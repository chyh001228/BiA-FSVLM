from typing import List
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BitsAndBytesConfig, CLIPVisionModel

from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    IMAGE_TOKEN_INDEX,
)

from .llava.model.language_model.llava_llama import (
    LlavaLlamaForCausalLM,
    LlavaLlamaModel,
)
from .segment_anything import build_sam_vit_h
import cv2


def _resolve_sam_checkpoint(path_or_hf_spec):
    """
    Resolve `--vision_pretrained` to a local .pth file path.

    This repo does not bundle model weights. `build_sam_vit_h()` (vendored,
    unmodified Meta SAM code) only knows how to `torch.load()` a local file,
    so a checkpoint hosted on the Hugging Face Hub has to be downloaded and
    cached first. Accepted forms for `path_or_hf_spec`:
      - an existing local path (used as-is, original behavior)
      - "hf://<repo_id>/<filename>", e.g. "hf://some-org/sam-vit-h/sam_vit_h_4b8939.pth"
        (downloaded and cached via `huggingface_hub.hf_hub_download`)
    The canonical upstream weights are also downloadable directly from Meta at
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    """
    if path_or_hf_spec is None:
        return None
    if os.path.isfile(path_or_hf_spec):
        return path_or_hf_spec
    if path_or_hf_spec.startswith("hf://"):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "Loading --vision_pretrained from the Hugging Face Hub requires "
                "`pip install huggingface_hub`."
            ) from e
        repo_and_file = path_or_hf_spec[len("hf://"):]
        repo_id, _, filename = repo_and_file.rpartition("/")
        if not repo_id or not filename:
            raise ValueError(
                f"Expected 'hf://<repo_id>/<filename>', got: {path_or_hf_spec}"
            )
        return hf_hub_download(repo_id=repo_id, filename=filename)
    raise FileNotFoundError(
        f"--vision_pretrained checkpoint not found: {path_or_hf_spec!r}. "
        "Pass a local path to sam_vit_h_4b8939.pth, or 'hf://<repo_id>/<filename>' "
        "to fetch it from the Hugging Face Hub."
    )


def _safe_gn_groups(channels: int, preferred: int = 8) -> int:
    """
    Largest group count <= preferred that evenly divides channels.

    GroupNorm requires channels % groups == 0. Ad-hoc dims (e.g. a
    dilation-branch width that doesn't divide by 8) previously caused the
    "8 if x % 8 == 0 else 1" pattern to silently fall back to a single
    group (= LayerNorm-over-all-channels), which is a much coarser norm
    than intended. This picks the closest safe value instead.
    """
    if channels <= 0:
        return 1
    for g in range(min(preferred, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def masks_noise(masks):
    def get_incoherent_mask(input_masks, sfact):
        mask = input_masks.float()
        w = input_masks.shape[-1]
        h = input_masks.shape[-2]
        mask_small = F.interpolate(mask, (h // sfact, w // sfact), mode="bilinear")
        mask_recover = F.interpolate(mask_small, (h, w), mode="bilinear")
        mask_residue = (mask - mask_recover).abs()
        mask_residue = (mask_residue >= 0.01).float()
        return mask_residue

    gt_masks_vector = masks / 255
    mask_noise = torch.randn(gt_masks_vector.shape, device=gt_masks_vector.device) * 1.0
    inc_masks = get_incoherent_mask(gt_masks_vector, 8)
    gt_masks_vector = ((gt_masks_vector + mask_noise * inc_masks) > 0.5).float()
    gt_masks_vector = gt_masks_vector * 255

    return gt_masks_vector


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale=1000,
    eps=1e-6,
):
    """
    Compute the DICE loss for mask prediction.
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Binary cross-entropy loss for mask prediction.
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss


class RefinerBenefitMixin:
    """
    Lightweight proxy-gain estimator for refinement modules.

    The model has no ground-truth mask at the refinement point, so the detector
    estimates whether a refinement is likely beneficial by checking whether the
    enhanced feature remains semantically stable while avoiding excessive energy
    or residual distortion. The resulting score is used only as a routing signal
    for BiAlign, not as an additional loss.

    Positive score  -> this refinement branch is considered reliable.
    Negative score  -> the corresponding BiAlign correction branch is disabled.
    """

    @staticmethod
    def _estimate_proxy_gain(before: torch.Tensor, after: torch.Tensor, eps: float = 1e-6):
        before_f = before.detach().float().flatten(1)
        after_f = after.detach().float().flatten(1)

        cos = F.cosine_similarity(before_f, after_f, dim=1).mean()
        before_energy = before_f.pow(2).mean(dim=1).sqrt().mean()
        after_energy = after_f.pow(2).mean(dim=1).sqrt().mean()
        energy_ratio = after_energy / (before_energy + eps)
        rel_delta = (after_f - before_f).pow(2).mean(dim=1).sqrt().mean() / (before_energy + eps)

        # A conservative heuristic:
        # - high cosine means the module preserves the original semantic space;
        # - energy ratio close to 1 means the module does not explode/collapse features;
        # - moderate residual change is allowed, but too-large change is penalized.
        gain = (cos - 0.80) + 0.30 * (0.35 - torch.abs(energy_ratio - 1.0)) + 0.20 * (0.35 - rel_delta)
        gain = torch.clamp(gain, min=-1.0, max=1.0)
        return gain

    @staticmethod
    def _estimate_proxy_gain_map(before: torch.Tensor, after: torch.Tensor, eps: float = 1e-6):
        """
        Spatial counterpart of `_estimate_proxy_gain`.

        The scalar version pools cosine/energy/residual statistics over the
        whole sample, which means one global number decides whether *every*
        spatial location of a [B, C, H, W] feature map is trustworthy. That
        is too coarse for farmland scenes where only part of the image (a
        cluster of parcels, a boundary region) may be poorly refined while
        the rest is fine. This computes the same criterion per spatial
        location so BiAlign can gate cross-modal correction region by
        region (a soft, gain-guided analogue of Mask2Former's masked
        attention) instead of all-or-nothing.

        Only meaningful for 4D [B, C, H, W] tensors; anything else falls
        back to the global scalar broadcast as a 1x1 map.
        """
        if before.dim() != 4:
            scalar = RefinerBenefitMixin._estimate_proxy_gain(before, after, eps)
            return scalar.view(1, 1, 1), scalar

        b_f = before.detach().float()
        a_f = after.detach().float()

        cos = F.cosine_similarity(b_f, a_f, dim=1)  # [B, H, W]
        before_energy = b_f.pow(2).mean(dim=1).sqrt()
        after_energy = a_f.pow(2).mean(dim=1).sqrt()
        energy_ratio = after_energy / (before_energy + eps)
        rel_delta = (a_f - b_f).pow(2).mean(dim=1).sqrt() / (before_energy + eps)

        gain_map = (
            (cos - 0.80)
            + 0.30 * (0.35 - torch.abs(energy_ratio - 1.0))
            + 0.20 * (0.35 - rel_delta)
        )
        gain_map = torch.clamp(gain_map, min=-1.0, max=1.0)  # [B, H, W]
        return gain_map, gain_map.mean()


class VisualFeatureRefiner(nn.Module, RefinerBenefitMixin):
    """
    Multi-scale visual feature refinement block for SAM image embeddings.
    Input:  [B, C, H, W]
    Output: [B, C, H, W]

    This is a redesign of the original single-branch 1x1-3x3-1x1 bottleneck.
    The original version renormalized the feature *after* adding the
    residual (`GroupNorm(x + branch(x))`), which rescales the frozen SAM
    embedding's per-group mean/variance on every forward pass regardless of
    how small the added branch is. That silently shifts the embedding
    distribution the (frozen or lightly-tuned) SAM prompt encoder / mask
    decoder were calibrated on, and the shift is invisible to the cosine
    based proxy-gain check because renormalization preserves direction
    (cosine stays high) while still changing absolute scale. This refiner
    instead follows the adapter convention used by domain-adapted SAM
    variants (SAM2 / MedSAM2): normalize *before* the branch (pre-norm,
    nnU-Net-style consistent norm placement), never renormalize the
    residual sum, zero-init the last projection, and gate the branch with a
    learnable scalar that starts near zero. The result is an exact identity
    map at initialization, so training starts from the frozen SAM baseline
    instead of an untrained random perturbation of it.

    The single fixed 3x3 receptive field is also replaced with a small
    parallel dilated-conv stack (rates 1/2/4), a lightweight ASPP-style
    branch inspired by DeepLabv3+, to better capture farmland plots at
    different scales (small fragmented parcels vs. large contiguous
    fields) without materially increasing parameter count.

    Besides the enhanced feature, the module stores a proxy-gain score in
    self.last_benefit (global scalar, kept for backward compatibility) and
    a per-location map in self.last_benefit_map. Both are passed to BiAlign
    to decide how strongly image features should be trusted when
    correcting the prompt.
    """
    def __init__(self, dim, hidden_dim=None, dropout=0.1, dilations=(1, 2, 4)):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.dilations = tuple(dilations)

        # Pre-activation norm: normalize the input to the branch, never the
        # residual sum, so the frozen SAM embedding scale is preserved.
        self.pre_norm = nn.GroupNorm(_safe_gn_groups(dim), dim)

        branch_width = max(hidden_dim // len(self.dilations), 8)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    dim, branch_width, kernel_size=3,
                    padding=d, dilation=d, bias=False,
                ),
                nn.GroupNorm(_safe_gn_groups(branch_width), branch_width),
                nn.GELU(),
            )
            for d in self.dilations
        ])

        merged_dim = branch_width * len(self.dilations)
        self.merge = nn.Conv2d(merged_dim, hidden_dim, kernel_size=1, bias=False)
        self.merge_norm = nn.GroupNorm(_safe_gn_groups(hidden_dim), hidden_dim)
        self.merge_act = nn.GELU()

        self.out_proj = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)
        # Zero-init the last projection: the branch contributes nothing at
        # step 0, so the module starts as an exact identity map.
        nn.init.zeros_(self.out_proj.weight)

        self.dropout = nn.Dropout2d(dropout)

        # Learnable, conservative-start gate (sigmoid(-4) ~= 0.018), mirroring
        # BiAlign's own image_gate initialization philosophy. Redundant with
        # the zero-init above at step 0, but keeps the branch conservative
        # even after out_proj has drifted away from zero during training.
        self.gate_logit = nn.Parameter(torch.tensor(-4.0))

        self.last_benefit = torch.tensor(0.0)
        self.last_benefit_map = None

    def forward(self, x):
        residual = x

        y = self.pre_norm(x)
        branch_outs = [branch(y) for branch in self.branches]
        y = torch.cat(branch_outs, dim=1)
        y = self.merge_act(self.merge_norm(self.merge(y)))
        y = self.out_proj(y)
        y = self.dropout(y)

        gate = torch.sigmoid(self.gate_logit)
        out = residual + gate * y

        benefit_map, benefit_scalar = self._estimate_proxy_gain_map(residual, out)
        self.last_benefit_map = benefit_map.to(device=out.device, dtype=out.dtype)
        self.last_benefit = benefit_scalar.to(device=out.device, dtype=out.dtype)
        return out


class PromptRefiner(nn.Module, RefinerBenefitMixin):
    """
    Lightweight residual prompt refinement block.
    Input:  [B, L, C]
    Output: [B, L, C]

    The module stores self.last_benefit, a prompt-side proxy-gain score. BiAlign
    uses this score to decide how strongly prompt features should be trusted when
    correcting image features.
    """
    def __init__(self, dim, hidden_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or dim

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.last_benefit = torch.tensor(0.0)

    def forward(self, x):
        residual = x
        y = self.fc1(x)
        y = self.act(y)
        y = self.dropout(y)
        y = self.fc2(y)
        y = self.dropout(y)
        y = y + residual
        y = self.norm(y)

        self.last_benefit = self._estimate_proxy_gain(residual, y).to(
            device=y.device,
            dtype=y.dtype,
        )
        return y


class BidirectionalSAMTextAligner(nn.Module):
    """
    Benefit-aware bidirectional BiAlign for FSVLM/LISA-style SAM decoding.

    Inputs:
      - image_embedding: SAM image embedding, usually [1, 256, 64, 64]
      - prompt_embeddings: [SEG] prompt embeddings, usually [K, 256]
      - visual_gain: proxy gain from VisualFeatureRefiner
      - prompt_gain: proxy gain from PromptRefiner

    Two gated correction directions are used:
      1) image -> prompt: image features correct the [SEG] prompt.
         Weight is controlled by positive visual_gain.
      2) prompt -> image: prompt features correct the SAM image embedding.
         Weight is controlled by positive prompt_gain.

    If a gain is negative, the corresponding correction direction is closed.
    Both correction outputs are norm-limited before being added, so BiAlign cannot
    over-perturb either the prompt embedding or the SAM image feature space.
    """

    def __init__(
        self,
        image_dim,
        prompt_dim,
        align_dim=None,
        num_queries=64,
        num_heads=8,
        dropout=0.1,
        max_prompt_update_ratio=0.25,
        max_image_update_ratio=0.10,
    ):
        super().__init__()
        align_dim = align_dim or prompt_dim
        if align_dim % num_heads != 0:
            num_heads = 1

        self.image_dim = image_dim
        self.prompt_dim = prompt_dim
        self.align_dim = align_dim
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.max_prompt_update_ratio = float(max_prompt_update_ratio)
        self.max_image_update_ratio = float(max_image_update_ratio)

        self.image_proj = nn.Conv2d(image_dim, align_dim, kernel_size=1, bias=False)
        self.prompt_proj = nn.Linear(prompt_dim, align_dim, bias=False)

        # Kept for visual-summary analysis and checkpoint compatibility.
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, align_dim) * 0.02)
        self.query_pos = nn.Parameter(torch.zeros(1, num_queries, align_dim))
        self.query_to_image = nn.MultiheadAttention(
            embed_dim=align_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # image -> prompt: prompt queries dense image tokens.
        self.prompt_to_query = nn.MultiheadAttention(
            embed_dim=align_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        # prompt -> image: image tokens query refined prompt tokens.
        self.image_to_prompt = nn.MultiheadAttention(
            embed_dim=align_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.query_norm = nn.LayerNorm(align_dim)
        self.prompt_norm = nn.LayerNorm(align_dim)
        self.image_token_norm = nn.LayerNorm(align_dim)

        self.prompt_ffn = nn.Sequential(
            nn.Linear(align_dim, align_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(align_dim * 4, align_dim),
            nn.Dropout(dropout),
        )
        self.image_ffn = nn.Sequential(
            nn.Linear(align_dim, align_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(align_dim * 4, align_dim),
            nn.Dropout(dropout),
        )

        self.prompt_out = nn.Sequential(
            nn.LayerNorm(align_dim),
            nn.Linear(align_dim, prompt_dim),
        )
        self.image_out = nn.Conv2d(align_dim, image_dim, kernel_size=1, bias=False)

        self.prompt_gate = nn.Sequential(
            nn.Linear(prompt_dim * 2, prompt_dim),
            nn.Sigmoid(),
        )
        self.image_gate = nn.Sequential(
            nn.Conv2d(image_dim * 2, image_dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # Learnable output-scale caps. The external gain weights decide which
        # branch dominates; these scales keep the branch outputs conservative.
        self.prompt_residual_scale = nn.Parameter(torch.tensor(0.05))
        self.image_residual_scale = nn.Parameter(torch.tensor(0.02))

        gate_conv = self.image_gate[0]
        nn.init.zeros_(gate_conv.weight)
        nn.init.constant_(gate_conv.bias, -4.0)  # sigmoid(-4) ~= 0.018

        self.image_norm = nn.GroupNorm(_safe_gn_groups(image_dim), image_dim)

    def _build_attn_bias_from_gain_map(self, gain_map, num_queries, bias_scale=2.0):
        """
        Turn a per-location visual proxy-gain map into an additive
        attention bias for `prompt_to_query` (image-to-prompt branch).

        This is a soft, continuous analogue of Mask2Former's masked
        attention: instead of a hard binary mask restricting queries to a
        predicted region, image tokens the visual refiner marked unreliable
        (low/negative gain) receive a negative bias so the [SEG] prompt
        attends to them less, while reliable tokens receive a mild boost.
        Falls back to no bias (uniform attention, original behavior) if no
        map is given or its spatial size doesn't match the image tokens.

        gain_map: [B, H, W], roughly in [-1, 1].
        Returns:  [B * num_heads, num_queries, H*W] additive bias, or None.
        """
        if gain_map is None:
            return None
        if gain_map.dim() != 3:
            return None

        b = gain_map.shape[0]
        flat = gain_map.reshape(b, -1)  # [B, HW]
        bias = torch.clamp(flat, min=-1.0, max=1.0) * bias_scale  # [B, HW]
        bias = bias.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, HW]
        bias = bias.expand(b, self.num_heads, num_queries, flat.shape[1])
        bias = bias.reshape(b * self.num_heads, num_queries, flat.shape[1])
        return bias

    @staticmethod
    def _to_batched_prompts(prompt_embeddings):
        if prompt_embeddings.dim() == 2:
            return prompt_embeddings.unsqueeze(0), "KC"
        if prompt_embeddings.dim() == 3 and prompt_embeddings.shape[1] == 1:
            return prompt_embeddings.squeeze(1).unsqueeze(0), "K1C"
        if prompt_embeddings.dim() == 3:
            return prompt_embeddings, "BKC"
        raise ValueError(f"Unsupported prompt_embeddings shape: {prompt_embeddings.shape}")

    @staticmethod
    def _restore_prompts(prompt_embeddings, style):
        if style == "KC":
            return prompt_embeddings.squeeze(0)
        if style == "K1C":
            return prompt_embeddings.squeeze(0).unsqueeze(1)
        return prompt_embeddings

    @staticmethod
    def _as_gain_tensor(gain, device, dtype):
        if gain is None:
            return torch.zeros((), device=device, dtype=dtype)
        if not torch.is_tensor(gain):
            gain = torch.tensor(float(gain), device=device, dtype=dtype)
        else:
            gain = gain.to(device=device, dtype=dtype)
        return gain.mean()

    @staticmethod
    def _limit_residual(delta, reference, max_ratio: float, eps: float = 1e-6):
        if max_ratio <= 0:
            return delta * 0.0
        reduce_dims = tuple(range(1, delta.dim()))
        delta_norm = delta.float().pow(2).mean(dim=reduce_dims, keepdim=True).sqrt()
        ref_norm = reference.float().pow(2).mean(dim=reduce_dims, keepdim=True).sqrt()
        limit = float(max_ratio) * ref_norm
        scale = torch.clamp(limit / (delta_norm + eps), max=1.0).to(
            device=delta.device,
            dtype=delta.dtype,
        )
        return delta * scale

    @staticmethod
    def _branch_weights(visual_gain, prompt_gain, device, dtype, eps: float = 1e-6):
        # Negative gain closes the corresponding branch.
        # visual_gain controls image -> prompt correction.
        # prompt_gain controls prompt -> image correction.
        vg = BidirectionalSAMTextAligner._as_gain_tensor(visual_gain, device, dtype)
        pg = BidirectionalSAMTextAligner._as_gain_tensor(prompt_gain, device, dtype)

        v_pos = torch.clamp(F.relu(vg), max=1.0)
        p_pos = torch.clamp(F.relu(pg), max=1.0)
        total = v_pos + p_pos
        active_mag = torch.clamp(total, max=1.0)

        w_image_to_prompt = active_mag * v_pos / (total + eps)
        w_prompt_to_image = active_mag * p_pos / (total + eps)

        return w_image_to_prompt, w_prompt_to_image, vg.detach(), pg.detach()

    def forward(
        self,
        image_embedding,
        prompt_embeddings,
        visual_gain=None,
        prompt_gain=None,
        visual_gain_map=None,
    ):
        if prompt_embeddings is None:
            return image_embedding, prompt_embeddings

        prompt_batched, style = self._to_batched_prompts(prompt_embeddings)
        if prompt_batched.shape[1] == 0:
            return image_embedding, prompt_embeddings

        b_img, _, h, w = image_embedding.shape
        b_prompt = prompt_batched.shape[0]
        if b_prompt != b_img:
            if b_img == 1 and b_prompt > 1:
                image_embedding = image_embedding.expand(b_prompt, -1, -1, -1).contiguous()
                if visual_gain_map is not None and visual_gain_map.shape[0] == 1:
                    visual_gain_map = visual_gain_map.expand(b_prompt, -1, -1).contiguous()
                b_img = b_prompt
            elif b_prompt == 1 and b_img > 1:
                prompt_batched = prompt_batched.expand(b_img, -1, -1).contiguous()
                b_prompt = b_img
            else:
                raise ValueError(
                    f"Batch mismatch: image batch={b_img}, prompt batch={b_prompt}"
                )

        if (
            visual_gain_map is not None
            and (visual_gain_map.dim() != 3 or visual_gain_map.shape[-2:] != (h, w))
        ):
            # Shape mismatch (e.g. visual refiner disabled or stale cache) —
            # fall back to no spatial bias rather than risk a hard crash.
            visual_gain_map = None

        w_i2p, w_p2i, vg_det, pg_det = self._branch_weights(
            visual_gain,
            prompt_gain,
            device=image_embedding.device,
            dtype=image_embedding.dtype,
        )
        self.last_visual_gain = vg_det
        self.last_prompt_gain = pg_det
        self.last_image_to_prompt_weight = w_i2p.detach()
        self.last_prompt_to_image_weight = w_p2i.detach()

        # Dense visual tokens from SAM image embedding.
        image_tokens = self.image_proj(image_embedding).flatten(2).transpose(1, 2)  # [B, HW, D]
        image_tokens = self.image_token_norm(image_tokens)

        # Visual-summary attention for interpretability. It does not directly
        # determine the final residual; the actual correction is gain-gated below.
        queries = self.query_tokens + self.query_pos
        queries = self.query_norm(queries.expand(b_img, -1, -1))
        visual_queries, q2i_weights = self.query_to_image(
            queries,
            image_tokens,
            image_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        self.last_q2i_weights = q2i_weights.detach()
        self.last_q2i_map = q2i_weights.detach().mean(dim=1).mean(dim=1).view(b_img, h, w)
        visual_queries = self.query_norm(visual_queries + queries)

        # ------------------------------------------------------------------
        # 1) Image features correct prompt features: image -> prompt.
        #    This branch is strong only when visual_gain > 0.
        # ------------------------------------------------------------------
        prompt_tokens = self.prompt_norm(self.prompt_proj(prompt_batched))
        attn_bias = self._build_attn_bias_from_gain_map(
            visual_gain_map, num_queries=prompt_tokens.shape[1]
        )
        prompt_context, p2i_weights = self.prompt_to_query(
            prompt_tokens,
            image_tokens,
            image_tokens,
            need_weights=True,
            average_attn_weights=False,
            attn_mask=attn_bias,
        )
        self.last_p2q_weights = p2i_weights.detach()
        prompt_tokens_refined = self.prompt_norm(prompt_tokens + prompt_context)
        prompt_tokens_refined = self.prompt_norm(
            prompt_tokens_refined + self.prompt_ffn(prompt_tokens_refined)
        )
        prompt_delta = self.prompt_out(prompt_tokens_refined)
        prompt_gate = self.prompt_gate(torch.cat([prompt_batched, prompt_delta], dim=-1))
        prompt_delta = prompt_gate * prompt_delta
        prompt_delta = self._limit_residual(
            prompt_delta,
            prompt_batched,
            max_ratio=self.max_prompt_update_ratio,
        )
        prompt_scale = torch.tanh(self.prompt_residual_scale).to(
            device=image_embedding.device,
            dtype=image_embedding.dtype,
        )
        refined_prompt = prompt_batched + w_i2p * prompt_scale * prompt_delta

        # ------------------------------------------------------------------
        # 2) Prompt features correct image features: prompt -> image.
        #    This branch is strong only when prompt_gain > 0.
        #    Uses the ORIGINAL projected prompt tokens (not refined_prompt)
        #    as key/value, so branch 2 does not consume branch 1's output.
        #    Chaining them would let a low-quality image-to-prompt
        #    correction (gated by visual_gain) leak into the prompt-to-image
        #    correction (gated by prompt_gain) within a single forward pass,
        #    compounding errors instead of keeping the two directions
        #    independently gated as the gain design intends.
        # ------------------------------------------------------------------
        image_residual = image_tokens
        image_tokens2, i2p_weights = self.image_to_prompt(
            image_tokens,
            prompt_tokens,
            prompt_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        self.last_i2p_weights = i2p_weights.detach()
        image_tokens2 = self.image_token_norm(image_tokens2 + image_residual)
        image_tokens2 = self.image_token_norm(image_tokens2 + self.image_ffn(image_tokens2))
        image_delta = image_tokens2.transpose(1, 2).reshape(b_img, self.align_dim, h, w)
        image_delta = self.image_out(image_delta)

        # Normalize BEFORE gating (not after): GroupNorm renormalizes its
        # input to roughly unit variance per group, so applying it after
        # `image_gate` (initialized to sigmoid(-4) ~= 0.018, i.e.
        # deliberately near-zero) would rescale the suppressed delta right
        # back up and silently cancel the conservative-start init.
        image_delta = self.image_norm(image_delta)
        image_gate = self.image_gate(torch.cat([image_embedding, image_delta], dim=1))
        image_delta = image_gate * image_delta
        image_delta = self._limit_residual(
            image_delta,
            image_embedding,
            max_ratio=self.max_image_update_ratio,
        )
        image_scale = torch.tanh(self.image_residual_scale).to(
            device=image_embedding.device,
            dtype=image_embedding.dtype,
        )
        refined_image = image_embedding + w_p2i * image_scale * image_delta

        if style in ("KC", "K1C") and refined_image.shape[0] != 1:
            refined_image = refined_image.mean(dim=0, keepdim=True)

        return refined_image, self._restore_prompts(refined_prompt, style)


class FSVLMMetaModel:
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(FSVLMMetaModel, self).__init__(config)

        self.config = config
        if not hasattr(self.config, "train_mask_decoder"):
            self.config.train_mask_decoder = kwargs["train_mask_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
            self.initialize_fsvlm_modules(self.config)

    def initialize_fsvlm_modules(self, config):
        # SAM: freeze image encoder / prompt encoder backbone, optionally train mask decoder
        self.visual_model = build_sam_vit_h(_resolve_sam_checkpoint(self.vision_pretrained))
        for param in self.visual_model.parameters():
            param.requires_grad = False

        if config.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True

        # Projection layer: map LLM hidden states to segmentation prompt space
        in_dim = config.hidden_size
        out_dim = config.out_dim
        text_fc = [
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])
        self.text_hidden_fcs.train()
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True

        # Visual feature refinement after SAM image encoder
        sam_embed_dim = self.visual_model.image_encoder.neck[0].out_channels
        self.visual_feature_refiner = VisualFeatureRefiner(
            dim=sam_embed_dim,
            hidden_dim=sam_embed_dim,
            dropout=0.1,
        )
        self.visual_feature_refiner.train()
        for param in self.visual_feature_refiner.parameters():
            param.requires_grad = True

        # Prompt refinement after text_hidden_fcs and before [SEG] extraction
        self.seg_prompt_refiner = PromptRefiner(
            dim=out_dim,
            hidden_dim=out_dim,
            dropout=0.1,
        )
        self.seg_prompt_refiner.train()
        for param in self.seg_prompt_refiner.parameters():
            param.requires_grad = True

        # SBANet-inspired bidirectional alignment between SAM image embeddings
        # and [SEG] prompt embeddings. This is the main added module.
        self.bidirectional_sam_text_aligner = BidirectionalSAMTextAligner(
            image_dim=sam_embed_dim,
            prompt_dim=out_dim,
            align_dim=out_dim,
            num_queries=getattr(config, "bidir_num_queries", 64),
            num_heads=getattr(config, "bidir_num_heads", 8),
            dropout=getattr(config, "bidir_dropout", 0.1),
        )
        self.bidirectional_sam_text_aligner.train()
        for param in self.bidirectional_sam_text_aligner.parameters():
            param.requires_grad = True

        # All three modules are always active in this release (VisualFeatureRefiner,
        # PromptRefiner, and gain-guided BiAlign). `enable_analysis_cache` / `analysis_cache`
        # support the optional heatmap/attention-map introspection in
        # `_cache_analysis_heatmap()`, unrelated to module toggling.
        self.use_prompt_refiner = True
        self.use_visual_refiner = True
        self.use_bialign = True
        self.enable_analysis_cache = False
        self.analysis_cache = {}


class FSVLMModel(FSVLMMetaModel, LlavaLlamaModel):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(FSVLMModel, self).__init__(config, **kwargs)

        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class FSVLMForCausalLM(LlavaLlamaForCausalLM):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14"
            )
        else:
            config.mm_vision_tower = config.vision_tower

        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.seg_token_idx = kwargs.pop("seg_token_idx")
        super().__init__(config)

        self.model = FSVLMModel(config, **kwargs)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def _align_seg_mask_to_hidden(self, seg_mask_i: torch.Tensor, hidden_len: int):
        """Make seg_token_mask length match hidden-state sequence length."""
        if seg_mask_i.numel() == hidden_len:
            return seg_mask_i
        if seg_mask_i.numel() > hidden_len:
            # Keep the tail because text tokens are after image tokens.
            return seg_mask_i[-hidden_len:]
        pad = torch.zeros(
            hidden_len - seg_mask_i.numel(),
            device=seg_mask_i.device,
            dtype=torch.bool,
        )
        return torch.cat([pad, seg_mask_i], dim=0)

    def _fallback_prompt_embedding(
        self,
        hidden_state_i: torch.Tensor,
        token_ids_i: torch.Tensor,
        attention_mask_i: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Fallback prompt when generated output does not contain [SEG].

        This keeps heatmap / mask analysis from silently producing no output.
        We use the mean hidden state of valid text tokens as a soft prompt.
        """
        text_len = token_ids_i.shape[0]
        text_states = hidden_state_i[-text_len:]

        if attention_mask_i is not None and attention_mask_i.shape[0] == text_len:
            valid = attention_mask_i.bool()
            if valid.any():
                return text_states[valid].mean(dim=0, keepdim=True)

        return text_states.mean(dim=0, keepdim=True)

    def _collect_prompt_embeddings(
        self,
        last_hidden_state: torch.Tensor,
        seg_token_mask: torch.Tensor,
        input_ids: torch.Tensor,
        attention_masks: torch.Tensor = None,
        offset: torch.Tensor = None,
    ):
        """
        Collect [SEG] embeddings per image.

        If no [SEG] token is found, use pooled text hidden state as fallback.
        This is important for baseline / weak checkpoints where generation may
        miss [SEG], otherwise no heatmap files will be produced.
        """
        if last_hidden_state.dim() == 2:
            last_hidden_state = last_hidden_state.unsqueeze(0)

        if offset is None:
            offset = torch.arange(
                0,
                input_ids.shape[0] + 1,
                device=input_ids.device,
                dtype=torch.long,
            )

        pred_embeddings = []
        hidden_len = last_hidden_state.shape[1]

        for i in range(len(offset) - 1):
            start_i = int(offset[i].item())
            end_i = int(offset[i + 1].item())
            emb_list = []

            for j in range(start_i, end_i):
                mask_j = self._align_seg_mask_to_hidden(seg_token_mask[j], hidden_len)
                emb_j = last_hidden_state[j][mask_j]

                if emb_j.shape[0] == 0:
                    attn_j = attention_masks[j] if attention_masks is not None else None
                    emb_j = self._fallback_prompt_embedding(
                        last_hidden_state[j],
                        input_ids[j],
                        attn_j,
                    )

                if emb_j.shape[0] > 0:
                    emb_list.append(emb_j)

            if len(emb_list) == 0:
                # Last-resort safeguard.
                j = start_i
                attn_j = attention_masks[j] if attention_masks is not None else None
                emb_list.append(
                    self._fallback_prompt_embedding(
                        last_hidden_state[j],
                        input_ids[j],
                        attn_j,
                    )
                )

            pred_embeddings.append(torch.cat(emb_list, dim=0))

        return pred_embeddings

    def clear_analysis_cache(self):
        if hasattr(self.model, "analysis_cache"):
            self.model.analysis_cache = {}
        return self

    def compute_prompt_image_attention_map(self, image_embedding, prompt_embedding):
        """
        Unified prompt-to-image heatmap for all variants.

        This does not depend on BiAlign internal attention, so the four variants
        can be compared fairly:
            query = mean [SEG] prompt embedding
            key   = SAM image spatial tokens
            heatmap = softmax(query @ key^T)
        """
        if prompt_embedding is None:
            return None
        if prompt_embedding.dim() == 2:
            prompt_embedding = prompt_embedding.unsqueeze(0)  # [1, K, C]
        elif prompt_embedding.dim() == 3 and prompt_embedding.shape[1] == 1:
            prompt_embedding = prompt_embedding.squeeze(1).unsqueeze(0)  # [1, K, C]

        b, c, h, w = image_embedding.shape
        image_tokens = image_embedding.flatten(2).transpose(1, 2)  # [B, HW, C]

        if prompt_embedding.shape[0] != b:
            if prompt_embedding.shape[0] == 1:
                prompt_embedding = prompt_embedding.expand(b, -1, -1).contiguous()
            elif b == 1:
                image_tokens = image_tokens.expand(prompt_embedding.shape[0], -1, -1).contiguous()
                b = prompt_embedding.shape[0]
            else:
                raise ValueError(
                    f"Batch mismatch for heatmap: image={image_embedding.shape}, prompt={prompt_embedding.shape}"
                )

        q = prompt_embedding.mean(dim=1, keepdim=True)  # [B, 1, C]
        # Use only the common channel dimension if a custom model changes dimensions.
        c_common = min(q.shape[-1], image_tokens.shape[-1])
        q = q[..., :c_common]
        k = image_tokens[..., :c_common]
        logits = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(max(c_common, 1))
        heatmap = F.softmax(logits, dim=-1).view(b, h, w)
        return heatmap

    def _cache_analysis_heatmap(self, image_embedding_i, prompt_embedding_i):
        # Always cache during evaluate/model_forward.
        # DeepSpeed + PEFT wrappers may set enable_analysis_cache on a wrapper object
        # rather than on self.model, which makes a guarded cache silently empty.
        # Caching detached CPU tensors is cheap for the analysis script and avoids
        # missing heatmap files.
        if not hasattr(self.model, "analysis_cache") or self.model.analysis_cache is None:
            self.model.analysis_cache = {}

        heatmap = self.compute_prompt_image_attention_map(
            image_embedding_i,
            prompt_embedding_i,
        )
        if heatmap is not None:
            self.model.analysis_cache.setdefault("unified_heatmaps", []).append(
                heatmap.detach().float().cpu()
            )

        aligner = getattr(self.model, "bidirectional_sam_text_aligner", None)
        if aligner is not None and hasattr(aligner, "last_q2i_map"):
            self.model.analysis_cache.setdefault("bialign_q2i_maps", []).append(
                aligner.last_q2i_map.detach().float().cpu()
            )

    def get_extra_module_param_counts(self):
        """Return parameter counts of the added modules."""
        counts = {"prompt_refiner": 0, "visual_refiner": 0, "bialign": 0}
        if hasattr(self.model, "seg_prompt_refiner"):
            counts["prompt_refiner"] = sum(p.numel() for p in self.model.seg_prompt_refiner.parameters())
        if hasattr(self.model, "visual_feature_refiner"):
            counts["visual_refiner"] = sum(p.numel() for p in self.model.visual_feature_refiner.parameters())
        if hasattr(self.model, "bidirectional_sam_text_aligner"):
            counts["bialign"] = sum(p.numel() for p in self.model.bidirectional_sam_text_aligner.parameters())
        return counts

    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        # Frozen SAM image encoder
        with torch.no_grad():
            image_embeddings_list = []
            for i in range(pixel_values.shape[0]):
                torch.cuda.empty_cache()
                image_embeddings = self.model.visual_model.image_encoder(
                    pixel_values[i].unsqueeze(0)
                )
                image_embeddings_list.append(image_embeddings)
            torch.cuda.empty_cache()
            image_embeddings = torch.cat(image_embeddings_list, 0)

        # Trainable visual refinement (always enabled; see self.use_visual_refiner in __init__).
        self.model.last_visual_refiner_gain = torch.zeros(
            (), device=image_embeddings.device, dtype=image_embeddings.dtype
        )
        self.model.last_visual_refiner_gain_map = None
        if (
            hasattr(self.model, "visual_feature_refiner")
            and getattr(self.model, "use_visual_refiner", True)
        ):
            image_embeddings = self.model.visual_feature_refiner(image_embeddings)
            self.model.last_visual_refiner_gain = getattr(
                self.model.visual_feature_refiner,
                "last_benefit",
                self.model.last_visual_refiner_gain,
            )
            self.model.last_visual_refiner_gain_map = getattr(
                self.model.visual_feature_refiner,
                "last_benefit_map",
                None,
            )

        return image_embeddings

    def predict(
        self,
        points=None,
        boxes=None,
        masks=None,
        text_embeding=None,
        image_embeddings=None,
        multimask_output=1,
    ):
        (
            sparse_embeddings,
            dense_embeddings,
        ) = self.model.visual_model.prompt_encoder(
            points=None,
            boxes=None,
            masks=None,
            text_embeds=text_embeding,
        )
        sparse_embeddings = sparse_embeddings.to(text_embeding.dtype)

        low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )
        return low_res_masks, iou_predictions

    def forward(self, **kwargs):
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        return self.model_forward(**kwargs)

    def model_forward(
        self,
        images: torch.FloatTensor,
        images_clip: torch.FloatTensor,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor,
        attention_masks: torch.LongTensor,
        offset: torch.LongTensor,
        masks_list: List[torch.FloatTensor],
        label_list: List[torch.Tensor],
        resize_list: List[tuple],
        inference: bool = False,
        **kwargs,
    ):
        image_embeddings = self.get_visual_embs(images)

        batch_size = image_embeddings.shape[0]
        assert batch_size == len(offset) - 1

        seg_token_mask = input_ids[:, 1:] == self.seg_token_idx
        seg_token_mask = torch.cat(
            [
                seg_token_mask,
                torch.zeros((seg_token_mask.shape[0], 1), device=input_ids.device).bool(),
            ],
            dim=1,
        )

        seg_token_mask = torch.cat(
            [
                torch.zeros((seg_token_mask.shape[0], 255), device=input_ids.device).bool(),
                seg_token_mask,
            ],
            dim=1,
        )

        if inference:
            n_batch = 1
            length = input_ids.shape[0]
            assert images_clip.shape[0] == 1
            images_clip_extend = images_clip.expand(length, -1, -1, -1).contiguous()

            output_hidden_states = []
            for i in range(n_batch):
                start_i, end_i = i * length, min((i + 1) * length, input_ids.shape[0])
                output_i = super().forward(
                    images=images_clip_extend[: end_i - start_i],
                    attention_mask=attention_masks[start_i:end_i],
                    input_ids=input_ids[start_i:end_i],
                    output_hidden_states=True,
                )
                output_hidden_states.append(output_i.hidden_states)
                torch.cuda.empty_cache()

            output_hidden_states_list = []
            output_hidden_states_level = torch.cat(output_hidden_states, dim=0)
            output_hidden_states_list.append(output_hidden_states_level)
            output_hidden_states = output_hidden_states_list
            output = None

        else:
            images_clip_list = []
            for i in range(len(offset) - 1):
                start_i, end_i = offset[i], offset[i + 1]
                images_clip_i = (
                    images_clip[i]
                    .unsqueeze(0)
                    .expand(end_i - start_i, -1, -1, -1)
                    .contiguous()
                )
                images_clip_list.append(images_clip_i)
            images_clip = torch.cat(images_clip_list, dim=0)

            output = super().forward(
                images=images_clip,
                attention_mask=attention_masks,
                input_ids=input_ids,
                labels=labels,
                output_attentions=True,
                output_hidden_states=True,
            )

            output_hidden_states = output.hidden_states

        hidden_states = []

        assert len(self.model.text_hidden_fcs) == 1
        x = self.model.text_hidden_fcs[0](output_hidden_states[-1])
        self.model.last_prompt_refiner_gain = torch.zeros(
            (), device=x.device, dtype=x.dtype
        )
        if (
            hasattr(self.model, "seg_prompt_refiner")
            and getattr(self.model, "use_prompt_refiner", True)
        ):
            x = self.model.seg_prompt_refiner(x)
            self.model.last_prompt_refiner_gain = getattr(
                self.model.seg_prompt_refiner,
                "last_benefit",
                self.model.last_prompt_refiner_gain,
            )
        hidden_states.append(x)
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

        pred_embeddings = self._collect_prompt_embeddings(
            last_hidden_state=last_hidden_state,
            seg_token_mask=seg_token_mask,
            input_ids=input_ids,
            attention_masks=attention_masks,
            offset=offset,
        )

        multimask_output = False
        pred_masks = []

        for i in range(len(pred_embeddings)):
            image_embedding_i = image_embeddings[i].unsqueeze(0)
            prompt_embedding_i = pred_embeddings[i]

            # SBANet-style bidirectional alignment:
            # 1) visual SAM embedding refines [SEG] prompt embedding;
            # 2) refined [SEG] prompt embedding refines SAM image embedding.
            if (
                hasattr(self.model, "bidirectional_sam_text_aligner")
                and getattr(self.model, "use_bialign", True)
            ):
                image_embedding_i, prompt_embedding_i = self.model.bidirectional_sam_text_aligner(
                    image_embedding_i,
                    prompt_embedding_i,
                    visual_gain=getattr(self.model, "last_visual_refiner_gain", None),
                    prompt_gain=getattr(self.model, "last_prompt_refiner_gain", None),
                    visual_gain_map=(
                        self.model.last_visual_refiner_gain_map[i : i + 1]
                        if getattr(self.model, "last_visual_refiner_gain_map", None) is not None
                        else None
                    ),
                )

            self._cache_analysis_heatmap(image_embedding_i, prompt_embedding_i)

            (
                sparse_embeddings,
                dense_embeddings,
            ) = self.model.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=prompt_embedding_i.unsqueeze(1),
            )
            sparse_embeddings = sparse_embeddings.to(prompt_embedding_i.dtype)

            low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                image_embeddings=image_embedding_i,
                image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )

            pred_mask = self.model.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )
            pred_masks.append(pred_mask[:, 0])

        model_output = output
        gt_masks = masks_list

        if inference:
            return {
                "pred_masks": pred_masks,
                "gt_masks": gt_masks,
            }

        output = model_output.logits

        ce_loss = model_output.loss
        ce_loss = ce_loss * self.ce_loss_weight

        mask_bce_loss = 0
        mask_dice_loss = 0
        num_masks = 0
        for batch_idx in range(len(pred_masks)):
            gt_mask = gt_masks[batch_idx]
            pred_mask = pred_masks[batch_idx]

            assert gt_mask.shape[0] == pred_mask.shape[0], (
                f"gt_mask.shape: {gt_mask.shape}, pred_mask.shape: {pred_mask.shape}"
            )

            mask_bce_loss += (
                sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                * gt_mask.shape[0]
            )
            mask_dice_loss += (
                dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                * gt_mask.shape[0]
            )
            num_masks += gt_mask.shape[0]

        mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
        mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        mask_loss = mask_bce_loss + mask_dice_loss

        loss = ce_loss + mask_loss

        return {
            "loss": loss,
            "ce_loss": ce_loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
        }

    def evaluate(
        self,
        images_clip,
        images,
        input_ids,
        resize_list,
        original_size_list,
        max_new_tokens=32,
        tokenizer=None,
        attention_mask=None,
        force_seg_token=True,
    ):
        if attention_mask is None:
            if tokenizer is not None and tokenizer.pad_token_id is not None:
                attention_mask = (input_ids != tokenizer.pad_token_id).long()
            else:
                attention_mask = torch.ones_like(
                    input_ids, dtype=torch.long, device=input_ids.device
                )
        else:
            attention_mask = attention_mask.to(input_ids.device)

        with torch.no_grad():
            # For segmentation evaluation, do not depend on free-form language generation.
            # Free generation often produces no [SEG] token, causing the fallback pooled-text
            # prompt to be used and making ablation metrics unstable.
            # We deterministically append one [SEG] token after the conversation prompt
            # and extract its hidden state as the SAM text prompt.
            if force_seg_token:
                seg_ids = torch.full(
                    (input_ids.shape[0], 1),
                    int(self.seg_token_idx),
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                output_ids = torch.cat([input_ids, seg_ids], dim=1)
            else:
                outputs = self.generate(
                    images=images_clip,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    return_dict_in_generate=True,
                    output_attentions=True,
                )
                output_ids = outputs.sequences

            full_attention_mask = torch.ones_like(
                output_ids, dtype=torch.long, device=output_ids.device
            )

            full_outputs = super().forward(
                images=images_clip,
                input_ids=output_ids,
                attention_mask=full_attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )

            output_hidden_states = full_outputs.hidden_states[-1]

            seg_token_mask = output_ids[:, 1:] == self.seg_token_idx
            seg_token_mask = torch.cat(
                [
                    seg_token_mask,
                    torch.zeros(
                        (seg_token_mask.shape[0], 1),
                        device=output_ids.device,
                        dtype=torch.bool,
                    ),
                ],
                dim=1,
            )
            seg_token_mask = torch.cat(
                [
                    torch.zeros(
                        (seg_token_mask.shape[0], 255),
                        device=output_ids.device,
                        dtype=torch.bool,
                    ),
                    seg_token_mask,
                ],
                dim=1,
            )

            hidden_states = []
            assert len(self.model.text_hidden_fcs) == 1
            x = self.model.text_hidden_fcs[0](output_hidden_states)
            self.model.last_prompt_refiner_gain = torch.zeros(
                (), device=x.device, dtype=x.dtype
            )
            if (
                hasattr(self.model, "seg_prompt_refiner")
                and getattr(self.model, "use_prompt_refiner", True)
            ):
                x = self.model.seg_prompt_refiner(x)
                self.model.last_prompt_refiner_gain = getattr(
                    self.model.seg_prompt_refiner,
                    "last_benefit",
                    self.model.last_prompt_refiner_gain,
                )
            hidden_states.append(x)

            last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

            if last_hidden_state.dim() == 2:
                last_hidden_state = last_hidden_state.unsqueeze(0)

            pred_embeddings = self._collect_prompt_embeddings(
                last_hidden_state=last_hidden_state,
                seg_token_mask=seg_token_mask,
                input_ids=output_ids,
                attention_masks=full_attention_mask,
                offset=None,
            )

            image_embeddings = self.get_visual_embs(images)

            multimask_output = False
            pred_masks = []
            for i in range(len(pred_embeddings)):
                image_embedding_i = image_embeddings[i].unsqueeze(0)
                prompt_embedding_i = pred_embeddings[i]

                if (
                    hasattr(self.model, "bidirectional_sam_text_aligner")
                    and getattr(self.model, "use_bialign", True)
                ):
                    image_embedding_i, prompt_embedding_i = self.model.bidirectional_sam_text_aligner(
                        image_embedding_i,
                        prompt_embedding_i,
                        visual_gain=getattr(self.model, "last_visual_refiner_gain", None),
                        prompt_gain=getattr(self.model, "last_prompt_refiner_gain", None),
                        visual_gain_map=(
                            self.model.last_visual_refiner_gain_map[i : i + 1]
                            if getattr(self.model, "last_visual_refiner_gain_map", None) is not None
                            else None
                        ),
                    )

                self._cache_analysis_heatmap(image_embedding_i, prompt_embedding_i)

                low_res_masks, iou_predictions = self.predict(
                    points=None,
                    text_embeding=prompt_embedding_i.unsqueeze(1),
                    image_embeddings=image_embedding_i,
                    multimask_output=multimask_output,
                )

                pred_mask = self.model.visual_model.postprocess_masks(
                    low_res_masks,
                    input_size=resize_list[i],
                    original_size=original_size_list[i],
                )
                pred_masks.append(pred_mask[:, 0])

        return output_ids, pred_masks
