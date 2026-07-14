# test.py
# -*- coding: utf-8 -*-
"""
Inference / evaluation script for BiA-FSVLM.

    - model is loaded by FSVLMForCausalLM.from_pretrained(args.version, ...)
    - test data is read from base_dir/test/lbl/*.png and base_dir/test/img/*
    - inference uses model.evaluate(...)
    - metrics: Accuracy, Accuracy_Class, mIoU, fwIoU, Mdice, Mrecall

Notes:
    - initializes SAM/refiner/BiAlign modules before inference
    - recreates the LoRA wrapper used during training before loading the
      DeepSpeed checkpoint (see apply_lora_for_eval), since a raw
      FSVLMForCausalLM state dict won't match LoRA-prefixed checkpoint keys
    - supports both --local_rank and --local-rank
"""

import argparse
import csv
import glob
import os
import sys
import re
from pathlib import Path

import cv2
import deepspeed  # kept for environment compatibility; not required by default
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor
from peft import LoraConfig, get_peft_model

from model.bia_fsvlm import FSVLMForCausalLM
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.metrics import Evaluator
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
    AverageMeter,
    Summary,
    intersectionAndUnionGPU,
)

def parse_args(args):
    parser = argparse.ArgumentParser(description="BiA-FSVLM inference / evaluation script")
    parser.add_argument(
        "--version", default="liuhaotian/llava-v1.5-7b", type=str,
        help="Base LLaVA backbone (local dir or HF Hub repo id) used to construct "
             "the model before loading the trained checkpoint via --ckpt_dir.",
    )
    parser.add_argument("--ckpt_dir", default="", type=str, help="DeepSpeed checkpoint dir or mp_rank_00_model_states.pt path")
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)
    parser.add_argument("--base_dir", default="./dataset/", type=str)
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for inference",
    )
    parser.add_argument("--encode_type", default="clip-vit")
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--vision-tower", default="openai/clip-vit-large-patch14", type=str)
    parser.add_argument("--local_rank", "--local-rank", default=0, type=int)
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )

    # Keep the same model initialization kwargs as the training script.
    parser.add_argument(
        "--vision_pretrained", default="./checkpoints/sam_vit_h_4b8939.pth", type=str,
        help="Local path to the SAM ViT-H checkpoint, or 'hf://<repo_id>/<filename>' "
             "to fetch it from the Hugging Face Hub (see model/bia_fsvlm.py).",
    )
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=0.5, type=float)
    parser.add_argument("--bce_loss_weight", default=2.0, type=float)

    # BiAlign config, consistent with train.py.
    parser.add_argument("--bidir_num_queries", default=64, type=int)
    parser.add_argument("--bidir_num_heads", default=8, type=int)
    parser.add_argument("--bidir_dropout", default=0.1, type=float)

    # Keep the original prompt behavior, but make it configurable.
    parser.add_argument("--prompt_text", default="This is a remote sensing image. Please segment farmland", type=str)

    # Metrics / output
    parser.add_argument("--metrics_csv", default="./best_result/test_result.csv", type=str)
    parser.add_argument("--save_pred", action="store_true", default=True)
    parser.add_argument("--save_overlay", action="store_true", default=True)

    return parser.parse_args(args)


def preprocess(
    x,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
) -> torch.Tensor:
    """Normalize pixel values and pad to a square SAM input."""
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    x = F.pad(x, (0, padw, 0, padh))
    return x


def get_torch_dtype(precision: str):
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def cast_image_tensor(x: torch.Tensor, precision: str) -> torch.Tensor:
    if precision == "bf16":
        return x.bfloat16()
    if precision == "fp16":
        return x.half()
    return x.float()


def maybe_find_image(mask_path: str) -> str:
    """
    Keep original replacement rule: lbl -> img.
    Add extension fallback for jpg/jpeg/tif/tiff if the direct path does not exist.
    """
    direct = mask_path.replace("lbl", "img")
    if os.path.exists(direct):
        return direct

    stem = os.path.splitext(direct)[0]
    for ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]:
        cand = stem + ext
        if os.path.exists(cand):
            return cand

    return direct


def safe_all_reduce_meter(meter):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        meter.all_reduce()


def build_prompt(args):
    prompt = DEFAULT_IMAGE_TOKEN + "\n" + args.prompt_text
    if args.use_mm_start_end:
        replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    else:
        replace_token = DEFAULT_IMAGE_TOKEN
    return prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)


def resolve_model_state_path(ckpt_dir: str):
    if not ckpt_dir:
        return None

    p = Path(ckpt_dir)

    if p.is_file():
        return p

    direct = p / "mp_rank_00_model_states.pt"
    if direct.exists():
        return direct

    candidates = list(p.rglob("mp_rank_00_model_states.pt"))
    if not candidates:
        raise FileNotFoundError(f"Cannot find mp_rank_00_model_states.pt under {ckpt_dir}")

    def step_num(fp):
        m = re.search(r"global_step(\d+)", str(fp))
        return int(m.group(1)) if m else -1

    candidates = sorted(candidates, key=step_num)
    return candidates[-1]



def apply_lora_for_eval(model, args):
    """Recreate the PEFT/LoRA wrapper used during training before loading DS checkpoint."""
    if args.lora_r <= 0:
        return model

    def find_linear_layers(model, lora_target_modules):
        cls = torch.nn.Linear
        lora_module_names = set()
        for name, module in model.named_modules():
            if (
                isinstance(module, cls)
                and all(
                    x not in name
                    for x in [
                        "visual_model",
                        "vision_tower",
                        "mm_projector",
                        "text_hidden_fcs",
                        "visual_feature_refiner",
                        "seg_prompt_refiner",
                        "bidirectional_sam_text_aligner",
                    ]
                )
                and any(x in name for x in lora_target_modules)
            ):
                lora_module_names.add(name)
        return sorted(list(lora_module_names))

    lora_target_modules = find_linear_layers(model, args.lora_target_modules.split(","))
    print("LoRA target modules:", lora_target_modules[:10], "... total =", len(lora_target_modules))

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)

def load_deepspeed_model_state(model, ckpt_dir: str):
    model_state_path = resolve_model_state_path(ckpt_dir)
    if model_state_path is None:
        print("No --ckpt_dir provided. Using base pretrained weights only.")
        return

    print(f"Loading DeepSpeed checkpoint from: {model_state_path}")
    ckpt = torch.load(model_state_path, map_location="cpu")

    if isinstance(ckpt, dict) and "module" in ckpt:
        raw_state = ckpt["module"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_state = ckpt["state_dict"]
    else:
        raw_state = ckpt

    model_sd = model.state_dict()
    load_state = {}
    unexpected = []
    shape_mismatch = []

    for k, v in raw_state.items():
        k2 = k[len("module."):] if k.startswith("module.") else k
        if k2 in model_sd:
            if tuple(v.shape) == tuple(model_sd[k2].shape):
                load_state[k2] = v
            else:
                shape_mismatch.append((k2, tuple(v.shape), tuple(model_sd[k2].shape)))
        else:
            unexpected.append(k2)

    missing = [k for k in model_sd.keys() if k not in load_state]

    print(f"Matched keys: {len(load_state)} / checkpoint {len(raw_state)} / model {len(model_sd)}")
    print(f"Missing keys after filtering: {len(missing)}")
    print(f"Unexpected keys after filtering: {len(unexpected)}")
    print(f"Shape mismatch keys: {len(shape_mismatch)}")
    if unexpected:
        print("First unexpected keys:", unexpected[:10])
    if missing:
        print("First missing keys:", missing[:10])
    if shape_mismatch:
        print("First shape mismatches:", shape_mismatch[:10])

    incompatible = model.load_state_dict(load_state, strict=False)
    print("Checkpoint load_state_dict finished.")
    print("load_state_dict missing:", len(getattr(incompatible, "missing_keys", [])))
    print("load_state_dict unexpected:", len(getattr(incompatible, "unexpected_keys", [])))


def main(args):
    args = parse_args(args)

    os.makedirs(args.vis_save_path, exist_ok=True)
    os.makedirs(os.path.dirname(args.metrics_csv) or ".", exist_ok=True)

    device = torch.device(f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu")
    torch_dtype = get_torch_dtype(args.precision)

    print("model class = model.bia_fsvlm.FSVLMForCausalLM")
    print("precision =", args.precision)
    print(
        "BiAlign config:",
        "queries =", args.bidir_num_queries,
        "heads =", args.bidir_num_heads,
        "dropout =", args.bidir_dropout,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    # Same as training: ensure [SEG] and image boundary tokens exist.
    tokenizer.add_tokens("[SEG]")
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    if args.use_mm_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)

    kwargs = {"torch_dtype": torch_dtype}
    if args.load_in_4bit:
        kwargs.update(
            {
                "torch_dtype": torch.float16,
                "load_in_4bit": True,
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_skip_modules=["visual_model"],
                ),
            }
        )
    elif args.load_in_8bit:
        kwargs.update(
            {
                "torch_dtype": torch.float16,
                "quantization_config": BitsAndBytesConfig(
                    llm_int8_skip_modules=["visual_model"],
                    load_in_8bit=True,
                ),
            }
        )

    model_args = {
        "train_mask_decoder": args.train_mask_decoder,
        "out_dim": args.out_dim,
        "ce_loss_weight": args.ce_loss_weight,
        "dice_loss_weight": args.dice_loss_weight,
        "bce_loss_weight": args.bce_loss_weight,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
        "bidir_num_queries": args.bidir_num_queries,
        "bidir_num_heads": args.bidir_num_heads,
        "bidir_dropout": args.bidir_dropout,
    }

    # Loading method is kept unchanged: from_pretrained(args.version, ...).
    model = FSVLMForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        **model_args,
        **kwargs,
    )

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # BiAlign config must be attached before initialize_fsvlm_modules().
    model.config.bidir_num_queries = args.bidir_num_queries
    model.config.bidir_num_heads = args.bidir_num_heads
    model.config.bidir_dropout = args.bidir_dropout
    model.get_model().config.bidir_num_queries = args.bidir_num_queries
    model.get_model().config.bidir_num_heads = args.bidir_num_heads
    model.get_model().config.bidir_dropout = args.bidir_dropout

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=device)

    # Important for modified model: initialize SAM, text projection, refiners and BiAlign module.
    if not hasattr(model.get_model(), "visual_model"):
        model.get_model().initialize_fsvlm_modules(model.get_model().config)

    # Recreate PEFT wrapper exactly as in training, otherwise checkpoint keys start with base_model.model.* and will not match.
    model = apply_lora_for_eval(model, args)

    # Training resized token embeddings after get_peft_model(...); keep the same order.
    model.resize_token_embeddings(len(tokenizer))

    # Load DeepSpeed-trained ablation checkpoint after all new modules and LoRA adapters are initialized.
    load_deepspeed_model_state(model, args.ckpt_dir)

    # Cast AFTER all modules have been initialized and checkpoint has been loaded.
    if not (args.load_in_4bit or args.load_in_8bit):
        if args.precision == "bf16":
            model = model.bfloat16().to(device)
        elif args.precision == "fp16":
            model = model.half().to(device)
        else:
            model = model.float().to(device)

    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=device)

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]
    clip_image_processor = CLIPImageProcessor.from_pretrained(args.vision_tower)
    transform = ResizeLongestSide(args.image_size)

    model.eval()

    masks_paths = sorted(glob.glob(os.path.join(args.base_dir, "test", "lbl", "*.png")))
    print("test masks:", len(masks_paths))

    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    evaluator = Evaluator(2)
    evaluator.reset()

    with torch.no_grad():
        for mask_path in masks_paths:
            image_path = maybe_find_image(mask_path)
            if not os.path.exists(image_path):
                print(f"File not found: {image_path}")
                continue

            image_np = cv2.imread(image_path)
            if image_np is None:
                print(f"Failed to read image: {image_path}")
                continue
            image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
            original_size_list = [image_np.shape[:2]]

            prompt = build_prompt(args)
            conv = conversation_lib.conv_templates[args.conv_type].copy()
            conv.messages = []
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], "")
            prompt = conv.get_prompt()

            image_clip = clip_image_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0]
            image_clip = image_clip.unsqueeze(0).to(device)
            image_clip = cast_image_tensor(image_clip, args.precision)

            image = transform.apply_image(image_np)
            resize_list = [image.shape[:2]]
            image = preprocess(
                torch.from_numpy(image).permute(2, 0, 1).contiguous(),
                img_size=args.image_size,
            ).unsqueeze(0).to(device)
            image = cast_image_tensor(image, args.precision)

            mask = Image.open(mask_path).convert("L")
            masks_np = np.array(mask)
            masks_np = (masks_np > 0).astype(np.int64)[np.newaxis, :, :]
            masks = torch.from_numpy(masks_np).long()

            input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
            input_ids = input_ids.unsqueeze(0).to(device)

            output_ids, pred_masks = model.evaluate(
                image_clip,
                image,
                input_ids,
                resize_list,
                original_size_list,
                max_new_tokens=512,
                tokenizer=tokenizer,
            )

            output_ids_decode = output_ids[0][output_ids[0] != IMAGE_TOKEN_INDEX]
            text_output = tokenizer.decode(output_ids_decode, skip_special_tokens=False)
            text_output = text_output.replace("\n", "").replace("  ", " ")
            print("text_output:", text_output)

            masks_list = masks.int()
            if len(pred_masks) == 0 or pred_masks[0].numel() == 0:
                output_list = torch.zeros_like(masks_list)
                pred_masks_for_save = [output_list.to(device).float()]
            else:
                output_list = (pred_masks[0].detach().cpu() > 0).int()
                pred_masks_for_save = pred_masks

            # Align GT and prediction mask shapes before metric computation.
            if masks_list.dim() == 2:
                masks_list = masks_list.unsqueeze(0)

            if output_list.dim() == 2:
                output_list = output_list.unsqueeze(0)

            if masks_list.dim() == 4 and masks_list.size(1) == 1:
                masks_list = masks_list[:, 0]

            if output_list.dim() == 4 and output_list.size(1) == 1:
                output_list = output_list[:, 0]

            if masks_list.shape != output_list.shape:
                print("Shape mismatch before metric:")
                print("  masks_list:", tuple(masks_list.shape))
                print("  output_list:", tuple(output_list.shape))

                # Common case: GT is [1, H, W], prediction is [K, H, W].
                if masks_list.dim() == 3 and output_list.dim() == 3:
                    if masks_list.size(0) == 1 and output_list.size(1) == masks_list.size(1) and output_list.size(2) == masks_list.size(2):
                        output_list = output_list[-1:].contiguous()
                    elif output_list.size(0) == 1 and masks_list.size(1) == output_list.size(1) and masks_list.size(2) == output_list.size(2):
                        masks_list = masks_list[-1:].contiguous()

                print("Shape after alignment:")
                print("  masks_list:", tuple(masks_list.shape))
                print("  output_list:", tuple(output_list.shape))

            evaluator.add_batch(masks_list.cpu().numpy(), output_list.cpu().numpy())

            intersection, union, acc_iou = 0.0, 0.0, 0.0
            for mask_i, output_i in zip(masks_list, output_list):
                output_i = output_i.to(device)
                mask_i = mask_i.to(device)
                intersection_i, union_i, _ = intersectionAndUnionGPU(
                    output_i.contiguous().clone(),
                    mask_i.contiguous(),
                    2,
                    ignore_index=255,
                )
                intersection += intersection_i
                union += union_i
                acc_iou += intersection_i / (union_i + 1e-5)
                acc_iou[union_i == 0] += 1.0

            intersection = intersection.cpu().numpy()
            union = union.cpu().numpy()
            acc_iou = acc_iou.cpu().numpy() / masks_list.shape[0]
            intersection_meter.update(intersection)
            union_meter.update(union)
            acc_iou_meter.update(acc_iou, n=masks_list.shape[0])

            if args.save_pred or args.save_overlay:
                for i, pred_mask in enumerate(pred_masks_for_save):
                    if pred_mask.shape[0] == 0:
                        continue

                    pred_mask_np = pred_mask.detach().cpu().numpy()[0] > 0
                    stem = os.path.basename(image_path).split(".")[0]

                    if args.save_pred:
                        save_path = os.path.join(args.vis_save_path, f"{stem}_mask_{i}.png")
                        cv2.imwrite(save_path, pred_mask_np.astype(np.uint8) * 255)
                        print(f"{save_path} has been saved.")

                    if args.save_overlay:
                        save_path = os.path.join(args.vis_save_path, f"{stem}_masked_img_{i}.png")
                        save_img = image_np.copy()
                        save_img[pred_mask_np] = (
                            image_np[pred_mask_np] * 0.5
                            + np.array([255, 0, 0]) * 0.5
                        ).astype(np.uint8)
                        save_img = cv2.cvtColor(save_img, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(save_path, save_img)
                        print(f"{save_path} has been saved.")

    Acc = evaluator.Pixel_Accuracy()
    Acc_class = evaluator.Pixel_Accuracy_Class()
    mIoU = evaluator.Mean_Intersection_over_Union()
    FWIoU = evaluator.Frequency_Weighted_Intersection_over_Union()
    _, dice, recall = evaluator.calculate_iou()

    safe_all_reduce_meter(intersection_meter)
    safe_all_reduce_meter(union_meter)
    safe_all_reduce_meter(acc_iou_meter)

    print(
        "Acc:{}, Acc_class:{}, mIoU:{}, fwIoU:{}, Mdice:{}, Mrecall:{}".format(
            Acc, Acc_class, mIoU, FWIoU, dice, recall
        )
    )

    with open(args.metrics_csv, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Accuracy", "Accuracy_Class", "mIoU", "fwIoU", "dice", "recall"])
        writer.writerow([Acc, Acc_class, mIoU, FWIoU, dice, recall])
    print(f"Saved metrics to {args.metrics_csv}")


if __name__ == "__main__":
    main(sys.argv[1:])
