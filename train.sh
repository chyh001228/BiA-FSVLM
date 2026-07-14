#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Train BiA-FSVLM (VisualFeatureRefiner + PromptRefiner + gain-guided BiAlign)
# ============================================================
# Usage:
#   1) Edit the paths below, or override them via environment variables
#   2) Run:
#        chmod +x train.sh
#        GPUS=1 bash train.sh
# ============================================================

PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
cd "${PROJECT_DIR}"

# ---------------------------
# Basic paths
# ---------------------------
# BASE_MODEL / CLIP_DIR accept either a local directory or a Hugging Face Hub
# repo id (e.g. "liuhaotian/llava-v1.5-7b", "openai/clip-vit-large-patch14"),
# since they are passed straight to transformers' `from_pretrained`.
# SAM_CKPT must be a local .pth path, or "hf://<repo_id>/<filename>" (see
# `_resolve_sam_checkpoint` in model/bia_fsvlm.py) to fetch it from the Hub.
BASE_MODEL=${BASE_MODEL:-liuhaotian/llava-v1.5-7b}
SAM_CKPT=${SAM_CKPT:-./checkpoints/sam_vit_h_4b8939.pth}
CLIP_DIR=${CLIP_DIR:-openai/clip-vit-large-patch14}

DATASET_DIR=${DATASET_DIR:-./dataset/}
VAL_DATASET=${VAL_DATASET:-./dataset/val/}

# ---------------------------
# Run settings
# ---------------------------
RUN_NAME=${RUN_NAME:-bia_fsvlm_full}
LOG_BASE_DIR=${LOG_BASE_DIR:-./runs}
METRICS_DIR=${METRICS_DIR:-./metrics}
VIS_SAVE_PATH=${VIS_SAVE_PATH:-./vis_output/train_vis}

GPUS=${GPUS:-1}
MASTER_PORT=${MASTER_PORT:-29517}

# Training hyperparameters (matching the paper's Implementation Details)
PRECISION=${PRECISION:-bf16}
IMAGE_SIZE=${IMAGE_SIZE:-512}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-512}
EPOCHS=${EPOCHS:-10}
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-1000}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-5}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-1}
WORKERS=${WORKERS:-2}
LR=${LR:-3e-4}

# Loss weights
CE_LOSS_WEIGHT=${CE_LOSS_WEIGHT:-1.0}
DICE_LOSS_WEIGHT=${DICE_LOSS_WEIGHT:-0.5}
BCE_LOSS_WEIGHT=${BCE_LOSS_WEIGHT:-2.0}

# Optional metric-oriented losses. Keep 0 to reproduce the paper's setting.
FOCAL_LOSS_WEIGHT=${FOCAL_LOSS_WEIGHT:-0.0}
BOUNDARY_LOSS_WEIGHT=${BOUNDARY_LOSS_WEIGHT:-0.0}
BOUNDARY_KERNEL_SIZE=${BOUNDARY_KERNEL_SIZE:-3}

# LoRA
LORA_R=${LORA_R:-8}
LORA_ALPHA=${LORA_ALPHA:-16}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-q_proj,v_proj}

# BiAlign config
BIDIR_NUM_QUERIES=${BIDIR_NUM_QUERIES:-64}
BIDIR_NUM_HEADS=${BIDIR_NUM_HEADS:-8}
BIDIR_DROPOUT=${BIDIR_DROPOUT:-0.1}

echo "[Info] Checking syntax of the model file..."
python -m py_compile model/bia_fsvlm.py
python -m py_compile train.py

mkdir -p "${LOG_BASE_DIR}" "${METRICS_DIR}" "${VIS_SAVE_PATH}" logs

echo "[Info] Start training"
echo "[Info] RUN_NAME=${RUN_NAME}"
echo "[Info] GPUS=${GPUS}"
echo "[Info] BASE_MODEL=${BASE_MODEL}"
echo "[Info] DATASET_DIR=${DATASET_DIR}"
echo "[Info] VAL_DATASET=${VAL_DATASET}"

deepspeed --num_gpus="${GPUS}" --master_port="${MASTER_PORT}" \
  train.py \
  --version "${BASE_MODEL}" \
  --dataset_dir "${DATASET_DIR}" \
  --val_dataset "${VAL_DATASET}" \
  --vision_pretrained "${SAM_CKPT}" \
  --vision-tower "${CLIP_DIR}" \
  --log_base_dir "${LOG_BASE_DIR}" \
  --metrics_dir "${METRICS_DIR}" \
  --exp_name "${RUN_NAME}" \
  --vis_save_path "${VIS_SAVE_PATH}" \
  --precision "${PRECISION}" \
  --image_size "${IMAGE_SIZE}" \
  --model_max_length "${MODEL_MAX_LENGTH}" \
  --epochs "${EPOCHS}" \
  --steps_per_epoch "${STEPS_PER_EPOCH}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accumulation_steps "${GRAD_ACCUM}" \
  --val_batch_size "${VAL_BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --lr "${LR}" \
  --ce_loss_weight "${CE_LOSS_WEIGHT}" \
  --dice_loss_weight "${DICE_LOSS_WEIGHT}" \
  --bce_loss_weight "${BCE_LOSS_WEIGHT}" \
  --focal_loss_weight "${FOCAL_LOSS_WEIGHT}" \
  --boundary_loss_weight "${BOUNDARY_LOSS_WEIGHT}" \
  --boundary_kernel_size "${BOUNDARY_KERNEL_SIZE}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --lora_target_modules "${LORA_TARGET_MODULES}" \
  --bidir_num_queries "${BIDIR_NUM_QUERIES}" \
  --bidir_num_heads "${BIDIR_NUM_HEADS}" \
  --bidir_dropout "${BIDIR_DROPOUT}" \
  --save_best_by mIoU \
  2>&1 | tee "logs/${RUN_NAME}_train_$(date +%Y%m%d_%H%M%S).log"

echo "[Info] Training finished."

CKPT_DIR="${LOG_BASE_DIR}/${RUN_NAME}/iter_train"
echo "[Info] Expected checkpoint dir: ${CKPT_DIR}"

if [[ -f "${CKPT_DIR}/latest" ]]; then
  echo "[Info] Latest checkpoint:"
  cat "${CKPT_DIR}/latest"
else
  echo "[Warning] ${CKPT_DIR}/latest not found. Check logs and saved checkpoint path."
fi

echo "[Info] Run metadata:"
if [[ -f "${METRICS_DIR}/${RUN_NAME}/run_meta.json" ]]; then
  cat "${METRICS_DIR}/${RUN_NAME}/run_meta.json"
else
  echo "[Warning] run_meta.json not found."
fi
