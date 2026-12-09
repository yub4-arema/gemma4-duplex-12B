#!/usr/bin/env bash
set -euo pipefail

# Default: DeepSpeed ZeRO-3 BF16 across 8 x A4000 (16GB each)
# For faster 8-GPU QLoRA DDP: CONFIG=src/tofu_llm/train/configs/a4000x8_qlora_ddp.yaml bash scripts/run_a4000x8.sh
CONFIG="${CONFIG:-src/tofu_llm/train/configs/a4000x8_zero3.yaml}"
NUM_GPUS="${NUM_GPUS:-8}"

uv run accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  -m tofu_llm.train.train_lora \
  --config "${CONFIG}"
