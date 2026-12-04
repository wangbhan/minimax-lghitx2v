#!/bin/bash
# 生成 Ref2VA 的 AdaLN 缓存（与 ref2av_int8_4step_sp2.json 配置严格一致）
set -e
export PLATFORM=cuda
export CUDA_VISIBLE_DEVICES=2

LIGHTX2V_PATH=/share/models/LightX2V
MODEL_PATH=/share/models/MiniMax-H3
CONFIG=/share/models/minimax/deploy/configs/ref2av_int8_4step_sp2.json

export PATH=/share/models/minimax/venv/bin:$PATH
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
export LORA_DTYPE=BF16

source "${LIGHTX2V_PATH}/scripts/base/base.sh"

python "${LIGHTX2V_PATH}/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py" \
  --model_cls minimax_h3 \
  --model_path "${MODEL_PATH}" \
  --config_json "${CONFIG}" \
  --model-variant ref2av
