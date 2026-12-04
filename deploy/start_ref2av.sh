#!/bin/bash
# Ref2VA 服务：GPU 2,3，端口 8002
# 启动前需完成：INT8 权重转换 + AdaLN 缓存生成（见 deploy/README）
set -e

LIGHTX2V_PATH=/share/models/LightX2V
MODEL_PATH=/share/models/MiniMax-H3
CONFIG=/share/models/minimax/deploy/configs/ref2av_int8_4step_sp2.json

# 单卡部署（内存约束：每 rank 常驻约 77GB CPU RAM，4 卡双服务会 OOM）
export CUDA_VISIBLE_DEVICES=2
export PATH=/share/models/minimax/venv/bin:/share/models/minimax/cuda126/bin:$PATH
export LIGHTX2V_METRIC_PORT=8102
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
export LORA_DTYPE=BF16

source "${LIGHTX2V_PATH}/scripts/base/base.sh"

cd "${LIGHTX2V_PATH}"
/share/models/minimax/venv/bin/python -m lightx2v.server \
  --model_cls minimax_h3 \
  --model-variant ref2av \
  --model_path "${MODEL_PATH}" \
  --config_json "${CONFIG}" \
  --host 0.0.0.0 \
  --port 8002
