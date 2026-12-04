#!/bin/bash
# 统一网关：端口 8000，Ark 协议兼容，供 sub2api 接入
set -e
VENV=/share/models/minimax/venv/bin
export GATEWAY_BACKEND_FL2VA=http://127.0.0.1:8001
export GATEWAY_BACKEND_REF2VA=http://127.0.0.1:8002
export GATEWAY_PUBLIC_BASE="${GATEWAY_PUBLIC_BASE:-http://127.0.0.1:8000}"
export GATEWAY_TOKENS_PER_SECOND="${GATEWAY_TOKENS_PER_SECOND:-1000}"
# export GATEWAY_API_KEY=sk-xxx  # 需要鉴权时取消注释

cd /share/models/minimax/deploy/gateway
exec ${VENV}/python -m uvicorn gateway:app --host 0.0.0.0 --port 8000
