#!/bin/bash
# 统一网关：端口 8000，Ark 协议兼容，供 sub2api 接入
set -e
VENV=/share/models/minimax/venv/bin
export GATEWAY_BACKEND_FL2VA=http://127.0.0.1:8001
export GATEWAY_BACKEND_REF2VA=http://127.0.0.1:8002
# video_url 返回给终端用户的公网地址（frpc 出口；本机调试可改回 http://127.0.0.1:8000）
export GATEWAY_PUBLIC_BASE="${GATEWAY_PUBLIC_BASE:-http://103.236.80.36:8110}"
export GATEWAY_TOKENS_PER_SECOND="${GATEWAY_TOKENS_PER_SECOND:-1000}"
# 单密钥鉴权：留空则关闭鉴权；请求需携带 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`
export GATEWAY_API_KEY="${GATEWAY_API_KEY:-sk-minimax-h3-2026-change-me}"

cd /share/models/minimax/deploy/gateway
exec ${VENV}/python -m uvicorn gateway:app --host 0.0.0.0 --port 8000
