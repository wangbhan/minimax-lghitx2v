# MiniMax-H3 视频生成服务部署（LightX2V）

基于 [LightX2V](https://github.com/ModelTC/LightX2V) 推理框架部署 [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的 **FL2VA** 与 **Ref2VA** 两个模型变体，提供带同步立体声音频的视频生成服务，并通过 FastAPI 网关（火山方舟 Ark 异步任务协议）统一对外。

实测硬件：**4 × RTX 4090 (24GB)**，Linux + CUDA 12.6 + torch 2.13。

## 一、总体架构

```
                        ┌─────────────────────────────┐
   客户端 ──Ark协议──▶ │  FastAPI 统一网关 (8000)     │
                        │  deploy/gateway/gateway.py  │
                        └──────┬──────────────┬───────┘
                               │ 按任务路由     │
                ┌──────────────▼──┐      ┌────▼──────────────┐
                │ FL2VA 服务(8001) │      │ Ref2VA 服务(8002) │
                │ GPU 0           │      │ GPU 2             │
                │ t2av/i2av/      │      │ ref2av            │
                │ l2av/fl2av      │      │ (参考图/视频/音频) │
                └────────┬────────┘      └────┬──────────────┘
                         │  共享同一份权重目录   │
                ┌────────▼────────────────────▼────────┐
                │  /share/models/MiniMax-H3 (464GB)     │
                │  transformer/ (FL2VA DiT)             │
                │  transformer_ref/ (Ref2VA DiT)        │
                │  text_encoder/ Qwen3-VL-32B (共享)    │
                │  vae/ audio_vae/ tokenizer/ processor/│
                └───────────────────────────────────────┘
```

| 组件 | 端口 | 说明 |
|---|---|---|
| FL2VA（LightX2V server） | 8001 | 文生视频 t2av、首帧 i2av、尾帧 l2av、首尾帧 fl2av |
| Ref2VA（LightX2V server） | 8002 | 多模态参考生成 ref2av（≤9图/≤3视频/≤3音频） |
| Ark 统一网关 | 8000 | 异步任务创建/查询/取消/下载，兼容火山方舟 Seedance 协议 |
| Metrics | 8101 / 8102 | 各自的 Prometheus 指标端口 |

## 二、部署步骤

### 步骤 1：准备模型权重

官方仓库为 diffusers 格式，`transformer/`（FL2VA）与 `transformer_ref/`（Ref2VA）共享 text_encoder / VAE，只需下载一份（约 210GB；完整仓库 464GB 含 FL2VA/、Ref2VA/ 原始 checkpoint 副本，本方案不需要）：

```bash
# 国内网络用 ModelScope（稳定）；或 HF_ENDPOINT=https://hf-mirror.com 用 hf download
python3 -c "
from modelscope import snapshot_download
snapshot_download('MiniMax/MiniMax-H3', local_dir='/share/models/MiniMax-H3',
    allow_patterns=['transformer/*','transformer_ref/*','text_encoder/*','vae/*',
                    'audio_vae/*','processor/*','tokenizer/*','scheduler/*',
                    'audio_scheduler/*','model_index.json','modular_model_index.json'],
    max_workers=8)"
```

### 步骤 2：安装 LightX2V

```bash
git clone https://github.com/ModelTC/LightX2V.git /share/models/LightX2V
python3 -m venv --system-site-packages /share/models/minimax/venv   # 复用宿主机 torch
source /share/models/minimax/venv/bin/activate
pip install -e /share/models/LightX2V -i https://mirrors.aliyun.com/pypi/simple/
```

### 步骤 3：安装加速算子（SageAttention2 + INT8 内核）

**SageAttention2**（注意：本机驱动 560 + CUDA 12.6 组合下 sm89 的 fp8 PV 内核会崩溃，
已在 `SageAttention/sageattention/core.py` 中把 sm89 dispatcher 改为 fp16 内核，见「踩坑」）：

```bash
git clone https://github.com/thu-ml/SageAttention.git
CUDA_HOME=<cuda126> CUDA_ARCHITECTURES="8.9" MAX_JOBS=32 \
  pip install -e ./SageAttention --no-build-isolation
```

**CUDA 12.6 工具链**（系统 nvcc 12.2/12.3 过旧时，从 NVIDIA 官方 deb 组装，无需 root 安装）：

```bash
BASE=https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2204/x86_64
for p in cuda-nvcc-12-6_12.6.85-1_amd64.deb cuda-cudart-dev-12-6_12.6.77-1_amd64.deb \
         cuda-cccl-12-6_12.6.77-1_amd64.deb cuda-nvvm-12-6_12.6.85-1_amd64.deb; do
  curl -sLO "$BASE/$p" && dpkg-deb -x $p /opt/cuda126_full
done
# /opt/cuda126_full/usr/local/cuda-12.6 即 CUDA_HOME
# 注意：还需补 crt 头文件（host_config.h），可从 pip 包 nvidia-cuda-nvcc-cu12 的
# nvidia/cuda_nvcc/include/crt 拷贝到 <CUDA_HOME>/include/crt
```

**INT8 量化内核 q8_kernels**（RTX 4090/Ada 专用；sgl-kernel 0.3.21 的 wheel 仅含 sm100 内核，4090 不可用）：

```bash
git clone https://github.com/KONAKONA666/q8_kernels.git
cd q8_kernels && git submodule update --init --recursive   # 需 third_party/cutlass
# 编译 gemm/quantizer/ops 三个扩展即可（flash_attention 非必需）
CUDA_HOME=<cuda126> TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=32 \
  python setup.py build_ext --inplace
# 若 cutlass 子模块拉取困难，可用 pip 的 nvidia-cutlass==3.5.1.0 wheel 中
# cutlass_library/source/ 目录，按 setup.py 的 include 路径做符号链接
```

### 步骤 4：生成 INT8 权重（每个变体一次）

```bash
cd /share/models/LightX2V
# FL2VA
python tools/convert/converter.py \
  --source /share/models/MiniMax-H3/transformer \
  --output /share/models/minimax/quant --output_name minimax_h3_fl2v_int8 \
  --model_type h3 --quantized --linear_type int8 --device cpu --single_file
# Ref2VA（同理，source 换成 transformer_ref）
```

耗时约 35 分钟/变体（638 个张量），产出约 31.7GB 单文件。int8-q8f 与 int8-sgl 共用同一权重格式。

### 步骤 5：下载 Turbo LoRA + 生成 AdaLN 缓存

Turbo 蒸馏 LoRA（4 步推理替代 40 步 CFG）：

```bash
python3 -c "
from modelscope import snapshot_download
snapshot_download('lightx2v/Minimax-h3-Turbo', local_dir='/share/models/minimax/lora',
    allow_patterns=['minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors',
                    'minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors'])"
```

AdaLN 缓存（把 13B AdaLN 分支的调制输出预计算缓存，推理时免加载 AdaLN 权重）。
**缓存与推理配置必须完全一致**（含 LoRA、lora_mode、LORA_DTYPE），否则启动失败：

```bash
bash deploy/gen_adaln_cache_fl2av.sh    # GPU 0，约 13 分钟
bash deploy/gen_adaln_cache_ref2av.sh   # GPU 2
```

### 步骤 6：启动服务

```bash
# 顺序启动：等第一个日志出现 "Application startup complete" 再启动第二个
nohup bash deploy/start_fl2av.sh  > /tmp/server_fl2v.log 2>&1 &
nohup bash deploy/start_ref2av.sh > /tmp/server_ref2v.log 2>&1 &
# 就绪检查
curl http://127.0.0.1:8001/v1/service/status
curl http://127.0.0.1:8002/v1/service/status
```

### 步骤 7：启动统一网关

```bash
nohup bash deploy/gateway/run_gateway.sh > /tmp/gateway.log 2>&1 &
curl http://127.0.0.1:8000/health   # {"status":"ok","backends":{"fl2va":"up","ref2va":"up"}}
```

## 三、使用方法

### Ark 协议（网关 8000，异步）

**鉴权**：单密钥机制，通过环境变量 `GATEWAY_API_KEY` 配置（留空则关闭鉴权）。
除 `/health` 外的所有接口都需要携带密钥，两种请求头任选其一：

```bash
-H "Authorization: Bearer <key>"
-H "X-API-Key: <key>"
```

密钥错误返回 401。默认密钥见 `deploy/gateway/run_gateway.sh`（生产环境务必修改）。

```bash
KEY="sk-xxx"

# 创建任务（文本生成；首尾帧/参考图通过 content[] 传 data URL / http URL / 服务器本地路径）
curl -X POST http://127.0.0.1:8000/api/v3/contents/generations/tasks \
  -H "Content-Type: application/json" -H "Authorization: Bearer $KEY" -d '{
    "model": "MiniMax-H3-T2VA",
    "content": [{"type":"text","text":"integrated_multimodal_description: ..."}],
    "duration": 5, "resolution": "768p", "ratio": "16:9", "seed": 42
  }'
# => {"id":"<task_id>","status":"queued","created_at":...}

# 查询任务（成功时返回 video_url 与 usage.completion_tokens）
curl -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/api/v3/contents/generations/tasks/<task_id>

# 下载结果 / 取消任务（同样需要鉴权）
curl -H "Authorization: Bearer $KEY" -o out.mp4 http://127.0.0.1:8000/api/v3/files/<task_id>
curl -X DELETE -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/api/v3/contents/generations/tasks/<task_id>
```

模型路由规则：`model` 名含 `fl2va`/`t2va` → FL2VA 服务；含 `ref2va` → Ref2VA 服务；
不指定时按输入自动路由（有引用视频/音频或图片 >2 张走 Ref2VA，其余走 FL2VA）。
`content[]` 中 `type=image` 两张分别作为首帧/尾帧（fl2av），一张为首帧（i2av）。
`duration` 4–15 秒，帧数 24fps；`ratio` 如 "16:9"，输出短边固定 768p。

### 外网访问（frpc + sub2api）

生产部署通过 frpc 将 sub2api 与网关暴露到公网（frps: 103.236.80.36）：

| frpc 代理名 | 本地端口 | 公网端口 | 用途 |
|---|---|---|---|
| sub2api | 8080 | 8120 | 用户调用入口（管理台 + Ark API） |
| gateway-api | 8000 | 8110 | video_url 下载出口 |

终端用户的完整调用路径：
1. `POST http://103.236.80.36:8120/api/v3/contents/generations/tasks`（带 sub2api 用户密钥）
2. 轮询 `GET .../tasks/{id}` 至 `succeeded`，响应中的 `video_url` 即公网可下载地址
   （`GATEWAY_PUBLIC_BASE=http://103.236.80.36:8110`）
3. 直接 GET 该 video_url 下载 mp4——下载接口免鉴权，128 位随机 task_id 本身即访问凭证
   （终端用户只有 sub2api 密钥、没有网关密钥，故下载不要求网关鉴权）

sub2api 侧配置：OpenAI 平台 API-Key 类型账号，Base URL 指向网关 `/api/v3`，
勾选 `Seedance (Ark)` 端点能力，`credentials.model_mapping` 配置公开模型名到内部变体的映射，
计费按成功任务的 `usage.completion_tokens` 扣减。

### LightX2V 原生 API（8001/8002，POST /v1/tasks/video/）

```json
{
  "task": "t2av",            // t2av | i2av | l2av | fl2av | ref2av
  "prompt": "integrated_multimodal_description: ... overall_soundscape: ... non_diegetic_music: ...",
  "image_path": "<base64 或服务器绝对路径>",
  "last_frame_path": "<fl2av 时的尾帧>",
  "seed": 42,
  "num_frames": 124,          // 对齐到 17n+5，范围 22–362
  "size": [544, 960],         // [height, width]，均需被 32 整除
  "save_result_path": "out.mp4"
}
```

异步接口：`GET /v1/tasks/{id}/status`、`GET /v1/tasks/{id}/result`、`DELETE /v1/tasks/{id}`。

实测性能（RTX 4090 单卡，INT8 + Turbo 4-step + block offload）：
22 帧 / 544×960 约 45–75 秒（含文本编码）。

## 四、关键配置说明（deploy/configs/*.json）

| 字段 | 值 | 说明 |
|---|---|---|
| `dit_quantized` / `dit_quant_scheme` | true / `int8-q8f` | INT8 权重量化，q8f 内核适配 RTX 40 系 |
| `attn_type` | `sage_attn2` | SageAttention2 加速 |
| `lora_configs` | Turbo 4-step v1.0 | 4 步蒸馏推理，免 CFG |
| `video_flow_shift` / `audio_flow_shift` | fl2av: 6.0/3.0，ref2av: 12.0/3.0 | **必须与 LoRA 版本匹配** |
| `cpu_offload` / `offload_granularity` | true / `block` | DiT 权重按块驻留内存、流入 GPU |
| `text_encoder_cpu_offload` + `text_encoder_offload_granularity` | true / `block` | 63GB 编码器逐块换入换出（**缺 granularity 会整体上 GPU 导致 24GB OOM**） |
| `use_adaln_cache` | true | 预计算 AdaLN 调制，推理免加载 13B AdaLN 分支 |
| `request_defaults` | 124 帧 / 544×960 | 默认出片规格，请求可覆盖 |

**内存预算**：每服务单卡常驻约 75GB CPU RAM（权重缓冲），空闲显存约 3.7GB，推理中峰值约 10–20GB。
4 卡双服务（SP2）需约 295GB 内存会 OOM，故采用单卡/服务；GPU 1、3 留作扩展。

## 五、踩坑记录

1. **sgl-kernel 0.3.21 无 sm89 内核**：wheel 只带 Blackwell(sm100) 的 common_ops，RTX 4090 加载报
   `undefined symbol`。改用 Ada 专用的 q8_kernels（int8-q8f 方案），权重格式与 int8-sgl 通用。
2. **SageAttention sm89 fp8 PV 内核崩溃**（`unspecified launch failure`）：本机 driver 560 /
   CUDA 12.6.85 编译组合下 dispatcher 默认的 fp8 路径不可用，已把 `sageattention/core.py`
   中 sm89 分支改为 fp16 内核（`pv_accum_dtype="fp32"`），GPU 实测 diff=0.034 正常。
   补丁见 `deploy/patches/sageattention-sm89-fp16.patch`。
3. **text_encoder 整体上卡 OOM**：`text_encoder_cpu_offload: true` 还必须配
   `text_encoder_offload_granularity: "block"`，否则 63GB 编码器前向时整体驻留 GPU。
4. **lightx2v 单进程模式缺分布式初始化**：server 代码在无 torchrun 环境下 `init_parallel`
   会直接调 `dist.get_world_size()`。已在 `lightx2v/utils/parallel.py` 加
   `dist.is_initialized()` 守卫（单进程视为 world_size=1，跳过并行网格构建）。
5. **metrics 端口冲突**：`LIGHTX2V_METRIC_PORT` 默认 8001，与 API 端口撞车，需显式改为 8101/8102。
6. **torchrun 走系统 Python**：venv 里没有 torch 入口脚本时 torchrun 会硬编码系统解释器；
   多卡启动应使用 `<venv>/bin/python -m torch.distributed.run ...`。
7. **系统 CUDA 头文件过旧**：`/usr/include/crt/host_config.h` 是 CUDA 10.2 时代的（拒绝 gcc>8），
   自组 CUDA 12.6 工具链后还需把新 crt 头放到 `<CUDA_HOME>/include/crt` 使其优先解析。
8. **网关任务 ID 映射**：网关自生成 task_id，查后端时必须换回 `backend_task_id`，否则后端 404。
9. **长序列 CUDA 非法内存访问（已修复）**：序列 token 数过大时（如 240 帧@768×1376 → L≈75141）
  Transformer FFN 的 q8 GEMM 触发 `illegal memory access`，且 CUDA 上下文被污染后所有后续任务
   秒败，只能重启服务恢复。根因：q8_kernels GEMM 内部分配 **M×N 的 int32 中间缓冲且 M 向上对齐到
   65536**——240 帧 → 131072×14336×4B = 7.5GB，24GB 卡分配失败且扩展层未检查返回值。修复：
   在 `lightx2v/common/ops/mm/mm_weight.py` 的 int8-q8f `apply()` 中按行分块（32768 行/块），
   中间缓冲降到 ~1.9GB。补丁见 `deploy/patches/lightx2v-fixes.patch`。修复后 240 帧两个变体
   均实测通过；362 帧（15s）显存不足被诚实 OOM 拒绝，故网关 `GATEWAY_MAX_FRAMES=240`。

## 六、目录结构

```
deploy/
├── configs/
│   ├── fl2av_int8_4step_sp2.json    # FL2VA 推理配置（文件名沿用 sp2，现为单卡）
│   ├── ref2av_int8_4step_sp2.json   # Ref2VA 推理配置
│   └── test_bf16_4step_smoke.json   # BF16 冒烟测试配置
├── start_fl2av.sh                   # FL2VA 服务启动（GPU 0 → 8001）
├── start_ref2av.sh                  # Ref2VA 服务启动（GPU 2 → 8002）
├── gen_adaln_cache_fl2av.sh         # FL2VA AdaLN 缓存生成（GPU 0）
├── gen_adaln_cache_ref2av.sh        # Ref2VA AdaLN 缓存生成（GPU 2）
└── gateway/
    ├── gateway.py                   # Ark 协议统一网关（FastAPI）
    ├── run_gateway.sh               # 网关启动（8000）
    └── data/                        # 任务注册表与媒体缓存（运行时生成）
```

本机资产路径（git 仓库不含权重）：

| 资产 | 路径 |
|---|---|
| 模型权重 | `/share/models/MiniMax-H3` |
| INT8 权重 | `/share/models/minimax/quant/minimax_h3_{fl2v,ref2v}_int8.safetensors` |
| Turbo LoRA | `/share/models/minimax/lora/` |
| AdaLN 缓存 | `/share/models/minimax/adaln_cache/` |
| Python venv | `/share/models/minimax/venv` |

## 七、常见运维

```bash
# 查看日志
tail -f /tmp/server_fl2v.log /tmp/server_ref2v.log /tmp/gateway.log

# 改配置后重启（注意 AdaLN 缓存一致性）
pkill -f lightx2v.server && sleep 3
nohup bash deploy/start_fl2av.sh > /tmp/server_fl2v.log 2>&1 &

# 出片目录
ls /share/models/LightX2V/save_results/server_cache/outputs/
```

PDD 说明：LightX2V 中的 PDD 是 MiniMax-H3-**Image**（文生图）专用的 6 步蒸馏加速，
不适用于本方案的视频模型；视频加速由 Turbo LoRA 承担。

## License

模型权重遵循 MiniMax H3 Community License；本仓库代码仅含部署配置与网关实现。
