# 从 4 秒到 10 秒：MiniMax-H3 长视频生成跨越的实现记录

> 硬件环境：RTX 4090 (24GB) × 4 / Driver 560.35.03 / CUDA 12.6 / torch 2.13.0+cu126
> 推理栈：LightX2V + q8_kernels (INT8) + SageAttention2 + Turbo 4-step 蒸馏 LoRA
> 日期：2026-12-05

## 一、问题背景

部署完成后服务长期稳定运行在 **96 帧（4 秒）@768p**。当用户请求 **240 帧（10 秒）** 任务时，
两个模型服务（FL2VA / Ref2VA）同时出现崩溃：

```
torch.AcceleratorError: CUDA error: an illegal memory access was encountered
```

内核日志伴随硬件级报错：

```
NVRM: Xid 31, MMU Fault: ENGINE GRAPHICS GPC2 faulted, ACCESS_TYPE_VIRT_WRITE
```

**最棘手的连锁反应**：CUDA 上下文一旦遭遇非法访问即永久损坏——崩溃后**所有后续任务在同一秒内
秒败**，必须重启服务才能恢复（重启冷加载需 10~25 分钟）。因此一次长任务失败会让服务瘫痪很久。

## 二、症状分析

收集失败样本后发现的规律：

| 观察 | 数据 | 推论 |
|---|---|---|
| 崩溃与帧数强相关 | 96 帧多次成功；240 帧确定性失败（约 17 秒后爆） | 与序列长度/激活规模相关的越界 |
| 崩溃点在去噪阶段 | profiler 日志停在 `step_pre` 之后，"Run DiT" 从未打印 | 出错内核在 Transformer block 内 |
| 堆栈第一帧 | `mm_weight.py:258 apply_lora`（INT8 GEMM + LoRA 路径） | 嫌疑集中在 INT8 量化算子链 |
| 错误异步上报 | `CUDA_LAUNCH_BLOCKING=1` 下错误仍浮出在阶段末尾的 `synchronize` | 故障内核运行在**旁路 CUDA 流**上（block offload 预取流），或错误被延迟检测 |
| 硬件无恙 | 无 ECC 错误；Xid 31 是纯软件越界写 | 软件内核 bug，不是卡坏 |

序列长度（打包后的 token 数 L，视频+音频）对比：

| 帧数 | 分辨率 | 序列长度 L（实测） | 结果 |
|---|---|---|---|
| 96 | 768×1376 | ≈ 39k | ✅ 稳定 |
| 140 | 768×1376 | ≈ 50k | ✅ 成功 |
| 226 | 768×1376 | ≈ 64k | ❌ OOM（诚实报错） |
| 240 | 768×1376 | **75141** | ❌ **非法内存访问** |

## 三、诊断过程（排除法 → 复现 → 定位）

### 3.1 第一轮：独立微基准（结果具有欺骗性）

把嫌疑算子逐个拆出来，在**空闲的 GPU 3** 上用 240 帧对应的真实 shape 做微基准：

| 算子 | 测试 shape | 结果 |
|---|---|---|
| SageAttention2 (fp16 内核) | S=64000, H=56, D=128，连续/非连续视图 | ✅ 正常 |
| q8 GEMM（int8×int8 真实路径） | M=64000~75141, K=5376, N=14336 | ✅ 正常 |
| q8 GEMM + expandable_segments | 同上 | ✅ 正常 |
| Triton RoPE | 索引算术审查：最大偏移 458M < int32 上限 | ✅ 排除 |
| 分配器 | expandable_segments 开/关对比 | 无关 |
| 上游修复 | 拉 LightX2V 最新 main | 无相关提交 |

⚠️ **这一轮全部通过——是一个重要的教训**：微基准在空闲显存下运行，坏掉的内存分配恰好能成功
（见第四章根因）。"单测通过"不等于"管线内通过"。

### 3.2 第二轮：在线判别实验

| 实验 | 设计 | 结果 |
|---|---|---|
| FL2VA 跑 240 帧 t2av | 两个服务共享同一套算子 | ❌ 同样崩溃 → 锁定共享内核，排除 ref2av 特有路径 |
| BF16（去 INT8）跑 240 帧 | 24GB 卡 | ❌ 直接 OOM → INT8 是必要的，不能绕过 |
| 关闭 expandable_segments | 服务器重启 | ❌ 仍崩 → 分配器 VMM 无关 |

### 3.3 第三轮：算子级同步插桩（决定性手段）

编写诊断脚本 `diag_sync_wrapper.py`：monkey-patch 推理管线的每个算子
（`project_qkv` / `_prepare_qkv` / `_attention` / `_ff` / Triton RoPE / q8 apply），
**在每个算子返回后执行设备级 `torch.cuda.synchronize()`**——设备级同步覆盖所有旁路流，
能把延迟浮出的故障"钉"到具体算子：

```python
def wrap(cls, name):
    orig = getattr(cls, name)
    def synced(self, *a, **k):
        out = orig(self, *a, **k)
        torch.cuda.synchronize()          # 设备级：覆盖所有流
        print(f"[SYNC-OK] {name}", flush=True)
        return out
    setattr(cls, name, synced)
```

在 GPU 3 离线复现 240 帧任务（必须复刻完整失败参数：`request_defaults` 里 240 帧/768×1376，
第一次因 CLI 参数没传、回退到 124 帧/544×960 而"假成功"），崩溃被精确钉住：

```
[SYNC-OK] project_qkv
[SYNC-OK] rope L=75141        ← 序列长度实测 75141
[SYNC-OK] _prepare_qkv
[SYNC-OK] q8 attn.to_out      ← attention 输出投影，正常
[SYNC-OK] _attention          ← attention 整体返回，正常
（崩溃！下一个算子是 FFN 的 q8 in_proj，未能走到它的同步打印）
```

**结论：故障内核 = FFN 的第一个 q8 GEMM（`ff.net.0.proj`），在真实管线的显存状态下崩溃。**

### 3.4 边界二分（暴露内存特征）

用 140 帧 / 226 帧做边界二分：

- 140 帧（L≈50k）：**完整成功**（2400 个同步标记全绿）
- 226 帧（L≈64k）：崩溃——但这次是**诚实的 OOM**：

```
RuntimeError: CUDA out of memory. Tried to allocate 3.74 GiB.
```

`3.74 GiB = 65536 × 14336 × 4 字节` —— 这个数字直接暴露了真相。

## 四、根因

反编译 q8_kernels 的调用行为并结合 OOM 数字：

1. **q8 GEMM 内部分配一个 `M_pad × N` 的 int32 中间缓冲**（int32 累加器），且
   **M 向上对齐到 65536 的倍数**；
2. 各帧数下的实际分配量：

| 帧数 | M（token 数） | M 对齐后 | int32 缓冲 = M_pad×14336×4 |
|---|---|---|---|
| 96 | 37152 | 65536 | **3.76 GB** —— 24GB 卡勉强放得下 ✅ |
| 226 | ≈62000 | 65536 | 3.76 GB（离线实验中因碎片/占用诚实 OOM） |
| 240 | 75141 | **131072** | **7.5 GB** —— 分配失败 ❌ |

3. **分配失败后扩展层未检查返回值**，内核继续写入未映射/无效地址 → 非法内存访问；
   之前微基准"通过"是因为空闲 24GB 显存恰好装得下 7.5GB，掩盖了缺陷。

一句话根因：**q8 GEMM 的巨型 int32 中间缓冲随序列长度平方级膨胀（M 对齐 65536 后翻倍），
24GB 卡在 M>65536 时分配失败，且失败未被处理。**

## 五、修复：按行分块（Row Chunking）

在 `lightx2v/common/ops/mm/mm_weight.py` 的 int8-q8f 算子 `apply()` 中按行分块调用 GEMM，
把 int32 中间缓冲限制在每块 ~1.9GB（纯 Python 补丁，无需重编 C++）：

```python
def apply(self, input_tensor):
    # q8_kernels GEMM 内部会分配 M_pad×N 的 int32 中间缓冲（M 对齐到 65536），
    # 长序列下分配失败且不被检查，表现为 CUDA illegal memory access。按行分块。
    orig_shape = input_tensor.shape
    flat = input_tensor.reshape(-1, orig_shape[-1])
    M = flat.shape[0]
    CHUNK = 32768
    if M <= CHUNK:
        ...  # 原路径
    else:
        bias = self._get_actual_bias()
        outs = []
        for i in range(0, M, CHUNK):
            part = flat[i : i + CHUNK]
            q, s = self.act_quant_func(part)          # 激活量化（逐行，分块安全）
            out_i = q8_linear(q, self.weight,
                              bias if i == 0 else None,
                              s.float(), self.weight_scale,
                              fuse_gelu=False, out_dtype=self.infer_dtype)
            outs.append(out_i.squeeze(0))
        output_tensor = torch.cat(outs, dim=0).unsqueeze(0)
    ...
```

要点：
- **分块大小 32768**：单块 int32 缓冲 = 32768×14336×4 ≈ 1.88GB，留足余量；
- **bias 只加在第一块**（若存在），避免重复加；
- 激活量化 `act_quant_func`（Triton 逐行量化）天然支持分块，逐块调用即可；
- 输出 `torch.cat` 恢复完整形状，下游 LoRA 分支无感知。

补丁文件：`deploy/patches/lightx2v-fixes.patch`（同文件还包含单进程模式的分布式守卫修复）。

## 六、修复后的验证

| 测试 | 结果 | 耗时 |
|---|---|---|
| 离线 FL2VA 240帧@768×1376（GPU 3） | ✅ 出片 10.1 秒视频 | — |
| FL2VA 服务端 240帧 | ✅ 完成 | 315 秒 |
| Ref2VA 服务端 240帧 + 参考图 | ✅ 完成 | 360 秒 |
| sub2api 全链路 10 秒任务 | ✅ 成功，公网 video_url，计费 5000 tokens | 270 秒 |
| 362 帧（15 秒） | ❌ 诚实 OOM 拒绝（24GB 显存物理不够，不再崩内核） | — |

最终配置：**网关 `GATEWAY_MAX_FRAMES=240`（10 秒）@768p**，所有任务类型（t2av/i2av/fl2av/ref2av）。

## 七、性能与开销

- 分块引入的额外开销：`torch.cat` 一次拷贝 + 逐块 kernel 启动，实测 240 帧端到端影响 < 5%；
- 96 帧及以下的任务走原路径（M ≤ 32768），**零开销**；
- 240 帧生成耗时：FL2VA ≈ 315s，Ref2VA（含参考图编码）≈ 360s。

## 八、运维注意事项

1. **CPU 内存峰值**：240 帧任务的 VAE 解码阶段 CPU RAM 峰值较高，两台服务同时跑 10 秒任务时
   系统内存（251GB）可用但余量收窄；不要与离线诊断/训练任务并发。
2. **CUDA 上下文污染**（历史遗留认知，现已无触发路径）：一旦出现 illegal memory access，
   进程内所有后续任务秒败，必须重启服务。网关的帧数护栏保证不会再触发。
3. **15 秒视频**：需要更大显存（≥48GB）或降分辨率/开启 CPU offload 换速度，当前硬件不支持。
4. 若未来升级 q8_kernels 上游，确认其 GEMM 的中间缓冲分配策略（是否支持分块/是否检查分配失败），
   再决定是否移除本补丁。

## 九、经验总结

1. **"单测通过"≠"管线通过"**：微基准在空闲资源下运行，恰好掩盖了"分配失败未检查"这类缺陷；
   必须在真实显存压力下复现。
2. **旁路流的错误会延迟浮出**：`CUDA_LAUNCH_BLOCKING=1` 只同步当前流，offload 预取流上的
   故障要靠**设备级 `torch.cuda.synchronize()` 插桩**才能钉到具体算子。
3. **诚实的 OOM 是好的 OOM**：修复前是非法内存访问 + 服务瘫痪；修复后越界需求表现为干净的
   OOM 异常，客户端可感知、可重试。
4. **先护栏后根治**：先上 `GATEWAY_MAX_FRAMES` 钳制保住服务可用性，再做根因诊断，两不耽误。
