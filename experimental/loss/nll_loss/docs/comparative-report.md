# NLLLoss 对比测试报告（新算子 vs 默认基线）

**状态**: ⚠️同量级/混合 — 精度等价（32/32），性能小 N 领先、大 N 落后（软目标未达，非阻塞）

> 新算子：`NLLLoss`（`experimental/loss/nll_loss`，ascend910b 原生 AscendC/MemBase，registry-invoke），对外入口 `aclnnNLLLoss`。
> 默认基线：**CANN 内置 `aclnnNLLLoss` 组合实现**（deployed `libopapi.so`，ascend910b 无内置 NLLLoss AICore kernel，走组合/分解路径）。
> 基线检测：信号 A=命中（`aarch64-linux/lib64/libopapi.so` 导出 `aclnnNLLLoss`+`aclnnNLLLossGetWorkspaceSize`）· B=命中（`include/aclnnop/aclnn_nll_loss.h`，与自定义同签名）· C=未命中（`config/ascend910b` 无内置 NLLLoss AICore kernel）；判定为**分解/组合基线**（可运行）。
> 环境：Ascend910B3（ascend910b，arch DAV_2201）+ CANN 9.0.0 + atk + torch_npu 2.9.0.post2。
> 计时口径：**host wall-clock（两侧同一口径）** —— `std::chrono::steady_clock` 包 `aclnnNLLLossGetWorkspaceSize`+`aclnnNLLLoss`+`aclrtSynchronizeStream`，warmup=15 / 计时=50，含 host launch+tiling 开销。对比性质：**跨实现**（自定义 AICore kernel vs 内置组合实现），非同 kernel。
> 真机：是 —— 全部用例在 NPU device 0 实跑（非 Mock/估算），两次复现一致。

## 1. 结论（一句话）
精度与内置基线逐用例等价（32/32，`double_benchmark`）；性能在小 N 用例领先（bf16_mean_small 1.73×、fp16_sum_small 1.36×），在大 N 用例落后 1.8×–3×（内置组合基线更成熟）；总体 geomean 加速比 0.73（自定义偏慢）。软性能目标（≤0.6× 基线耗时，即 ≥1.67×）**未达**，属软目标不阻塞交付；性能调优（step 4.5）本次未开启。

## 2. 精度对比（等价性门槛：新算子 vs CPU/torch golden，来自 GT3 ATK 正确性测试）
判据 `standard.acc = double_benchmark`（浮点社区标准），golden = `torch.ops.aten.nll_loss_forward`（fp32）。

| dtype | 代表 shape | 判据 | max 相对误差（观测） | 结果 |
|---|---|---|---|---|
| fp32 | [N,C] 各 reduction | double_benchmark | ≤ 2.7e-7 | ✅ |
| fp16 | [N,C] 各 reduction | double_benchmark | ~1.5e-4 … 4.8e-4 | ✅ |
| bf16 | [N,C] 各 reduction | double_benchmark | ~6e-4 … 3.8e-3 | ✅ |
| ignore-all→0 | mean，全 ignore | double_benchmark | 0（out=0, tw=0） | ✅ |

**总体**：32/32 通过（100.0%），精度达标 **Pass**（GT3 主 Agent 已独立复跑复核）。两实现语义等价 → 性能对比成立。

## 3. 性能对比（新算子 vs 默认基线，真机 host wall-clock）
加速比 = 基线耗时 / 新算子耗时（>1 表示新算子更快）。**保留全部劣势行并注明**。

| shape | dtype | reduction | 新算子 avg(us) | 基线 avg(us) | 加速比 | 备注 |
|---|---|---|---|---|---|---|
| N=256,C=8 | fp32 | none | 37.66 | 33.35 | 0.89 | 小 N，同量级略慢 |
| N=20000,C=16 | fp32 | sum | 102.69 | 64.49 | 0.63 | 大 N 劣势 |
| N=65536,C=32 | fp32 | mean | 241.26 | 120.82 | 0.50 | 大 N 劣势 |
| N=20000,C=16 | fp16 | none | 123.20 | 68.05 | 0.55 | 大 N 劣势（含 1 次 host 抖动毛刺，min=95us） |
| N=256,C=8 | fp16 | sum | 49.08 | 66.73 | **1.36** | 小 N 领先 |
| N=65536,C=32 | fp16 | mean | 249.74 | 121.79 | 0.49 | 大 N 劣势 |
| N=65536,C=32 | bf16 | none | 248.83 | 82.54 | 0.33 | 大 N 劣势（最差行） |
| N=20000,C=16 | bf16 | sum | 80.08 | 80.30 | 1.00 | 持平 |
| N=256,C=8 | bf16 | mean | 34.15 | 59.05 | **1.73** | 小 N 领先 |

**总体**：9 例全测；平均加速比 0.83，geomean 0.73（口径 基线/新，<1 即新算子偏慢）；均值 新算子 129.6us / 基线 77.5us。
判据：软性能目标（≥1.67×）**未达**；perf 为软目标（非关键项），不阻塞验收。根因：内置组合基线在大 N 更成熟；自定义 kernel 逐样本 `GetValue` gather + 固定 ~33MB workspace，大 N 未做向量化 gather/多核负载均衡（后续 perf-tune 项，本次未开启）。

## 4. 绑定证据（确系自定义 kernel 上板 / 两侧确系不同实现）
- **ldd**：自定义二进制 `aclnnNLLLoss` 解析自 `libcust_opapi.so`；基线二进制解析自内置 `libopapi.so`。
- **workspace 指纹**：自定义侧 ws ≈ 33–42 MB（自定义 kernel tiling）；基线侧 ws = 0/512/1536/10240/1.3MB/8MB（内置组合），量级迥异 → 不同代码路径。
- **对照实验（决定性）**：把**自定义二进制**在 **不设** `ASCEND_CUSTOM_OPP_PATH` 下运行，其 ws 立刻塌缩为与基线**完全一致**（512/0/1536/1361920/10240…）→ 证明自定义 kernel 仅在 OPP 路径生效时真正上板，且所测基线确为内置回退实现。

## 5. 已知限制 / 口径说明
- 口径为**端到端 aclnn host 时延**（GetWorkspaceSize + launch + device 计算 + sync），非纯 device kernel time——这是任务指定的统一口径。纯 device kernel-time 对比无法给出：ATK 两节点 `pyaclnn vs npu --task performance_device` 的 npu 基线侧 torch_npu profiler 采不到（`op_summary is null`，device_perf=0），故基线纯 device 时间在本 SoC 不可测。
- 跨实现对比（自定义 AICore kernel vs 内置组合），建立在第 2 节精度等价之上；两侧同一 host wall-clock 口径、同一 bench 源码、字节一致的输入。
- fp16_none_large 自定义侧偶发 1–4ms host 抖动毛刺（34MB workspace 首触），抬高该例均值但不改结论（`perf_results.json` 含 `min_us` 供稳健判读）。

## 6. 产物
| 产物 | 路径 |
|---|---|
| 性能结果（机器可读） | experimental/loss/nll_loss/tests/reports/perf/perf_results.json |
| bench 源码 / 运行脚本 | experimental/loss/nll_loss/tests/reports/perf/{bench_nll_loss.cpp, run_perf.sh, merge_perf.py} |
| 两侧原始日志（含 ws 指纹） | experimental/loss/nll_loss/tests/reports/perf/{custom.log, baseline.log} |
| 精度判据（GT3） | experimental/loss/nll_loss/tests/reports/atk_result.json（32/32 PASS, double_benchmark） |
| 本报告 | experimental/loss/nll_loss/docs/comparative-report.md |
