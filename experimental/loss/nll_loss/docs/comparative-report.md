# NLLLoss 对比测试报告（新算子 vs 默认基线）

**状态**: ✅通过 — 精度等价（32/32）；性能经 Step 4.5 调优后 custom/baseline geomean **0.519 ≤ 0.60**（软目标达成，大 N 全部领先）

> 注：本表已更新为 **Step 4.5 性能调优后** 的最终数据（向量化 gather + right-size workspace，2 迭代）。调优全过程见 `docs/performance-report.md`；调优前基线（geomean 1.37）见该报告 §1。

> 新算子：`NLLLoss`（`experimental/loss/nll_loss`，ascend910b 原生 AscendC/MemBase，registry-invoke），对外入口 `aclnnNLLLoss`。
> 默认基线：**CANN 内置 `aclnnNLLLoss` 组合实现**（deployed `libopapi.so`，ascend910b 无内置 NLLLoss AICore kernel，走组合/分解路径）。
> 基线检测：信号 A=命中（`aarch64-linux/lib64/libopapi.so` 导出 `aclnnNLLLoss`+`aclnnNLLLossGetWorkspaceSize`）· B=命中（`include/aclnnop/aclnn_nll_loss.h`，与自定义同签名）· C=未命中（`config/ascend910b` 无内置 NLLLoss AICore kernel）；判定为**分解/组合基线**（可运行）。
> 环境：Ascend910B3（ascend910b，arch DAV_2201）+ CANN 9.0.0 + atk + torch_npu 2.9.0.post2。
> 计时口径：**host wall-clock（两侧同一口径）** —— `std::chrono::steady_clock` 包 `aclnnNLLLossGetWorkspaceSize`+`aclnnNLLLoss`+`aclrtSynchronizeStream`，warmup=15 / 计时=50，含 host launch+tiling 开销。对比性质：**跨实现**（自定义 AICore kernel vs 内置组合实现），非同 kernel。
> 真机：是 —— 全部用例在 NPU device 0 实跑（非 Mock/估算），两次复现一致。

## 1. 结论（一句话）
精度与内置基线逐用例等价（32/32，`double_benchmark`）；经 Step 4.5 调优（向量化批量 gather + right-size workspace）后，性能 custom/baseline geomean 由 1.37 降至 **0.519**，**7/9 用例 ≤0.60、全部大 N 用例达标（0.32–0.575×）**，软性能目标（≤0.60× 基线耗时）**达成**；仅两小 N(N=256) 用例受 aclnn 两段式 launch 地板主导仍 >0.60（非 kernel 开销）。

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

下表为 **Step 4.5 调优后** 最终数据。加速比 = 基线耗时 / 新算子耗时（>1 表示新算子更快）；括号内为 custom/baseline（≤0.60 为软目标）。

| shape | dtype | reduction | 新算子 avg(us) | 基线 avg(us) | 加速比 (c/b) | 备注 |
|---|---|---|---|---|---|---|
| N=65536,C=32 | fp32 | mean | 38.44 | 120.00 | **3.12** (0.320) | 大 N，原 0.50→现 3.12 |
| N=65536,C=32 | fp16 | mean | 46.47 | 128.48 | **2.76** (0.362) | 大 N，原 0.49→现 2.76 |
| N=20000,C=16 | bf16 | sum | 33.37 | 80.47 | **2.41** (0.415) | 大 N，原 1.00→现 2.41 |
| N=65536,C=32 | bf16 | none | 37.31 | 88.21 | **2.36** (0.423) | 大 N，原最差 0.33→现 2.36 |
| N=20000,C=16 | fp16 | none | 42.82 | 77.25 | **1.80** (0.554) | 大 N，原 0.55→现 1.80 |
| N=20000,C=16 | fp32 | sum | 34.88 | 60.67 | **1.74** (0.575) | 大 N，原 0.63→现 1.74 |
| N=256,C=8 | bf16 | mean | 32.93 | 57.11 | **1.73** (0.577) | 小 N 领先 |
| N=256,C=8 | fp16 | sum | 43.22 | 60.57 | 1.40 (0.713) | 小 N，host launch 地板主导，未达 0.60 |
| N=256,C=8 | fp32 | none | 32.97 | 32.23 | 0.98 (1.023) | 小 N，host launch 地板主导，未达 0.60 |

**总体**：9 例全测；geomean 加速比 **1.93**（custom/baseline geomean **0.519**）；均值 新算子 38.0us / 基线 78.3us。
判据：软性能目标（custom/baseline ≤ 0.60）**达成**（geomean 0.519）；7/9 例达标、全部大 N 用例达标（0.32–0.575×）。未达标 2 例均为小 N(N=256)，kernel 已降至 ~15–20us，端到端受 aclnn 两段式 launch/GetWorkspaceSize/sync 固定地板（~25–35us）主导，非 kernel 开销。调优过程与逐迭代数据见 `docs/performance-report.md`。

## 4. 绑定证据（确系自定义 kernel 上板 / 两侧确系不同实现）
- **ldd**：自定义二进制 `aclnnNLLLoss` 解析自 `libcust_opapi.so`；基线二进制解析自内置 `libopapi.so`。
- **workspace 指纹**：自定义侧 ws（调优后）≈ 16.8–25 MB（含 16MB 系统保留；调优前为 33–42 MB）；基线侧 ws = 0/512/1536/10240/1.3MB/8MB（内置组合），量级不同 → 不同代码路径。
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
