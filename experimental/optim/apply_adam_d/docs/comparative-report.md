# ApplyAdamD 对比测试报告（新算子 vs 默认基线）

**状态**: ⚠️同量级（大 shape 领先、小/中 fp16 略劣；精度等价 588/588 + ATK 18/18 已建立）

> 新算子：`ApplyAdamD`（`experimental/optim/apply_adam_d`，ascend910b 原生 AscendC，registry-invoke，自带 kernel/tiling）。**无 aclnn L2 接口**（图模式 TF/GE 风格算子，`aclnn_exclude`），经 ACL 单算子动态执行 `aclopCompileAndExecuteV2("ApplyAdamD", …)` 上板。
> 默认基线：CANN 已部署内置 `ApplyAdamD`（ascend910b 上的 AICore TBE 内核，kernel 名 `ApplyAdamD_<hash>_high_performance_*`，block_dim 2–40；CANN-Dev 侧对应 `tbe/impl/apply_adam_d.py` 的 DSL 实现）。本算子即为该 builtin 的 ascend910b SoC 扩展（开源原生 AscendC kernel）。
> 基线检测：信号 A=`aclnnApplyAdamDGetWorkspaceSize` **未命中**（`nm -D` 全空，本算子无 aclnn）· B=`aclnnop/aclnn_apply_adam_d.h` **不存在** · C=内置 OpType `ApplyAdamD` 在 ascend910b OPP **命中**（可经单算子动态执行运行）→ 判定为 **legacy 内置 AICore（TBE）基线**。
> 环境：Ascend 910B3（ascend910b / dav-2201）+ CANN 9.0.0 + ATK 26.4.30 + torch_npu 2.9.0.post2。
> 计时口径：`msprof op --warm-up=10 --launch-count=5` 取 device `Task Duration(us)`（主指标），另以 `aclrtEvent` 200 次端到端均值（e2e）佐证；两侧用**同一**口径与同一 `aad_aclop` bench 二进制，仅切换 `ASCEND_CUSTOM_OPP_PATH`（pin=新算子 / unset=内置基线）。对比性质：**同计算单元 AICore-vs-AICore**（干净对比）；固定 1800MHz 无降频。
> 真机：是 — 全部 12 组 (shape,dtype) × 两侧均在 NPU device 实跑（非 Mock/估算）。

## 1. 结论（一句话）

新算子与内置基线**同量级**：大 shape（4194304）领先约 **1.22–1.53×**（device），小/中 shape 在 fp16 上略劣（最低 0.72×，启动/带宽占比与内置 fp16 专用快路所致），geomean(device) ≈ **1.04×**（新/基线 0.958）；精度等价已建立——ATK kernel-vs-cpu **18/18**、整体真机精度 **588/588**，逐 dtype 误差远低于 spec 阈值。

## 2. 精度对比（等价性门槛：新算子 vs CPU/torch fp32 融合 golden）

ATK `kernel` 后端（真机自定义内核，`aclopCompileAndExecuteV2`）vs `cpu`（手写 fp32 融合 Adam golden）；判据 `single_bm`（MERE/MARE 浮点社区标准，含 atol 组合容差）。

| 用例 / dtype | 代表 shape | 判据(standard.acc) | max_abs 误差 | spec 阈值(max_relative) | 结果 |
|---|---|---|---|---|---|
| fp32 | [2,3]…[2,3,4,5]/empty | single_bm | ≤ 5.96e-8 | 1.22e-4 | ✅ |
| fp16 | [2,3]…大 shape | single_bm | ≤ 2.42e-4 | 9.77e-4 | ✅ |
| bf16 | [2,3]…大 shape | single_bm | ≤ 1.90e-3 | 7.81e-3 | ✅ |

**总体**：ATK 精度 **18/18 通过（100.0%）**，判定 **Pass**（3 dtype × useNesterov{0,1} + 边界 rank0/1/2/4/empty + 极值 grad=0/ε=1e-12/β1_power=1e-6）。更全口径真机精度 **588/588**（黑盒 515 + 白盒 73，见 `docs/precision-report.md`）。两实现语义等价 → 性能对比成立。

## 3. 性能对比（新算子 vs 默认基线，真机 device 耗时）

加速比 = 基线 device / 新算子 device（>1 = 新算子更快）。**保留全部 12 行（含劣势行）**。

| shape (元素数) | dtype | nesterov | 新算子 device(us) | 基线 device(us) | 加速比(基线/新) | e2e 加速比 | 备注 |
|---|---|---|---|---|---|---|---|
| 4096 | fp32 | off | 3.24 | 3.18 | 0.98× | 0.90× | 小 shape，启动开销主导，限核后基本持平 |
| 262144 | fp32 | on | 10.40 | 10.44 | 1.00× | 1.13× | 持平 |
| 4194304 | fp32 | off | 52.00 | 66.78 | **1.28×** | **1.42×** | 大 shape 领先 |
| 4194304 | fp32 | on | 57.86 | 70.80 | **1.22×** | **1.59×** | 大 shape 领先 |
| 4096 | fp16 | on | 3.48 | 3.32 | 0.95× | 1.07× | 小 shape，持平/略劣 |
| 262144 | fp16 | off | 10.58 | 7.58 | 0.72× | 0.87× | **劣势**：内置 fp16 专用快路；新算子 fp16 统一升 FP32 计算（保精度）|
| 4194304 | fp16 | on | 45.30 | 38.80 | 0.86× | 0.79× | **劣势**：同上，fp16 大 shape 内置更快 |
| 4194304 | fp16 | off | 41.12 | 35.72 | 0.87× | 0.78× | **劣势**：同上 |
| 4096 | bf16 | off | 3.54 | 3.56 | 1.01× | 0.96× | 小 shape 持平 |
| 262144 | bf16 | on | 11.94 | 11.30 | 0.95× | 0.94× | 中 shape 略劣 |
| 4194304 | bf16 | off | 41.86 | 64.18 | **1.53×** | **1.30×** | 大 shape 领先 |
| 4194304 | bf16 | on | 46.42 | 67.56 | **1.46×** | **1.35×** | 大 shape 领先 |

**总体**：device 几何平均加速比 ≈ **1.04×**（等价口径 新/基线 geomean = 0.958；e2e geomean 加速比 ≈ 1.06×）。新算子在 **6/12** 组（全部大 shape fp32/bf16 + 部分小 shape）≥ 基线，劣势集中在 fp16 中/大 shape（根因见 §5）。按 ATK 默认 device 性能阈值 0.95（新/基线）判 **Failed@0.95**，但本算子 `standard.perf = not_key`（REQUIREMENTS §7 软目标）——属**同量级**，不阻塞验收。REQUIREMENTS §7 的 0.6× 软目标（新/基线 ≤0.6）未严格达成（最接近 e2e 0.63，见 `docs/performance-report.md`）。

## 4. 绑定证据（确系自定义 kernel 上板，非内置回退）

- **op-name hash 区分**：新算子侧 kernel 名为 `te_applyadamd_<hash>_{0,1,27,256,257,283}`（6 个 TilingKey = 3 dtype × useNesterov，msprof 实采），与内置基线 `ApplyAdamD_<hash>_high_performance_*` **完全不同** → 计时确系自定义内核，非内置回退。
- **vendor 切换可控**：仅 `ASCEND_CUSTOM_OPP_PATH` pin 到 custom_nn vendor 时跑出 `te_applyadamd_*`；unset 后回退内置 `ApplyAdamD_*high_performance` → 两态由 vendor 优先级确定性切换。
- **ATK plog 佐证**：ATK kernel 后端 18 例运行时 plog 实测派发到自定义包 op-impl（custom_nn），未引用内置路径。
- **数值自证**：新算子 vs fp32 golden fp32 路径 max_abs≤6e-8（≈逐位精确），与内置基线属同一数学函数。

## 5. 已知限制 / 口径说明

- **fp16 劣势根因**：内置基线对 fp16 有专用快路；新算子为保证精度对 fp16/bf16 **统一升 FP32 内部计算**（A2/dav-2201 上 Div/Sqrt 不支持 bf16，bf16 必须升 FP32；fp16 同口径以求一致）。这是“正确性优先”的有意取舍，导致 fp16 大/中 shape 慢 ~13–28%。后续可为 fp16 增设原生半精快路（需评估 fp16 Div/Sqrt 精度是否仍满足 9.77e-4）。
- **小 shape**：经 tiling 限核优化（`MIN_ELEM_PER_CORE=2048`，小 shape block_dim 由 ~40 降至 2）已从原 ~2× 劣势修复到与基线持平。
- **对比性质**：AICore-vs-AICore 同计算单元，两侧均经 `aclopCompileAndExecuteV2` 单算子动态执行（各自跑自身 host tiling + 按 simplified_key 选预编译二进制），口径一致、可复现。
- **ATK 路径性能 N/A**：ATK `kernel` 后端经 subprocess+`aclInit`-per-call 启动，含脚手架开销，不反映器件耗时；故性能以本节 `msprof op` 直采为准（ATK 仅用于精度等价门槛）。

## 6. 产物

| 产物 | 路径 |
|---|---|
| 本对比报告 | `experimental/optim/apply_adam_d/docs/comparative-report.md` |
| 性能原始数据（12 组，custom+builtin，device+e2e） | `experimental/optim/apply_adam_d/docs/perf/results.csv` |
| 性能 bench 源码 / sweep 脚本 | `experimental/optim/apply_adam_d/docs/perf/aad_aclop.cpp`、`docs/perf/sweep.sh` |
| msprof OpBasicInfo 采样 | `experimental/optim/apply_adam_d/docs/perf/OpBasicInfo_*.csv` |
| 性能验收报告（含优化前后对比） | `experimental/optim/apply_adam_d/docs/performance-report.md` |
| ATK 精度 xlsx + 摘要 | `experimental/optim/apply_adam_d/tests/atk/report/*.xlsx`、`tests/atk/report/accuracy_summary.txt` |
| ATK 精度报告 | `experimental/optim/apply_adam_d/docs/atk-report.md` |
| 整体精度验收报告（588/588） | `experimental/optim/apply_adam_d/docs/precision-report.md` |
