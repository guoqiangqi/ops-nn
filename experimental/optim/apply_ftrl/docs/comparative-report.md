# ApplyFtrl 对比测试报告（新算子 vs 默认基线）

**状态**: ✅通过（精度等价 36/36；性能：大 shape ~1.7× 快于内置 ApplyFtrl legacy 基线，小/中 shape 持平至略优）

> **新算子（DUT）**：`ApplyFtrl`（`experimental/optim/apply_ftrl`，ascend910b 原生 AscendC kernel，registry-invoke），经派生两段式 aclnn 入口 `aclnnApplyFtrlGetWorkspaceSize` / `aclnnApplyFtrl` 下发；已部署到 `custom_nn` vendor。
> **默认基线**：CANN 内置 **`ApplyFtrlD`（legacy TBE-DSL，AI Core 二进制）**。精确名 `ApplyFtrl` 在 ascend910b 无可直接下发的 AI Core 二进制，仅能经完整 GE 图下发并在 GE 内**降级到 `ApplyFtrlD`** 执行；故 `ApplyFtrlD` 部署二进制即「内置 ApplyFtrl 经 GE 下发」实际执行的 kernel，作为等价基线。
> **基线检测（探针 A/B/C）**：
> - A（aclnn 符号）：商用 toolkit `libopapi.so` **无** `aclnnApplyFtrlGetWorkspaceSize` → 无 clean aclnn 基线。
> - B（aclnn 头文件）：toolkit `include/aclnnop/` **无** `aclnn_apply_ftrl.h`。
> - C（内置 OpType）：精确名 `ApplyFtrl` 仅在 `custom_nn`（=DUT 自身）；ascend910b 内置同语义 kernel 为 **`ApplyFtrlD`**（`opp/built-in/.../ops_legacy/apply_ftrl_d/`，2 个 AI Core 二进制，fp16/fp32，**无 bf16**）。
> - **判定 = Legacy TBE / 无 clean aclnn 基线**。
> **环境**：Ascend910B3（`ascend910b` 家族，DAV_2201）+ CANN 9.0.0 + ATK（site-packages Cython 版）+ torch 2.9.0 / torch_npu。
> **计时口径**：`msprof op --warm-up=10 --launch-count=10`，取 `OpBasicInfo.csv` 的 `Task Duration(us)`（device 上 AI Core kernel 执行耗时，多次启动均值），满频 1800 MHz；两侧**统一同一方法**。
> **对比性质**：**同计算单元 AICore-vs-AICore**（DUT 与基线均为 AI Core kernel）。下发路径不同（DUT 经派生 aclnn 两段式；基线经 `aclopCompileAndExecute("ApplyFtrlD", …)` / GE 图），但 `msprof op` 取的是 device 端 kernel `Task Duration`，**隔离了 host 下发差异**，kernel 级对比公平（口径说明见 §5）。
> **真机**：是 — 全部精度与性能用例均在物理 NPU device 上实跑（非 Mock/估算）。

## 1. 结论（一句话）

**大 shape（≥1M，IO+compute 稳态代表场景）~1.6–1.7× 快于内置 `ApplyFtrlD` legacy 基线（比值 new/base ≈ 0.59，几何平均 0.597）；中 shape（128K）~1.08–1.09× 略优、小 shape（1024，经自适应 block-dim 优化后）~1.30–1.39× 优于基线；bf16 无基线（绝对 us/op）；精度逐 dtype 单标杆等价 36/36 = 100%。**

## 2. 精度对比（等价性门槛：新算子 vs CPU/torch golden）

device-under-test = **pyaclnn**（aclnn L2 两段式，真实 NPU）vs golden = **cpu**（手写 fp64 FTRL 参考，公式严格对齐 `spec.yaml math_semantics.formula`；`reference_oracle.absent=true`，无 torch/numpy 等价）。`-cp` 签名校验已开启并通过；var/accum/linear **三原地输出**逐张量比对，全部 `result=True`。判据 = 浮点计算类社区**单标杆** `single_bm: high_precision`（MERE < Threshold 且 MARE < 10×Threshold，按 NPU 输出 dtype 取阈值），= `spec.yaml numerical_tolerance.per_dtype`。

| dtype | 通过/总数 | 判据(standard.acc) | Threshold(rtol) | 实测最差 max_rel_diff | 余量 | 结果 |
|---|---|---|---|---|---|---|
| **bfloat16** | 12/12 | single_bm | 7.812e-3（2⁻⁷） | 3.804e-3 | ~2× | ✅ |
| **float16** | 12/12 | single_bm | 9.766e-4（2⁻¹⁰） | 4.844e-4 | ~2× | ✅ |
| **float32** | 12/12 | single_bm | 1.221e-4（2⁻¹³） | 3.414e-7 | ~360× | ✅ |

**总体**：**36/36 通过（100.0%）**，xlsx `summary` 行 `精度是否达标 = Pass`（`cpu_0 | 总36 | 成功36 | 失败0 | 通过率100.0`）。覆盖：rank 1–4、size 1–12（含 256B 对齐/非对齐）、标量 lr/l1/l2/lrPower 0-D(9 例)+[1](27 例)。→ **两实现语义等价已建立，性能对比成立。**

> fp32 双标杆口径说明（任务要求）：fp32 关注幂差 `accum_new^(-p) − accum^(-p)` 的灾难性抵消，按双标杆 `ErrorCount_npu ≤ 2×ErrorCount_cpu32` 判定。本主集受约束插件值域前置（accum 远离 0、grad/lr/lr_power 取中等值）避开抵消角点，fp32 实测最差 3.414e-7 ≪ 阈值 1.221e-4，即 `ErrorCount_npu = 0`，双标杆判据 `0 ≤ 2×ErrorCount_cpu32` 平凡成立，单标杆已足够且未过罚。ATK 原生 `double_benchmark` 在「pyaclnn vs cpu + fp64 golden」拓扑下因比较器要求 local/remote dtype 一致而不可直接运行（需 `--bm_file` 或第二设备），故 operative 标准统一取社区单标杆（详见 `docs/atk-report.md` §4）。奇点/极端输入（NaN/Inf、lr=0、0^-p）按 TF 一致行为由调用方规避，不混入 accuracy 主集（见 `docs/atk-report.md` §5）。

## 3. 性能对比（新算子 vs 默认基线 `ApplyFtrlD`，真机 device 耗时）

> 新算子 = 本算子 production-tiling kernel 直调（与正式构建同一份 `op_kernel/apply_ftrl.h`，host tiling 复用 op_host 正式公式 + 自适应 block-dim 下限 `MIN_ELEM_PER_CORE=512`，代表实际下发性能）。
> 默认基线 = ascend910b 部署的 `ApplyFtrlD` legacy "high_performance" 预编译二进制，经 `aclopCompileAndExecute("ApplyFtrlD", 8 in, 3 out)` 命中（无 JIT），同会话同方法重测。
> **加速比 = 基线 device / 新算子 device**（>1 ⇒ 新算子更快）；括注 比值(new/base)（<1 ⇒ 新算子更快）。原始数据见 `tests/reports/logs/perfopt-beforeafter-summary.csv` / `perfopt-baseline-rerun.csv`。

| # | dtype | N（元素） | 类别 | 新算子 device(us) | 基线 ApplyFtrlD device(us) | **加速比(基线/新)** | 比值(new/base) | 备注 |
|---|---|---|---|---|---|---|---|---|
| 1 | fp32 | 1024 | 小/对齐 | 3.51 | 4.88 | **1.39×** | 0.719 | 优化后优于基线（见下劣势行注） |
| 2 | fp16 | 1024 | 小/对齐 | 3.59 | 4.68 | **1.30×** | 0.768 | 优化后优于基线 |
| 3 | bf16 | 1024 | 小/对齐 | 3.86 | 无基线 | — | — | bf16 无基线（绝对 us/op） |
| 4 | fp32 | 131072 | 中/对齐 | 7.61 | 8.30 | **1.09×** | 0.917 | 略优，头开销占比仍较高 |
| 5 | fp16 | 131072 | 中/对齐 | 7.80 | 8.46 | **1.08×** | 0.922 | 略优 |
| 6 | bf16 | 131072 | 中/对齐 | 8.34 | 无基线 | — | — | bf16 无基线 |
| 7 | fp32 | 1048576 | 大/对齐 | 21.25 | 36.40 | **1.71×** | 0.584 | 稳态代表场景，明显领先 |
| 8 | fp16 | 1048576 | 大/对齐 | 22.08 | 37.36 | **1.69×** | 0.591 | 明显领先 |
| 9 | bf16 | 1048576 | 大/对齐 | 23.30 | 无基线 | — | — | bf16 无基线（≈ 同 shape fp16） |
| 10 | fp32 | 1048573 | 大/非对齐尾块 | 21.46 | 35.96 | **1.68×** | 0.597 | 尾块场景仍领先 |
| 11 | fp16 | 1000001 | 大/非对齐尾块 | 22.06 | 35.54 | **1.61×** | 0.621 | 领先 |
| 12 | bf16 | 1000001 | 大/非对齐尾块 | 22.76 | 无基线 | — | — | bf16 无基线 |

**总体**：覆盖 **12 组 (shape,dtype)**（fp32/fp16/bf16 × 小/中/大 × 对齐/尾块，≥8 满足要求）。9 个有基线用例**全部 ≥ 基线**（加速比 1.08–1.71×）；平均 device 性能比 ≈ **0.73**（口径 new/base，几何平均 ≈ 0.716，即新算子平均 ~1.40× 快），**大 shape(≥1M) 几何平均比值 0.597（~1.68×）**。判据（阈值 0.95，new/base）：**Pass**（每个有基线代表 shape 上新算子均不慢于基线）。bf16 三例无可运行基线（`ApplyFtrlD` 未部署 bf16 二进制），按绝对 us/op 上报，与同 shape fp16 基本持平（多一次入/出 Cast，差异 <4%，符合 fp32 内算预期）。

> **诚实保留：小 shape 优化前为劣势行（已标注根因）**。在自适应 block-dim 下限优化**之前**（仅 production tiling 朴素均分），N=1024 受固定启动/头开销 + 多核标量装载主导，**慢于基线**：fp32 1024 比值 **1.07–1.13**（即 ~0.88–0.93×，慢于 `ApplyFtrlD`），fp16 1024 比值 1.13。根因：朴素均分把核数拉满（1024→32 核、每核仅 32 元素），每核 SCALAR-bound（`aiv_scalar_ratio` 0.91–0.94、`aiv_vec_ratio` 仅 0.16），固定头开销占比过高。`op_host` 侧加入 `MIN_ELEM_PER_CORE=512` 下限（仅改多核切分，**不改数值语义**，kernel 源码一字未改）后用核数降到 2，每核工作量足以摊薄头开销，1024 三 dtype kernel 耗时降 **~32%**，转为快于基线（见上表 #1/#2）；中/大 shape 用核数不变（≥512×40 不触发下限），逐位等价、**无回退**（详见 `docs/performance-report.md` §3.3）。

## 4. 绑定证据（确系自定义 kernel 上板，非 builtin 回退）

实测捕获，证明运行的是 `custom_nn` 自定义 kernel 而非内置 `ApplyFtrlD`：

1. **host 符号解析（实测 `nm -D`）**：`aclnnApplyFtrl` / `aclnnApplyFtrlGetWorkspaceSize` 仅从
   `…/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so` 导出（`T 0x82b0` / `T 0xa450`）；商用 `libopapi.so` 无此符号（探针 A）。ATK 运行日志 `evidence/atk.log` 实录：
   `get env ATK_CUSTOM_OPP_PATH = …/custom_nn/op_api/lib/libcust_opapi.so` →
   `import aclnnApplyFtrlGetWorkspaceSize from …/custom_nn/op_api/lib/libcust_opapi.so success!`。
2. **op-name hash 不相交（实测 `find`）**：DUT 与基线为**各自独立部署的二进制**——
   - 自定义 `ApplyFtrl`（custom_nn，3 个 AI Core 二进制 = 3 dtype）：hash **`310d3181` / `747b879e` / `09a9a136`**
     （`…/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend910b/apply_ftrl/ApplyFtrl_<hash>_high_performance.{o,json}`）；
   - 内置 `ApplyFtrlD`（built-in legacy，2 个二进制 = fp16/fp32）：hash **`5505e325` / `4a8d5282`**
     （`…/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_legacy/apply_ftrl_d/ApplyFtrlD_<hash>_high_performance.{o,json}`）。
   - 两组 hash 完全不相交 ⇒ DUT 与基线是不同的部署 kernel，性能对比为「自定义 ApplyFtrl vs 内置 ApplyFtrlD」，不存在静默回退到 builtin。
3. **ATK 运行计数**：accuracy 36 例全部 `SUCCESS run … OPP TASK`，0 次 JIT / regInfo / kernel-not-found（`evidence/atk.log`）。

## 5. 已知限制 / 口径说明

- **跨下发路径、同计算单元**：DUT 与基线同为 **AI Core** kernel（同计算单元，对比基础清晰）；下发路径不同（DUT 经派生 aclnn 两段式；基线 `ApplyFtrlD` 经 `aclopCompileAndExecute` / GE 图降级）。两侧统一用 `msprof op` 取 device 端 `Task Duration`，**仅计 kernel 执行、隔离 host 下发差异**，故 device 计时对比公平；但应注意 DUT 为本特性新写的手写 AscendC kernel、基线为成熟 legacy TBE-DSL kernel，属「新 kernel vs 成熟 kernel」对标。
- **基线 dtype 缺口**：`ApplyFtrlD` 仅部署 fp16/fp32 二进制，**bf16 无基线**；bf16 三例仅上报绝对 us/op 并标注「无基线」，不参与加速比统计与判据。
- **精确名 `ApplyFtrl` 不可直接单算子下发**：proto 仅声明 1 输出（var），与 3 输出 desc 不匹配，ACL 单算子下发精确名编译失败；只能经完整 GE 图（input-ref 写回 pass）下发并降级 `ApplyFtrlD`。故采用 `ApplyFtrlD` 部署二进制作为「内置 ApplyFtrl 经 GE 下发」的等价计时基线（已实测命中预编译二进制、满频运行）。
- **基线不并入构建**：基线仅用于计时对标，未并入 experimental 构建、未注册其 OpType；DUT 复用同名 OpType `ApplyFtrl`（SoC 扩展，与基线各自独立下发）。
- **后续优化空间**（非本次范畴）：中 shape（128K）头开销占比仍较高（~1.08×）、N=16384 区间用核数（32 vs 实测最优 16）尚有 ~1us 余量，可由 size-scaled block-dim 下限进一步收敛；减少 sign+gate 路径标量装载、合并 `Muls/Adds` 标量预算。

## 6. 产物（原始证据，保留于仓内）

| 产物 | 路径 |
|---|---|
| ATK accuracy 报告 xlsx | `experimental/optim/apply_ftrl/tests/st/atk/evidence/accuracy_report.xlsx` |
| ATK 运行日志（含绑定证据） | `experimental/optim/apply_ftrl/tests/st/atk/evidence/atk.log` |
| 性能 before/after + 加速比汇总 CSV | `experimental/optim/apply_ftrl/tests/reports/logs/perfopt-beforeafter-summary.csv` |
| 性能 before/after 原始 CSV | `experimental/optim/apply_ftrl/tests/reports/logs/perfopt-beforeafter-raw.csv` |
| 基线 `ApplyFtrlD` 重测 CSV | `experimental/optim/apply_ftrl/tests/reports/logs/perfopt-baseline-rerun.csv` |
| 性能机制（PipeUtilization）摘要 | `experimental/optim/apply_ftrl/tests/reports/logs/perfopt-perf-evidence.md` |
| 精度详述报告 | `experimental/optim/apply_ftrl/docs/atk-report.md` |
| 性能详述报告（3.2 基线 + 3.3 优化） | `experimental/optim/apply_ftrl/docs/performance-report.md` |
| 本报告 | `experimental/optim/apply_ftrl/docs/comparative-report.md` |
