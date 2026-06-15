# ApplyFtrl 迭代三 联调验证报告（汇合验证 — 全量 NPU ST 精度 + 全覆盖）

- **算子**: apply_ftrl (OpType: ApplyFtrl)
- **目标芯片**: ascend910b (DAV_2201)
- **迭代编号**: 3
- **运行环境**: NPU 实测（8× Ascend 910B3；本轮 device 0 HBM 被占满 65535/65536，改用空闲卡 `ASCEND_RT_VISIBLE_DEVICES=1` → 物理卡 1，逻辑 device 0，VECTOR_CORE_NUM=40）
- **验证日期**: 2026-06-15
- **CANN**: /usr/local/Ascend/ascend-toolkit（set_env.sh）

---

## 状态

**状态**: ✅通过

迭代三汇合验证在真实 NPU（910B3）上跑通**全量** ST：多 dtype（fp16/fp32/bf16）× **全 12 TilingKey 组合** × 边界 × **极端 NaN/Inf** × **确定性**，三输出 var/accum/linear 全比对，**通过率 = 100%（42/42）**。UT（CPU 孪生）op_host 44/44 + op_kernel 19/19 本轮复跑通过。迭代一/二 24 用例同口径 NPU 复跑零漂移，无回归。本轮未发现 kernel 缺陷，未修改主线 `op_kernel/apply_ftrl.h` / `op_host`（git 工作区确认源码改动=0），故无需重跑正式包构建。

---

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证 | ✅通过 | 通过率: 100%（op_host 44/44 + op_kernel 19/19，CPU 孪生 tikicpulib，本轮复跑 exit 0） |
| ST 验证 | ✅通过 | 通过率: 100%（42/42，真实 NPU 运行主线 kernel：24 回归 + 3 TilingKey 补全 + 9 极端 NaN/Inf + 6 确定性，三输出对 fp64 CPU golden 位置级比对） |
| 前序回归 | ✅通过 | 迭代一/二 24 用例（fp16/fp32/bf16 各 8）同口径 NPU 复跑全 PASS，实测精度逐项与迭代二吻合，无回归 |

---

## 关键指标

- **UT 总用例数**: 63，通过: 63，失败: 0
  - op_host（Tiling 30 + InferShape 14，gtest + CANN registry）: 44/44
  - op_kernel（CPU 孪生 `ICPU_RUN_KF` 直跑主线 kernel）: 19/19（含 T014-016 极端 NaN/Inf、T017 确定性、T018 原地写回、T019 多 tile 尾块）
- **ST 总用例数**: 42，通过: 42，失败: 0
  - 回归（多 dtype × TilingKey × 边界）: 24/24（fp16 8 + fp32 8 + bf16 8）
  - TilingKey 补全（padTail=0 & HAS_L1=0，补齐 NPU 12 组合）: 3/3（fp16/fp32/bf16 各 1）
  - 极端 NaN/Inf（位置级语义）: 9/9（3 pattern × 3 dtype）
  - 确定性（bit-wise reproducible）: 6/6（每 dtype 对齐多核 + 非对齐尾块满核 各 1，两次执行字节一致）
- **ST 通过率**: **100%**
- **TilingKey 覆盖**: 12/12 组合（3 dtype × PAD_TAIL{0,1} × HAS_L1{0,1}）全部在真实 NPU 实测

---

## ST 验证细节（真实 NPU）

**被测对象**：主线 `op_kernel/apply_ftrl.h` 的统一计算类 `NsApplyFtrl::ApplyFtrl<T, PAD_TAIL, HAS_L1>`（与正式算子构建编译的同一份 kernel 源码），T ∈ {`half`, `float`, `bfloat16_t`}，12 组合（3 dtype × PAD_TAIL{0,1} × HAS_L1{0,1}）各一具名 `__global__` 入口。经 NPU Kernel 直调（`<<<>>>`）在真实 910B3 上运行，三输出（`var`→var_out 端口、`accum`/`linear` 原地写回各自输入 GM，Ref Tensor）回读后比对。

**工程**：`tests/st/npu_kernel_direct/`（迭代一/二工程**复用并扩展**）。本轮新增：
- `scripts/gen_extreme.py` — 极端输入生成（nan_grad / accum_zero_pow / lr_zero），fp64 golden 含 NaN/Inf。
- `scripts/verify_extreme.py` — 位置级 NaN/Inf 语义比对 + 有限元素 MERE/MARE。
- `run_extreme.sh` — 9 极端用例 NPU 运行编排（复用 run.sh 已编译 binary）。
- `run_determinism.sh` — 同输入两次执行三输出 sha256 字节一致比对。
- `run_tilingkey_complete.sh` — 补全 run.sh 矩阵未覆盖的 padTail=0 & HAS_L1=0 组合（3 dtype），使 12 TilingKey 组合 100% 在 NPU 实测。

### 精度判定口径

- **正常元素（回归 + 极端中 golden 有限处）**：浮点计算类社区单标杆 MERE/MARE，PASS = MERE < Threshold 且 MARE < 10×Threshold；近零 golden（|g|<NEAR_ZERO）改用绝对容差 ATOL（分母趋零会虚高 MARE，非放宽真实误差）。来源 spec.yaml `numerical_tolerance`。

  | dtype | Threshold | MARE 限值 | NEAR_ZERO | ATOL |
  |-------|-----------|-----------|-----------|------|
  | fp16 | 2⁻¹⁰ ≈ 9.766e-4 | 9.766e-3 | 2e-3 | 2e-3 |
  | bf16 | 2⁻⁷ ≈ 7.813e-3 | 7.813e-2 | 2e-2 | 2e-2 |
  | fp32 | 2⁻¹³ ≈ 1.221e-4 | 1.221e-3 | 1e-3 | 1.221e-4 |

- **极端元素（NaN/Inf 位置语义，对标 spec.yaml `extreme_inputs` machine_check）**：
  - `nan_grad`（mode=nan_propagate）：要求 NPU 与 golden 的非有限位置**完全一致**（isnan==isnan 且 isinf==isinf 且 Inf 同号），三输出均须满足 → 验证 NaN 逐元素精确传播、不污染相邻元素、且 var 门控对 NaN 回落 0 与 golden 一致。
  - `accum_zero_pow` / `lr_zero`（mode=produces_nonfinite）：要求 golden 非有限处 NPU **必非有限**（produces_nan），且整张量至少存在一个非有限元素；有限元素须通过 MERE/MARE。

### 回归用例矩阵（24 例，每 dtype 8）

| 用例族 | N | PAD_TAIL | HAS_L1 | l1 | 覆盖路径 |
|------|---|----------|--------|----|---------|
| ?01 | 256 | 0 | 1 | 0.01 | 256B 对齐主路径 |
| ?02 | 1024 | 0 | 1 | 0.01 | 对齐多核 |
| ?03 | 4097 | 1 | 1 | 0.01 | 非对齐尾块（两级尾块对齐，usedCores=40） |
| ?04 | 12716 | 1 | 1 | 0.005 | 非对齐尾块 + 满核（usedCores=40） |
| ?05 | 1024 | 0 | 1 | 0.0 | l1==0 运行期快路 |
| ?06 | 4097 | 1 | 0 | 0.0 | HAS_L1=0 编译期快路 + 尾块 |
| ?07 | 257 | 1 | 1 | 0.01 | 小规模非对齐尾块 |
| ?08 | 0 | 0 | 1 | 0.01 | 空 Tensor 短路 |

（`?` = F(fp16) / S(fp32) / B(bf16)；24/24 全 PASS，三输出 var/accum/linear nz_fail=0，精度裕量与迭代二逐项吻合，详见日志 `iter3-st-npu-regression-24.log`。）

### TilingKey 补全用例（3 例，使 NPU 覆盖全 12 组合）

上表 24 用例覆盖 12 TilingKey 组合（dtype × PAD_TAIL × HAS_L1）中的 9 个；余下 `padTail=0 & HAS_L1=0`（对齐主路径 + 编译期快路）此前仅 op_kernel UT（T007/T011，CPU 孪生）覆盖，本轮补到真实 NPU：

| 用例 | dtype | N | PAD_TAIL | HAS_L1 | l1 | var/accum/linear | 结果 |
|------|-------|---|----------|--------|----|------------------|------|
| TK_fp32_pad0_l0 | fp32 | 1024 | 0 | 0 | 0.0 | MERE 6.59e-7 / 2.62e-9 / 8.17e-7 | PASS |
| TK_fp16_pad0_l0 | fp16 | 1024 | 0 | 0 | 0.0 | MERE 1.73e-4 / 1.64e-4 / 1.73e-4 | PASS |
| TK_bf16_pad0_l0 | bf16 | 1024 | 0 | 0 | 0.0 | MERE 1.17e-3 / 1.31e-3 / 1.39e-3 | PASS |

（HAS_L1=0 静态丢弃门控，l1=0.0 使 golden 门控在 l1=0 时与无门控 `var=-linear_t/quadratic` 等价；3/3 nz_fail=0，详见 `iter3-st-npu-tilingkey-complete-3.log`。至此 12/12 TilingKey 组合全部在真实 NPU 实测通过。）

### 极端 NaN/Inf 用例矩阵（9 例，实测位置语义全部 exact_class=True）

| 用例 | dtype | N | pattern | 预期（与 NPU 实测一致） | 结果 |
|------|-------|---|---------|------------------------|------|
| EX01 | fp32 | 300(尾块) | nan_grad | accum/linear NaN@{3,299}，var 全有限（NaN 经门控回落 0），其余元素精确吻合 | PASS |
| EX02 | fp32 | 256 | accum_zero_pow | linear 整张量 NaN（Inf−Inf），accum=0 有限，var=0 有限 | PASS |
| EX03 | fp32 | 256 | lr_zero | var 整张量 NaN（Inf/Inf），linear 整张量 +Inf，accum 有限（与 lr 无关） | PASS |
| EX04 | fp16 | 300(尾块) | nan_grad | 同 EX01（fp16 入口 Cast 路径） | PASS |
| EX05 | fp16 | 256 | accum_zero_pow | 同 EX02 | PASS |
| EX06 | fp16 | 256 | lr_zero | 同 EX03 | PASS |
| EX07 | bf16 | 300(尾块) | nan_grad | 同 EX01（bf16 入口 Cast + 标量借道） | PASS |
| EX08 | bf16 | 256 | accum_zero_pow | 同 EX02 | PASS |
| EX09 | bf16 | 256 | lr_zero | 同 EX03 | PASS |

**关键结论**：9/9 用例三输出的非有限位置/种类/Inf 符号与 fp64 golden **逐元素完全一致**（`exact_class=True`），有限元素 MERE/MARE 全部达标（nz_fail=0）。即 NPU fp32 内核的 IEEE NaN/Inf 语义与 numpy fp64 oracle 完全对齐：
- NaN 逐元素精确传播至 accum/linear，**不污染相邻元素**（per-element 独立），且 var 的 `|linear_t|>l1` 门控对 NaN/Inf 比较返回 false → 回落 0/产生 NaN，与 golden `np.where` 完全一致；
- `accum_new = accum + grad²` 与 lr 无关 → lr_zero 下 accum 仍有限正确；
- 与 spec.yaml `extreme_inputs`（「与 TF 原生一致，调用方规避」）语义一致。

### 确定性用例矩阵（6 例，两次 NPU 执行三输出 sha256 字节一致）

| 用例 | dtype | N | 路径 | 两次 sha256 | 结果 |
|------|-------|---|------|-------------|------|
| DT01 | fp32 | 1024 | 对齐多核 | 完全一致 | PASS |
| DT02 | fp32 | 12716 | 非对齐尾块满核（usedCores=40） | 完全一致 | PASS |
| DT03 | fp16 | 1024 | 对齐多核 | 完全一致 | PASS |
| DT04 | fp16 | 12716 | 非对齐尾块满核 | 完全一致 | PASS |
| DT05 | bf16 | 1024 | 对齐多核 | 完全一致 | PASS |
| DT06 | bf16 | 12716 | 非对齐尾块满核 | 完全一致 | PASS |

对标 spec.yaml `determinism: bitwise_reproducible=true`：6/6 用例同输入连续两次真实 NPU 执行，三输出 var/accum/linear sha256 字节级完全一致（多核切分顺序无关性确认），详见日志 `iter3-st-npu-determinism-6.log`。

---

## 迭代三全覆盖目标核对

| 全覆盖项 | 覆盖来源 | 状态 |
|---------|---------|------|
| 全 dtype（fp16/fp32/bf16） | 回归 24 + TilingKey 补全 3 + 极端 9 + 确定性 6 均覆盖三 dtype | ✅ NPU |
| 全 12 TilingKey 组合（dtype × PAD_TAIL × HAS_L1） | 回归 24 覆盖 9 组合 + TilingKey 补全 3（padTail=0 & HAS_L1=0）→ 12/12 NPU 实测 | ✅ NPU |
| PAD_TAIL{0,1} | 回归 ?01/?02/?05（pad0）+ ?03/?04/?06/?07（pad1）；极端 nan_grad pad1、其余 pad0；确定性 pad0+pad1 | ✅ NPU |
| HAS_L1 快路（编译期 + 运行期 l1==0） | 回归 ?05（运行期 l1==0）+ ?06（HAS_L1=0 编译期 pad1）+ TilingKey 补全（HAS_L1=0 编译期 pad0） | ✅ NPU |
| 空 Tensor | 回归 ?08（fp16/fp32/bf16 各一，0 字节文件直通 PASS） | ✅ NPU |
| scalar 0-D / [1] | **拆分覆盖**：kernel-direct 层 8 标量均读为 1 元素 GM（`SetGlobalBuffer(...,1)`/`GetValue(0)`），0-D 与 [1] 字节同构 → 全 39 ST 用例已在 NPU 实测 1 元素标量读路径；0-D vs [1] **shape 形态接受**由 op_host UT 覆盖（infershape S004=0-D、S005=[1]；tiling scalarShape{1}） | ✅ NPU(读路径) + UT(形态) |
| 极端 grad-NaN | 极端 EX01/EX04/EX07（nan_grad，位置级精确传播比对） | ✅ NPU |
| 极端 accum_new=0 & lr_power>0 | 极端 EX02/EX05/EX08（accum_zero_pow，Inf−Inf=NaN 整张量比对） | ✅ NPU |
| 极端 lr=0（Inf/NaN 位置比对） | 极端 EX03/EX06/EX09（lr_zero，Inf/Inf=NaN + Inf 位置/符号比对） | ✅ NPU |
| 确定性重复执行字节一致 | 确定性 DT01-DT06（两次执行三输出 sha256 一致） | ✅ NPU |

> scalar 0-D/[1] 说明：NPU Kernel 直调无 aclnn/infershape 设备段，标量 shape 是 host 构造概念；kernel 一律按 1 元素 GM 读取（0-D 与 [1] 字节同构），故二者在内核数值层等价，已被全部 ST 用例实测。形态接受差异（0-D 合法、[1] 合法、非标量兜底）属 host/infershape 职责，由 op_host UT（S004/S005/S013）覆盖。

---

## 前序回归（迭代一/二）

迭代一（fp16 8 例）与迭代二（fp16/fp32/bf16 各 8 = 24 例）的 ST 用例，本轮以**同 shape / 同 PAD_TAIL / 同 HAS_L1 / 同 l1 / 同口径**（MERE/MARE + 近零绝对容差）在真实 NPU 复跑（`iter3-st-npu-regression-24.log`），24/24 全 PASS，实测精度逐项与迭代二报告吻合（如 fp16 F01 var 1.804e-4/4.544e-4 一致），整合到迭代三主线后行为零漂移，**无回归**。主线 `op_kernel/apply_ftrl.h` / `op_host` 自迭代二起源码改动=0（A1-Main 全功能核对结论），UT op_host 由 28→44、op_kernel 由 6→19（A2 全覆盖扩充）后复跑全通过。

---

## NPU 执行证据（可追溯）

| 证据 | 路径 |
|------|------|
| ST NPU 回归运行日志（24 用例 NPU 运行 + 三输出精度比对，异常行计数=0） | `experimental/optim/apply_ftrl/tests/reports/logs/iter3-st-npu-regression-24.log` |
| ST NPU TilingKey 补全日志（3 用例 padTail=0 & HAS_L1=0 NPU 运行，补齐 12 组合） | `experimental/optim/apply_ftrl/tests/reports/logs/iter3-st-npu-tilingkey-complete-3.log` |
| ST NPU 极端 NaN/Inf 运行日志（9 用例位置级语义比对全文，exact_class=True） | `experimental/optim/apply_ftrl/tests/reports/logs/iter3-st-npu-extreme-9.log` |
| ST NPU 确定性运行日志（6 用例两次执行 sha256 字节一致全文） | `experimental/optim/apply_ftrl/tests/reports/logs/iter3-st-npu-determinism-6.log` |
| UT CPU 孪生运行日志（op_host 44 + op_kernel 19，本轮复跑全文） | `experimental/optim/apply_ftrl/tests/reports/logs/iter3-integration-ut-cpu-twin.log` |
| ST 工程（编译并真实运行主线 kernel，多 dtype + 极端 + 确定性） | `experimental/optim/apply_ftrl/tests/st/npu_kernel_direct/` |
| 复跑命令（环境 + 空闲卡） | `cd experimental/optim/apply_ftrl/tests/st/npu_kernel_direct && source $ASCEND_HOME_PATH/set_env.sh && export ASCEND_RT_VISIBLE_DEVICES=1` |
| 复跑命令（回归 24，含编译） | `bash run.sh`（单 dtype: `bash run.sh --dtype fp32`） |
| 复跑命令（极端 9，复用 binary） | `bash run_extreme.sh` |
| 复跑命令（确定性 6，复用 binary） | `bash run_determinism.sh` |
| 复跑命令（TilingKey 补全 3，复用 binary） | `bash run_tilingkey_complete.sh` |
| 复跑命令（UT） | `cd experimental/optim/apply_ftrl && bash tests/ut/run.sh` |

NPU 设备实测证据（摘自日志）：`coreNum=40`（910B3 真实向量核数）；满核用例（N=12716/4097）`usedCores=40` 多核真实并行；`aclrtSetDevice(0)` 成功（`ASCEND_RT_VISIBLE_DEVICES=1` → 物理卡 1，因 device 0 HBM 满载 507033）；`aclrtSynchronizeStream` 返回 ACL_SUCCESS；输出经 `aclrtMemcpy(DEVICE_TO_HOST)` 回读后比对。三套日志 `507035 / aclrt.*failed / Segmentation / abort / RESULT: FAIL` 计数均=0。非 Mock、非 CPU 孪生。

---

## 结论

迭代三汇合验证通过：
1. **ST 全量 NPU 实测 42/42（100%）**：多 dtype（fp16/fp32/bf16）× **全 12 TilingKey 组合** × 边界 × 极端 NaN/Inf × 确定性，三输出 var/accum/linear 全比对达标。
2. **极端 NaN/Inf**：9/9 用例非有限位置/种类/Inf 符号与 fp64 golden 逐元素完全一致（exact_class=True），有限元素 MERE/MARE 达标 → 内核 IEEE 奇点语义与 spec `extreme_inputs` 完全对齐，NaN 不污染相邻元素。
3. **确定性**：6/6 用例两次 NPU 执行三输出 sha256 字节级一致 → 满足 spec `bitwise_reproducible`。
4. **UT** op_host 44/44 + op_kernel 19/19 本轮复跑通过率 100%。
5. **无回归**：迭代一/二 24 用例同口径 NPU 复跑零漂移；主线源码改动=0，无需重跑正式包构建。
6. 全覆盖目标（全 dtype / PAD_TAIL / HAS_L1 快路 / 空 Tensor / scalar 0-D・[1] / 三类极端 / 确定性）逐项核对完成，保留可追溯 NPU 执行日志。
