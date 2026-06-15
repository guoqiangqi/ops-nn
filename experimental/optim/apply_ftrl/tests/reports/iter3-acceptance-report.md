# ApplyFtrl 迭代三 测试工程师验收报告（测试执行 / CP3）

- **算子**: apply_ftrl（OpType: ApplyFtrl）
- **目标芯片**: ascend910b（DAV_2201）
- **迭代编号**: 3
- **运行环境**: NPU 实测（8× Ascend 910B3；本轮 `ASCEND_RT_VISIBLE_DEVICES=0` → 物理卡 0（bus C1，3.7GB/65GB 空闲），coreNum=40），CANN `/usr/local/Ascend/cann-9.0.0`（`set_env.sh`）
- **验收日期**: 2026-06-15
- **真值源**: `docs/spec.yaml`（L0 数学契约）；精度 tolerance fp16 2⁻¹⁰ / bf16 2⁻⁷ / fp32 2⁻¹³（MERE/MARE 社区单标杆，近零走绝对容差，来源 spec.yaml `numerical_tolerance`）
- **本轮动作**: **实际复跑**全量 C++ Mock ST（L0+L1+L2+确定性，clean build）+ NPU 直调全量 ST（真实 910B3：回归 24 + TilingKey 补全 3 + 极端 NaN/Inf 9 + 确定性 6 = 42）+ 复核 UT（CPU 孪生 63）。非仅复读历史报告；未改任何被测源码（`op_host/apply_ftrl_*` / `op_kernel/apply_ftrl.*` git 改动=0），未 git commit。

---

## 状态

**状态**: ✅通过

迭代三测试执行验收通过。两条 ST 轨道本轮全部实测复跑通过：C++ 原生 ST（Mock，CPU golden 全量）**528/528 PASS**（NUMERIC L0+L1 517 + L2 异常 8 + 确定性 3，含 CPU golden / 比对器 / L2 校验契约三组辨别力自测全过）；NPU 直调全量 ST（真实 910B3，整合后主线 kernel 三输出比对）**42/42 PASS**（回归 24 + TilingKey 补全 3 + 极端 NaN/Inf 9 + 确定性 6）。累计 ST 通过率 = **100%（570/570）**。三输出 var/accum/linear 均参与比对且达标；全 dtype（fp16/fp32/bf16）× 全 12 TilingKey 分支（dtype × PAD_TAIL × HAS_L1，12/12 真实 NPU 实测）× 边界 × 极端 × 确定性全覆盖。前序回归（迭代一/二 24 用例）同口径 NPU 复跑零漂移，无回归。UT（CPU 孪生）op_host 44/44 + op_kernel 19/19 本轮复跑通过率 100%。

---

## 验收摘要

| 验收项 | 结论 | 详情 |
|--------|------|------|
| **用例覆盖** | ✅ 完整 | 全 dtype（fp16/fp32/bf16）× 全 12 TilingKey 组合（PAD_TAIL{0,1} × HAS_L1{0,1}）× 边界（空 Tensor / 标量 0-D・[1] / shape-mismatch / dtype-not-supported）× 极端（grad-NaN / accum_zero_pow / lr_zero）× 确定性，与 TEST.md §4–§12 及 spec.yaml 各 spec-owned 字段逐项对应。C++ Mock 黑盒 CSV 驱动 L0 11 + L1 506 + L2 8 + DET 3 = **528 条**；NPU 直调 **42 条**覆盖 kernel 全分支 + 极端语义 + bit 一致性。 |
| **ST 通过率** | ✅ 100% | 累计 **570/570**：C++ Mock 528/528 + NPU 直调 42/42。无失败用例。另含自测闸门：CPU golden 手算真值 G1/G2/G3 全 PASS、比对器辨别力 T1–T5 全 OK（T3/T4/T5-signflip 故意越界数据被正确判 FAIL）、L2 入参校验契约辨别力自测全 PASS → 保证「PASS 非因比对器/校验器失能」。 |
| **回归测试** | ✅ 通过（无回归） | 迭代一/二 24 用例（fp16/fp32/bf16 各 8）以同 shape/同 PAD_TAIL/同 HAS_L1/同 l1/同口径在真实 NPU 复跑，24/24 全 PASS，worst-case 精度逐项与迭代二报告吻合（fp16 1.876e-4/4.859e-4、fp32 1.348e-6/2.044e-4、bf16 1.406e-3/3.885e-3，零漂移）。主线源码改动=0（git 工作区确认），无需重跑正式包构建。 |
| **黑盒 CSV 覆盖** | ✅ L0+L1+L2 全执行 | 设计 L0/L1/L2 = 11/506/6（`tests/st/testcases/`）。本轮 C++ Mock **全量执行 L0+L1+L2+确定性**：黑盒清单 `case_run_manifest_mock.csv` 528 行全 PASS（L0 11 + L1 506 + L2 8 + DET 3，0 FAIL）。L2 执行 8 条 = CSV 6 条 + 2 条手写断言（null_input 161001 / use_locking=true 161002，按 TEST.md §12 不便数据驱动者于校验层直断）。 |

---

## 关键指标

| 指标 | C++ 原生 ST（Mock，全量） | NPU 直调 ST（Real 910B3，全量） | 累计 ST |
|------|---------------------------|----------------------------------|---------|
| 总用例数 | 528（L0 11 + L1 506 + L2 8 + DET 3） | 42（回归 24 + TilingKey 3 + 极端 9 + 确定性 6） | **570** |
| 通过数 | 528 | 42 | **570** |
| 失败数 | 0 | 0 | **0** |
| 通过率 | 100% | 100% | **100%** |

> 支撑证据（本轮复跑）：UT（CPU 孪生 tikicpulib）op_host 44/44 + op_kernel 19/19 = **63/63**，日志 `tests/reports/logs/iter3-acceptance-ut-cpu-twin.log`。含 UT 后总执行 633/633。

---

## C++ Mock ST 执行细节（全量 L0+L1+L2+确定性，CPU golden）

命令：`cd experimental/optim/apply_ftrl/tests/st && bash run.sh --mock`（clean build）。CSV 驱动，黑盒清单唯一真值 `tests/st/testcases/aclnnApplyFtrl_l{0,1,2}_test_cases.csv`。

| 分组 | 结果 | 说明 |
|------|------|------|
| NUMERIC L0 | 11/11 PASS | 单因子 100% 覆盖（dtype × rank × 标量形态 × value_range）+ 空 tensor |
| NUMERIC L1 | 506/506 PASS | pairwise 组合 + 典型边界 + 空 tensor（3）+ 极端 NaN/Inf（3，走 NaN/Inf 感知比较） |
| NUMERIC 合计 | **517/517 PASS** | 三输出 var/accum/linear 分别比对（fp64 golden 完美预言机 MERE=MARE=0），并校验不变量 accum_out ≥ 0（全 OK） |
| L2 异常 | 8/8 PASS | host 校验层正确拒绝且错误类别一致：① float64 dtype-not-supported ② int64/fp16 dtype 组合异常 ③ rank=9 维度超限 ④ shape-mismatch ⑤ lr 非标量 ⑥ fp32/fp16 受支持但不一致 ⑦ null_input(161001) ⑧ use_locking=true(161002) |
| 确定性 | 3/3 PASS | 同输入重复执行 3 次三输出字节级一致（fp32/fp16/bf16） |
| **自测闸门** | 全 PASS | CPU golden G1（\|linear\|>l1）/G2（\|linear\|≤l1→0）/G3（l2 in quad）手算真值全对；比对器 T1（exact）/T2（in-tol）PASS + T3（MERE 越界）/T4（MARE 越界）/T5（Inf 符号翻转）正确判 FAIL；L2 校验契约辨别力自测全 PASS |

> 黑盒执行清单：`tests/st/case_run_manifest_mock.csv`（528 行，PASS 528 / FAIL 0）。执行日志：`tests/reports/logs/iter3-acceptance-st-cpp-mock.log`。

---

## NPU 直调 ST 执行细节（真实 910B3，全量）

**被测对象**：主线 `op_kernel/apply_ftrl.h` 统一计算类 `NsApplyFtrl::ApplyFtrl<T, PAD_TAIL, HAS_L1>`（与正式算子构建编译同一份 kernel），T ∈ {`half`, `float`, `bfloat16_t`}，12 组合各一具名 `__global__` 入口。经 NPU Kernel 直调（`<<<>>>`）在真实 910B3 运行，三输出（var→var_out 端口、accum/linear 原地写回 GM）D2H 回读后比对。工程：`tests/st/npu_kernel_direct/`。本轮 4 套脚本全跑：

| 子套件 | 命令 | 用例数 | 结果 | 日志 |
|--------|------|-------|------|------|
| 回归（多 dtype × TilingKey × 边界） | `bash run.sh` | 24 | **24/24 PASS** | `iter3-acceptance-st-npu-regression-24.log` |
| TilingKey 补全（padTail=0 & HAS_L1=0） | `bash run_tilingkey_complete.sh` | 3 | **3/3 PASS** | `iter3-acceptance-st-npu-tilingkey-complete-3.log` |
| 极端 NaN/Inf（位置级语义） | `bash run_extreme.sh` | 9 | **9/9 PASS** | `iter3-acceptance-st-npu-extreme-9.log` |
| 确定性（bit-wise reproducible） | `bash run_determinism.sh` | 6 | **6/6 PASS** | `iter3-acceptance-st-npu-determinism-6.log` |
| **NPU 合计** | — | **42** | **42/42 PASS (100%)** | — |

### NPU 直调实测精度（每 dtype worst-case；全用例 nz_fail=0；近零 \|golden\|<NEAR_ZERO 走绝对容差）

| dtype | Threshold | worst MERE（限值） | worst MARE（限 10×） | 裕量 | 判定 |
|-------|-----------|---------------------|------------------------|------|------|
| fp16 | 9.766e-4 | 1.876e-4（< 9.766e-4） | 4.859e-4（< 9.766e-3） | MERE ~5.2× / MARE ~20× | PASS |
| fp32 | 1.221e-4 | 1.348e-6（< 1.221e-4） | 2.044e-4（< 1.221e-3） | MERE ~90× / MARE ~6× | PASS |
| bf16 | 7.813e-3 | 1.406e-3（< 7.813e-3） | 3.885e-3（< 7.813e-2） | MERE ~5.5× / MARE ~20× | PASS |

三 dtype worst-case 三输出 MERE/MARE 均远低于各自 spec 阈值，全用例 nz_fail=0；与迭代二实测逐项吻合（零漂移）。

### TilingKey 分支覆盖（全 dtype × PAD_TAIL × HAS_L1 = 12/12 真实 NPU 实测）

| dtype | (0,1) 对齐+HasL1 | (1,1) 尾块+HasL1 | (1,0) 尾块+编译快路 | (0,0) 对齐+编译快路 |
|-------|------------------|------------------|----------------------|----------------------|
| fp16 | ✅ NPU F01/F02/F05 | ✅ NPU F03/F04/F07 | ✅ NPU F06 | ✅ NPU TK_fp16_pad0_l0 |
| fp32 | ✅ NPU S01/S02/S05 | ✅ NPU S03/S04/S07 | ✅ NPU S06 | ✅ NPU TK_fp32_pad0_l0 |
| bf16 | ✅ NPU B01/B02/B05 | ✅ NPU B03/B04/B07 | ✅ NPU B06 | ✅ NPU TK_bf16_pad0_l0 |

> 迭代三相对迭代二的关键补强：(PAD_TAIL=0, HAS_L1=0) 最简组合此前仅 op_kernel UT（CPU 孪生）覆盖，本轮经 `run_tilingkey_complete.sh` 补到真实 NPU（3 dtype 各 1，nz_fail=0），**12/12 TilingKey 组合 100% 在真实 910B3 实测**。满核证据：F04/S04/B04/S06/S04（N=12716/4097）真实 `usedCores=40`（910B3 全核并行）。

### 极端 NaN/Inf（9 例，位置级语义 27/27 exact_class=True）

| pattern | dtype 覆盖 | 预期语义（与 NPU 实测一致） | 结果 |
|---------|-----------|------------------------------|------|
| nan_grad（EX01/04/07） | fp32/fp16/bf16 | accum/linear NaN 逐元素精确传播、不污染相邻元素；var 门控对 NaN 回落 0 与 golden 一致 | 3/3 PASS |
| accum_zero_pow（EX02/05/08） | fp32/fp16/bf16 | 0 的负幂 ⇒ Inf，Inf−Inf ⇒ linear 整张量 NaN；accum=0 有限 | 3/3 PASS |
| lr_zero（EX03/06/09） | fp32/fp16/bf16 | Inf/Inf ⇒ var 整张量 NaN；linear +Inf；accum 与 lr 无关仍有限 | 3/3 PASS |

> 9 用例三输出非有限位置/种类/Inf 符号与 fp64 golden 逐元素完全一致（`exact_class=True` × 27 = 9 案 × 3 输出，无一 False），有限元素 MERE/MARE 全达标 → 内核 IEEE NaN/Inf 语义与 spec `extreme_inputs` 完全对齐。

### 确定性（6 例，两次 NPU 执行三输出 sha256 字节一致）

每 dtype 对齐多核（N=1024）+ 非对齐尾块满核（N=12716）各 1；DT01-DT06 同输入连续两次真实 NPU 执行，三输出 var/accum/linear sha256 字节级完全一致 → 满足 spec `determinism.bitwise_reproducible=true`。

---

## spec.yaml 验收映射（每 spec-owned 字段 → 执行落地）

| spec.yaml 字段 | 执行落地 | 状态 |
|----------------|---------|------|
| `dtype_policy.supported_combinations`（全 bf16/fp16/fp32） | Mock L0/L1 全 dtype + NPU 回归/补全/极端/确定性全 dtype | ✅ |
| `outputs[].shape_rule` + `shape_constraints`（四张量同 shape；标量 0-D/[1]） | Mock rank 1–8 + 标量双形态；NPU 多 N + 标量 1 元素读路径；UT infershape S004/S005 形态接受 | ✅ |
| `broadcast.kind: numpy`（仅 scalar 广播） | 标量 lr/l1/l2/lr_power 广播到张量 shape，张量间不广播 | ✅ |
| `boundary_conditions[]`（5 项） | 空 Tensor（NPU ?08 + Mock empty）/ 0-D / [1] / shape-mismatch（L2 04）/ dtype-not-supported（L2 01/02） | ✅ |
| `extreme_inputs[]`（3 项） | NPU EX01-09（位置级）+ Mock L1 504/505/506（NaN/Inf 感知比较） | ✅ |
| `math_semantics.formula` + `reference_oracle`（absent=true） | CPU golden 按 spec formula 在 fp64/fp32 实现（架构师裁定 absent），三输出对拍 | ✅ |
| `numerical_tolerance.per_dtype` | fp16/bf16/fp32 阈值逐 dtype 取值，MERE/MARE 社区标准，近零绝对容差 | ✅ |
| `determinism`（bitwise_reproducible） | NPU DT01-06 两次执行 sha256 一致 + Mock DET 3 次字节一致 | ✅ |
| `math_semantics.invariants`（accum_out_nonneg） | Mock 正常用例校验 accum 输出 ≥ 0（全 OK） | ✅ |

---

## 迭代三全覆盖目标核对

| 全覆盖项 | 覆盖来源 | 状态 |
|---------|---------|------|
| 全 dtype（fp16/fp32/bf16） | Mock 全量 + NPU 回归 24 / 补全 3 / 极端 9 / 确定性 6 均覆盖三 dtype | ✅ |
| 全 12 TilingKey 组合 | NPU 回归 24（9 组合）+ 补全 3（padTail=0 & HAS_L1=0）→ 12/12 真实 NPU 实测 | ✅ NPU |
| PAD_TAIL{0,1} | NPU ?01/?02/?05（pad0）+ ?03/?04/?06/?07（pad1）；极端 nan_grad pad1；确定性 pad0+pad1 | ✅ NPU |
| HAS_L1 快路（编译期 + 运行期 l1==0） | NPU ?05（运行期 l1==0）+ ?06（HAS_L1=0 编译期 pad1）+ TilingKey 补全（HAS_L1=0 编译期 pad0） | ✅ NPU |
| 空 Tensor | NPU ?08（3 dtype）+ Mock empty 派生 | ✅ |
| scalar 0-D / [1] | NPU 全 ST 1 元素标量读路径 + Mock 双形态 + UT infershape S004/S005 形态接受 | ✅ |
| 极端 grad-NaN / accum_new=0 / lr=0 | NPU EX01-09（位置级 exact_class=True）+ Mock L1 504/505/506 | ✅ NPU |
| 确定性重复执行字节一致 | NPU DT01-06（sha256 一致）+ Mock DET 3 | ✅ NPU |
| 三输出 var/accum/linear 全比对 | Mock 三输出分别比对 + NPU 三输出 D2H 回读比对（spec aliasing inplace_with） | ✅ |

---

## 执行证据（可追溯）

| 证据 | 路径 | 本轮 |
|------|------|------|
| C++ Mock ST 全量复跑日志（自测闸门 + L0 11 + L1 506 + L2 8 + DET 3 = 528/528） | `tests/reports/logs/iter3-acceptance-st-cpp-mock.log` | 本轮新增 |
| C++ Mock 黑盒执行清单（528 行，PASS 528 / FAIL 0） | `tests/st/case_run_manifest_mock.csv` | 本轮重生成 |
| NPU 回归 ST 复跑日志（24 用例真实 NPU + 三输出比对，coreNum=40，错误标记=0） | `tests/reports/logs/iter3-acceptance-st-npu-regression-24.log` | 本轮新增 |
| NPU TilingKey 补全日志（3 用例 padTail=0 & HAS_L1=0，补齐 12/12） | `tests/reports/logs/iter3-acceptance-st-npu-tilingkey-complete-3.log` | 本轮新增 |
| NPU 极端 NaN/Inf 日志（9 用例位置级语义，27/27 exact_class=True） | `tests/reports/logs/iter3-acceptance-st-npu-extreme-9.log` | 本轮新增 |
| NPU 确定性日志（6 用例两次执行 sha256 字节一致） | `tests/reports/logs/iter3-acceptance-st-npu-determinism-6.log` | 本轮新增 |
| UT CPU 孪生复跑日志（op_host 44 + op_kernel 19 = 63/63） | `tests/reports/logs/iter3-acceptance-ut-cpu-twin.log` | 本轮新增 |
| 汇合验证报告（迭代三 ST NPU 42/42 / UT 63/63） | `tests/reports/iter3-integration-report.md` | 沿用（输入） |
| L0/L1/L2 黑盒用例 / L0 覆盖报告 | `tests/st/testcases/aclnnApplyFtrl_l{0,1,2}_test_cases.csv` / `..._l0_coverage_report.yaml` | 沿用 |
| 复跑命令（C++ Mock 全量） | `cd experimental/optim/apply_ftrl/tests/st && bash run.sh --mock` | — |
| 复跑命令（NPU 全量） | `cd experimental/optim/apply_ftrl/tests/st/npu_kernel_direct && source $ASCEND_HOME_PATH/set_env.sh && bash run.sh && bash run_tilingkey_complete.sh && bash run_extreme.sh && bash run_determinism.sh` | — |
| 复跑命令（UT） | `cd experimental/optim/apply_ftrl && bash tests/ut/run.sh` | — |

NPU 实测证据（摘自本轮日志）：42 用例 + 12 模板实例编译均打印 `coreNum=40`（910B3 真实向量核数），满核用例（N=12716/4097）`usedCores=40` 真实多核并行；`ASCEND_RT_VISIBLE_DEVICES=0` → 物理卡 0（device 0 本轮空闲 3.7GB/65GB）；输出经 `aclrtMemcpy(DEVICE_TO_HOST)` 回读后比对；四套 NPU 日志 `507035 / Segmentation / abort / aclrt.*failed / RESULT: FAIL / >>> *FAIL` 计数均=0。非 Mock、非 CPU 孪生。极端/确定性/补全三套复用 `run.sh` 已编译 binary，单 case 调试输出已落各自独立日志，未覆盖回归主证据。

---

## 观察与说明（不影响验收结论）

1. **L2 执行 8 条 vs CSV 6 条**：CSV 黑盒 6 条（dtype/shape/标量/维度异常）+ 2 条手写断言（null_input 161001、use_locking=true 161002），后者按 TEST.md §12「不便数据驱动 CSV 表达」于 aclnn 入参校验层 C++ 直断，本轮全 PASS。
2. **本轮未发现新缺陷**：未修改被测主线源码（`op_kernel/apply_ftrl.h` / `op_host`，git 工作区确认改动=0），与汇合验证报告结论一致；无需重跑正式包构建。本轮仅重生成测试侧产物（`case_run_manifest_mock.csv` / `dev_run_mock.log`）与新增 `iter3-acceptance-*` 日志。
3. **scalar 0-D vs [1] 形态接受**：NPU Kernel 直调层标量按 1 元素 GM 读取（0-D 与 [1] 字节同构），数值层等价已被全 ST 实测；形态接受差异属 host/infershape 职责，由 op_host UT（infershape S004/S005）覆盖，本轮 UT 复跑通过。

---

## 结论

迭代三测试执行验收 **✅通过**：
1. 累计 ST 通过率 = **100%（570/570）**：C++ Mock 全量 528/528（L0 11 + L1 506 + L2 8 + DET 3）+ NPU 直调 42/42（回归 24 + TilingKey 补全 3 + 极端 9 + 确定性 6）+ 自测闸门全过。含 UT 后总执行 633/633。
2. 全 dtype（fp16/fp32/bf16）× **全 12 TilingKey 组合（12/12 真实 NPU 实测）** × 边界（空 Tensor / 标量双形态 / shape-mismatch / dtype 异常）× 极端（grad-NaN / accum_zero_pow / lr_zero）× 确定性全覆盖。
3. 三输出 var/accum/linear 均参与精度比对且全部达标（worst-case MERE/MARE 远低于各 spec 阈值，全用例 nz_fail=0）；极端 27/27 exact_class=True；确定性 6/6 bit 一致。
4. 前序回归（迭代一/二 24 用例）同口径 NPU 复跑零漂移，无回归；主线源码改动=0。
5. 全部执行证据已落盘 `tests/reports/logs/`（含 7 份本轮新增日志），可复跑可追溯；未 git commit。
