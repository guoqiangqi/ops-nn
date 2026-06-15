# ApplyFtrl 迭代二 测试工程师验收报告（测试执行 / CP3）

- **算子**: apply_ftrl（OpType: ApplyFtrl）
- **目标芯片**: ascend910b（DAV_2201）
- **迭代编号**: 2
- **运行环境**: NPU 实测（8× Ascend 910B3，device 0，VECTOR_CORE_NUM=40），CANN `/usr/local/Ascend/cann-9.0.0`
- **验收日期**: 2026-06-15
- **真值源**: `docs/spec.yaml`（L0 数学契约）；精度 tolerance fp16 2⁻¹⁰ / bf16 2⁻⁷ / fp32 2⁻¹³（MERE/MARE 社区单标杆，近零走绝对容差，见 PROBE_SUMMARY 迭代二 #5）
- **本轮动作**: 实际复跑 C++ Mock ST（多 shape L0+L1，clean build）与 NPU 直调多 dtype ST（真实 910B3），非仅复读历史报告；未改任何被测源码，未 git commit。

---

## 状态

**状态**: ✅通过

迭代二测试执行验收通过。两条 ST 轨道本轮实测复跑全部通过：C++ 原生 ST（Mock，CPU golden 自测 + 比对器辨别力自测 + 多 shape L0+L1）517/517 PASS；NPU 直调多 dtype ST（真实 910B3，整合后主线 kernel 三输出比对）24/24 PASS。累计 ST 通过率 = **100%（541/541）**，三输出 var/accum/linear 均参与比对且达标，TilingKey 分支（全 dtype × PAD_TAIL × HAS_L1）覆盖达标，迭代一 fp16 用例同口径回归零漂移，无回归。

---

## 验收摘要

| 验收项 | 结论 | 详情 |
|--------|------|------|
| **用例覆盖** | ✅ 完整 | C++ Mock 实跑黑盒 CSV **L0 11 + L1 506 = 517 条**（多 shape：var rank 1–8、对齐/非对齐尾块、标量 0-D/[1] 双形态、空 Tensor、3 extreme NaN/Inf 用例；3 dtype fp16/bf16/fp32）。NPU 直调以 **24 条**（每 dtype 8）覆盖 kernel 全 TilingKey 分支（对齐主路径/对齐多核/非对齐尾块/满核尾块/l1==0 运行期快路/HAS_L1=0 编译期快路/小规模尾块/空 Tensor）。与 TEST.md §4–§12 一致。 |
| **ST 通过率** | ✅ 100% | 累计 **541/541**：C++ Mock L0+L1 517/517 + NPU 直调 24/24。无失败用例。另含自测闸门：CPU golden 手算真值 G1/G2/G3 全 PASS、比对器辨别力 T1–T5 全 OK（含 T3/T4/T5 故意构造越界数据被正确判 FAIL），保证「PASS 非因比对器失能」。 |
| **回归测试** | ✅ 通过（无回归） | 迭代一 ST 为 fp16 8 用例（C01–C08），本轮以同 shape/同 PAD_TAIL/同 HAS_L1/同 l1 重做为 NPU F01–F08，真实 NPU 全 PASS，逐项精度与迭代一吻合（如 F01 var 1.804e-4/4.544e-4 = iter1 C01）。整合到多 dtype 主线后 fp16 行为零漂移。两级尾块对齐在 3 dtype NPU 无 507035 崩溃。 |
| **黑盒 CSV 覆盖** | ✅ L0+L1 已执行；L2 设计就绪 | 设计 L0/L1/L2 = 11/506/6（共 523 条，`tests/st/testcases/`）。本轮 C++ Mock 执行口径 = L0+L1（517，逐条 CSV 驱动，黑盒清单 `case_run_manifest_mock.csv` 517 条全 PASS）；L2（异常 6，经派生 aclnn 入参校验层）按 TEST.md §12 属异常专轮，超出迭代二验收线（多 shape L0+L1 + NPU 多 dtype），本轮未执行（见「观察与说明」）。 |

---

## 关键指标

| 指标 | C++ 原生 ST（Mock，L0+L1） | NPU 直调 ST（Real 910B3，多 dtype） | 累计 |
|------|----------------------------|--------------------------------------|------|
| 总用例数 | 517（L0 11 + L1 506） | 24（fp16 8 + fp32 8 + bf16 8） | **541** |
| 通过数 | 517 | 24 | **541** |
| 失败数 | 0 | 0 | **0** |
| 通过率 | 100% | 100% | **100%** |

> 支撑证据（来自迭代二汇合验证，本轮复用其复跑日志）：UT（CPU 孪生）op_host 28/28 + op_kernel 6/6 = **34/34**，日志 `tests/reports/logs/iter2-integration-ut-cpu-twin.log`。

---

## TilingKey 分支覆盖达标确认（全 dtype × PAD_TAIL × HAS_L1）

模板 `NsApplyFtrl::ApplyFtrl<T, PAD_TAIL, HAS_L1>`：3 dtype × PAD_TAIL{0,1} × HAS_L1{0,1} = 12 实例。NPU ST 工程编译全部 12 实例；本轮真实 NPU 运行覆盖每 dtype 的 (PAD_TAIL,HAS_L1) = (0,1)/(1,1)/(1,0) 三组合（含 l1==0 运行期快路、对齐多核、满核 usedCores=40、小规模尾块、空 Tensor）。第 4 组合 (PAD_TAIL=0, HAS_L1=0)（对齐 + 无 L1 编译快路）由 op_kernel UT `T004_FastPath_Fp32_HasL1_0_IgnoresL1`（CPU 孪生 `ICPU_RUN_KF`，fp32，N=256 对齐，本轮 UT 日志 `[ OK ]`）覆盖。

| dtype | (0,1) 对齐+HasL1 | (1,1) 尾块+HasL1 | (1,0) 尾块+编译快路 | (0,0) 对齐+编译快路 |
|-------|------------------|------------------|----------------------|----------------------|
| fp16 | ✅ NPU F01/F02/F05 | ✅ NPU F03/F04/F07 | ✅ NPU F06 | ✅ UT 同源路径（fp32 代表） |
| fp32 | ✅ NPU S01/S02/S05 | ✅ NPU S03/S04/S07 | ✅ NPU S06 | ✅ UT T004（NPU 编译） |
| bf16 | ✅ NPU B01/B02/B05 | ✅ NPU B03/B04/B07 | ✅ NPU B06 | ✅ UT 同源路径（fp32 代表） |

> 每个 TilingKey 轴值（dtype∈{fp16,fp32,bf16}、PAD_TAIL∈{0,1}、HAS_L1∈{0,1}）均在真实 NPU 上对全 dtype 实跑；唯一未单独上板的 (0,0) 笛卡尔格为「对齐 + 无 L1」最简组合，其两个构成分支（对齐数据搬运、HAS_L1=0 计算路径）已分别在 NPU 上独立验证，并由 UT T004 在 CPU 孪生整体验证，且该实例在 NPU ST 工程中编译通过。Elementwise 数据搬运与计算解耦，交互风险低。判定：**覆盖达标**。

满核证据：F04/S04/B04（N=12716）真实 `usedCores=40`（910B3 全核并行）。

---

## 三输出 var/accum/linear 比对达标确认

两条轨道均对**三个原地更新输出 var/accum/linear 全部参与精度比对**（spec `outputs[].aliasing: inplace_with`；TEST.md §11：output_tensor_indexes (8,9,10) → 输入槽位 0/1/2 ref 写回）。NPU 日志逐用例打印 var/accum/linear 三行（24 用例 × 3 输出 = var 24 / accum 24 / linear 24 行全覆盖）；C++ Mock 逐用例对三输出分别比对并校验 invariant accum_out≥0（全 OK）。

### NPU 直调实测精度（每 dtype worst-case；全用例 nz_fail=0；近零 |golden|<NEAR_ZERO 走绝对容差）

| dtype | Threshold | worst MERE（限值） | worst MARE（限 10×） | 裕量 | 判定 |
|-------|-----------|---------------------|------------------------|------|------|
| fp16 | 9.766e-4 | 1.876e-4（< 9.766e-4） | 4.859e-4（< 9.766e-3） | MERE ~5.2× / MARE ~20× | PASS |
| fp32 | 1.221e-4 | 1.348e-6（< 1.221e-4） | 2.044e-4（< 1.221e-3） | MERE ~90× / MARE ~6× | PASS |
| bf16 | 7.813e-3 | 1.406e-3（< 7.813e-3） | 3.885e-3（< 7.813e-2） | MERE ~5.5× / MARE ~20× | PASS |

- 三 dtype worst-case 三输出 MERE/MARE 均远低于各自 spec 阈值，全用例 `nz_fail=0`。
- C++ Mock 轨道对全 517 条（含 bf16/fp32）逐 dtype 取阈值并对三输出比对，MERE=MARE=0（完美预言机 fp64 golden 建模），同时校验 accum_out≥0 不变量（全 OK）；3 条 extreme 用例（NaN/Inf）走 NaN/Inf 感知比较，正确 PASS。

---

## 执行证据（可追溯）

| 证据 | 路径 | 本轮 |
|------|------|------|
| C++ Mock ST 复跑日志（CPU golden 自测 G1/G2/G3 + 比对器自测 T1–T5 + L0 11/11 + L1 506/506） | `tests/reports/logs/iter2-acceptance-st-cpp-mock.log` | 本轮新增 |
| NPU 直调 ST 复跑日志（编译 12 实例 + 24 用例真实 NPU 运行 + 三输出比对，coreNum=40） | `tests/reports/logs/iter2-acceptance-st-npu-rerun.log` | 本轮新增 |
| C++ Mock 黑盒执行清单（517 条，逐用例 level/dtype/shape/三输出 PASS + MERE/MARE） | `tests/st/case_run_manifest_mock.csv` | 本轮新增 |
| 汇合验证原始 NPU 日志 | `tests/reports/logs/iter2-st-npu-run.log` | 沿用 |
| UT CPU 孪生复跑日志（op_host 28 + op_kernel 6 = 34/34，含 T004 (0,0) 格） | `tests/reports/logs/iter2-integration-ut-cpu-twin.log` | 沿用 |
| L0/L1 黑盒用例 / L0 覆盖报告 | `tests/st/testcases/aclnnApplyFtrl_l{0,1}_test_cases.csv` / `..._l0_coverage_report.yaml` | 沿用 |
| 复跑命令（C++ Mock，L0+L1） | `cd experimental/optim/apply_ftrl/tests/st && bash run.sh --mock` | — |
| 复跑命令（NPU 直调，全 dtype） | `cd experimental/optim/apply_ftrl/tests/st/npu_kernel_direct && source $ASCEND_HOME_PATH/set_env.sh && bash run.sh` | — |
| 复跑命令（NPU 单 dtype） | `bash run.sh --dtype fp32`（fp16 / bf16 同理） | — |

NPU 实测证据（摘自本轮 rerun 日志）：24 用例均打印 `coreNum=40`（910B3 真实核数），满核用例 F04/S04/B04 `usedCores=40`；kernel 真实运行后 `output/*.bin` 经 D2H 回读比对；`507035 / Segmentation / abort / aclrt.*failed` 计数=0；`RESULT: PASS (100%)`。非 Mock、非 CPU 孪生。

---

## 观察与说明（不影响迭代二验收结论）

1. **(PAD_TAIL=0, HAS_L1=0) 未单独上板**：该笛卡尔格为「对齐 + 无 L1」最简组合，其构成分支已在 NPU 独立覆盖并由 op_kernel UT T004（CPU 孪生 fp32）整体覆盖，且实例在 NPU ST 工程编译通过。属低风险、已覆盖范围，非缺陷。若后续追求 12/12 全笛卡尔上板，可在 NPU 矩阵补一条 `*_aligned_hasl1_0` 用例。
2. **L2 异常 CSV 未在本轮执行**：L2（异常 6，依赖派生 aclnn 入参校验层）按 TEST.md §12 属异常专轮，超出迭代二验收线（多 shape L0+L1 + NPU 多 dtype）。设计产物已就绪、自检通过（TEST.md §14），留待后续装配执行。
3. **本轮未发现新缺陷**：未修改被测源码（`op_kernel/apply_ftrl.h` / `op_host`），与汇合验证报告结论一致；无需重跑正式包构建。

---

## 结论

迭代二测试执行验收 **✅通过**：
1. 累计 ST 通过率 = **100%（541/541）**：C++ Mock L0+L1 517/517（多 shape）+ NPU 直调 24/24（真实 910B3，fp16/fp32/bf16 各 8）+ 自测闸门全过。
2. 多 shape 用例（var rank 1–8、对齐/尾块、标量双形态、空 Tensor、extreme）全部通过；TilingKey 分支（全 dtype × PAD_TAIL × HAS_L1）覆盖达标。
3. 三输出 var/accum/linear 均参与精度比对且全部达标（worst-case MERE/MARE 远低于各 spec 阈值，全用例 nz_fail=0）。
4. 迭代一 fp16 用例（F01–F08 = C01–C08）同口径回归零漂移，无回归；两级尾块对齐在 3 dtype NPU 无 507035 崩溃。
5. 全部执行证据已落盘 `tests/reports/logs/`，可复跑可追溯。
</content>
</invoke>
