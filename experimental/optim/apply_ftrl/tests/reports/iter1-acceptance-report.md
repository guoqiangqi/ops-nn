# ApplyFtrl 迭代一 测试工程师验收报告（测试执行 / CP3）

- **算子**: apply_ftrl（OpType: ApplyFtrl）
- **目标芯片**: ascend910b（DAV_2201）
- **迭代编号**: 1
- **运行环境**: NPU 实测（8× Ascend 910B3，device 0，VECTOR_CORE_NUM=40），CANN `/usr/local/Ascend/cann-9.0.0`
- **验收日期**: 2026-06-15
- **真值源**: `docs/spec.yaml`（L0 数学契约）；精度 tolerance fp16 2^-10 / bf16 2^-7 / fp32 2^-13（MERE/MARE，社区单标杆）
- **本轮动作**: 实际复跑 C++ Mock ST 与 NPU 直调 ST（非仅复读历史报告），保留可追溯执行证据；未改任何被测源码，未 git commit。

---

## 状态

**状态**: ✅通过

迭代一测试执行验收通过。两条 ST 轨道实测复跑全部通过：C++ 原生 ST（Mock，CPU golden 自测 + L0 全 11 条）11/11 PASS；NPU 直调 ST（真实 910B3，主线 kernel 三输出比对）8/8 PASS。ST 通过率 = 100%，三输出 var/accum/linear 均参与比对且达标。

---

## 验收摘要

| 验收项 | 结论 | 详情 |
|--------|------|------|
| **用例覆盖** | ✅ 完整 | L0 黑盒 CSV 11 条（单因子覆盖 100%：24 因子 / 101 因子值，`aclnnApplyFtrl_l0_coverage_report.yaml`）全部转写进 C++ ST 并实跑；3 dtype（5 bf16 + 5 fp16 + 1 fp32）+ rank 1–8 + 标量 0-D/[1] 双形态 + 空 Tensor 全覆盖。NPU 直调以 8 条 fp16 代表性用例覆盖 kernel 全分支（对齐/非对齐尾块/多核满核/l1==0 运行期快路/HAS_L1=0 编译期快路/空 Tensor）。对照 TEST.md §4–§7、§12 一致。 |
| **ST 通过率** | ✅ 100% | NPU 直调 8/8 + C++ Mock L0 11/11 + CPU golden 自测（G1/G2/G3）+ 比对器辨别力自测（T1–T5）全过。无失败用例。 |
| **回归测试** | ✅ 通过（首迭代无前序回归） | 本算子为 iter1，无前序迭代用例。两级尾块对齐修复在真实 NPU 回归确认有效：C03/C04/C07 尾块路径无 507035 向量核异常崩溃，精度达标。 |
| **黑盒 CSV 覆盖** | ✅ L0 已执行；L1/L2 设计就绪 | 设计 L0/L1/L2 = 11/506/6（共 523 条，`tests/st/testcases/`）。迭代一 ST 执行口径 = L0（11，C++ Mock 实跑）+ NPU 直调 fp16 分支矩阵（8）。L1（pairwise 功能/精度 506）与 L2（异常 6，经 aclnn 入参校验层）按 TEST.md §12 属更完整执行轮，超出 iter1 最低验收线，本轮未执行（见「观察与说明」）。 |

---

## 关键指标

| 指标 | C++ 原生 ST（Mock） | NPU 直调 ST（Real 910B3） | 合计 |
|------|---------------------|----------------------------|------|
| 总用例数 | 11（L0 全量） | 8（fp16 分支矩阵） | 19 |
| 通过数 | 11 | 8 | 19 |
| 失败数 | 0 | 0 | 0 |
| 通过率 | 100% | 100% | **100%** |

> 另含自测闸门：CPU golden 手算真值自测 3/3（G1 软阈值生效分支 / G2 |linear|≤l1 短路置零 / G3 l2 进 quadratic），精度比对器辨别力自测 5/5（T1 完全一致 PASS、T2 容差内 PASS、T3 MERE 越界 FAIL、T4 MARE 越界 FAIL、T5 NaN/Inf 感知），均 PASS。这些自测保证「PASS 非因比对器失能」。

---

## 三输出 var/accum/linear 比对达标确认

两条轨道均对 **三个原地更新输出 var/accum/linear 全部参与精度比对**（output_tensor_indexes (8,9,10) → 输入槽位 0/1/2 ref 写回，TEST.md §11）。

NPU 直调实测精度（fp16，Threshold=9.766e-4，MARE 限 9.766e-3；近零 |golden|<2e-3 用 atol=2e-3，全用例 nz_fail=0）：

| 用例 | N / 路径 | var (MERE/MARE) | accum (MERE/MARE) | linear (MERE/MARE) | 结果 |
|------|---------|------------------|--------------------|---------------------|------|
| C01_aligned_l1 | 256 / 对齐主路径 | 1.804e-4 / 4.544e-4 | 1.603e-4 / 4.334e-4 | 1.876e-4 / 4.665e-4 | PASS |
| C02_aligned_1024_l1 | 1024 / 对齐多核 | 1.763e-4 / 4.732e-4 | 1.639e-4 / 4.833e-4 | 1.725e-4 / 4.719e-4 | PASS |
| C03_tail_4097_l1 | 4097 / 非对齐尾块 | 1.719e-4 / 4.759e-4 | 1.712e-4 / 4.815e-4 | 1.732e-4 / 4.781e-4 | PASS |
| C04_tail_12716_l1 | 12716 / 尾块+满核(40) | 1.728e-4 / 4.819e-4 | 1.678e-4 / 4.857e-4 | 1.758e-4 / 4.858e-4 | PASS |
| C05_l1zero_fastpath | 1024 / l1==0 运行期快路 | 1.732e-4 / 4.776e-4 | 1.639e-4 / 4.833e-4 | 1.725e-4 / 4.719e-4 | PASS |
| C06_hasl1_0_compile | 4097 / HAS_L1=0 编译期快路+尾块 | 1.740e-4 / 4.859e-4 | 1.712e-4 / 4.815e-4 | 1.732e-4 / 4.781e-4 | PASS |
| C07_small_tail_257 | 257 / 小规模非对齐尾块 | 1.771e-4 / 4.650e-4 | 1.633e-4 / 4.541e-4 | 1.698e-4 / 4.633e-4 | PASS |
| C08_empty_tensor | 0 / 空 Tensor 短路 | 空(0 elem)→PASS | 空(0 elem)→PASS | 空(0 elem)→PASS | PASS |

- 三输出 MERE 均 ≤ ~1.9e-4（< 9.766e-4 限值，约 5× 裕量），MARE 均 ≤ ~4.9e-4（< 9.766e-3 限值，约 20× 裕量）。
- C++ Mock 轨道对全 11 条 L0（含 bf16/fp32）逐 dtype 选阈值并对三输出比对，MERE=MARE=0（完美预言机建模），同时校验 accum_out≥0 不变量（全 OK）。

---

## 执行证据（可追溯）

| 证据 | 路径 | 本轮 |
|------|------|------|
| C++ Mock ST 复跑日志（CPU golden 自测 + 比对器自测 + L0 11/11） | `tests/reports/logs/iter1-acceptance-st-cpp-mock.log` | 本轮新增 |
| NPU 直调 ST 复跑日志（编译 + 8 用例真实 NPU 运行 + 三输出比对，coreNum=40） | `tests/reports/logs/iter1-acceptance-st-npu-rerun.log` | 本轮新增 |
| 汇合验证原始 NPU 日志 | `tests/reports/logs/iter1-st-npu-run.log` | 沿用 |
| UT CPU 孪生原始日志（op_host 19 + op_kernel 1） | `tests/reports/logs/iter1-ut-cpu-twin.log` | 沿用 |
| L0 黑盒用例 / 覆盖报告 | `tests/st/testcases/aclnnApplyFtrl_l0_test_cases.csv` / `..._l0_coverage_report.yaml` | 沿用 |
| 复跑命令（C++ Mock） | `cd experimental/optim/apply_ftrl/tests/st && bash run.sh --mock` | — |
| 复跑命令（NPU 直调） | `cd experimental/optim/apply_ftrl/tests/st/npu_kernel_direct && source $ASCEND_HOME_PATH/set_env.sh && bash run.sh` | — |

NPU 实测证据（摘自本轮 rerun 日志）：8 用例均打印 `coreNum=40`（910B3 真实核数），kernel 真实运行后 `output/*.bin` 经 D2H 回读比对；`RESULT: PASS (100%)`。非 Mock、非 CPU 孪生。

---

## 观察与说明（不影响 iter1 验收结论）

1. **NPU 真实硬件数值保真在 iter1 覆盖 fp16**：NPU 直调 8 条均为 fp16 主线 TilingKey（与 TEST.md §2/npu_kernel_direct 设计一致）。bf16/fp32 的数值保真在 C++ Mock 轨道经 golden+比对器在全 L0 shape 上验证（公式可计算、三输出重映射、per-dtype 阈值、accum≥0 不变量），但 bf16/fp32 的**真实 device 上板数值**未在 iter1 单独跑。建议后续迭代将 bf16/fp32 纳入 NPU 直调矩阵以补齐真实硬件三 dtype 闭环。属已知范围裁剪，非缺陷。
2. **L1/L2 黑盒 CSV 未在 iter1 执行**：L1（pairwise 功能/精度 506）与 L2（异常 6，依赖 aclnn 派生封装的入参校验层）按 TEST.md §12 属更完整执行轮，超出迭代一最低验收线（L0 + NPU 直调）。设计产物已就绪、自检通过（TEST.md §14），留待后续迭代装配执行。
3. **本轮未发现新缺陷**：未修改被测源码（`op_kernel/apply_ftrl.h` 等），与汇合验证报告结论一致；无需重跑正式包构建。

---

## 结论

迭代一测试执行验收 **✅通过**：
1. ST 通过率 = **100%**（NPU 直调 8/8 真实 910B3 + C++ Mock L0 11/11 + 自测闸门全过）。
2. L0 黑盒用例覆盖完整（11 条 / 单因子 100%），与 testcases CSV 及 TEST.md 一致。
3. 三输出 var/accum/linear 均参与精度比对且全部达标（MERE/MARE 远低于阈值，含尾块/多核/快路/空 Tensor 全分支）。
4. 两级尾块对齐修复在真实 NPU 回归确认有效，无 507035 崩溃。
5. 全部执行证据已落盘 `tests/reports/logs/`，可复跑可追溯。
