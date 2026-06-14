# ApplyFtrl 测试设计评审报告（1.4R）

**状态**: ✅通过

**评审场景**: scene: test-design-review（CP2 前置、不触达用户、只评审不改 TEST.md）
**算子**: apply_ftrl（OpType `ApplyFtrl`），范式 Elementwise，目标芯片 ascend910b
**评审输入**:
- 测试设计文档: `experimental/optim/apply_ftrl/docs/TEST.md`
- L0 数学契约（唯一真值源）: `experimental/optim/apply_ftrl/docs/spec.yaml`
- spec 自审: `experimental/optim/apply_ftrl/docs/SPEC_REVIEW.md`（1.2.5R，状态 ✅通过）
- 需求文档: `experimental/optim/apply_ftrl/docs/REQUIREMENTS.md`
- 测试用例: `tests/st/testcases/`（L0/L1/L2 CSV + L0 coverage report）+ `tests/st/design/`（03–07）

> 真值源约束：dtype 矩阵 / shape / 边界 / 极端 / 精度判据 / oracle / 确定性以 spec.yaml 为准；
> REQUIREMENTS.md 仅解释背景与验收来源，不覆盖 spec-owned 字段。本评审为条款级，证据均回指 spec.yaml 与机器核对。

---

**条款总数**: 7 | 通过: 7 | 发现问题(HIGH): 0 | 需关注(MED): 0 | 咨询(LOW): 2

---

## spec.yaml 测试映射核对

TEST.md §3「spec.yaml 测试映射（强制）」章节存在，逐字段核对承接情况：

| spec 字段 | TEST.md 承接位置 | 状态 |
|-----------|-----------------|------|
| `dtype_policy.supported_combinations`（全 bf16 / 全 fp16 / 全 fp32，8 输入+3 输出同 dtype） | §3 映射表 + §4 dtype 矩阵（C1/C2/C3） | ✓ |
| `outputs[].shape_rule`（=grad.shape）+ `shape_constraints.global_constraints`（四张量同 shape） | §3 + §5 shape 用例（var rank 1–8，accum/linear/grad/输出 = var.shape） | ✓ |
| `broadcast.kind: numpy`（仅 scalar 广播） | §3 + §5 广播说明（标量 0-D/[1] 广播到张量 shape；张量间不广播） | ✓ |
| `boundary_conditions[]`（5 项 B1–B5） | §3 + §6 边界用例（逐项映射 + machine_check 列） | ✓ |
| `extreme_inputs[]`（3 项 E1–E3） | §3 + §7 极端输入用例（逐项映射 L1_504/505/506） | ✓ |
| `numerical_tolerance.per_dtype` | §3 + §8 精度验收标准（rtol/atol 逐 dtype） | ✓ |
| `math_semantics.formula` + `reference_oracle`（absent=true） | §3 + §9 golden/oracle（替代来源已显式声明，见 TEST-SPEC-5） | ✓ |
| `determinism`（required=true, bitwise_reproducible） | §3 + §10 确定性测试 | ✓ |
| `math_semantics.invariants`（accum_out_nonneg） | §3 + §6/§11（accum 输出 ≥ 0，golden 隐式校验） | ✓ |
| `outputs[].aliasing: inplace_with`（var/accum/linear 三原地写回） | §11 三输出原地更新校验 | ✓ |

结论：所有 spec-owned 字段在 TEST.md 中均有可定位的承接位置，无缺项。

## 用例覆盖核对

> 机器核对：对 L0(11)/L1(506)/L2(6) CSV 解析 11 张量 shape/dtype 与 8 输入数据范围逐行校验。
> L0：bad_shape=0 / bad_dtype=0 / bad_scalar=0 / bad_accum=0 / bad_lr=0；L1：同上全 0。
> 全量 523 条 testcase_name 全局唯一（11+506+6=523）。

| spec 项 | 期望覆盖 | 实际用例 | 覆盖状态 |
|---------|---------|---------|---------|
| dtype 组合: 全 bf16→bf16 | L0 + L1 | L0/L1 均含；coverage_report var.dtype 等 11 个 dtype 因子 100% | ✓ |
| dtype 组合: 全 fp16→fp16 | L0 + L1 | L0/L1 均含 | ✓ |
| dtype 组合: 全 fp32→fp32 | L0 + L1 | L0_003 + L1 多条 + 全部 extreme | ✓ |
| 四张量 + 3 输出同 shape | 全部用例 | L0/L1 机器核验 bad_shape=0 | ✓ |
| 8 输入+3 输出同 dtype | 全部正常/边界用例 | L0/L1 机器核验 bad_dtype=0 | ✓ |
| 标量 0-D（`((),)`）形态 | L0 + L1 | L0 19 槽 / L1 1085 槽为 0-D | ✓ |
| 标量 1-D（`(1,)`）形态 | L0 + L1 | L0 25 槽 / L1 939 槽为 [1] | ✓ |
| var rank 1–8 | L0 | coverage_report var.dimensions 1–8 100% | ✓ |
| boundary B1（lr/l1/l2/lr_power 0-D，正常更新） | L0/L1 | 由 0-D 槽位用例覆盖（accum_out_nonneg 隐式校验） | ✓ |
| boundary B2（标量 [1]，正常更新） | L0/L1 | 由 1-D 槽位用例覆盖 | ✓ |
| boundary B3（空 tensor [0,3] 直通） | L0×1 + L1×3 | L0_011_empty_tensor + L1_501/502/503（bf16/fp16/fp32） | ✓ |
| boundary B4（var/accum shape 不一致→报错） | L2 | `..._exception_shape_dim_error`（var[2,3] vs accum[2,3,4]）+ var rank=9 维度超限 | ✓ |
| boundary B5（dtype 不支持/不一致→报错） | L2 | float64 / int64+float16 组合 / float32+float16 受支持但不一致 | ✓ |
| extreme E1（grad NaN→传播） | L1 | L1_504_extreme_grad_nan（grad 范围 nan） | ✓ |
| extreme E2（accum_new=0 且 lr_power>0→Inf/NaN） | L1 | L1_505_extreme_accum_new_zero（accum=0,grad=0,lr_power=0.5） | ✓ |
| extreme E3（lr=0→除零→Inf/NaN） | L1 | L1_506_extreme_lr_zero（lr 范围 [0,0]） | ✓ |
| 三输出原地写回精度比对 | 全部 | output_tensor_indexes=(8,9,10)，§11 说明重映射至输入槽位 0/1/2 | ✓ |
| 正常用例值域前置（accum>0, lr≠0） | 全部正常 | L0/L1 机器核验 bad_accum=0 / bad_lr=0 | ✓ |
| determinism 确定性 | 测试工程开发阶段 | §10 设计声明（重复执行 bitwise 一致，复用 L0 输入） | ✓ |

## 条款级评审结论

| 条款 ID | 维度 | 状态 | 证据 / spec.yaml 依据 |
|---------|------|------|----------------------|
| TEST-SPEC-1 | spec 一致性（测试映射章节） | ✓ | TEST.md §3 含「spec.yaml 测试映射（强制）」表，dtype/shape/boundary/extreme/tolerance/oracle/determinism/invariants/aliasing 映射齐备；满足 T4。 |
| TEST-SPEC-2 | dtype 覆盖 | ✓ | spec `dtype_policy.supported_combinations` 3 组合（8 输入+3 输出同 dtype）全覆盖：L0 coverage_report 11 个 dtype 因子均 100%；L1 机器核验每行 11 dtype 相等且 3 dtype 全出现。 |
| TEST-SPEC-3 | 边界/极端覆盖 | ✓ | spec `boundary_conditions[]` B1–B5、`extreme_inputs[]` E1–E3 逐项映射至具体用例（§6/§7），每项 ≥1 用例；空 tensor 3 dtype、shape/dtype 异常入 L2。 |
| TEST-SPEC-4 | 精度判据 | ✓ | TEST.md §8 rtol/atol 与 spec `numerical_tolerance.per_dtype` 逐项一致：fp16=9.77e-4(2^-10)、bf16=7.81e-3(2^-7)、fp32=1.22e-4(2^-13)，metric=max_relative，MERE/MARE 社区标准；无自设/默认值（满足 T2）。 |
| TEST-SPEC-5 | oracle 一致性 | ✓ | spec `reference_oracle.absent=true`。TEST.md §9 **显式声明替代 golden 来源** = spec `math_semantics.formula`（numpy，fp64/fp32），对标 `tf.raw_ops.ApplyFtrl` / canndev `apply_ftrl_d.py`；§9 公式与 spec formula 逐行一致（accum_new/幂/linear_t/quadratic/sign+软阈值/where）。满足 T5「absent=true 须显式声明替代来源并记录」——已记录于本报告。 |
| TEST-COV-1 | 用例分级 | ✓ | L0=11（单因子 100% + 1 empty，核心路径=正常 shape×3 dtype×标量形态）；L1=506（pairwise 500 + 3 empty + 3 extreme，≥ ascendc-st-design 默认 --target-count=500）；L2=6（异常）。边界/extreme 正确分配至 L1，异常入 L2。 |
| TEST-REQ-1 | 需求承接 | ✓ | REQUIREMENTS 验收口径与约束均可追溯：§4.4 精度→TEST §8；§4.2/§5.3 dtype/shape/标量/空 tensor/use_locking→TEST §4/§5/§6/§12；三输出参与比对→TEST §8/§11；§7 性能软目标→TEST §13；null_input(161001)/use_locking=true 由 §12 注明在 aclnn 入参校验层 C++ 断言（不便数据驱动 CSV，合理）。满足 T5（需求无承接缺项）。 |

## 黑盒机器证据 / workflow validator（设计阶段项）核对

`.claude/skills/ops-registry-invoke-workflow/resources/validate_workflow_state.py` 中**设计阶段可判定**项：

| 校验项 | 结论 |
|--------|------|
| `blackbox_case_targets` 块存在且含 L0/L1/L2 | ✓ TEST.md §12 含 `blackbox_case_targets: L0:11 / L1:506 / L2:6` |
| L1 target ≥ ascendc-st-design 默认 --target-count | ✓ 生成器 default=500（generate_test_cases.py:407），506 ≥ 500 |
| 各 level CSV 行数 == TEST.md target | ✓ L0=11 / L1=506 / L2=6（与 §12 一致） |
| CSV 每行可推导 L0/L1/L2 level（无 unknown-level） | ✓ 文件名含 `_l0_`/`_l1_`/`_l2_`，`infer_level_from_path` 命中 |
| `validate_blackbox_design_constraints`（05 无 `match` 约束） | ✓ 05_约束定义.yaml 全为 `calculate` 类型，无 `match`，校验空跑通过 |
| CP2/CP3 项（case_manifest.json / 结果 JSON / 执行证据） | TEST.md §14 正确声明由测试执行场景产出，不属本设计阶段 |

## 问题清单

无 HIGH / MED 级别问题。所有 7 条款通过，无需回 1.4 修订。

| 条款 ID | 严重度 | 证据(TEST.md 位置) | spec.yaml 依据 | 修复建议 |
|---------|--------|--------------------|---------------|----------|
| —（无失败条款） | — | — | — | — |

### 咨询性提示（LOW，非阻塞，供测试工程开发阶段 1.5/CP2 落实）

1. **per-dtype 精度阈值不在 CSV 行内**：L0/L1/L2 CSV 的 `precision_tolerances` / `absolute_precision` 列为空，精度阈值由 TEST.md §8（= spec `numerical_tolerance.per_dtype`）按 dtype 承载。测试工程开发阶段须在比对逻辑中按张量 dtype 取对应 rtol/atol（fp16/bf16/fp32），并对 extreme 用例（§7）切换 NaN/Inf 感知比较（`equal_nan`、Inf 同号相等），不计入 MERE/MARE 数值阈值。此为 ascendc-st-design 输出惯例，非设计缺陷。
2. **validator 生成器路径前缀差异**：validator 以 `ops/ascendc-st-design/scripts/generate_test_cases.py` 解析 L1 默认 target，本仓技能位于 `.claude/skills/ascendc-st-design/...`，CP2/CP3 运行 validator 时该自动解析可能不命中；但 L1=506 ≥ 500 与 §12 目标已硬性满足，属执行环境配置项，不影响设计正确性。
