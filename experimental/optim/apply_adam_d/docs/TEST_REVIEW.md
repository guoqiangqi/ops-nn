# ApplyAdamD 测试设计评审报告（TEST_REVIEW.md）

> 工作流阶段：1.4R 测试设计评审（CP2 前置，自动执行）
> 评审对象：`docs/TEST.md` + `tests/st/testcases/`（L0/L1/L2 CSV + L0 coverage report）+ `tests/st/design/`（参数定义/约束/因子值机器证据）
> 真值源：`docs/spec.yaml`（spec-owned 字段唯一来源）；需求承接来源：`docs/REQUIREMENTS.md`
> 评审范围：仅 Markdown 测试设计文档与测试用例表 / 设计机器证据；不评审 .cpp/.h/.py 代码
> 评审人：ascendc-ops-tester（scene: test-design-review）｜评审时间：2026-06-14

---

**状态**: ✅通过

**条款总数**: 7 | 通过: 7 | 发现问题(HIGH): 0 | 需关注(MED): 2 | 提示(LOW): 2

> 结论：TEST.md 含「spec.yaml 测试映射」强制章节；dtype/shape/tolerance/oracle 五大易误用字段均直接取自 spec.yaml；spec.error_codes 三项 L2 全覆盖；oracle `absent=true` 已显式声明替代 golden 来源（不阻断 CP2）。
> **无 spec-owned 字段冲突**：REQUIREMENTS 与 spec.yaml 在 dtype（{bf16,fp16,fp32}）、shape_rule（同形）、tolerance（fp32 2⁻¹³ / fp16 2⁻¹⁰ / bf16 2⁻⁷）、formula（两分支分母均用更新后 v_new）上完全一致。
> 黑盒不可自动生成的 rank=0 / NaN 两项缺口处理 **可接受且清晰可追溯**（详见下文 TEST-SPEC-3）。

---

## 条款级评审结论

| 条款 ID | 维度 | 结论 | 关键证据 |
|---------|------|------|----------|
| **TEST-SPEC-1** | spec 测试映射章节完整性 | ✅通过 | TEST.md §2「spec.yaml 测试映射（强制章节）」逐字段映射 dtype/shape/broadcast/boundary/extreme/formula/oracle/tolerance/determinism/error_codes |
| **TEST-SPEC-2** | dtype 组合覆盖 | ✅通过 | spec 3 组同 dtype 组合（all-fp32/all-fp16/all-bf16）L0+L1 全覆盖；约束 C-DTYPE-001..012 强制 13 张量 dtype=var.dtype |
| **TEST-SPEC-3** | 边界/极端覆盖 | ✅通过（含声明式补充） | spec 5 boundary + 4 extreme 逐项映射；rank0/NaN 两项黑盒不可生成，显式声明 ST 工程补定点用例，可追溯 |
| **TEST-SPEC-4** | 精度判据取值 | ✅通过 | §8 rtol/atol 三档逐 dtype 取自 spec.numerical_tolerance.per_dtype，无默认/自定 |
| **TEST-SPEC-5** | oracle 一致性 | ✅通过 | spec `reference_oracle.absent=true`；§4 显式声明替代 golden = numpy CPU oracle(=spec.formula)，nesterov 分母用更新后 v_new（非 v_hat 笔误） |
| **TEST-COV-1** | 用例分级 | ✅通过 | L0(8 例) 单因子 100%；L1(501 例) 两两 78.03%；L2(6 例) 异常；关键路径在 L0、边界/extreme/异常分布合理 |
| **TEST-REQ-1** | 需求承接 | ✅通过 | REQUIREMENTS 的 dtype/nesterov/同形/标量/社区精度/确定性/error_codes/图模式/性能软目标均可追溯到 TEST.md 测试项 |

---

## spec.yaml 测试映射核对

| spec 字段 | TEST.md 承接位置 | 状态 |
|-----------|-----------------|------|
| `dtype_policy.supported_combinations`（3 组同 dtype） | §2 映射表 + §5 dtype 矩阵 + 约束 C-DTYPE-001..012 | ✓ |
| `inputs[].dtype_set` = [bf16,fp16,fp32] | §2 + `03_参数定义.yaml` dtype_with_ranges 三档 | ✓ |
| `inputs[tensor].rank_range` = [0,8] | §5 shape 矩阵（rank 1..4）+ §6 rank0/rank8/空 tensor | ✓ |
| `inputs[scalar].shape.symbolic` = [1] | §2 + 约束 IMPLICIT-SHAPE-{scalar} expr=[1]；全用例标量列恒 `(1,)` | ✓ |
| `outputs[].shape_rule` = `x.shape = grad.shape`（同形/原地） | §2 + §5 + 约束 IMPLICIT-SHAPE-{m,v,grad,var_out,m_out,v_out}=var.shape | ✓ |
| `outputs[].dtype_rule` = `x.dtype = grad.dtype` | §2 + 约束 C-DTYPE-010..012 | ✓ |
| `broadcast.kind` = numpy（张量间无广播） | §2 + §5（无张量间广播，标量恒 [1]） | ✓ |
| `boundary_conditions[]`（5 项） | §6 边界覆盖表（逐项映射） | ✓ |
| `extreme_inputs[]`（4 项） | §7 极端输入覆盖表（逐项映射） | ✓ |
| `numerical_tolerance.per_dtype` | §8 精度验收标准（逐 dtype 取值） | ✓ |
| `math_semantics.formula` | §4 golden 公式（与 spec 逐行一致） | ✓ |
| `math_semantics.reference_oracle`（absent=true） | §4 显式声明替代 golden 来源 | ✓ |
| `determinism`（required=true, bitwise） | §9 确定性测试（重复执行 2 次逐位比对） | ✓ |
| `error_codes`（3 项） | §10 异常用例覆盖表（L2） | ✓ |

---

## 用例覆盖核对

### dtype 组合（spec.dtype_policy.supported_combinations）

| spec 项 | 期望覆盖 | 实际用例数（L0/L1，实测 CSV） | 覆盖状态 |
|---------|---------|------------------------------|---------|
| 全 float32 → float32 | L0 + L1 | L0=3 / L1=153 | ✓ |
| 全 float16 → float16 | L0 + L1 | L0=3 / L1=151 | ✓ |
| 全 bfloat16 → bfloat16 | L0 + L1 | L0=2 / L1=197 | ✓ |

### useNesterov 两分支

| 分支 | 期望覆盖 | 实际用例数（实测 CSV） | 覆盖状态 |
|------|---------|----------------------|---------|
| use_nesterov=False（numerator=m_new） | L0 + L1 | L0=6 / L1=267 | ✓ |
| use_nesterov=True（numerator=m_new·β1+(1-β1)·grad） | L0 + L1 | L0=2 / L1=234 | ✓ |

### boundary_conditions[]（spec 5 项）

| spec 项 | 期望覆盖 | 承接用例 | 覆盖状态 |
|---------|---------|----------|---------|
| rank=2 等形 [2,3] | L0/L1 | L0_003=[1,2]、L0_005=[8,7] 等 | ✓ |
| 标量+rank1 [1]（GetShapeSize()==1） | L1 | rank-1 用例已覆盖；**精确 [1] 定点由 ST 工程补**（声明） | ◐ 声明式补充 |
| rank=0 标量张量 [] | ST 显式补 | 黑盒生成器把 rank0 纠正为 rank1，无法自动产生；**ST 工程显式补 1 例**（GEIR 0 维） | ◐ 声明式补充（可接受） |
| 空 Tensor [0]（轴含 0） | L0+L1 | L0_EmptyTensor_001=[65,3,0]、L1_EmptyTensor_001=[16,0] | ✓ |
| 高 rank=4 [2,3,4,5] | L0/L1 | L0_004=[5,1,8,51371]（rank4）+ L1 rank4 多例 | ✓（rank4 等价覆盖） |

### extreme_inputs[]（spec 4 项）

| spec 项 | 期望覆盖 | 承接用例 | 覆盖状态 |
|---------|---------|----------|---------|
| grad 全 0 | 值域+ST 定点 | grad.value_range 含 [0,0]（L0_004/L0_006/L1 多例命中）；ST 补全 0 grad 定点 | ✓（值域已命中） |
| epsilon 极小 1e-12 | 值域 | epsilon.value_range 含 [1e-12,1e-12]（L0_001/004/006 命中） | ✓ |
| (1-beta1_power)≈1（beta1_power=1e-6） | 值域 | beta1_power.value_range 含 [1e-06,1e-06]（L0_001/L1_001 命中） | ✓ |
| grad 含 NaN（沿 axis=-1 传播） | ST 显式补 | NaN 不入常规值域池（会污染 matches_oracle）；**ST 工程显式补 1 例**注入 NaN（声明） | ◐ 声明式补充（可接受） |

### error_codes（spec 3 项，L2）

| spec error_code | 承接 L2 用例 | 覆盖状态 |
|-----------------|--------------|---------|
| dtype_not_supported | `..._float64_random_var_dtype_exception`（var=float64）+ `..._int64_float16_random_dtype_combo_exception`（dtype 不一致） | ✓ |
| shape_mismatch | `..._exception_shape_dim_error`（m=[2,3,4]≠var）+ `..._random_var_dim_exception`（rank=9>8） | ✓ |
| null_input | `..._null_input_var_exception`（var=nullptr） | ✓ |
| （format 异常，非 spec 必需） | `..._random_var_format_exception` | ○ 额外兜底（非阻断） |

---

## 问题清单

| 条款 ID | 严重度 | 证据(TEST.md / 用例 位置) | spec.yaml 依据 | 修复建议 |
|---------|--------|---------------------------|----------------|----------|
| TEST-COV-1 | MED | `tests/st/testcases/` 缺 `ApplyAdamD_l1_coverage_report.yaml`（仅有 L0 coverage report）；TEST.md §3 引用 L1 两两覆盖 78.03% 但无对应机器证据文件 | — | ST 工程补出 L1 coverage report（或 TEST.md §3 标注该数值来自运行期日志），保证 78.03% 可追溯 |
| TEST-SPEC-4 | MED | L0/L1 CSV 的 `precision_tolerances` / `absolute_precision` 两列为空（实测）；逐 dtype 阈值仅落在 TEST.md §8 文档，未嵌入用例行 | `numerical_tolerance.per_dtype` | ST 工程执行期须按 dtype 从 §8/spec 注入 rtol/atol（fp32=1.22e-04 / fp16=9.77e-04 / bf16=7.81e-03）；非 TEST.md 设计缺陷，仅工程提醒 |
| TEST-COV-1 | LOW | TEST.md §5 分布计数与实测 CSV 不符：dtype L1 标 168/139/194（fp32/fp16/bf16），实测 153/151/197；nesterov L1 标 false=234/true=266，实测 false=267/true=234（数值偏差且 True/False 标注互换） | — | 修订 §5 计数为实测值；不影响覆盖结论（三 dtype 均 >150、两分支均 >230，分布均衡） |
| TEST-SPEC-3 | LOW（已声明，非缺陷） | §6/§7/§12 deferred 项：rank=0、grad NaN、精确 [1] 标量退化、grad=0 定点、rank=8 上限 | `boundary_conditions[]` / `extreme_inputs[]` | 确认上述 ◐ 项进入 1.5 ST 工程开发的定点用例清单（TEST.md 已以 ◐ + "ST 工程显式补" 明确标注，追溯链完整，可接受） |

---

## 重点核查结论（应主 Agent 要求）

1. **TEST-SPEC-1 + 强制章节**：TEST.md §2 为标题即「spec.yaml 测试映射（强制章节）」，14 个 spec-owned 字段逐行映射到设计承接位置。**满足 T4，不触发 ❌**。
2. **最易误用 5 字段是否直取 spec.yaml**：
   - `dtype_policy.supported_combinations` → §5 + C-DTYPE-001..012 ✓
   - `outputs[].shape_rule`（同形/原地） → §5 + IMPLICIT-SHAPE-* ✓
   - `numerical_tolerance.per_dtype` → §8 三档阈值逐字对齐 spec（fp32 1.22e-04 / fp16 9.77e-04 / bf16 7.81e-03，metric=max_relative）✓
   - `boundary_conditions[]` → §6 逐项 ✓
   - `extreme_inputs[]` → §7 逐项 ✓
   全部直取 spec，无重新解释、无第二真值源。
3. **覆盖度**：dtype 三档 × useNesterov 两分支 6 组合 L0/L1 全覆盖（实测计数见上）；boundary（grad=0/epsilon 极小/(1-β1_power)≈1/空 tensor/不同 rank）齐备；extreme（NaN）以声明式补充覆盖；L2 异常 null_input/shape_mismatch/dtype_not_supported 齐备。
4. **精度阈值来源 + golden v_new**：§8 阈值来自 `spec.numerical_tolerance.source = ops-precision-standard/float_compute_community.md` 锁定值；§4 golden 两分支分母均用更新后 **v_new**（`np.sqrt(v_new)`），并明确修正现有 `optim/apply_adam_d/tests/assets/golden.py:69` 的 `v_hat` 未定义笔误（已核验该文件第 69 行确为 `np.sqrt(v_hat)`，会触发 NameError；nesterov 分子 `m_hat` 定义正确，与 spec 一致）。**无 v_hat 误用进入 golden 判据**。
5. **无 aclnn → 图模式路径**：REQUIREMENTS §3/§5 确认无 aclnn L2 接口；TEST.md §1 走 GE/GEIR 图模式，参考 `examples/test_geir_apply_adam_d.cpp`（已核验该文件存在）。路径合理。
6. **rank=0 / NaN 黑盒缺口处理**：两项确属黑盒随机生成器固有不可生成（rank0 被纠正为 rank1；NaN 入值域池会污染 matches_oracle）。TEST.md §6#3、§7#4、§12 均以 ◐ 标注并明示"ST 工程显式补 1 例"，**缺口处理可接受、追溯链清晰**，下游 1.5 ST 工程承接即可闭环。

**CP2 阻断判定**：oracle `absent=true` 已按规则显式声明替代 golden 来源（TEST-SPEC-5 通过，不阻断 CP2）。无 HIGH 问题、无 spec-owned 冲突。**评审通过，可进入 CP2。**
