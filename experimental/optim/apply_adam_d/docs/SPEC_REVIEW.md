# ApplyAdamD spec.yaml 自审报告（1.2.5R）

**状态**: ✅通过

**spec.yaml 路径**: experimental/optim/apply_adam_d/docs/spec.yaml
**REQUIREMENTS.md 路径**: experimental/optim/apply_adam_d/docs/REQUIREMENTS.md

**结论**: 13 条 SPEC-* 条款中 8 条机器可判项全 ✓，5 条为 v1 schema 暂缓项（⚠ 非阻塞，由 REQUIREMENTS / DESIGN 承载）；无 ❌。spec 与 REQUIREMENTS 在 spec-owned 字段（芯片 / dtype / IO / 错误码 / formula / paradigm / lifecycle）上一致，无冲突。

> 本场景只读、只评审，不修改 spec.yaml（R1）。修订（若需）由 scene: spec-generation 执行。

---

## 13 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---------|------|-------------|-------------------|------------|
| SPEC-CHIP-1   | ✓ | `op.platform_constraints.supported_chips = [Ascend910B]` | §2 运行环境：Atlas A2 训练/推理系列，芯片号 Ascend910B（实测 910B3，dav-2201） | `[Ascend910B] ⊆ {Ascend910B}`，子集关系成立；与 chip_registry.yaml 对齐（Ascend910B→DAV_2201，supported_dtypes 含 bf16/fp16/fp32）|
| SPEC-DAV-1    | ⚠ | v1 暂缓（spec 无 `dav_macros` 字段） | §2 编译宏架构 DAV_2201（arch22） | schema 顶层 `additionalProperties:false`，`dav_macros` 未纳入 op-spec.json；DAV 宏由 REQUIREMENTS §2 / DESIGN 承载。非阻塞 |
| SPEC-DTYPE-1  | ✓ | `dtype_policy.supported_combinations` 输入 dtype 集 = {float32, float16, bfloat16}（3 组合，各组合 10 输入均同 dtype） | §4.3 数据类型支持：{BFLOAT16, FLOAT16, FLOAT}（int8 不支持）；§4.1 取舍说明以 {BF16,FLOAT16,FLOAT} 为准 | 集合相等：`{fp32,fp16,bf16} == {bf16,fp16,fp32}` ✓ |
| SPEC-DTYPE-2  | ✓ | 全部 10 个 `inputs[].dtype_set = [bfloat16, float16, float32]` | §4.2/§4.3 全部输入与 var 同 dtype，三档 {bf16,fp16,fp32} | 集合包含：每个 input.dtype_set ⊇ 需求三档 ✓ |
| SPEC-IO-1     | ✓ | inputs=10 `[var,m,v,beta1_power,beta2_power,lr,beta1,beta2,epsilon,grad]`；outputs=3 `[var,m,v]` | §5 明确**无 aclnn 接口**；以 §6 IR 定义 / §4.2 IO 规格为准（10 输入 / 3 输出，名字顺序一致） | 数量 + name 集合完全对齐。备注：§5 无 ACLNN 参数列表（aclnn_exclude 图模式算子），对齐基准取 §6 `REG_OP(ApplyAdamD)` 的 10in/3out，与 spec 逐名一致 ✓ |
| SPEC-ARG-1    | ⚠ | v1 暂缓（spec 无 `interface_binding.arg_order`） | §6 IR 输入顺序 var..grad | `interface_binding.*` 未纳入 schema；arg 顺序由 REQUIREMENTS §6 / DESIGN 承载。非阻塞 |
| SPEC-ERROR-1  | ✓ | `op.error_codes = [null_input, shape_mismatch, dtype_not_supported]` | §4.2 约束：非同形/标量 GetShapeSize()!=1 → tiling 校验失败；dtype 与 var 不一致 → GRAPH_FAILED。§8 无独立错误码枚举 | 三者均在 error_code_enum.yaml 受控集内；REQUIREMENTS 未独立枚举错误码，spec 集合 ⊇ §4.2 隐含失败类（shape_mismatch、dtype_not_supported）+ null_input 兜底，`⊇` 成立 ✓ |
| SPEC-PERF-1   | ⚠ | v1 暂缓（spec 无 `performance_baseline`） | §7 性能要求：端到端 ≤0.6× builtin 基线，msprof/ATK 测量，≥8 组合 | `performance_baseline` 未纳入 schema；性能软目标由 REQUIREMENTS §7 / DESIGN 承载。非阻塞（§7 自身亦为软目标非门禁）|
| SPEC-RES-1    | ⚠ | v1 暂缓（spec 无 `performance_budget`） | §8.2 资源约束：仅系统预留 workspace，核数 GetCoreNumAiv() 动态，32B 对齐 | `performance_budget` 未纳入 schema；资源约束由 REQUIREMENTS §8.2 / DESIGN 承载。非阻塞 |
| SPEC-FORMULA-1| ✓ | `math_semantics.formula` 引用 lr/beta2_power/beta1_power/m/beta1/grad/v/beta2/epsilon/var + use_nesterov | §4.1 数学公式（lr_t / m_new / v_new / var_new 双分支） | 逐项核对：10 个 input name（var,m,v,beta1_power,beta2_power,lr,beta1,beta2,epsilon,grad）全部出现在 formula；nesterov 分支用 use_nesterov 属性，分母 `epsilon+sqrt(v)` 用更新后 v_new（CP1 定稿一致）✓ |
| SPEC-PARADIGM-1| ✓ | `op.category = elementwise`，`op.paradigms = [Elementwise]` | §4.1 范式 Elementwise（同形张量 + 标量参数，逐元素独立计算）；§9 难度 Level 2 多输入 Elementwise | category=elementwise 隐含必含 Elementwise，spec 已含；REQUIREMENTS 无额外修饰范式（无 Reduction/NumericalStable 等），集合差为空 ✓ |
| SPEC-LIFECYCLE-1| ✓ | `op.lifecycle = deprecated` | §1 原型标注 "DEPRECATED. Please use ApplyAdam instead"；§8.4 算子已被原型标注 deprecated | 字符串匹配：deprecated ↔ deprecated ✓ |
| SPEC-INTERFACE-1| ⚠ | v1 暂缓（spec 无 `interface_binding`） | §5（无 aclnn）/ §6（GE IR REG_OP(ApplyAdamD)，DynamicShape/DynamicRank 支持）| `interface_binding.*` 未纳入 schema；接口绑定由 REQUIREMENTS §5/§6 / DESIGN 承载。非阻塞 |

---

## 统计

- **机器可判条款**: 8 条（CHIP-1, DTYPE-1, DTYPE-2, IO-1, ERROR-1, FORMULA-1, PARADIGM-1, LIFECYCLE-1）→ 全 ✓
- **v1 schema 暂缓条款**: 5 条（DAV-1, ARG-1, PERF-1, RES-1, INTERFACE-1）→ ⚠（非阻塞，由 REQUIREMENTS/DESIGN 承载）
- **❌ 失败条款**: 0

## 问题清单

无（无 ❌ 条款）。

## 备注（非阻塞，供 1.3/1.4 关注）

1. **§4.1 golden.py nesterov 笔误**：REQUIREMENTS §4.1 / §10 标记现有 `optim/apply_adam_d/tests/assets/golden.py` 第 69 行 nesterov 分支误用未定义变量 `v_hat`，须在 1.4 测试设计阶段修正为 `np.sqrt(v_new)`。spec.formula 已正确使用更新后 v（`epsilon + np.sqrt(v)`，v 已被前一语句更新为 v_new），与 CP1 定稿一致——spec 侧无问题，仅提示下游测试落地时勿照搬旧 golden。
2. **§5 无 aclnn**：SPEC-IO-1 对齐基准取 §6 IR 定义而非 §5 ACLNN 列表（本算子 aclnn_exclude 图模式），属合理；下游 DESIGN/测试不应臆造两段式 aclnn 原型。
