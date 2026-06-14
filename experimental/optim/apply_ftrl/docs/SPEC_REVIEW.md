# ApplyFtrl spec 自审报告（1.2.5R）

**状态**: ✅通过

**spec.yaml 路径**: experimental/optim/apply_ftrl/docs/spec.yaml
**REQUIREMENTS.md 路径**: experimental/optim/apply_ftrl/docs/REQUIREMENTS.md

> 自动执行场景（scene: spec-review），只读评审、不修改 spec.yaml。对 13 条 SPEC-\* 条款逐项对照
> spec ↔ REQUIREMENTS 中机器可判的项。9-stage 已全 PASS 为本次评审前置。

## 关键映射决策确认（1.2.5 → 1.2.5R）

下列映射经评审确认为 **必要映射、非语义偏移**：

| 决策 | 评审确认 |
|------|---------|
| `op.category = elementwise`（而非目录域名 optim） | ✓ optim 不在 spec schema category 受控枚举内；Elementwise 范式对应 category=elementwise；REQUIREMENTS §4.1 锁定范式=Elementwise。必要映射。 |
| `outputs` 的 shape_rule/dtype_rule RHS 引用 `grad`（而非同名 var/accum/linear） | ✓ 规避 output slot 覆盖同名 input；`global_constraints` 锁定 `var.shape==accum.shape==linear.shape==grad.shape` 同 shape/同 dtype（REQUIREMENTS §4.2/§5.3）。语义等价。 |
| `reference_oracle.absent=true` | ✓ ApplyFtrl 无单一 torch/numpy callable、无 CANN 已部署 aclnn（TF/GE 融合优化器）；语义由 formula（stage 8 跑通）+ invariants + boundary/extreme 覆盖；CPU golden 按 formula 在 fp64/fp32 实现（REQUIREMENTS §4.4）。 |
| 性能(§7)/workspace(§8.2)/CANN 版本(§2) 暂缓写入 spec | ✓ v1 schema（顶层 additionalProperties: false）未定义 performance_baseline/performance_budget/interface_binding；继续由 REQUIREMENTS 承载。 |

## 13 条 SPEC-\* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---------|------|-------------|------------------|------------|
| SPEC-CHIP-1     | ✓ | `op.platform_constraints.supported_chips: [Ascend910B]` | §2 芯片号 ascend910b（DAV_2201）；§2 注「仅新增 ascend910b」 | `{Ascend910B} ⊆ {ascend910b}` 成立。§2 虽列 Atlas A2/A3 系列，但显式芯片号=ascend910b 且任务范围注明仅 ascend910b，spec 正确收敛为子集，arch35/ascend950 不在本任务范围。 |
| SPEC-DAV-1      | ⚠ | v1 暂缓（spec 无 dav_macros 字段） | §2 编译宏 DAV_2201 / `__NPU_ARCH__=2201` / arch22 | `dav_macros` 尚未纳入 op-spec.json schema，由 REQUIREMENTS §2 + 后续 DESIGN 承载。非阻塞。 |
| SPEC-DTYPE-1    | ✓ | `dtype_policy.supported_combinations` 输入 dtype 集 = {bfloat16, float16, float32} | §4.3 fp16/fp32/bfloat16 | 集合相等。3 行 combination（全 bf16 / 全 fp16 / 全 fp32），8 输入同 dtype、无混合精度入参，与 §4.3「所有 8 个输入与输出 dtype 必须严格一致」吻合。 |
| SPEC-DTYPE-2    | ✓ | 8 个 inputs[].dtype_set 均为 [bfloat16, float16, float32] | §4.3 数据类型支持 | 集合包含（覆盖）成立。 |
| SPEC-IO-1       | ✓ | inputs=8（var/accum/linear/grad/lr/l1/l2/lr_power）；outputs=3（var/accum/linear） | §4.2 输入8个 + §5.2 ACLNN 参数列表 | 输入数量=8、名字逐一对齐 ACLNN（varRef→var, accumRef→accum, linearRef→linear, grad, lr, l1, l2, lrPower→lr_power）。输出 3 个对应 §4.2「原地更新语义」中 var/accum/linear 三 Ref Tensor（GE proto 仅声明 1 端口 var，accum/linear 经 input ref 原地写回，spec 用 3 outputs 表达此语义），名字对齐。 |
| SPEC-ARG-1      | ⚠ | v1 暂缓（spec 无 interface_binding.arg_order） | §4.2/§5.2 入口签名顺序 var→accum→linear→grad→lr→l1→l2→lr_power | `interface_binding.arg_order` 尚未纳入 schema；参数顺序由 REQUIREMENTS §4.2/§5.2 + DESIGN 承载。非阻塞。 |
| SPEC-ERROR-1    | ✓ | `op.error_codes: [null_input, dtype_not_supported, shape_mismatch]` | §5.3 约束（dtype 必须一致 / shape 必须一致）；§8 约束 | spec 错误码 ⊇ REQUIREMENTS 显式的可报错条件：dtype 不一致→dtype_not_supported、shape 不一致→shape_mismatch。值域前置条件（accum≥0、lr≠0）§8.1 明确「调用方保证、算子内不做运行时校验」⇒ 不需错误码。备注（咨询性）：§5.3「use_locking 仅 false；true 不支持」未单列错误码，属 attribute 约束（spec attributes.use_locking machine_constraint={kind:bool}），不阻塞。 |
| SPEC-PERF-1     | ⚠ | v1 暂缓（spec 无 performance_baseline） | §7 软目标 ≤0.6×基线、msprof/ATK 测量 | `performance_baseline` 尚未纳入 schema；由 REQUIREMENTS §7 承载（软目标、不阻断）。非阻塞。 |
| SPEC-RES-1      | ⚠ | v1 暂缓（spec 无 performance_budget） | §8.2 workspace 16MB / UB 192KB / 32B 对齐 | `performance_budget` 尚未纳入 schema；由 REQUIREMENTS §8.2 + DESIGN 承载。非阻塞。 |
| SPEC-FORMULA-1  | ✓ | `math_semantics.formula` 引用 var/accum/linear/grad/lr/l1/l2/lr_power | §4.1 数学公式（8 输入全参与） | formula 字符串包含全部 8 个 input name：var（linear_t / var=）、accum、linear、grad、lr、l1（sign*l1, abs>l1）、l2（2.0*l2）、lr_power（**(-lr_power)）。 |
| SPEC-PARADIGM-1 | ✓ | `op.paradigms: [Elementwise]`；`category: elementwise` | §4.1 范式=Elementwise | category=elementwise 隐含 Elementwise；与 REQUIREMENTS 暗示范式集合差为空。无遗漏修饰范式（无 Reduction/广播跨核依赖；scalar 广播由 broadcast.kind=numpy 表达）。 |
| SPEC-LIFECYCLE-1| ✓ | `op.lifecycle: experimental` | 仓规划 experimental/optim/apply_ftrl/；SoC 扩展任务 | experimental 与 REQUIREMENTS 落地路径、任务性质（experimental 先行）匹配。 |
| SPEC-INTERFACE-1| ⚠ | v1 暂缓（spec 无 interface_binding） | §5（aclnn 派生，非已部署）/§6（GE IR） | `interface_binding.*` 尚未纳入 schema；接口绑定由 REQUIREMENTS §5/§6 + DESIGN 承载。非阻塞。 |

## 统计

- 条款总数: 13 | ✓ 通过: 8 | ⚠ 关注（非阻塞，均为 v1 schema 暂缓字段）: 5 | ❌ 失败: 0
- ⚠ 全部来自「v1 schema 未纳入字段」（SPEC-DAV-1 / SPEC-ARG-1 / SPEC-PERF-1 / SPEC-RES-1 / SPEC-INTERFACE-1），对应信息由 REQUIREMENTS + 后续 DESIGN 承载，符合输入字段所有权约定，不构成 spec ↔ REQUIREMENTS 语义冲突。

## 问题清单

无 ❌ 失败条款。无需回 1.2.5（spec-generation）修订。

### 咨询性提示（非阻塞，供 1.3 设计参考）

1. **use_locking=true 行为**：REQUIREMENTS §5.3/§8.4「仅 false，true 不支持」未在 spec.op.error_codes 单列错误码。属 attribute 约束（spec 已用 `attributes.use_locking.machine_constraint: {kind: bool}` 表达），不影响 L0 数学语义，1.3/1.4 在接口校验层落实即可。
2. **Power 实现路线 / bf16 scalar cast 限制 / UB 预算**（REQUIREMENTS §4.1/§8.4/§8.2 风险点）为实现侧约束，不属 spec L0 字段，留待 1.3 方案设计经 API 验证落地。
