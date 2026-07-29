# ISSUE-007 — InferShape 中 GetIrOutputInstanceInfo 返回值未判空（SEC-3.5）

**状态**: 记录不修（A2/A3 基线既有、共享 host、超出 A5 新增范围；按 ISSUE-004 先例延后）
**发现阶段**: 阶段四 4.2a 全量代码检视（组1 SEC-3.5）
**影响**: A2/A3/A5 共享 `op_host/fused_sgd_infershape.cpp`（非 A5 回归）

## 问题

`InferShapeForFusedSgd` 与 `InferDataTypeForFusedSgd` 中，`context->GetIrOutputInstanceInfo()`
返回的 6 处指针未判空即解引用 `->GetInstanceStart()`：

- `infershape.cpp:54-56`（paramsOut/gradsOut/momentumOutInstanceInfo）→ 解引用于 :74/76/80
- `infershape.cpp:104-106`（同三指针）→ 解引用于 :109/111/113

同文件其余全部 context 返回指针（:32/35/60/62/66/75/77/81/98/101）均有
`OP_CHECK_NULL_WITH_CONTEXT`，唯这 6 处缺失，属内部一致性疏漏。

## 假设检验

自信值 85%：规范违反 SEC-3.5 +40%、同文件防御缺失对比 +30%、外部框架接口返回可能 null +15%。

## 溯源（git blame）

6 行均由**原始 A2/A3 特性提交 `e5aeaa9c2`（author nunnons2, 2026-06-23）「【特性】新增fusedSgd」**引入，
非 A5 / ISSUE-006 新增。A2/A3/A5 共享同一 infershape.cpp，行为一致。

## 实际风险

已注册算子声明 3 个 IR 输出（params/grads/momentum_buffer），index 0/1/2 恒在范围内，
`GetIrOutputInstanceInfo` 实测不会返回 null → 现网非崩溃点，属防御性加固缺口。

## 处置

符合项目既定决策（LOG.md 2026-07-28 用户裁决 ISSUE-004 先例）：基线既有、与 A2/A3 一致、
超出 A5 新增范围的共享 host 健壮性缺口**记录不修**，提请用户知悉与独立整改。

## 修复建议（供独立整改）

```cpp
auto paramsOutInstanceInfo = context->GetIrOutputInstanceInfo(OUTPUT_PARAMS_INDEX);
OP_CHECK_NULL_WITH_CONTEXT(context, paramsOutInstanceInfo);
auto gradsOutInstanceInfo = context->GetIrOutputInstanceInfo(OUTPUT_GRADS_INDEX);
OP_CHECK_NULL_WITH_CONTEXT(context, gradsOutInstanceInfo);
auto momentumOutInstanceInfo = context->GetIrOutputInstanceInfo(OUTPUT_MOMENTUM_BUFFER_INDEX);
OP_CHECK_NULL_WITH_CONTEXT(context, momentumOutInstanceInfo);
```
在 :56 与 :106 后各补三行。因属 A2/A3 共享代码，整改须同步回归 A2/A3。
