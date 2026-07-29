# ISSUE-008 — grad_scale 反缩放除法无零值/特殊值守卫（SEC-2.3 / TOPK-6）

**状态**: 记录不修（A2/A3 基线既有、A5 刻意对齐；按 ISSUE-004 先例延后）
**发现阶段**: 阶段四 4.2a 全量代码检视（组3 MED、组4 LOW）
**影响**: A2/A3/A5 三实现共有（非 A5 回归）

## 问题

反缩放除法 `invGradScale = 1.0f / gradScaleValue` 中，`gradScaleValue` 直接从 GM 用户张量
`grad_scale` 读取（`GetValue(0)`），全作用域无 `==0` / nan / inf 守卫。用户传 `grad_scale=0`
→ `invGradScale=+inf` → 梯度污染为 inf；传 nan → 全链 nan 传播并回写 params_ref。

三处同源：
- `op_kernel/fused_sgd_f32.h:124-126`（MemBase fp32）
- `op_kernel/fused_sgd_f16_bf16.h:141-143`（MemBase fp16/bf16）
- `op_kernel/arch35/fused_sgd_regbase.h:92`（RegBase A5）

## 假设检验

- MemBase：SEC-2.3 + TOPK-6 各 ~72%（MED）——P3 外部输入除数无守卫 +30%、GM 值不可控 +15%、
  领域除法/特殊值 +10%；浮点除零得 inf 非整数除零 UB，等级 SUSPICIOUS。
- RegBase：~40%（LOW）——同源，与基线一致（-15% 上游等价），低于阈值。

## 溯源（git blame）

f32.h:124-126 由**原始 A2/A3 提交 `e5aeaa9c2`（nunnons2, 2026-06-23）**引入。A5 `regbase.h:92`
为**对齐 A2/A3 数学/边界基线刻意复制同一模式**（正确的一致性设计，非 A5 新缺陷）。

## 实际风险与缓解

真机 554/554 + PyTorch L0+L1 270/270 + TTK 19/19 全通过——业务约定下 grad_scale 由 PyTorch
GradScaler 传入恒为有效正标量，未触发。属外部输入契约层面而非现网崩溃点。

## 处置

符合项目既定决策（ISSUE-004 先例）：基线既有、三实现一致、超出 A5 新增范围**记录不修**。

## 修复建议（供独立整改，须三分支同步）

在读取 `gradScaleValue` 后加守卫，例如 `if (gradScaleValue == 0.0f) { invGradScale = 1.0f; }`，
或在 README/DESIGN 显式声明 grad_scale 非零/有限输入契约。三处（f32 / f16_bf16 / regbase）
须同步修改以保持一致，并回归 A2/A3。
