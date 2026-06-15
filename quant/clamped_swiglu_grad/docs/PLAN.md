# ClampedSwigluGrad 迭代执行计划

## 迭代一：基础路径（无可选输入，FP32 dtype，无 clamp）

- 输入：gradOutput(FP32) + x(FP32)，weightOptional=None，yOrigin=None，groupIndexOptional=None，clampLimitOptional=None
- 前向分解：仅 F3–F5（无 clamp，m_{x0}≡1, m_{x1}≡1, m_r≡1）
- 梯度公式：
  - dg = grad_output · silu'(g̃) · ũ （w_t=1, m_{x0}=1, m_r=1）
  - du = grad_output · f （m_{x1}=1, m_r=1）
  - silu'(g̃) = s + f − f·s 数值改写
- gradX 输出，不计算 gradWeightOptional
- 验收：FP32 精度验证通过（rtol=1e-4, atol=1e-4）

## 迭代二：clamp mask + 开区间约定 + 多 dtype

- clampLimitOptional 传入：启用 F1/F2 clamp mask
- m_{x0} = I(g < c) 开区间（FP32 CompareScalar，禁止 BF16 比较）
- m_{x1} = I(-c < u < c) 开区间（FP32 CompareScalar）
- 编译期剪枝：`if constexpr(HAS_CLAMP)` 控制 mask 子图
- BF16/FP16 dtype：Cast 流水线（输入→FP32 计算→输出 Cast 回原 dtype）
- 验收：
  - 开区间边界验证（g=c → m_{x0}=0, u=±c → m_{x1}=0）
  - BF16/FP16 精度验证（BF16: rtol=2e-3, FP16: rtol=1e-3）
  - clamp 缺省路径与迭代一结果一致

## 迭代三：weight 路径 + gradWeight 输出 + groupIndex mask

- weightOptional 不为空：w_t = weight，计算 gradWeightOptional；需同时提供 yOrigin
- grad_weight = Σ(grad_output · yOrigin) along hidden 维 — **不含 m_{x0}/m_{x1} mask**
- 新增 weightQueue、gradWeightQueue Buffer
- groupIndexOptional：m_r mask，仅前 trunc 行梯度非零
- 确定性计算：workspace 二阶段 reduce（当 num_block_h > 1）
- 验收：
  - gradWeightOptional 精度验证（FP32: rtol=1e-4）
  - grad_weight 不含 m_{x0}/m_{x1} 验证
  - groupIndex 场景验证
  - 确定性验证（相同输入 → 相同 gradWeightOptional）

## 迭代四：yOrigin 优化 + 双缓冲 + 全功能覆盖 + 性能优化

- yOrigin 优化：从 yOrigin 恢复部分中间值（f = silu(g̃)），减少重算；gradWeight 直接使用 yOrigin
- 双缓冲流水线优化（DB=2 for gradOutput/x input queues）
- 性能目标验证：Vector ≥ 65%, HBM带宽 ≥ 75%（T≥2048, H≥2048）
- 延迟目标：相比 PyTorch autograd 串行实现加速 ≥ 1.5×
- UB 预算核算：单核 ≤ 248 KB
- 全组合验证：所有 dtype × 有/无 clamp × 有/无 weight × 有/无 groupIndex × 有/无 yOrigin
- DAV_3510 (Ascend910PR/Ascend950DT) 平台验证

## 迭代结果判定

| 迭代 | 通过条件 | 回退条件 |
|------|----------|----------|
| 一 | FP32 基础路径精度通过 | 修复公式/Cast 后重跑 |
| 二 | 开区间边界 + 多 dtype 精度通过 | 修复 mask/CompareScalar 后重跑 |
| 三 | grad_weight + groupIndex + 确定性通过 | 修复 reduce/workspace 后重跑 |
| 四 | 性能达标 + 全组合覆盖通过 | 优化流水线/UB 后重跑 |