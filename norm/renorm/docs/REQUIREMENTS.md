# renorm 算子需求分析文档

## 1. 算子功能描述

renorm 算子对输入张量沿指定维度进行重归一化。沿 `dim` 维度将输入张量切片为子张量，对每个子张量计算 p-范数，若 p-范数超过 `maxNorm` 则缩放该子张量使其 p-范数等于 `maxNorm`；若 p-范数不超过 `maxNorm` 则保持不变。

## 2. 数学公式

### 2.1 核心公式

$$
output_i = \left\{
\begin{aligned}
input_i, & \quad ||input_i||_p \le maxNorm \\
\frac{input_i}{max(||input_i||_p, eps)} \cdot maxNorm, & \quad ||input_i||_p > maxNorm
\end{aligned}
\right.
$$

其中 $i$ 为沿 `dim` 维度切片的子张量。

### 2.2 p-范数计算

$$
||input_i||_p = \left\{
\begin{aligned}
count\_nonzero(input_i), & \quad p = 0 \\
\sqrt[p]{reduce\_sum(|input_i|^p)}, & \quad p > 0 \text{ 且 } p \neq inf \\
max(|input_i|), & \quad p = inf
\end{aligned}
\right.
$$

其中 `p = 0` 时，范数为子张量中非零元素个数（0-范数语义）。

### 2.3 eps 说明

为防止除零，当 p-范数接近 0 时使用 `max(norm, eps)` 作为分母。eps 取一个极小正数（如 1e-12）。

## 3. 输入输出规格

### 3.1 aclnnRenorm

| 参数 | 类型 | 输入/输出 | 描述 | 约束 |
|------|------|-----------|------|------|
| self | aclTensor* | 输入 | 输入张量 | FLOAT32/FLOAT16/BFLOAT16, ND格式, 2-8维, 支持非连续 |
| p | aclScalar* | 输入 | 范数幂次 | p >= 0, FLOAT32 |
| dim | int64_t | 输入 | 指定维度 | [-ndim, ndim-1] |
| maxNorm | aclScalar* | 输入 | 最大范数值 | maxNorm >= 0, FLOAT32 |
| out | aclTensor* | 输出 | 输出张量 | 与self同dtype同shape, 支持非连续 |

### 3.2 aclnnInplaceRenorm

| 参数 | 类型 | 输入/输出 | 描述 | 约束 |
|------|------|-----------|------|------|
| selfRef | aclTensor* | 输入/输出 | 输入兼输出张量 | FLOAT32/FLOAT16/BFLOAT16, ND格式, 2-8维, 支持非连续 |
| p | aclScalar* | 输入 | 范数幂次 | p >= 0, FLOAT32 |
| dim | int64_t | 输入 | 指定维度 | [-ndim, ndim-1] |
| maxNorm | aclScalar* | 输入 | 最大范数值 | maxNorm >= 0, FLOAT32 |

## 4. 支持数据类型

| 数据类型 | aclnnRenorm | aclnnInplaceRenorm |
|----------|-------------|---------------------|
| FLOAT32 | ✅ | ✅ |
| FLOAT16 | ✅ | ✅ |
| BFLOAT16 | ✅ | ✅ |

> A5 (dav-3510) 平台全部支持以上三种数据类型。

## 5. 精度要求

| 输入dtype | atol | rtol | 参考基准 |
|-----------|------|------|----------|
| FLOAT32 | 2^-14 (≈6.1e-5) | 2^-14 | PyTorch torch.renorm |
| FLOAT16 | 2^-11 (≈4.9e-4) | 2^-11 | PyTorch torch.renorm |
| BFLOAT16 | 2^-9 (≈1.95e-3) | 2^-9 | PyTorch torch.renorm |

## 6. 芯片类型

- 目标架构：A5 (dav-3510 / Ascend 910B5)
- 需要使用 A5 Vector 指令集实现
- 条件编译宏：`__DAV_3510__`

## 7. Shape 约束

- 输入维度范围：[2, 8]
- 支持非连续 Tensor
- 支持空 Tensor（元素数为 0）

## 8. 特殊场景

| 场景 | 处理方式 |
|------|----------|
| p = 0 | 范数为非零元素个数（0-范数），按 count_nonzero 语义处理 |
| p = inf | 使用 max(|x|) 作为范数 |
| maxNorm = 0 | 所有输出为 0 |
| norm <= maxNorm | 不缩放，输出等于输入 |
| 空张量 | 直接返回空张量 |
| 非连续张量 | 需按 strides 正确访问 |

## 9. 错误码

| 错误码 | 值 | 触发条件 |
|--------|------|----------|
| ACLNN_ERR_PARAM_NULLPTR | 161001 | self/p/maxNorm/out 为空指针 |
| ACLNN_ERR_PARAM_INVALID | 161002 | dtype不支持、shape不一致、dtype不一致、p<0、dim越界、maxNorm<0、维度不在[2,8] |

## 10. 可行性评估

- **计算可行性**：renorm 核心操作为 Abs + Power + ReduceSum + Power(1/p) + Compare + Div + Mul，均为 A5 Vector 标准指令，完全可行
- **性能可行性**：核心瓶颈在 ReduceSum 沿 dim 维度的归约，需合理 Tiling 切分以优化 UB 利用率
- **精度可行性**：FLOAT32 精度可满足 atol=1e-5 要求；FLOAT16/BFLOAT16 需注意中间计算（如 Power、ReduceSum）应在 FLOAT32 下完成以保证精度

## 11. aclnnAPI 接口列表

| API | 功能 | 版本 |
|-----|------|------|
| aclnnRenormGetWorkspaceSize | 获取 workspace 大小 | 9.1 |
| aclnnRenorm | 执行 renorm 计算 | 9.1 |
| aclnnInplaceRenormGetWorkspaceSize | 获取 workspace 大小（原地） | 9.1 |
| aclnnInplaceRenorm | 执行 renorm 原地计算 | 9.1 |
