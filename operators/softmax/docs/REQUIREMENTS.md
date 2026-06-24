# Softmax 算子需求分析

## 1. 功能描述

沿指定维度对输入张量计算 Softmax 归一化。

**基本公式**：
$$y_i = \frac{\exp(x_i)}{\sum_j \exp(x_j)}$$

**数值稳定版（内部实现）**：
$$y_i = \frac{\exp(x_i - \max(x))}{\sum_j \exp(x_j - \max(x))}$$

其中求和沿 `dim` 指定的维度进行，max 为沿 `dim` 维度的切片最大值。

**应用场景**：
- 分类模型输出层，将 logits 转换为概率分布
- 注意力机制中计算注意力权重
- 强化学习策略概率输出

## 2. 输入输出规格

| 参数 | 类型 | 必需 | 描述 |
|------|------|------|------|
| x | Tensor | 是 | 输入张量，ND 格式，任意 rank |
| dim | int64 | 是（默认 -1） | 计算 Softmax 的维度，支持负数索引 |
| y | Tensor | 输出 | 输出张量，shape/dtype 与 x 相同 |

## 3. 支持数据类型

| x dtype | y dtype |
|---------|---------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

## 4. 精度要求

采用生态算子精度标准（MERE/MARE）：

**误差定义**：
- MERE = avg(|actual - golden| / (|golden| + 1e-7))
- MARE = max(|actual - golden| / (|golden| + 1e-7))

| 数据类型 | MERE 阈值 | MARE 阈值 |
|----------|-----------|-----------|
| float16 | 2^-10 ≈ 9.77e-4 | 10 × 2^-10 ≈ 9.77e-3 |
| float32 | 2^-13 ≈ 1.22e-4 | 10 × 2^-13 ≈ 1.22e-3 |
| bfloat16 | 2^-7 ≈ 7.81e-3 | 10 × 2^-7 ≈ 7.81e-2 |

## 5. 芯片类型

- **目标芯片**：ascend950 (Ascend950PR)
- **CANN 版本**：cann-9.1.0

## 6. 支持范围

| 参数 | 范围 | 备注 |
|------|------|------|
| x 维度数 (rank) | 1 ~ 8 | cases 实测 2~5 维 |
| x 各维度大小 | 1 ~ 2097152 | cases 实测 2~1000003 |
| dim | [-rank, rank-1] | 支持负数索引 |

## 7. 算子特殊行为

与 `torch.nn.functional.softmax` 保持一致（均源自 `x - max(x)` 重整）：

1. **切片含任意 +inf**：整切片输出 NaN（inf - inf = NaN 沿切片传播）
2. **切片全为 -inf**：整切片输出 NaN（max = -inf, -inf - (-inf) = NaN）
3. **切片含 -inf 与有限元素**：-inf 位置输出 0，有限元素按正常归一化
4. **切片含 NaN**：整切片输出 NaN

## 8. 可行性评估

- **参考实现**：
  - CANN 内置 `aclnnSoftmax` API（$ASCEND_HOME_PATH/include/aclnnop/aclnn_softmax.h）
  - ops-nn 仓库 `activation/softmax_v2/` 有已验证的 Ascend C 实现
  - cann-bench `examples/aclnn_launch_example/` 提供完整 ACLNN 注册框架
- **技术路径**：
  - ACLNN L2 API：两段式调用 `aclnnSoftmaxGetWorkspaceSize` + `aclnnSoftmax`
  - L0 API：通过 `ADD_TO_LAUNCHER_LIST_AICORE` 注册自定义 Kernel
  - Tiling：在 host tiling 解析 axes 属性，计算 outer/dim/inner 三段切分
  - Kernel：使用 Ascend C 向量指令实现 softmax（ReduceMax → Sub → Exp → ReduceSum → Muls）
- **难度评估**：中等
  - 需要处理 bf16 在 Ascend950 上的向量指令限制
  - 需要处理非末维度（dim != -1）的内存 layout
  - 需要处理特殊值（inf/nan）的边界情况
- **验收目标**：cann-bench 20 个用例全部精度通过
