# 模型场景与数学背景

## 概述

GlobalLpPool（全局 Lp 池化）是一种全局池化操作，对输入张量的空间维度进行 Lp 范数归约。其数学定义为：

$$y = \left(\sum |x|^p\right)^{1/p}, \quad \text{keepdims=True}$$

其中 $p$ 为 Lp 范数的指数（默认 $p=2$，即 L2 范数），空间维度被归约为 1。该算子兼容 ONNX GlobalLpPool 算子。

## 数学背景

### Lp 范数

Lp 范数是向量范数的推广，定义为：

$$\|x\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}$$

当 $p=1$ 时为 L1 范数（绝对值之和），$p=2$ 时为 L2 范数（欧几里得范数），$p \to \infty$ 时逼近最大值范数。

在 GlobalLpPool 中，对每个通道 $c$ 的空间维度独立计算 Lp 范数：

$$y_{n,c} = \left(\sum_{h,w} |x_{n,c,h,w}|^p\right)^{1/p}$$

### 与相关算子的关系

- **GlobalAveragePool**：当 $p=1$ 时，GlobalLpPool 退化为 GlobalAveragePool 的分子部分（缺少除以元素个数的步骤）。
- **GlobalLpNorm**：在 PyTorch 中，`F.lp_pool` 实现了 Lp 池化，但包含额外的归一化（除以 kernel_size）。
- **ReduceSum + Power**：GlobalLpPool 可分解为 PreElewise(|x|^p) → ReduceSum → PostElewise(^(1/p)) 三步。

### 数值特性

- **$p=1$ 路径**：仅需 Abs 操作，无指数运算，精度最高。
- **$p=2$ 路径**：仅需 Mul (x*x) 操作，避免 Abs+Pow 链，精度较高。
- **通用 $p$ 路径**：需 Abs → Ln → Muls(p) → Exp 链实现 $|x|^p$，数值精度受 Ln/Exp 影响。
  - 当 $|x|=0$ 时，$\ln(0) = -\infty$，Exp 后为 0，结果正确但需注意 NaN 传播。
  - 当 $|x|$ 极大时，$|x|^p$ 可能溢出（fp16 尤其敏感）。

## 典型模型场景

### 场景 1：特征提取网络中的全局池化

在 CNN 分类网络中，GlobalLpPool 可作为全局池化层替代 GlobalAveragePool，使用 L2 范数聚合空间特征。

| 项 | 说明 |
|:---|:---|
| 输入 | 4D (NCHW) 特征图，如 [1, 64, 32, 32] |
| 属性 | p=2.0 (L2 范数) |
| 输出 | [N, C, 1, 1] 全局特征向量 |
| 计算逻辑 | 对每个通道的 H×W 空间维度计算 L2 范数 |

### 场景 2：3D 医学图像处理

在 3D 卷积网络中处理体数据（如 CT/MRI），GlobalLpPool 对 5D 输入的空间维度进行归约。

| 项 | 说明 |
|:---|:---|
| 输入 | 5D (NCD0D1D2) 体数据，如 [1, 32, 4, 8, 8] |
| 属性 | p=2.0 |
| 输出 | [N, C, 1, 1, 1] |
| 计算逻辑 | 对 D0×D1×D2 空间维度计算 Lp 范数 |

### 场景 3：稀疏特征正则化

使用 L1 范数（p=1）进行全局池化，鼓励特征稀疏性，用于正则化场景。

| 项 | 说明 |
|:---|:---|
| 输入 | 4D (NCHW) 特征图，如 [2, 32, 4, 4] |
| 属性 | p=1.0 (L1 范数) |
| 输出 | [N, C, 1, 1] |
| 计算逻辑 | 对空间维度取绝对值后求和 |

## 调用方式建议

- **推荐场景**：特征提取网络的全局池化层，需要 L2 或 L1 范数聚合空间特征时使用。
- **不推荐场景**：需要可学习参数的池化（应使用 AdaptiveAvgPool + 后续 FC）；需要非固定 kernel 的局部池化（应使用 LpPool）。
- **参数建议**：默认 p=2.0 适用于大多数场景；p=1.0 适用于稀疏正则化；p>2 时注意 fp16 溢出风险。

## 总结

GlobalLpPool 是一个 Reduction 类算子，核心计算链为 PreElewise(|x|^p) → ReduceSum → PostElewise(^(1/p))。支持 4D (NCHW) 和 5D (NCD0D1D2) 输入，空间维度归约为 1（keepdims=True）。算子对 p 值有快速路径优化（p=1 走 Abs，p=2 走 Mul，其余走 Abs→Ln→Muls→Exp 通用链）。
