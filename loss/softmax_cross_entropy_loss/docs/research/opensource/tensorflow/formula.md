# SparseSoftmaxCrossEntropyWithLogits 算子公式（TensorFlow）

## 概述

SparseSoftmaxCrossEntropyWithLogits 是分类任务的标准损失算子（损失函数类）：对每个样本的 logits 计算归一化对数概率（log_softmax），再按类别索引取出目标类的负对数概率作为该样本损失；同时输出解析梯度（softmax - onehot）供反向传播直接复用。常见于分类网络（CNN/MLP 等）的 loss 头，与 CANN SoftmaxCrossEntropyLoss、ONNX SoftmaxCrossEntropyLoss 同族。kernel 实现为 `SparseXentEigenImpl`（Eigen 表达式模板，CPU/GPU 同源），公式直接从该实现提取。

---

## 输入输出规格

| 张量 | 形状 | 数据类型 | 含义 |
| :--- | :--- | :--- | :--- |
| features（logits）$x$ | $[B, C]$ | half / bfloat16 / float / double | 未缩放分数 |
| labels $y$ | $[B]$ | int32 / int64 | 目标类别索引，合法域 $[0, C)$ |
| loss $\ell$ | $[B]$ | 同 $x$ | 逐样本交叉熵损失 |
| backprop $g$ | $[B, C]$ | 同 $x$ | 解析梯度 $\partial \ell_i / \partial x_{ij} = \text{softmax}(x_i)_j - \mathbb{1}\{j = y_i\}$ |

无属性参数（无 ignore_index / reduction / weights；reduction 由调用方组合）。稠密对照算子 SoftmaxCrossEntropyWithLogits 的 labels 为 $[B, C]$ 概率分布，公式见"多 dtype/变体分支"一节。

---

## 数学公式

### 核心计算公式

从 `SparseXentEigenImpl::Compute`（tensorflow/core/kernels/sparse_xent_op.h:168-225）的 6 个计算步骤直接翻译。设 $x_{ij}$ 为第 $i$ 个样本第 $j$ 类的 logit，$y_i \in [0, C)$ 为其标签：

**第 1 步：行最大值**（sparse_xent_op.h:195）

$$
m_i = \max_{j=1}^{C} x_{ij}
$$

**第 2 步：中心化**（sparse_xent_op.h:199-201）

$$
z_{ij} = x_{ij} - m_i
$$

**第 3 步：行对数和**（sparse_xent_op.h:204）

$$
s_i = \sum_{j=1}^{C} \exp\left(z_{ij}\right)
$$

**第 4 步：逐样本损失**（SparseXentLossGenerator，sparse_xent_op.h:69-80，沿类别维求和后）

$$
\ell_i = \log\left(s_i\right) - z_{i, y_i} = \log\left(\sum_{j=1}^{C} e^{x_{ij} - m_i}\right) - \left(x_{i, y_i} - m_i\right)
$$

由 `SparseXentLossGenerator` 的逐元素定义（仅 $j = y_i$ 处非零）：

$$
\ell_i = \sum_{j=1}^{C} \mathbb{1}\{j = y_i\} \cdot \left( \log s_i - z_{ij} \right)
$$

**第 5 步：指数还原**（sparse_xent_op.h:218，backprop 缓冲就地覆盖）

$$
e_{ij} = \exp\left(z_{ij}\right)
$$

**第 6 步：解析梯度**（SparseXentGradGenerator，sparse_xent_op.h:109-119）

$$
g_{ij} = \frac{e_{ij}}{s_i} - \mathbb{1}\{j = y_i\} = \text{softmax}(x_i)_j - \mathbb{1}\{j = y_i\}
$$

**等价总公式**（与理论定义数值一致，$m_i$ 平移不变性保证）：

$$
\ell_i = -\log \frac{\exp(x_{i, y_i})}{\sum_{j=1}^{C} \exp(x_{ij})} = -\,\text{softmax}(x_i)_{y_i} \text{ 的对数}
$$

**非法标签分支**（仅 GPU，sparse_xent_op.h:74-76）：$y_i \notin [0, C)$ 时

$$
\ell_i = \mathrm{NaN}, \qquad g_{ij} = \mathrm{NaN}
$$

### 符号定义

| 符号 | 含义 | 取值范围/约束 |
| :--- | :--- | :--- |
| $B$ | batch 大小 | $\geq 0$（0 时空输出） |
| $C$ | 类别数 | $\geq 1$（kernel 约束，sparse_xent_op.cc:76-79） |
| $x_{ij}$ | logits 元素 | 浮点，可为任意有限/无限值 |
| $y_i$ | 类别索引 | $[0, C)$，int32/int64 |
| $m_i$ | 行最大值（scratch 第一角色） | $\leq$ 该行所有元素 |
| $z_{ij}$ | 中心化 logits（backprop 缓冲第一角色） | $\leq 0$ |
| $s_i$ | 行指数和（scratch 第二角色） | $[1, C]$ |
| $\mathbb{1}\{j = y_i\}$ | one-hot 指示函数 | 值 0 或 1 |
| $\ell_i$ | 逐样本损失（loss 输出） | $\geq 0$（有限输入时） |
| $g_{ij}$ | 解析梯度（backprop 输出） | $(-1, C)$ |

### 常量系数

本算子 kernel 无 magic number 常量（无 epsilon、无缩放系数）；唯一的字面常量是无效标签的 NaN 哨兵值：

| 符号 | 值 | 说明 | 源码来源 |
| :--- | :--- | :--- | :--- |
| $\mathrm{NaN}$ | quiet NaN | 非法标签时 loss/grad 的填充值 | `tensorflow/core/kernels/sparse_xent_op.h:75`（`Eigen::NumTraits<T>::quiet_NaN()`） |
| 指示阈值 | 1.0 / 0.0 | GradGenerator 的 subtract 分支值 | `tensorflow/core/kernels/sparse_xent_op.h:117` |

### 数值稳定性处理

1. **减最大值防 exp 溢出**（sparse_xent_op.h:194-201）：$z_{ij} \leq 0$ 使 $\exp(z_{ij}) \in (0, 1]$，上溢不可能；下溢时 $e_{ij} \to 0$，由 $s_i \geq 1$ 保证 $\log(s_i)$ 有限，不产生 log(0)。
2. **loss 用 $\log(s_i) - z_{i,y_i}$ 而非 $-\log(\text{softmax})$**（sparse_xent_op.h:174-176 注释）：避免 $-\log(e/s) = \log(s) - \log(e)$ 中对极小 $e$ 取对数的精度损失，也避免了先 softmax 再 log 的两次大数相减。
3. **float16 输入提升 float32 计算**（nn_ops.py:4599-4600）：exp/log 的 fp16 量化误差大，Python 封装层完成提升与回转。
4. **标签越界防护**：`FastBoundsCheck`（sparse_xent_op.h:74、114）防越界读；CPU 侧另有 `CheckInvalidLabelIndex` 前置报错（sparse_xent_op.cc:36-51）。

### 源码位置关联

| 公式步骤 | 源码位置 | 关键代码 |
| :--- | :--- | :--- |
| 行最大值 $m_i$ | `tensorflow/core/kernels/sparse_xent_op.h:195` | `RowMaxReduction<Device, T>::Compute(ctx, logits, scratch)` |
| GPU 行最大值 | `tensorflow/core/kernels/sparse_xent_op_gpu.cu.cc:52-54` | `functor::ReduceImpl<T, gpuprim::Max, ...>(ctx, maximum.data(), logits.data(), 2, rows, cols, 1, 1, ...)` |
| 中心化 $z_{ij}$ | `tensorflow/core/kernels/sparse_xent_op.h:199-201` | `To32Bit(backprop) = To32Bit(logits) - To32Bit(scratch).reshape(batch_by_one).broadcast(one_by_class)` |
| 行和 $s_i$ | `tensorflow/core/kernels/sparse_xent_op.h:204` | `To32Bit(scratch) = To32Bit(backprop).exp().sum(along_class)` |
| 损失 $\ell_i$ | `tensorflow/core/kernels/sparse_xent_op.h:209-214` | `To32Bit(loss) = To32Bit(backprop).generate(sparse_xent_loss_gen).sum(along_class)` |
| 损失生成器 | `tensorflow/core/kernels/sparse_xent_op.h:77-79` | `TF_PREDICT_FALSE(label == depth) ? (log(sum_exp_logits_(batch)) - logits_(coords)) : T(0.0)` |
| 指数还原 $e_{ij}$ | `tensorflow/core/kernels/sparse_xent_op.h:218` | `To32Bit(backprop) = To32Bit(backprop).exp()` |
| 梯度生成器 | `tensorflow/core/kernels/sparse_xent_op.h:117-118` | `T subtract = (depth == label) ? T(1.0) : T(0.0); return exp_logits_(coords) / sum_exp_logits_(batch) - subtract` |

### 多 dtype 分支

kernel 单模板覆盖全部浮点类型，**数学公式无 dtype 分支**；dtype 相关差异在封装与注册层：

| dtype | 计算路径 | 差异说明 |
| :--- | :--- | :--- |
| float32 | kernel 模板直接计算 | 基准路径 |
| float64 | 仅 CPU 注册（sparse_xent_op.cc:138-139） | GPU 无 double 注册 |
| float16 | Python 层提升 float32 计算，结果 cast 回 float16（nn_ops.py:4599-4600、4629-4630） | 公式不变，中间量精度提升 |
| bfloat16 | kernel 模板直接计算（CPU/GPU 均注册） | 无 Python 层提升（nn_ops.py:4599 条件仅匹配 float16） |

**稠密变体分支**（SoftmaxCrossEntropyWithLogits，xent_op.h:82-108）：labels 为概率分布 $l_{ij}$（可广播）时：

$$
\ell_i = \sum_{j=1}^{C} l_{ij} \cdot \left( \log s_i - z_{ij} \right), \qquad g_{ij} = \frac{e_{ij}}{s_i} - l_{ij}
$$

取 $l$ 为 one-hot 时与稀疏版公式完全一致。
