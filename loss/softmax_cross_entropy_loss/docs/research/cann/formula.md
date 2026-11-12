# SoftmaxCrossEntropyLoss 算子公式

## 概述

SoftmaxCrossEntropyLoss 是分类交叉熵损失算子：对 scores 沿类轴做 log_softmax，按 labels 收取负对数概率得到逐样本损失，支持 weights 每类加权、ignore_index 掩蔽、reduction 归约，同时输出全量 log 概率 `log_prop`。常见于分类网络训练的 loss 计算。

> **⚠️ Kernel 代码缺失，公式基于 op_proto 语义与 ONNX 规范推导。** 本算子 AscendC kernel（及 Tiling/Shape 推导）所在源码仓未下载，无法从 Compute 方法提取公式。推导依据：op_proto 注册声明（`ascend/torchair/third_party/ascend/include/ops/op_proto/inc/nn_norm_ops.h:2232`，上游预提取，注释标注 "Compatible with the ONNX operator SoftmaxCrossEntropyLoss"）+ ONNX 官方规范（https://onnx.ai/onnx/operators/onnx__SoftmaxCrossEntropyLoss.html ，已 webfetch 验证）+ ONNX 官方参考实现（onnx/backend/test/case/node/softmax_cross_entropy_loss.py，已验证）。

## 输入输出规格

| 张量 | 形状 | 数据类型 | 含义 |
|:-----|:-----|:---------|:-----|
| scores | (N, C) 或 (N, C, D1, ..., Dk) | DT_DOUBLE / DT_FLOAT / DT_FLOAT16 / DT_BFLOAT16 | 预测得分，C 为类别数，softmax 沿类轴（dim=1） |
| labels | (N) 或 (N, D1, ..., Dk) | DT_INT32 / DT_INT64 | 目标类别索引，取值 [0, C) 或等于 ignore_index |
| weights（可选） | (C,) | 同 scores | 每类手动缩放权重，缺省视为全 1 |
| loss | reduction=none: 同 labels；否则标量 | 同 scores | 加权损失 |
| log_prop | 同 scores | 同 scores | log 概率 = log_softmax(scores)，不受掩蔽影响的全量输出 |

属性：`ignore_index`（Int，默认 0）、`reduction`（String，默认 "mean"，取值 none/sum/mean）。

## 数学公式

### 核心计算公式

以 2D 输入 scores = $X \in \mathbb{R}^{N \times C}$、labels $y_i$ 为例（N-D 情形见下节）。

第一步，log_softmax（数值稳定形式）：

$$
\begin{aligned}
m_i &= \max_{1 \leq j \leq C} x_{ij} \\
s_i &= \log \sum_{j=1}^{C} \exp(x_{ij} - m_i) \\
\ell_{ij} &= x_{ij} - m_i - s_i
\end{aligned}
$$

第二步，构造逐位置的 gather 权重 $W_i$（掩蔽与加权在此统一）：

$$
W_i =
\begin{cases}
0, & y_i = \text{ignore\_index} \\
w_{y_i}, & \text{weights 提供且} \ y_i \neq \text{ignore\_index} \\
1, & \text{weights 缺省且} \ y_i \neq \text{ignore\_index}
\end{cases}
$$

第三步，逐样本损失（ONNX 规范：$l_i = -y[i][c]$，$p=\text{Softmax(scores)}$，$y=\log(p)$，$c=\text{labels}[i]$）：

$$
l_i = -\,W_i \cdot \ell_{i,\, y_i}
$$

第四步，归约：

$$
\text{loss} =
\begin{cases}
(l_1, \dots, l_N), & \text{reduction} = \text{none} \\
\displaystyle\sum_{i=1}^{N} l_i, & \text{reduction} = \text{sum} \\
\displaystyle\frac{\sum_{i=1}^{N} l_i}{\sum_{i=1}^{N} W_i}, & \text{reduction} = \text{mean}
\end{cases}
$$

第五步，log 概率输出：

$$
\text{log\_prop} = \ell \quad (\text{全量 log\_softmax 矩阵，不做掩蔽/加权})
$$

### N-D 情形

scores 形状 $(N, C, D_1, \dots, D_k)$ 时，记 $D = \prod_{t=1}^{k} D_t$，reshape 为 $(N, C, D)$：softmax 沿类轴（axis=1）计算，labels reshape 为 $(N, D)$，逐位置 $(i, d)$ 按上式计算 $l_{i,d}$ 与 $W_{i,d}$；reduction=none 时 loss reshape 回 $(N, D_1, \dots, D_k)$，sum/mean 时对全部 $N \times D$ 个位置归约，log_prop reshape 回 scores 形状。

### 符号定义

| 符号 | 含义 | 取值范围/约束 |
|:-----|:-----|:--------------|
| $x_{ij}$ | scores 元素 | 浮点，理论无界 |
| $y_i$ | labels 元素 | $[0, C)$ 或 $= \text{ignore\_index}$ |
| $w_j$ | weights 元素 | 每类权重，无符号约束 |
| $m_i$、$s_i$ | 行最大值、log-sum-exp 中间量 | 数值稳定性辅助 |
| $\ell_{ij}$ | log_softmax 输出（log_prop 元素） | $\leq 0$，行内 $\sum_j \exp(\ell_{ij}) = 1$ |
| $W_i$ | gather 权重（含掩蔽） | $W_i \geq 0$；掩蔽位为 0 |
| $l_i$ | 逐样本损失 | 无 weights 时 $\geq 0$；有 weights 时符号随 $w$ |
| $\text{ignore\_index}$ | 被忽略的标签值 | 整数，可不在 $[0, C)$ 内 |
| $\text{reduction}$ | 归约方式 | none / sum / mean |

### 常量系数

本算子**无计算类 magic number**。仅属性默认值参与语义（golden.py 直接取用）：

| 符号 | 值 | 说明 | 依据来源 |
|:-----|:---|:-----|:---------|
| ignore_index 默认 | 0 | 类别 0 样本默认被掩蔽（与 PyTorch 的 -100 不同） | op_proto `nn_norm_ops.h:2232`（上游预提取） |
| reduction 默认 | "mean" | 默认均值归约 | op_proto `nn_norm_ops.h:2232`（上游预提取） |

### 数值稳定性处理

1. **减最大值防 exp 溢出**：log_softmax 采用 $\ell_{ij} = x_{ij} - m_i - \log\sum_j \exp(x_{ij} - m_i)$。ONNX 官方参考实现 `softmaxcrossentropy()` 同样先做 `np.max(x, axis=1)` 减法（其表述为 $\log\frac{\exp(x-m)}{\sum \exp(x-m)}$，代数等价），是交叉熵族的标准稳定性策略。注：kernel 缺失，AscendC 侧实际采用的稳定性策略无法确认，本条为规范侧依据 + golden 实现策略。
2. **低精度提升计算**：FP16/BF16 输入建议提升至 FP32 计算 log_softmax 与归约，输出再 cast 回原 dtype（AscendC 交叉熵族常见策略；kernel 缺失无法确认，作为 golden.py 实现策略）。
3. **mean 分母为零**：全部样本被 ignore_index 掩蔽且无 weights 时 $\sum W_i = 0$，结果为 0/0（ONNX 参考实现产生 NaN）。属未定义边界，golden.py 不覆盖该场景。

### 源码位置关联

Kernel 缺失，公式步骤与信源依据的对应关系如下：

| 公式步骤 | 依据来源 | 关键内容 |
|:---------|:---------|:---------|
| log_softmax 定义 | ONNX 规范 Summary | $p = \text{Softmax(scores)}$，$y = \log(p)$，log_prob 输出 = $\log(\text{prob})$ |
| 减最大值稳定性 | ONNX 参考实现 softmaxcrossentropy() | `max_x = np.max(x, axis=1); exp(x - max_x)` |
| 逐样本损失 | ONNX 规范 Summary | $l[i][d_1]\dots[d_k] = -y[i][c][d_1]\dots[d_k]$，$c = \text{labels}$ |
| weights 加权 | ONNX 规范 Summary | $l = -y[i][c]\dots \times \text{weights}[c]$ |
| ignore_index 掩蔽 | ONNX 规范 Summary | labels 等于 ignore_index 时 $l = 0$ |
| mean 归约分母 | ONNX 规范 + 参考实现 | 无权：$\text{ReduceMean}(L)$；有权：$\text{ReduceSum}(L) / \text{ReduceSum}(W)$，$W$ 为按 label gather 的权重（掩蔽位置置 0，无权时为 0/1 指示） |
| sum 归约 | ONNX 规范 Summary | $\text{Sum}(L)$（L 已含加权与掩蔽） |
| 属性与默认值 | op_proto `nn_norm_ops.h:2232`（上游预提取） | ignore_index=0、reduction="mean"、4 浮点 dtype + 2 整型 labels |
| 双输出契约 | op_proto + torchair raw op `auto_generated_ge_raw_ops.py:52983` | 返回 (loss, log_prop) |

### 多 dtype 分支

Kernel 缺失，无法确认 AscendC 侧的 dtype 模板差异。按 op_proto 类型集合与 ONNX 规范给出 golden 实现分支：

| dtype | golden 计算策略 | 说明 |
|:-----|:---------------|:-----|
| FP32 | FP32 直接计算 | 标准精度路径 |
| FP64 | FP64 直接计算 | 高精度路径 |
| FP16 | 提升至 FP32 计算，输出 cast 回 FP16 | 防 exp/log 低精度失真；golden 采用条件分支处理 |
| BF16 | （建议提升 FP32） | NumPy 无原生 bfloat16，golden 无法覆盖，标注为未验证 |

## 与同族算子的语义关联

| 算子 | 公式差异 | 关系 |
|:-----|:---------|:-----|
| SoftmaxCrossEntropyWithLogits（nn_norm_ops.h:94，老算子） | 无 weights/ignore_index/reduction；输出 loss[N] + backprop[N,C]（softmax 概率），反向 $d(\text{loss})/d(x) = \text{softmax}(x) \cdot \text{grad}$（op-plugin 反向实现见走读） | 同文件同族前身，已被废弃路径使用 |
| CrossEntropyLoss（aclnnCrossEntropyLoss，op-plugin :7149 调用） | 本公式 + label_smoothing 平滑 + zloss（$lse^2$ 正则）；ignore_index 默认 -100 | 功能超集后继，Eager 侧现行承接者，log_prob 输出契约与本算子一致 |

golden.py 常量与实现与本文档严格一致：`ignore_index=0`、`reduction="mean"` 默认值取自上表；FP16 条件分支提升 FP32 计算遵循"数值稳定性处理"第 2 条。
