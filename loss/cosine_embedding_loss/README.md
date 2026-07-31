# CosineEmbeddingLoss

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：计算两个输入张量的余弦嵌入损失。输入 `x1` 和 `x2` 按最后一维作为特征维，前导维展平为样本维；`target` 中大于等于 0 的样本按相似样本处理，小于 0 的样本按不相似样本处理。
- 计算公式：

  $$
  cos_i = \frac{\sum_j x1_{i,j} x2_{i,j}}{\max(\sqrt{\sum_j x1_{i,j}^2}\sqrt{\sum_j x2_{i,j}^2}, 1e-8)}
  $$

  $$
  loss_i =
  \begin{cases}
  1 - cos_i, & target_i \ge 0 \\
  \max(0, cos_i - margin), & target_i < 0
  \end{cases}
  $$

`reduction` 为 `none` 时输出逐样本 loss，`sum` 时输出 loss 之和，`mean` 时输出 loss 均值。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| x1 | 输入 | 第一个输入张量，最后一维为特征维。 | INT32、FLOAT16、FLOAT32 | ND |
| x2 | 输入 | 第二个输入张量，shape 和 dtype 与 `x1` 一致。 | INT32、FLOAT16、FLOAT32 | ND |
| target | 输入 | 标签张量，元素数等于 `x1` 前导维展平后的样本数，取正/负语义。 | INT32、FLOAT16、FLOAT32 | ND |
| margin | 属性 | 不相似样本分支的间隔，默认 0.0。 | FLOAT | - |
| reduction | 属性 | 归约方式，支持 `none`、`sum`、`mean`，默认 `mean`。 | STRING | - |
| y | 输出 | 损失输出。`none` 输出逐样本结果，`sum`/`mean` 输出标量。 | FLOAT32 | ND |

## 约束说明

- `x1` 与 `x2` 的 shape 和 dtype 必须一致。
- `target` 的元素数必须等于 `x1` 除最后一维外的元素数。
- 输入按 ND 格式处理。
- 当前 aclnn 接口不涉及，通过 GE/算子 IR 调用。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| 图模式调用 | [test_geir_cosine_embedding_loss.cpp](examples/arch35/test_geir_cosine_embedding_loss.cpp) | 通过[算子IR](op_graph/cosine_embedding_loss_proto.h)构图方式调用 `CosineEmbeddingLoss` 算子。 |
