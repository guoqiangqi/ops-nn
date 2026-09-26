# ScatterAddBwd（experimental）

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 算子功能：ScatterAddBwd 是 ScatterAdd 前向算子的反向算子，用于计算前向源张量 `x` 和逐行缩放因子 `s` 的梯度。算子根据索引向量 `indices`，从上游梯度 `y_grad` 中取出对应行，分别计算 `x_grad` 和 `s_grad`，常用于 MoE（Mixture of Experts）模型训练中的反向传播。
- 计算公式：

  对于每个源行 $i = 0, 1, \ldots, N-1$：

  $$
  x\_grad[i, :] = y\_grad[\text{indices}[i], :] \times s[i]
  $$

  $$
  s\_grad[i] = \sum_{j=0}^{H-1} y\_grad[\text{indices}[i], j] \times x[i, j]
  $$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| y_grad | 输入 | 上游梯度张量，形状 `(D, H)`。 | FLOAT16、BFLOAT16 | ND |
| x | 输入 | 前向中的源张量，形状 `(N, H)`。 | FLOAT16、BFLOAT16 | ND |
| s | 输入 | 前向中的逐行缩放因子，形状 `(N,)`。 | FLOAT16、BFLOAT16 | ND |
| indices | 输入 | 目标行索引，形状 `(N,)`。 | INT32 | ND |
| x_grad | 输出 | `x` 的梯度，形状 `(N, H)`。 | FLOAT16、BFLOAT16 | ND |
| s_grad | 输出 | `s` 的梯度，形状 `(N,)`。 | FLOAT16、BFLOAT16 | ND |

## 约束说明

- `y_grad`、`x`、`s`、`x_grad`、`s_grad` 的数据类型必须一致，仅支持 FLOAT16、BFLOAT16。
- `y_grad`、`x`、`x_grad` 的 `dim[1]`（隐藏维度 H）必须相同。
- `x`、`s`、`indices`、`x_grad`、`s_grad` 的 `dim[0]`（源行数 N）必须相同。
- `y_grad` 和 `x` 必须为 2 维张量，`s`、`indices` 必须为 1 维张量。
- 隐藏维度 H 需满足 `align(H) * element_size * 12 <= 180KB`（受 UB 容量限制）。
- 当前支持 Atlas A2 和 Atlas A3 系列产品。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn调用 | [test_aclnn_scatter_add_bwd.cpp](./examples/test_aclnn_scatter_add_bwd.cpp) | 使用 BF16 数据和 INT32 索引，通过 [aclnnScatterAddBwd](./docs/aclnnScatterAddBwd.md) 接口调用。 |
| torch_extension调用 | [torch_extension](./torch_extension) | 通过 `cann_ops_nn.scatter_add_bwd(y_grad, x, s, indices)` 调用，返回 `(x_grad, s_grad)`。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Tream | 个人开发者 | ScatterAddBwd | 2026/09/25 | 首次开源 ScatterAddBwd 算子，支持 FLOAT16/BFLOAT16。 |
