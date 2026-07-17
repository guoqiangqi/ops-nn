# muon_bmm_scale_add

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：融合批量矩阵乘、偏置缩放和矩阵乘结果缩放，减少拆分为多个算子时产生的中间结果读写。矩阵乘使用float32累加，最终输出转换为bfloat16。
- 计算公式：

  对于第$b$个批次，计算过程为：

  $$
  P_b = A_{L,b} @ A_{R,b} \in \mathbb{R}^{M \times N}
  $$

  $$
  Y_b = \alpha C_b +
  \begin{cases}
  \beta P_b, & \mathrm{HAS\_BETA}=1, \\
  P_b, & \mathrm{HAS\_BETA}=0.
  \end{cases}
  $$

  其中，$A_L$、$A_R$和$C$分别表示输入`x1`、`x2`和`bias`，$P$表示批量矩阵乘结果，$Y$表示输出`y`；$B$表示批量大小，$M$、$N$和$K$表示矩阵维度。当`beta`不等于`1.0`时，$\mathrm{HAS\_BETA}=1$；`beta=None`或`beta=1.0`时，$\mathrm{HAS\_BETA}=0$，此时不执行$\beta P_b$乘法。`beta=None`的数学语义等价于`beta=1.0`。

## 函数原型

```python
torch.ops.cann_ops_nn.muon_bmm_scale_add(
    x1,
    x2,
    bias,
    alpha,
    *,
    beta=None,
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x1` | Tensor | 必选 | 批量矩阵乘的左矩阵，对应公式中的`x1`。 | `torch.bfloat16` | $(B, M, K)$ |
| `x2` | Tensor | 必选 | 批量矩阵乘的右矩阵，对应公式中的`x2`。 | `torch.bfloat16` | $(B, K, N)$ |
| `bias` | Tensor | 必选 | 偏置矩阵，对应公式中的`bias`，不支持广播。 | `torch.bfloat16` | $(B, M, N)$ |
| `alpha` | float | 必选 | `bias`的缩放系数，对应公式中的$alpha$。 | float32 | - |
| `beta` | float | 可选 | 批量矩阵乘结果的缩放系数，对应公式中的$beta$，默认值为`None`；传入`None`时等价于`1.0`。 | float32 | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | 必选 | 融合计算结果。 | `torch.bfloat16` | $(B, M, N)$ |

## 约束说明

- 该接口支持训练、推理场景下的前向计算，当前不支持自动微分。
- 该接口支持单算子模式调用，当前不支持TorchAir图模式调用。
- `x1`、`x2`和`bias`必须是同一NPU设备上的Tensor，数据格式为ND。
- `x1`、`x2`和`bias`均为3维Tensor，且$B$、$M$、$N$和$K$必须大于0，不支持空Tensor。
- `x1`和`x2`的批量维必须相同，`x1`的$K$维必须等于`x2`的$K$维，`bias`的shape必须为$(B, M, N)$。
- `x1`、`x2`和`bias`的数据类型必须为`torch.bfloat16`，不支持数据类型自动转换。
- 支持传入非连续的`x1`、`x2`和`bias`，接口内部会将其转换为连续Tensor。
- 不支持批量维或`bias`广播，不支持矩阵转置，不支持原地计算。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  torch_npu.npu.set_device(0)

  B, M, K, N = 2, 16, 32, 24
  alpha = 0.5
  beta = -1.0

  x1 = torch.randn(B, M, K, device="npu", dtype=torch.bfloat16)
  x2 = torch.randn(B, K, N, device="npu", dtype=torch.bfloat16)
  bias = torch.randn(B, M, N, device="npu", dtype=torch.bfloat16)

  y = torch.ops.cann_ops_nn.muon_bmm_scale_add(
      x1,
      x2,
      bias,
      alpha=alpha,
      beta=beta,
  )

  # beta不传或传入None时，矩阵乘结果的缩放系数为1.0。
  y_default_beta = torch.ops.cann_ops_nn.muon_bmm_scale_add(
      x1,
      x2,
      bias,
      alpha=alpha,
  )

  print(y.shape, y.dtype)
  print(y_default_beta.shape, y_default_beta.dtype)
  ```
