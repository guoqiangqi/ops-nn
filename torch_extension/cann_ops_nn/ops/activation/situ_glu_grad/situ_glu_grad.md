# cann_ops_nn.situ_glu_grad

## 产品支持情况

- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
- <term>Ascend 950PR/Ascend 950DT</term>：支持
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
- <term>Atlas 推理系列产品</term>：不支持
- <term>Atlas 训练系列产品</term>：不支持

## 功能说明

- 接口功能：

  `situ_glu` 的反向梯度算子。给定前向输出梯度 `grad_y` 与前向输入 `x`，按 SiTU 门控线性单元公式对 `x` 求导，返回输入梯度 `grad_x`。底层封装 `aclnnSituGluGrad`。

  > 前向算子参见 [cann_ops_nn.situ_glu](../situ_glu/situ_glu.md)。

- 计算公式：

  对给定的输入张量 `x`，基于输入参数 `dim` 进行合轴，合轴后维度为 `[pre, cut]`，其中 `cut` 必须为偶数。令 `h = cut // 2`。

  根据 `activate_left` 对 `x` 进行前后切分得到 `gate` 与 `up`（与前向一致）：

  - `activate_left=True`（默认）：`gate = x[..., :h]`，`up = x[..., h:]`
  - `activate_left=False`：`gate = x[..., h:]`，`up = x[..., :h]`

  记前向中间量：

  $$
  t_g = \tanh\left(\frac{gate}{\beta}\right),\quad s_g = \text{sigmoid}(gate),\quad \text{situ\_a} = \beta \cdot t_g \cdot s_g
  $$

  当 `linear_beta > 0` 时：

  $$
  t_u = \tanh\left(\frac{up}{linear\_beta}\right),\quad up' = linear\_beta \cdot t_u
  $$

  当 `linear_beta <= 0` 时，$up' = up$。前向输出为 $y = \text{situ\_a} \cdot up'$。

  已知前向输出梯度 $\text{grad\_y}$（shape 与前向输出 `y` 一致，即 `dim` 轴为 `x` 的一半），反向各部分梯度为：

  $$
  \text{grad\_situ\_a} = \text{grad\_y} \cdot up'
  $$

  $$
  \text{grad\_up'} = \text{grad\_y} \cdot \text{situ\_a}
  $$

  对 `gate` 求导：

  $$
  \text{grad\_gate} = \text{grad\_situ\_a} \cdot s_g \cdot \left((1 - t_g^2) + \beta \cdot t_g \cdot (1 - s_g)\right)
  $$

  对 `up` 求导：

  - `linear_beta > 0` 时：$\text{grad\_up} = \text{grad\_up'} \cdot (1 - t_u^2)$
  - `linear_beta <= 0` 时：$\text{grad\_up} = \text{grad\_up'}$

  最后按 `activate_left` 拼回与 `x` 同形状的梯度：

  - `activate_left=True`：$\text{grad\_x} = \text{concat}([\text{grad\_gate}, \text{grad\_up}], \text{dim})$
  - `activate_left=False`：$\text{grad\_x} = \text{concat}([\text{grad\_up}, \text{grad\_gate}], \text{dim})$

  输出张量 `grad_x` 的维度与 `x` 完全一致。

## 函数原型

```python
torch.ops.cann_ops_nn.situ_glu_grad(
    grad_y,
    x,
    *,
    dim=-1,
    beta=1.0,
    linear_beta=0.0,
    activate_left=True,
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_y` | Tensor | 必选 | 前向输出 `y` 的梯度。 | `torch.float32` / `torch.float16` / `torch.bfloat16` | 与 `x` 一致，但 `dim` 维度大小为 `x.shape[dim] // 2` |
| `x` | Tensor | 必选 | 前向输入，`dim` 维度会被均分为 gate 与 up 两部分。`grad_y` 与 `x` 数据类型需一致。 | `torch.float32` / `torch.float16` / `torch.bfloat16` | 1-8维，`dim` 维度为偶数 |
| `dim` | int | 可选 | 切分维度，取值范围 `[-x.dim(), x.dim()-1]`，默认 `-1`。 | - | - |
| `beta` | float | 可选 | SiTU 门控部分的缩放系数，需与前向 `situ_glu` 保持一致，建议为非零值，默认 `1.0`。 | - | - |
| `linear_beta` | float | 可选 | up 路径线性 tanh 的缩放系数，需与前向 `situ_glu` 保持一致。小于等于0时 up 路径不进行变换，默认 `0.0`。 | - | - |
| `activate_left` | bool | 可选 | 切分 `x` 时 gate 是否为前半部分，需与前向 `situ_glu` 保持一致。`True` 表示 gate 为前半、up 为后半；`False` 表示 gate 为后半、up 为前半。默认 `True`。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `grad_x` | Tensor | 输入 `x` 的梯度。 | 与 `x` 相同 | 与 `x` 完全一致 |

## 约束说明

- 该接口支持单算子模式和 TorchAir 图模式调用。
- `grad_y`、`x` 需为 NPU Tensor，且在同一设备上。
- 输入数据类型支持 `torch.float32`、`torch.float16`、`torch.bfloat16`，`grad_y` 与 `x` 数据类型需一致。
- `x` 在 `dim` 维度上的大小必须为偶数。
- `dim` 取值范围为 `[-x.dim(), x.dim()-1]`。
- 不支持空 Tensor。
- 输入不支持包含 ±inf 或 nan。
- `beta`、`linear_beta`、`activate_left`、`dim` 需与前向 `situ_glu` 调用时的取值一致，否则梯度结果不正确。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  x = torch.randn(2, 32, dtype=torch.float32, requires_grad=True).npu()
  y = torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)
  grad_y = torch.randn_like(y)
  grad_x = torch.ops.cann_ops_nn.situ_glu_grad(
      grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True
  )
  print(grad_x.shape, grad_x.dtype)
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, grad_y, x):
          return torch.ops.cann_ops_nn.situ_glu_grad(
              grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True
          )

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(2, 32, dtype=torch.float32).npu()
  grad_y = torch.randn(2, 16, dtype=torch.float32).npu()
  grad_x = model(grad_y, x)
  ```
