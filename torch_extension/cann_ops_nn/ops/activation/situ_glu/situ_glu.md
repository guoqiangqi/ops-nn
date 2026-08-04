# cann_ops_nn.situ_glu

## 产品支持情况

- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
- <term>Ascend 950PR/Ascend 950DT</term>：支持
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
- <term>Atlas 推理系列产品</term>：不支持
- <term>Atlas 训练系列产品</term>：不支持

## 功能说明

- 接口功能：

  SiTU 门控线性单元（SiTU Gated Linear Unit）激活函数。对输入张量 `x` 沿指定维度 `dim` 切分为门控（gate）与上路径（up）两半，按 SiTU 公式计算输出。底层封装 `aclnnSituGlu`。

- 计算公式：

  对给定的输入张量 `x`，基于输入参数 `dim` 进行合轴，合轴后维度为 `[pre, cut]`，其中 `cut` 必须为偶数。令 `h = cut // 2`。

  根据 `activate_left` 对 `x` 进行前后切分：

  - `activate_left=True`（默认）：`gate = x[..., :h]`，`up = x[..., h:]`
  - `activate_left=False`：`gate = x[..., h:]`，`up = x[..., :h]`

  根据 `beta`、`linear_beta` 进行 SiTU 计算：

  $$
  situ\_a = \beta \cdot \tanh\left(\frac{gate}{\beta}\right) \cdot \text{sigmoid}(gate)
  $$

  当 `linear_beta > 0` 时：

  $$
  up = linear\_beta \cdot \tanh\left(\frac{up}{linear\_beta}\right)
  $$

  输出：

  $$
  y = situ\_a \cdot up
  $$

  输出张量 `y` 的维度与 `x` 一致，`dim` 轴上的大小为 `x` 的一半，其他维度与 `x` 相同。

## 函数原型

```python
torch.ops.cann_ops_nn.situ_glu(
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
| `x` | Tensor | 必选 | SiTU 输入，`dim` 维度会被均分为两部分。 | `torch.float32` | 1-8维，`dim` 维度为偶数 |
| `dim` | int | 可选 | 切分维度，取值范围 `[-x.dim(), x.dim()-1]`，默认 `-1`。 | - | - |
| `beta` | float | 可选 | SiTU 门控部分的缩放系数，建议为非零值，默认 `1.0`。 | - | - |
| `linear_beta` | float | 可选 | up 路径线性 tanh 的缩放系数。小于等于0时 up 路径不进行变换，默认 `0.0`。 | - | - |
| `activate_left` | bool | 可选 | 切分 `x` 时 gate 是否为前半部分。`True` 表示 gate 为前半、up 为后半；`False` 表示 gate 为后半、up 为前半。默认 `True`。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | SiTU 激活结果。 | 与 `x` 相同 | 与 `x` 相同，但 `dim` 维度为 `x.shape[dim] // 2` |

## 约束说明

- 该接口支持单算子模式和 TorchAir 图模式调用。
- `x` 需为 NPU Tensor。
- 输入数据类型仅支持 `torch.float32`。
- `x` 在 `dim` 维度上的大小必须为偶数。
- `dim` 取值范围为 `[-x.dim(), x.dim()-1]`。
- 不支持空 Tensor。
- 输入不支持包含 ±inf 或 nan。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  x = torch.randn(2, 32, dtype=torch.float32).npu()

  y = torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)
  print(y.shape, y.dtype)
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x):
          return torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=1.0)

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(2, 32, dtype=torch.float32).npu()
  y = model(x)
  ```
