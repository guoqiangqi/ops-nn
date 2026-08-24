# avg_pool3d_backward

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

- 接口功能：完成三维平均池化算子的反向传播，从梯度 `grad_output` 和正向输入 `self`（对应公式中的 input）计算正向输入的梯度。底层调用 `aclnnAvgPool3dBackward`。

- 计算公式：
  反向时的输入输出尺寸关系如下，其中 `grad_output`（$N,C,D_{out},H_{out},W_{out}$）为池化输出尺寸，`self`（$N,C,D_{in},H_{in},W_{in}$）为正向输入尺寸，`kernelSize`（$kD,kH,kW$）为池化窗口大小，`stride` 为池化步长，`padding` 为补零层数：

  $$
  D_{in} = (D_{out} - 1) * {stride[0]} + kernel\_size[0] - 2 * padding[0]
  $$

  $$
  H_{in} = (H_{out} - 1) * {stride[1]} + kernel\_size[1] - 2 * padding[1]
  $$

  $$
  W_{in} = (W_{out} - 1) * {stride[2]} + kernel\_size[2] - 2 * padding[2]
  $$

  若 `ceil_mode` 为 `True` 且满足：

  $$
  (D_{out} - 1) * stride[0] >= D_{in} + padding[0]
  $$

  则 `D_out` 的 shape 需减 1，`H_out`、`W_out` 同理。

## 函数原型

```python
torch.ops.cann_ops_nn.avg_pool3d_backward(
    grad_output,
    self,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override=None,
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `grad_output` | Tensor | 必选 | 三维平均池化正向传播的输出梯度。 | `torch.float16`、`torch.bfloat16`、`torch.float32` | 4维或5维 |
| `self` | Tensor | 必选 | 正向过程的输入，对应计算公式中的 input。 | 与 `grad_output` 相同 | 与 `grad_output` 相同 |
| `kernel_size` | int | 必选 | 池化窗口大小，对应计算公式中的 k。 | - | 长度为 3（KD，KH，KW），各维度数值必须大于 0 |
| `stride` | int | 必选 | 池化操作的步长。 | - | 长度为 3（SD，SH，SW），各维度数值必须大于 0 |
| `padding` | int | 必选 | 在输入的 D、H、W 方向上的 padding 补零层数。 | - | 长度为 3（PD，PH，PW），数值在 [0, kernel_size 对应维度数值 / 2] 的范围内 |
| `ceil_mode` | bool | 必选 | 推导输出 shape 时是否向上取整。 | - | - |
| `count_include_pad` | bool | 必选 | 计算平均池化时是否包含 padding 填充的 0。 | - | - |
| `divisor_override` | int | 可选 | 取平均时的除数，默认值为 `None`（当值为 0 或 `None` 时不生效，使用默认平均除数）。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `output` | Tensor | 输出正向输入的梯度，shape 与 `self` 相同。 | 与 `grad_output` 相同 | 与 `self` 相同 |

## 约束说明

- 该接口当前仅支持图模式调用（eager 直调方式已移除），且仅支持 arch35（Ascend 950）平台。
- `grad_output`、`self` 均需为 NPU Tensor。
- `grad_output` 与 `self` 的维度保持一致，支持 4 维（NCDHW 布局）或 5 维（NCDHW 布局）。
- `kernel_size`、`stride`、`padding` 的长度必须为 3。
- `divisor_override` 为 `None` 或 0 时，使用默认的平均除数。

## 确定性计算

默认非确定性实现，支持通过全局确定性开关（`aclrtSetSysParamOpt` 或 PyTorch 的 `torch.use_deterministic_algorithms`）开启确定性计算。

## 调用说明

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops


  class Model(torch.nn.Module):
      def __init__(self):
          super().__init__()

      def forward(self, grad_output, x):
          return torch.ops.cann_ops_nn.avg_pool3d_backward(
              grad_output,
              x,
              [2, 2, 2],
              [2, 2, 2],
              [0, 0, 0],
              ceil_mode=False,
              count_include_pad=True,
              divisor_override=None,
          )


  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  grad_output = torch.randn(1, 16, 4, 4, 4, dtype=torch.float16).npu()
  x = torch.randn(1, 16, 8, 8, 8, dtype=torch.float16).npu()
  grad_input = model(grad_output, x)
  print(grad_input.shape, grad_input.dtype)
  ```
