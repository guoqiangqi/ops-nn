# cann_ops_nn.situ_mx_quant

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

- 接口功能：

  对输入`x`执行Situ激活函数和MX量化(Microscaling Quantization)的融合计算。底层封装`aclnnSituMxQuant`。

- 计算流程：

  1. Situ激活：
     - 将`x`最后一维均分为`gate`和`up`两部分（由`activate_left`决定方向）
     - `situ_a = beta * tanh(gate / beta) * sigmoid(gate)`
     - 当`linear_beta > 0`时，`up = linear_beta * tanh(up / linear_beta)`
     - `situOut = situ_a * up`
  2. MX量化(OCP算法)：
     - 对`situOut`按32元素为一组提取BF16指数的最大值
     - 计算E8M0 scale: `sharedExp = floorLog2(maxAbs) - emax`
     - 计算reciprocal scale并将数据量化为FP8

## 函数原型

```python
torch.ops.cann_ops_nn.situ_mx_quant(
    x,
    beta=1.0,
    linear_beta=0.0,
    activate_left=False,
    dst_type=36,
    round_mode="rint",
) -> (Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 输入数据，最后一维必须为偶数（2H）。 | `torch.float16` 或 `torch.bfloat16` | 1-7维，最后一维为 2H |
| `beta` | float | 可选 | Situ激活的beta参数，必须大于0。 | - | - |
| `linear_beta` | float | 可选 | Situ激活的linear_beta参数，≤0时不启用。 | - | - |
| `activate_left` | bool | 可选 | gate取左半部分(true)还是右半部分(false)。 | - | - |
| `dst_type` | int | 可选 | 目标量化类型：`36`=E4M3FN，`35`=E5M2。 | - | - |
| `round_mode` | str | 可选 | 舍入模式：`"rint"`、`"round"`、`"floor"`。FP8输出仅支持`"rint"`。 | - | - |

### dst_type 说明

| `dst_type` | 含义 | 格式 | 最大值 | emax |
| --- | --- | --- | --- | --- |
| `36` | FP8_E4M3FN | 4位指数 + 3位尾数 | 448 | 8 |
| `35` | FP8_E5M2 | 5位指数 + 2位尾数 | 57344 | 15 |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | 量化输出。 | `torch.float8_e4m3fn` 或 `torch.float8_e5m2` | `x.shape[:-1] + [H]` |
| `y_scale` | Tensor | MX量化E8M0 scale。 | `torch.float8_e8m0fnu` | `x.shape[:-1] + [ceil(H/64), 2]` |

其中 `H = x.shape[-1] / 2`。

## 约束说明

- 该接口支持单算子模式和TorchAir图模式调用。
- `x`必须为NPU Tensor。
- `x`的维数必须大于等于1，最后一维必须为偶数。
- `x`的数据类型必须为`torch.float16`或`torch.bfloat16`。
- `beta`参数必须大于0。
- `dst_type`支持`36`(E4M3FN)或`35`(E5M2)。
- `round_mode`必须为`"rint"`。
- `axis`固定为`-1`（最后一维），暂不支持其他轴。
- 不支持空Tensor和非连续Tensor。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用（FP16→FP8_E4M3FN输出）：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  x = torch.randn(16, 128, dtype=torch.float16).npu()

  y, y_scale = torch.ops.cann_ops_nn.situ_mx_quant(
      x, beta=1.0, linear_beta=0.0, activate_left=False, dst_type=36, round_mode="rint",
  )
  ```

- 单算子模式调用（BF16→FP8_E5M2输出+linear_beta）：

  ```python
  x = torch.randn(32, 256, dtype=torch.bfloat16).npu()

  y, y_scale = torch.ops.cann_ops_nn.situ_mx_quant(
      x, beta=0.5, linear_beta=2.0, activate_left=False, dst_type=35, round_mode="rint",
  )
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x):
          y, y_scale = torch.ops.cann_ops_nn.situ_mx_quant(
              x, beta=1.0, linear_beta=0.0, activate_left=False, dst_type=36, round_mode="rint",
          )
          return y, y_scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(16, 128, dtype=torch.bfloat16).npu()
  y, y_scale = model(x)
  ```
