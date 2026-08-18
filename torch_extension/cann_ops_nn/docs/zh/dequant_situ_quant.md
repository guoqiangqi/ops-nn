# dequant_situ_quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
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

- **接口功能**：对输入x执行反量化(Dequant)、Situ激活函数和量化(Quant)的融合计算。底层封装aclnnDequantSituQuant。

- **计算公式**：

    1. 根据输入数据类型x的不同，反量化路径不同：

    - INT8路径：

    $$
    dequantOut_i = cast\_to\_float(x_i) \times weight\_scale_i + bias_i
    $$

    - INT32路径：

    $$
    dequantOut_i = cast\_to\_float(x_i) \times weight\_scale_i \times activation\_scale_i + bias_i
    $$

    - BF16/FLOAT16路径（预反量化）：

    $$
    dequantOut_i = cast\_to\_float(x_i)
    $$

    2. Situ激活：

    $$
    situ_a = \beta \times \tanh(gate / \beta) \times sigmoid(gate)
    $$

    当linear\_beta > 0时：

    $$
    up = linear\_beta \times \tanh(up / linear\_beta)
    $$

    $$
    situOut = situ_a \times up
    $$

    其中，当activate\_left为true时，gate取dequantOut的前半部分，up取后半部分；当activate\_left为false时，gate取dequantOut的后半部分，up取前半部分。

    3. 量化：

    - static模式：

    $$
    y_i = trunc(situOut_i / quant\_scale_i + quant\_offset_i)
    $$

    - dynamic模式：

    $$
    scale_i = absmax(situOut_i) / 127
    $$

    $$
    y_i = trunc(situOut_i / scale_i)
    $$

## 函数原型

```python
torch.ops.cann_ops_nn.dequant_situ_quant(
    x,
    *,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    beta=4.0,
    linear_beta=25.0,
    activate_left=True,
    quant_type="dynamic",
) -> (Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| ---- | ---- | ---- | ---- | ---- | ---- |
| x | Tensor | 必选 | 输入数据，对应公式中的x。不支持非连续，数据格式支持ND。 | int8、int32、bfloat16、float16 | INT8: 2-8维；其他: 2维，最后一维为2H |
| weight_scale | Tensor | 可选 | 反量化weight scale，对应公式中的weight\_scale。不支持非连续，数据格式支持ND。 | float32 | 1维，shape为(2H,)或(1,) |
| activation_scale | Tensor | 可选 | 反量化activation scale，对应公式中的activation\_scale。不支持非连续，数据格式支持ND。 | float32 | 1维，shape为(1,) |
| bias | Tensor | 可选 | 反量化bias，对应公式中的bias。不支持非连续，数据格式支持ND。 | float32 | 1维，shape为(2H,)或(1,) |
| quant_scale | Tensor | 可选 | 量化scale，对应公式中的quant\_scale。不支持非连续，数据格式支持ND。 | float32 | 1维，shape为(H,)或(1,) |
| quant_offset | Tensor | 可选 | 量化offset，对应公式中的quant\_offset。不支持非连续，数据格式支持ND。 | float32 | 1维，shape为(H,)或(1,) |
| group_index | Tensor | 可选 | MoE group索引。不支持非连续，数据格式支持ND。 | int64 | 1维，shape为(K,) |
| beta | float | 可选 | Situ激活的beta参数，对应公式中的β。默认4.0。 | - | - |
| linear_beta | float | 可选 | Situ激活的linear_beta参数，对应公式中的linear\_beta。默认25.0。 | - | - |
| activate_left | bool | 可选 | 表示gate取dequantOut的前半部分还是后半部分，对应公式中的activate\_left。默认true。 | - | - |
| quant_type | str | 可选 | 量化模式，对应公式中的static/dynamic模式。支持"static"和"dynamic"。默认"dynamic"。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| ---- | ---- | ---- | ---- | ---- | ---- |
| y | Tensor | 必选 | 量化输出，对应公式中的y。不支持非连续，数据格式支持ND。 | int8 | INT8: x.shape[:-1]+[H]；其他: [M, H] |
| y_scale | Tensor | 必选 | 动态量化scale，对应公式中的scale（仅dynamic模式有意义）。不支持非连续，数据格式支持ND。 | float32 | INT8: x.shape[:-1]；其他: [M] |

其中H = x.shape[-1] / 2。

## 约束说明

- 该接口支持训练、推理场景下使用。

- 该接口支持单算子模式和TorchAir图模式调用。

- x及可选Tensor均需为NPU Tensor；可选Tensor可以传None。

- x的最后一维必须为偶数。当x的数据类型为INT8时，维度≥2维；当x的数据类型为INT32/BF16/FLOAT16时，维度为2维。

- beta参数不能为0。

- 当quant_type为"static"时，quant_scale必须提供。

- 支持空Tensor（当x.size(0) == 0时直接返回空输出）。

- 关于quant_type的约束说明如下：

  | quant_type | 含义 | quant_scale | quant_offset |
  | ---- | ---- | ---- | ---- |
  | "static" | 静态量化 | 必选 | 可选 |
  | "dynamic" | 动态量化 | 可选（作为smoothScale） | 不生效 |

- 各数据类型的输入约束如下：

  | x数据类型 | 必选输入 | 可选输入 | 禁止输入 |
  | ---- | ---- | ---- | ---- |
  | INT8 | x, weight_scale | bias, quant_scale, quant_offset | activation_scale, group_index |
  | INT32 | x, weight_scale, activation_scale | bias, group_index | quant_scale, quant_offset |
  | BF16 | x | — | weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index |
  | FLOAT16 | x | — | weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index |

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用（INT8, dynamic量化）：

```python
import torch
import torch_npu
import cann_ops_nn.ops

x = torch.randint(-127, 127, (16, 64), dtype=torch.int8).npu()
weight_scale = torch.full((64,), 0.1, dtype=torch.float32).npu()

y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
    x, weight_scale=weight_scale,
    beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
)
```

- 单算子模式调用（INT8, static量化）：

```python
x = torch.randint(-127, 127, (32, 128), dtype=torch.int8).npu()
weight_scale = torch.full((128,), 0.1, dtype=torch.float32).npu()
quant_scale = torch.tensor([1.0], dtype=torch.float32).npu()

y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
    x, weight_scale=weight_scale, quant_scale=quant_scale,
    beta=4.0, linear_beta=25.0, activate_left=True, quant_type="static",
)
```

- 单算子模式调用（BF16, 预反量化）：

```python
x = torch.randn(32, 128, dtype=torch.bfloat16).npu()

y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
    x, beta=4.0, linear_beta=25.0, activate_left=True, quant_type="dynamic",
)
```

- 图模式（torchair）调用：

```python
import torch
import torch_npu
import torchair
import cann_ops_nn.ops

class Model(torch.nn.Module):
    def forward(self, x, weight_scale, quant_scale):
        y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
            x, weight_scale=weight_scale, quant_scale=quant_scale,
            beta=4.0, linear_beta=25.0, activate_left=True, quant_type="static",
        )
        return y, y_scale

model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
x = torch.randint(-127, 127, (16, 64), dtype=torch.int8).npu()
weight_scale = torch.full((64,), 0.1, dtype=torch.float32).npu()
quant_scale = torch.tensor([1.0], dtype=torch.float32).npu()
y, y_scale = model(x, weight_scale, quant_scale)
```
