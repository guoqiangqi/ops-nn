# situ_mx_quant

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

- **接口功能**：将Situ激活函数与动态MX（Microscaling）量化融合为一个算子，对输入x进行Situ激活后，对激活的结果进行MX量化，输出量化后的结果和scale。底层封装aclnnSituMxQuant。

- **计算公式**：

    1. Situ激活：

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

    其中，当activate\_left为true时，gate取x的前半部分，up取后半部分；当activate\_left为false时，gate取x的后半部分，up取前半部分。

    2. MX量化（OCP算法）：

    $$
    shared\_exp = floor(log2(max(|situOut_i|))) - emax
    $$

    $$
    y\_scale = 2^{shared\_exp}  (E8M0)
    $$

    $$
    y = cast\_to\_fp8(situOut / y\_scale)
    $$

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

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| ---- | ---- | ---- | ---- | ---- | ---- |
| x | Tensor | 必选 | 输入数据，对应公式中的x。不支持非连续，数据格式支持ND。 | float16、bfloat16 | 1-7维，最后一维为2H |
| beta | float | 可选 | Situ激活的beta参数，对应公式中的β。默认1.0。 | - | - |
| linear_beta | float | 可选 | Situ激活的linear_beta参数，对应公式中的linear\_beta。默认0.0。 | - | - |
| activate_left | bool | 可选 | 表示gate取x的前半部分还是后半部分，对应公式中的activate\_left。默认false。 | - | - |
| dst_type | int | 可选 | 表示输出y的数据类型，对应公式中cast\_to\_fp8的目标类型。默认36。 | - | - |
| round_mode | str | 可选 | 表示量化舍入模式，公式中cast的舍入方式。默认"rint"。 | - | - |

### dst_type 说明

| dst_type | 含义 | 格式 | 最大值 | emax |
| ---- | ---- | ---- | ---- | ---- |
| 36 | FP8_E4M3FN | 4位指数 + 3位尾数 | 448 | 8 |
| 35 | FP8_E5M2 | 5位指数 + 2位尾数 | 57344 | 15 |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| ---- | ---- | ---- | ---- | ---- | ---- |
| y | Tensor | 必选 | 量化输出，对应公式中的y。不支持非连续，数据格式支持ND。 | float8_e4m3fn、float8_e5m2 | x.shape[:-1]+[H] |
| y_scale | Tensor | 必选 | MX量化的scale（E8M0格式），对应公式中的y\_scale。不支持非连续，数据格式支持ND。 | float8_e8m0fnu | x.shape[:-1]+[ceil(H/64), 2] |

其中H = x.shape[-1] / 2。

## 约束说明

- 该接口支持训练、推理场景下使用。

- 该接口支持单算子模式和TorchAir图模式调用。

- x必须为NPU Tensor。

- x的维数必须大于等于1，最后一维必须为偶数。

- x的数据类型必须为torch.float16或torch.bfloat16。

- beta参数必须大于0。

- dst_type支持36(FP8_E4M3FN)或35(FP8_E5M2)。

- round_mode必须为"rint"。

- axis固定为-1（最后一维），暂不支持其他轴。

- 不支持空Tensor和非连续Tensor。

- 关于y_scale的shape约束说明如下：
  - H = x.shape[-1] / 2
  - scaleNum = ceil(H / 64)
  - y_scale.shape = x.shape[:-1] + [scaleNum, 2]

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
    x, beta=1.0, dst_type=36, round_mode="rint",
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
            x, beta=1.0, dst_type=36, round_mode="rint",
        )
        return y, y_scale

model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
x = torch.randn(16, 128, dtype=torch.bfloat16).npu()
y, y_scale = model(x)
```
