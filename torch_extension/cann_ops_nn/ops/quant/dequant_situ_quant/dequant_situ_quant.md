# cann_ops_nn.dequant_situ_quant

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

- 接口功能：

  对输入`x`执行反量化(Dequant)、Situ激活函数和量化(Quant)的融合计算。底层封装`aclnnDequantSituQuant`。

- 计算流程：

  1. 反量化（根据x数据类型选择路径）：
     - INT8: `dequantOut = cast_to_float(x) * weight_scale + bias`
     - INT32: `dequantOut = cast_to_float(x) * weight_scale * activation_scale + bias`
     - BF16/FLOAT16: `dequantOut = cast_to_float(x)`（预反量化）
  2. Situ激活：
     - 将 `dequantOut` 最后一维均分为 `gate` 和 `up` 两部分（由 `activate_left` 决定方向）
     - `situ_a = beta * tanh(gate / beta) * sigmoid(gate)`
     - 当 `linear_beta > 0` 时，`up = linear_beta * tanh(up / linear_beta)`
     - `situOut = situ_a * up`
  3. 量化：
     - static: `y = trunc(situOut / quant_scale + quant_offset)`
     - dynamic: `scale = absmax(situOut) / 127`，`y = trunc(situOut / scale)`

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

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 输入数据，最后一维必须为偶数。 | `torch.int8` / `torch.int32` / `torch.bfloat16` / `torch.float16` | INT8: 2-8维；其他: 2维，最后一维为 2H |
| `weight_scale` | Tensor | 可选 | 反量化weight scale。INT8/INT32必选。 | `torch.float32` | 1维，shape为`(2H,)`或`(1,)` |
| `activation_scale` | Tensor | 可选 | 反量化activation scale。仅INT32必选。 | `torch.float32` | 1维，shape为`(1,)` |
| `bias` | Tensor | 可选 | 反量化bias。 | `torch.float32` | 1维，shape为`(2H,)`或`(1,)` |
| `quant_scale` | Tensor | 可选 | 量化scale。`quant_type="static"`时必选；`quant_type="dynamic"`时作为smoothScale。仅INT8使用。 | `torch.float32` | 1维，shape为`(H,)`或`(1,)` |
| `quant_offset` | Tensor | 可选 | 量化offset。仅`quant_type="static"`时有效。 | `torch.float32` | 1维，shape为`(H,)`或`(1,)` |
| `group_index` | Tensor | 可选 | MoE group索引。INT32/BF16/FLOAT16可选。 | `torch.int64` | 1维，shape为`(K,)` |
| `beta` | float | 可选 | Situ激活的beta参数，不能为0。默认4.0。 | - | - |
| `linear_beta` | float | 可选 | Situ激活的linear_beta参数，≤0时不启用。默认25.0。 | - | - |
| `activate_left` | bool | 可选 | gate取左半部分(true)还是右半部分(false)。默认true。 | - | - |
| `quant_type` | str | 可选 | 量化模式，支持 `"static"` 和 `"dynamic"`。默认 `"dynamic"`。 | - | - |

### quant_type 说明

| `quant_type` | 含义 | `quant_scale` | `quant_offset` |
| --- | --- | --- | --- |
| `"static"` | 静态量化 | 必选 | 可选 |
| `"dynamic"` | 动态量化 | 可选（作为smoothScale） | 不生效 |

### 各数据类型的输入约束

| x 数据类型 | 必选输入 | 可选输入 | 禁止输入 |
|------------|----------|----------|----------|
| INT8 | x, weight_scale | bias, quant_scale, quant_offset | activation_scale, group_index |
| INT32 | x, weight_scale, activation_scale | bias, group_index | quant_scale, quant_offset |
| BF16 | x | — | weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index |
| FLOAT16 | x | — | weight_scale, activation_scale, bias, quant_scale, quant_offset, group_index |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | 量化输出。 | `torch.int8` | INT8: `x.shape[:-1] + [H]`；其他: `[M, H]` |
| `y_scale` | Tensor | 动态量化scale。static模式下为无意义值。 | `torch.float32` | INT8: `x.shape[:-1]`；其他: `[M]` |

其中 `H = x.shape[-1] / 2`。

## 约束说明

- 该接口支持单算子模式和TorchAir图模式调用。
- `x`及可选Tensor均需为NPU Tensor；可选Tensor可以传`None`。
- `x`的最后一维必须为偶数。INT8维度≥2维，INT32/BF16/FLOAT16为2维。
- `beta`参数不能为0。
- 当`quant_type="static"`时，`quant_scale`必须提供。
- 支持空Tensor（当`x.size(0) == 0`时直接返回空输出）。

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
