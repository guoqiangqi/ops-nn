# cann_ops_nn.dynamic_hi_f4_quant

## 产品支持情况

- <term>Ascend 960DT</term>：支持

## 功能说明

- 接口功能：

  基于 HiF4（HiFloat4）量化规范的动态量化算子，采用三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4），对输入张量沿指定 `axis` 方向按 64 个元素为一组（Block）进行在线量化，输出两路：量化后的 HiFloat4 元素 `y`、`axis` 方向打包的三层缩放因子 `scale`。底层封装 `aclnnDynamicHiF4Quant`。

- 计算流程：

  1. 将输入 `x` 沿 `axis` 方向按 64 个元素为一个 Block 切分。
  2. 每个 Block 内，通过三级层级计算 Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。
  3. 对元素进行 S1P2 打包得到量化输出 `y`。
  4. 输出 `axis` 方向打包的三层缩放因子 `scale`。

## 函数原型

```python
torch.ops.cann_ops_nn.dynamic_hi_f4_quant(
    x,
    *,
    axis=-1,
    scale_alg=0,
) -> (Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 输入张量，量化轴方向大小需为 64 的倍数（`axis=-1` 时 `-1` 轴、`axis=-2` 时 `-1` 和 `-2` 轴）。 | `torch.float16`、`torch.bfloat16` | 2-7 维 |
| `axis` | int | 可选 | 量化轴，支持 `-1`、`-2`（或等价的正数索引），默认 `-1`。 | - | - |
| `scale_alg` | int | 可选 | Eb/Ec 缩放因子比较阈值选择，支持 `0`、`1`，默认 `0`。`0` 时阈值为 4/2，`1` 时阈值为 3.75/1.875。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | HiF4 量化输出（S1P2，每两个 4-bit 元素打包为一个字节）。 | `torch.uint8`（HiFloat4 打包） | `x.shape[:-1] + [D // 2]` |
| `scale` | Tensor | `axis` 方向三层缩放因子打包。 | `torch.float32`（HiFloat4_SCALE 编码载体） | `axis=-1`：`x.shape[:-1] + [D // 64] + [1]`；`axis=-2`：`x.shape[:-2] + [M // 64] + [D] + [1]` |

其中 `D = x.shape[-1]`，`M = x.shape[-2]`。

示例：

```
x.shape = [1024, 512], axis = -1
  → y.shape     = [1024, 256]
  → scale.shape = [1024, 8, 1]

x.shape = [1024, 512], axis = -2
  → y.shape     = [1024, 256]
  → scale.shape = [16, 512, 1]
```

## 约束说明

- 输入 `x` 的 rank 范围为 `[2, 7]`。
- `axis` 仅支持 `-1`、`-2`（或指向末轴/倒数第二轴的等价正数索引），且取值需在输入维度范围内。
- `axis=-1` 时，输入 `x` 的 `-1` 轴大小必须为 64 的倍数；`axis=-2` 时，输入 `x` 的 `-1` 轴和 `-2` 轴大小都必须为 64 的倍数。
- `scale_alg` 仅支持 `0`、`1`，默认 `0`。
- 输出 `y` 为 HIFLOAT4 格式（S1P2），每两个 4-bit 元素打包为一个 uint8。
- 输出 `scale` 为 HIFLOAT4_SCALE 格式，每个 Block 4 字节（Ea + Eb + Ec 打包）。
- `scale` 的 `torch.float32` 仅作为 4 字节编码载体，不代表普通浮点数值；图模式通过 Bitcast 保留编码并返回相同的存储 dtype。
- 单算子模式与 TorchAir 图模式均支持。

## 确定性与精度

- 确定性计算：默认支持确定性计算。
- 精度要求：二进制一致。

## 调用说明

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  x = torch.randn(1024, 512, dtype=torch.bfloat16).npu()
  y, scale = torch.ops.cann_ops_nn.dynamic_hi_f4_quant(x, axis=-1)
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x):
          y, scale = torch.ops.cann_ops_nn.dynamic_hi_f4_quant(x, axis=-1)
          return y, scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=True)
  x = torch.randn(1024, 512, dtype=torch.bfloat16).npu()
  y, scale = model(x)
  ```
