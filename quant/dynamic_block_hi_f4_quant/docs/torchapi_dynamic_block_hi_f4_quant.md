# cann_ops_nn.dynamic_block_hi_f4_quant

## 产品支持情况

- <term>Ascend 960DT</term>：支持

## 功能说明

- 接口功能：

  基于 MX（Microscaling）量化规范的动态量化算子，采用 HiF4 三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4），对输入张量沿 -1 轴和 -2 轴方向按 64×64 基本块进行在线量化，输出三路：量化后的 HiFloat4 元素 `y`、-1 轴方向的缩放因子 `scale1`、-2 轴方向的缩放因子 `scale2`。底层封装 `aclnnDynamicBlockHiF4Quant`。

- 计算流程：

  1. 将输入 `x` 沿 -1 轴和 -2 轴方向按 64×64 基本块切分。
  2. 每个 64×64 基本块内，通过三级层级计算 Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。
  3. 对元素进行 S1P2 打包得到量化输出 `y`。
  4. 输出 -1 轴方向和 -2 轴方向各自打包的三层缩放因子 `scale1`、`scale2`。

## 函数原型

```python
torch.ops.cann_ops_nn.dynamic_block_hi_f4_quant(
    x,
    *,
    round_mode="rint",
    scale_alg=0,
) -> (Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 输入张量，-1 轴和 -2 轴大小需为 64 的倍数。 | `torch.float16`、`torch.bfloat16` | 2-7 维 |
| `round_mode` | str | 可选 | 取整模式，支持 `"rint"`、`"trunc"`，默认 `"rint"`。 | - | - |
| `scale_alg` | int | 可选 | Eb/Ec 缩放因子比较阈值选择，支持 `0`、`1`，默认 `0`。`0` 时阈值为 4/2，`1` 时阈值为 3.75/1.875。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | HiF4 量化输出（S1P2，每两个 4-bit 元素打包为一个字节）。 | `torch.uint8`（HiFloat4 打包） | `x.shape[:-1] + [D // 2]` |
| `scale1` | Tensor | -1 轴方向三层缩放因子打包。 | `torch.float32`（HiFloat4_SCALE 编码载体） | `x.shape[:-1] + [D // 64] + [1]` |
| `scale2` | Tensor | -2 轴方向三层缩放因子打包。 | `torch.float32`（HiFloat4_SCALE 编码载体） | `x.shape[:-2] + [M // 64] + [D] + [1]` |

其中 `D = x.shape[-1]`，`M = x.shape[-2]`。

示例：

```
x.shape = [128, 128]
  → y.shape      = [128, 64]
  → scale1.shape = [128, 2, 1]
  → scale2.shape = [2, 128, 1]

x.shape = [32, 128, 128]
  → y.shape      = [32, 128, 64]
  → scale1.shape = [32, 128, 2, 1]
  → scale2.shape = [32, 2, 128, 1]
```

## 约束说明

- 输入 `x` 的 rank 范围为 `[2, 7]`。
- 输入 `x` 的 -1 轴和 -2 轴大小必须为 64 的倍数。
- 输出 `y` 为 HIFLOAT4 格式（S1P2），每两个 4-bit 元素打包为一个 uint8。
- 输出 `scale1`/`scale2` 为 HIFLOAT4_SCALE 格式，每个 Block 4 字节（Ea + Eb + Ec 打包）。
- `scale1`/`scale2` 的 `torch.float32` 仅作为 4 字节编码载体，不代表普通浮点数值；图模式通过 Bitcast 保留编码并返回相同的存储 dtype。
- `round_mode` 仅支持 `"rint"`、`"trunc"`。
- `scale_alg` 仅支持 `0`、`1`，默认 `0`。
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

  x = torch.randn(128, 128, dtype=torch.bfloat16).npu()
  y, scale1, scale2 = torch.ops.cann_ops_nn.dynamic_block_hi_f4_quant(x)
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x):
          y, scale1, scale2 = torch.ops.cann_ops_nn.dynamic_block_hi_f4_quant(x)
          return y, scale1, scale2

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=True)
  x = torch.randn(128, 128, dtype=torch.bfloat16).npu()
  y, scale1, scale2 = model(x)
  ```
