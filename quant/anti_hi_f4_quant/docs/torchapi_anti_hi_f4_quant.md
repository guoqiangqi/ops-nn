# cann_ops_nn.anti_hi_f4_quant

## 产品支持情况

- <term>Ascend 960DT</term>：支持

## 功能说明

- 接口功能：

  HiF4 反量化算子。将 HiFloat4（S1P2 编码，4-bit）量化数据结合三层缩放因子（Ea/Eb/Ec）反量化为高精度浮点格式（FLOAT16 或 BFLOAT16），与 `dynamic_hi_f4_quant` 的输出配套使用。底层封装 `aclnnAntiHiF4Quant`。

- 计算公式：

  `y = element_value × Ec × Eb × Ea`

  其中 `element_value` 为 S1P2 解码后的元素值，Ea 为 Block Scale（E6M2），Eb/Ec 为 Sub-block/Micro-block Scale（E1M0）。

## 函数原型

```python
torch.ops.cann_ops_nn.anti_hi_f4_quant(
    x,
    scale,
    *,
    dst_type=27,
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | HiF4 量化数据，torch 侧以 uint8 打包存储（每字节 2 个 4-bit 元素）。-1/-2 轴对应的逻辑元素数需为 64 的倍数。 | `torch.uint8`（HiFloat4 打包） | 2-7 维，末维为逻辑元素数的一半 |
| `scale` | Tensor | 必选 | 三层缩放因子（Ea/Eb/Ec 打包），torch 侧以 float32 存储。PER_CHANNEL：`x.shape[:-1] + [ceil(D/64), 1]`（axis=-1 量化）；PER_HEAD：`x.shape[:-2] + [ceil(M/64), D, 1]`（axis=-2 量化）。量化模式由 scale 的 shape 自动判定。 | `torch.float32`（HiFloat4_SCALE） | 3-8 维（rank = x rank + 1） |
| `dst_type` | int | 可选 | 输出数据类型：`1`=float16，`27`=bfloat16，默认 `27`。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | 反量化输出。 | 由 `dst_type` 决定（float16/bfloat16） | `x.shape[:-1] + [D]`，其中 `D = x.shape[-1] × 2` |

示例：

```
x.shape = [64, 64]（uint8，即 64×128 个 HiF4 元素）, scale.shape = [64, 2, 1], dst_type = 27
  → y.shape = [64, 128]    # 末维为 x 末维 × 2（还原元素个数）
```

## 约束说明

- 输入 `x` 的 rank 范围为 `[2, 7]`，dtype 必须为 uint8。
- 输入 `scale` 的 rank 范围为 `[3, 8]`（= x rank + 1），shape 需与 PER_CHANNEL/PER_HEAD 模式匹配。
- `scale` 必须为连续的 `torch.float32` 张量，并与 `x` 位于同一设备；float32 仅作为 HIFLOAT4_SCALE 的 4 字节编码载体，不代表普通浮点数值。
- `x` 的 -1 轴和 -2 轴对应的逻辑元素数（末维 × 2）都必须为 64 的倍数。
- `dst_type` 仅支持 `1`、`27`。
- `grouped_dynamic_hi_f4_quant` 的 scale 包含分组预留空间，与本接口支持的 scale 布局不同，不能直接传入。
- HiF4 无 offset（zeroPointsType=NO_OFFSET）、无 sqrt（NO_SQRT_MODE）。
- 单算子模式与 TorchAir 图模式均支持。

## 确定性与精度

- 确定性计算：默认支持确定性计算。
- 精度要求：二进制一致。

## 调用说明

- 单算子模式调用（量化-反量化 round-trip）：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  x = torch.randn(64, 128, dtype=torch.bfloat16).npu()
  y_quant, scale = torch.ops.cann_ops_nn.dynamic_hi_f4_quant(x, axis=-1)
  # y_quant: uint8 [64, 64]；scale: float32 [64, 2, 1]
  y = torch.ops.cann_ops_nn.anti_hi_f4_quant(y_quant, scale, dst_type=27)
  # y: bfloat16 [64, 128]
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x):
          y_quant, scale = torch.ops.cann_ops_nn.dynamic_hi_f4_quant(x, axis=-1)
          y = torch.ops.cann_ops_nn.anti_hi_f4_quant(y_quant, scale, dst_type=27)
          return y, scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=True)
  x = torch.randn(64, 128, dtype=torch.bfloat16).npu()
  y, scale = model(x)
  ```
