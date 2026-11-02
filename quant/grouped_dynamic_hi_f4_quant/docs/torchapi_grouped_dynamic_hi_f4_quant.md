# cann_ops_nn.grouped_dynamic_hi_f4_quant

## 产品支持情况

- <term>Ascend 960DT</term>：支持

## 功能说明

- 接口功能：

  基于 HiF4（HiFloat4）量化规范的分组动态量化算子，采用三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4）。将输入 `x` 的第 0 维按 `group_index` 分组，每个分组内沿第 0 维（-2 轴）方向按 64 个元素为一组（Block）进行在线量化，输出两路：量化后的 HiFloat4 元素 `y`、按分组组织的三层缩放因子 `scale`。底层封装 `aclnnGroupedDynamicHiF4Quant`。

- 计算流程：

  1. 按 `group_index` 将输入 `x` 的第 0 维划分为若干分组。
  2. 每个分组内，沿第 0 维（-2 轴）按 64 个元素为一个 Block，通过三级层级计算 Ea（E6M2）、Eb（E1M0）、Ec（E1M0）缩放因子。
  3. 对元素进行 S1P2 打包得到量化输出 `y`。
  4. 三层缩放因子按分组组织后输出 `scale`。

## 函数原型

```python
torch.ops.cann_ops_nn.grouped_dynamic_hi_f4_quant(
    x,
    group_index,
    scale_alg=0,
) -> (Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 输入张量，-1 轴大小需为 64 的倍数。 | `torch.float16`、`torch.bfloat16` | 2 维 `[m, n]` |
| `group_index` | Tensor | 必选 | 分组边界索引（不含起始 0）：取值 ≥ 0、非递减、最后一个元素等于 `m`。 | `torch.int32` | 1 维 `[g]` |
| `scale_alg` | int | 可选 | Eb/Ec 缩放因子比较阈值选择，支持 `0`、`1`，默认 `0`。`0` 时阈值为 4/2，`1` 时阈值为 3.75/1.875。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | HiF4 量化输出（S1P2，每两个 4-bit 元素打包为一个字节）。 | `torch.uint8`（HiFloat4 打包） | `[m, n // 2]` |
| `scale` | Tensor | 按分组组织的三层缩放因子打包。 | `torch.float32`（HiFloat4_SCALE 编码载体） | `[m // 64 + g, n, 1]` |

其中 `m = x.shape[0]`，`n = x.shape[1]`，`g = group_index.shape[0]`。

`scale` 的第 0 维遵循底层算子的分组预留布局 `m // 64 + g`，不是各组有效 Block 数之和。
各组的 scale 起始行是 `group_start // 64 + group_id`（`group_id` 从 0 开始），预留区域的内容不保证有效，不应作为有效缩放因子读取。

示例：

```
x.shape = [128, 128], group_index.shape = [2]（如 group_index = [64, 128]）
  → y.shape     = [128, 64]
  → scale.shape = [4, 128, 1]    # 128 // 64 + 2 = 4
```

## 约束说明

- 输入 `x` 仅支持 2 维，且 -1 轴大小必须为 64 的倍数。
- `group_index` 为 int32 一维非空张量，取值 ≥ 0 且非递减，最后一个元素必须等于 `x.shape[0]`。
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

  x = torch.randn(128, 128, dtype=torch.bfloat16).npu()
  group_index = torch.tensor([64, 128], dtype=torch.int32).npu()
  y, scale = torch.ops.cann_ops_nn.grouped_dynamic_hi_f4_quant(x, group_index)
  ```

- 图模式（torchair）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  class Model(torch.nn.Module):
      def forward(self, x, group_index):
          y, scale = torch.ops.cann_ops_nn.grouped_dynamic_hi_f4_quant(x, group_index)
          return y, scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=True)
  x = torch.randn(128, 128, dtype=torch.bfloat16).npu()
  group_index = torch.tensor([64, 128], dtype=torch.int32).npu()
  y, scale = model(x, group_index)
  ```
