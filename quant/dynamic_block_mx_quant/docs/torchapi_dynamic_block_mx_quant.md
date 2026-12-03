# dynamic_block_mx_quant

## 产品支持情况

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT系列产品</term>：支持

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3系列产品</term>：不支持

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2系列产品</term>：不支持

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2推理产品</term>：不支持

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas推理系列产品</term>：不支持

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas训练系列产品</term>：不支持

<!-- end id6 -->

## 功能说明

- 接口功能：以数据块（32\*32）为基本块对输入做 MX 量化。每个基本块计算一个量化参数 scale，并广播为 -1 轴（scale1）与 -2 轴（scale2）两路 E8M0 输出；块内元素除以 scale 后按 round_mode 转换为 dst_type，得到量化结果 y。
- 计算公式：同[aclnnDynamicBlockMxQuant](./aclnnDynamicBlockMxQuant.md)与[aclnnDynamicBlockMxQuantV2](./aclnnDynamicBlockMxQuantV2.md)功能说明（scale_alg=0 为 OCP 指数算法，scale_alg=1 为 cuBLAS ceil，scale_alg=2 为 Dynamic Dtype Range）。
- 接口版本：本 PTA 接口一个 schema 同时覆盖两套 ACLNN 接口——**不传 `max_low_bound`** 时调用 `aclnnDynamicBlockMxQuant`（V1，兼容旧版 CANN）；**传入 `max_low_bound`** 时调用 `aclnnDynamicBlockMxQuantV2`。

## 函数原型

```python
cann_ops_nn.dynamic_block_mx_quant(
    x,
    *,
    round_mode='rint',
    dst_type=296,
    scale_alg=0,
    dst_type_max=0.0,
    max_low_bound=None
) -> Tuple[Tensor, Tensor, Tensor]
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 待量化的输入数据。`dst_type` 为 FLOAT4 时最后一维必须为偶数。 | float16、bfloat16、float32 | 2 维或 3 维 |
| `round_mode` | str | 可选 | 元素转换舍入模式，支持 `'rint'`/`'round'`/`'floor'`；`dst_type` 为 FP8 时仅支持 `'rint'`。默认 `'rint'`。 | - | - |
| `dst_type` | int | 可选 | 输出 y 的数据类型（torch_npu dtype 枚举）：291=FLOAT8_E5M2，292=FLOAT8_E4M3FN，296=FLOAT4_E2M1，297=FLOAT4_E1M2。默认 `296`。 | - | - |
| `scale_alg` | int | 可选 | scale 计算方法：0=OCP Microscaling Formats (Mx) Specification；1=cuBLAS ceil（仅 FP8）；2=Dynamic Dtype Range（仅 FLOAT4_E2M1）。默认 `0`。 | - | - |
| `dst_type_max` | float | 可选 | 目标数据类型最大值 `Amax(DType)`，仅 `scale_alg=2` 生效；取 `0.0`（使用目标类型最大值）或 `[6.0, 12.0]`。默认 `0.0`。 | - | - |
| `max_low_bound` | float | 可选 | 块内最大绝对值的下界钳位值，仅 `scale_alg=1` 时允许传入，需为非负有限数；`Amax = max(Amax, max_low_bound)`，块内元素全为 0 时不钳位。**不传（默认 None）走 ACLNN V1，传入走 ACLNN V2。** | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | 量化结果。FLOAT4 输出以 uint8 承载（每字节 2 个元素，最后一维减半）；FP8 输出与输入 x 同 shape。 | float4_e2m1/float4_e1m2（uint8 承载）、float8_e5m2、float8_e4m3fn | FLOAT4：`x.shape[:-1] + [N // 2]`；FP8：与 x 一致 |
| `scale1` | Tensor | -1 轴每个 32 元素块的量化 scale，成对存放（末维固定为 2）。 | float8_e8m0fnu | `(..., ceil(ceil(N / 32) / 2), 2)` |
| `scale2` | Tensor | -2 轴每个 32 元素块的量化 scale，成对存放（末维固定为 2）。 | float8_e8m0fnu | `(..., ceil(ceil(M / 32) / 2), N, 2)` |

## 约束说明

- 该接口支持推理场景下使用。
- 执行模式：支持 eager（单算子直接调用）与 TorchAir 图模式调用（converter 见 `torch_extension/graph_convert_dynamic_block_mx_quant.py`）。
- `x` 仅支持 2 维或 3 维；dtype 支持 float16/bfloat16/float32；`dst_type` 为 FLOAT4 时最后一维必须为偶数；不支持空 Tensor。
- `scale_alg=1` 时 `dst_type` 必须为 FLOAT8_E5M2/FLOAT8_E4M3FN；`scale_alg=2` 时 `dst_type` 必须为 FLOAT4_E2M1。
- `dst_type_max` 需为有限值，且为 `0.0` 或 `[6.0, 12.0]`；`scale_alg != 2` 时必须为 `0.0`。
- `max_low_bound` 仅在 `scale_alg=1` 时允许传入；传入即走 ACLNN V2 接口。`max_low_bound=0.0` 与不传的数值行为一致，但不传时走 V1 接口。

## 确定性计算

- 默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  M, N = 128, 256
  x = torch.randn(M, N, dtype=torch.bfloat16).npu()

  # V1 接口（不传 max_low_bound）：OCP 算法 + FLOAT4_E2M1 输出
  y, scale1, scale2 = cann_ops_nn.dynamic_block_mx_quant(x, dst_type=296, scale_alg=0)
  print(y.shape, scale1.shape, scale2.shape)  # torch.Size([128, 128]) torch.Size([128, 4, 2]) torch.Size([2, 256, 2])

  # V2 接口（传 max_low_bound）：cuBLAS ceil 算法 + FP8 输出 + 下界钳位
  y, scale1, scale2 = cann_ops_nn.dynamic_block_mx_quant(
      x, dst_type=292, scale_alg=1, max_low_bound=0.5)
  print(y.shape, y.dtype)  # torch.Size([128, 256]) torch.float8_e4m3fn
  ```

- TorchAir 图模式调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn

  class Model(torch.nn.Module):
      def forward(self, x):
          return cann_ops_nn.dynamic_block_mx_quant(
              x, dst_type=292, scale_alg=1, max_low_bound=0.5)

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(128, 256, dtype=torch.bfloat16).npu()
  y, scale1, scale2 = model(x)
  ```
