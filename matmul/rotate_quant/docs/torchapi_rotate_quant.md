# rotate_quant

## 产品支持情况

<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- Atlas 200I/500 A2推理产品：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：不支持
<!-- end id6 -->

## 功能说明

对输入最后一维按长度 K 划分，每段与对应的旋转矩阵相乘，再对乘积进行量化，返回量化结果和缩放因子。

令 B=N/K，输入第 m 行的第 b 段为 $X_{m,b}\in\mathbb{R}^{K}$，则旋转结果为：

$$
Z_{m,b}=X_{m,b}R_b.
$$

普通模式下，rotation 为 (K,K) 时所有段共享同一旋转矩阵；为 (B,K,K) 时第 b 段使用 rotation[b]。分组模式沿 M 轴连续划分 X，第 e 组为 $X_e$，计算规则为：

$$
Z_{e,m,b}=X_{e,m,b}R_{e,b}.
$$

rotation 为 (E,K,K) 时，组内所有段共享 rotation[e]；为 (E,B,K,K) 时使用 rotation[e,b]。各组的旋转结果按原 M 轴位置组成输出。

Ascend 950 支持可选的 alpha 裁剪和 MX 量化，沿最后一维每 32 个元素计算一个缩放因子。Atlas A2/A3 支持按行进行 INT8/INT4 动态量化。完整数学语义分别见 [aclnnRotateQuant](aclnnRotateQuant.md) 和 [aclnnRotateQuantV2](aclnnRotateQuantV2.md)。

## 函数原型

```python
cann_ops_nn.rotate_quant(
    x, rotation, *, alpha=None, dst_dtype=None, axis=-1,
    round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False,
    group_list=None, group_list_type=0
) -> (Tensor y, Tensor scale)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | 待旋转量化的输入。分组时仅支持二维。 | float16、bfloat16 | 普通模式为 (*,N)，分组模式为 (M,N)；各平台限制见约束说明。 |
| rotation | Tensor | 必选 | 旋转矩阵，数据类型必须与 x 相同。 | float16、bfloat16 | 普通模式为 (K,K) 或 (N/K,K,K)；分组模式为 (E,K,K) 或 (E,N/K,K,K)。 |
| alpha | Tensor | 可选 | 裁剪系数，默认 None。Ascend 950 上有效范围为 (0,1)，None 或范围外的值不做裁剪。 | bfloat16 | (1,) |
| dst_dtype | int / torch.dtype | 可选 | 指定量化目标类型；None 按 torch.int8 处理，保持原 Torch 接口默认值。Ascend 950 必须显式指定 MX 类型。 | 见下表 | - |
| axis | int | 可选 | 量化轴，只支持 -1 或 x.dim()-1；默认 -1。 | - | - |
| round_mode | str | 可选 | 量化结果的取整方式：rint、round、floor，默认 rint。MXFP8 仅支持 rint。 | - | - |
| scale_alg | int | 可选 | 缩放因子计算方法。MXFP4 支持 0、2，MXFP8 支持 0、1，INT8/INT4 仅支持 0；默认 0。 | - | - |
| dst_type_max | float | 可选 | 量化目标最大值。scale_alg=2 时必须在 [6,12]，其他情况必须为 0；默认 0.0。 | - | - |
| transpose_y | bool | 可选 | 当前仅支持 False；默认 False。 | - | - |
| group_list | Tensor | 可选 | M 轴分组列表，默认 None，表示普通模式。 | int64 | (E,) |
| group_list_type | int | 可选 | 0 表示 cumsum，1 表示 count；默认 0。group_list=None 时仍须为 0 或 1。 | - | - |

alpha、dst_dtype、axis、round_mode、scale_alg、dst_type_max、transpose_y、group_list 均为关键字参数。axis、round_mode、scale_alg、dst_type_max、transpose_y 显式传入 None 时，分别采用 -1、rint、0、0.0、False。

## 返回值说明

| dst_dtype | 支持产品 | y 的实际数据类型 | y 的实际 shape | scale 的实际数据类型和 shape |
| --- | --- | --- | --- | --- |
| torch.int8（或 1、None） | Atlas A2/A3 | torch.int8 | (M,N) | torch.float32，(M,) |
| torch.quint4x2（或 16） | Atlas A2/A3 | torch.int32 | (M,N/8) | torch.float32，(M,) |
| torch_npu.float4_e2m1fn_x2（或 296） | Ascend 950 | torch.uint8 | (*,N/2) | torch.uint8，(*,ceil(N/64),2) |
| torch.float8_e5m2 / torch_npu.float8_e5m2（或 23、291） | Ascend 950 | torch.float8_e5m2 | (*,N) | torch.uint8，(*,ceil(N/64),2) |
| torch.float8_e4m3fn / torch_npu.float8_e4m3fn（或 24、292） | Ascend 950 | torch.float8_e4m3fn | (*,N) | torch.uint8，(*,ceil(N/64),2) |

分组模式下，表中的 `*` 为 M。所有返回张量均位于 x 所在的 NPU 设备上。

INT4 输出每个 int32 打包 8 个 INT4 值；FP4 输出每个 uint8 打包 2 个 FP4 值。MX scale 使用 uint8 保存 FLOAT8_E8M0 编码，不能将该字节的整数值直接视为缩放因子。上述打包规则与算子仓 FlatQuant Torch 接口一致。

## 约束说明

- 支持非连续输入，ACLNN层会先将其转换为连续Tensor后再交给kernel处理。返回的y和scale由接口分配为连续Tensor。
- 仅支持单算子模式调用，不支持图模式调用。
- 不传 group_list 时调用普通 RotateQuant；传入 group_list 时调用 RotateQuantV2，需要安装包含该接口的算子库。
- Ascend 950PR&950DT 系列产品：
  - 普通模式 x 的维度范围为 [1,7]，rotation 支持 (K,K) 或 (N/K,K,K)。
  - 分组模式 x 为 (M,N)，rotation 支持 (E,K,K) 或 (E,N/K,K,K)。M 可为 0，N 必须大于 0。
  - K 仅支持 32、64、128、256；N 必须是 K 的整数倍。
  - 仅支持 MXFP4-E2M1、MXFP8-E4M3FN、MXFP8-E5M2 量化输出。
- Atlas A2/A3 系列产品：
  - x 仅支持二维 (M,N)，rotation 仅支持二维 (K,K)。
  - N 必须是 K 的整数倍且能被 8 整除；非空计算时 N 范围为 [128,16000]，K 范围为 [16,1024]。
  - 仅支持 INT8/INT4 输出；alpha 和 group_list 仅支持 None。
- group_list 非 None 时，仅支持 Ascend 950PR&950DT 系列产品；group_list 为 NPU 上的一维 int64 Tensor，长度满足 1≤E≤1024，并与 rotation 第一维相同；不支持长度为 0 的列表。
- group_list_type=0 时，列表须为非负、单调不减的累计行数，末项不超过 M；group_list_type=1 时，列表须为非负的各组行数，总和不超过 M。
- 普通模式的空 Tensor 行为与 ACLNN 接口一致，返回相应 shape 的空输出。

## 确定性计算

默认支持确定性计算

## 调用说明

Ascend 950 普通 MXFP8 量化，使用每个 N 轴片段独立的旋转矩阵：

```python
import torch
import torch_npu
import cann_ops_nn

M, N, K = 640, 4096, 128
x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
rotation = torch.randn(N // K, K, K, dtype=x.dtype, device=x.device)
y, scale = cann_ops_nn.rotate_quant(x, rotation, dst_dtype=torch.float8_e4m3fn)
assert y.shape == (M, N)
assert scale.shape == (M, (N + 63) // 64, 2)
```

Ascend 950 分组 MXFP4 量化，支持组内共享和按 N 轴片段独立两种旋转矩阵：

```python
import torch
import torch_npu
import cann_ops_nn

M, N, K, E = 640, 4096, 128, 4
x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
group_list = torch.tensor([160, 160, 160, 160], dtype=torch.int64, device=x.device)
group_cumsum = torch.tensor([160, 320, 480, 640], dtype=torch.int64, device=x.device)
alpha = torch.tensor([0.95], dtype=torch.bfloat16, device=x.device)

for rotation_shape in ((E, K, K), (E, N // K, K, K)):
    rotation = torch.randn(rotation_shape, dtype=x.dtype, device=x.device)
    y, scale = cann_ops_nn.rotate_quant(
        x, rotation, alpha=alpha, dst_dtype=torch_npu.float4_e2m1fn_x2,
        scale_alg=2, dst_type_max=6.0, group_list=group_list, group_list_type=1,
    )
    assert y.shape == (M, N // 2)
    assert scale.shape == (M, (N + 63) // 64, 2)

    # 仅将组表改为 cumsum 表达，保持输入、rotation 和量化参数一致。
    y_cumsum, scale_cumsum = cann_ops_nn.rotate_quant(
        x, rotation, alpha=alpha, dst_dtype=torch_npu.float4_e2m1fn_x2,
        scale_alg=2, dst_type_max=6.0, group_list=group_cumsum, group_list_type=0,
    )
    assert torch.equal(y, y_cumsum)
    assert torch.equal(scale, scale_cumsum)
```

Atlas A2/A3 普通 INT8 量化，在对应产品上单独运行：

```python
import torch
import torch_npu
import cann_ops_nn

x = torch.randn(128, 512, dtype=torch.float16, device="npu:0")
rotation = torch.randn(64, 64, dtype=x.dtype, device=x.device)
y, scale = cann_ops_nn.rotate_quant(x, rotation)
assert y.dtype == torch.int8 and y.shape == (128, 512)
assert scale.dtype == torch.float32 and scale.shape == (128,)
```
