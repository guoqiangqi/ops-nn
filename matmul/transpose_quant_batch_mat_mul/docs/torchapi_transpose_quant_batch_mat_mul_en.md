# transpose_quant_batch_mat_mul

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T19:12:58.207Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Performs the quantized matrix multiplication of tensor x1 and tensor x2. The bottom layer encapsulates aclnnTransposeQuantBatchMatMul; when x2 is in FRACTAL_NZ format, it encapsulates aclnnTransposeQuantBatchMatMulWeightNz. This API supports five quantization modes: **MX quantization** (MXFP8 and MXFP4), **FP8 quantization** (K-C), **HIFP8 quantization**, **HIFP4 quantization**, and **INT8 W8A8 K-C**.
- Description of the five quantization modes:

  | Quantization Mode | x1/x2 Data Type | x1_scale | x2_scale | K/N Constraints |
  | --- | --- | --- | --- | --- |
  | MX | torch.float8_e4m3fn (MXFP8) or torch.uint8 (MXFP4, with x1_dtype/x2_dtype set to float4_e2m1fn_x2) | torch.float8_e8m0fnu, 4D | torch.float8_e8m0fnu, 4D | K is a multiple of 64; N is unrestricted |
  | FP8 (K-C) | torch.float8_e4m3fn and torch.float8_e5m2 (any combination) | torch.float32, 1D (M,) | torch.float32, 1D (N,) | K=512, N=128 |
  | HIFP8 | torch.uint8 (hifloat8 storage, with x1_dtype/x2_dtype set to torch_npu.hifloat8) | Not passed (None) | torch.uint64 or torch.int64 (interpreted bitwise; the lower 32 bits are the float32 bit pattern), 1D (N,), per-channel FIXPIPE dequantization scale | K and N are unrestricted but must be positive |
  | HIFP4 | torch.uint8 (hifloat4 4-bit packed storage, with x1_dtype/x2_dtype set to hifloat4) | torch.float32 (4 bytes, with x1_scale_dtype set to hifloat4_scale), 4D | torch.float32 (4 bytes, with x2_scale_dtype set to hifloat4_scale), 4D | K is a multiple of 64 |
  | INT8 W8A8 (K-C) | torch.int8 | torch.float32, 2D (M, B) | torch.float32, 2D (B, N) | K is a multiple of 32; N is a multiple of 16 |

- Formula (taking each slice along the batch dimension as an example):

  - MX quantization:

    $$
    y[m, n] = \sum_{j=0}^{K/32-1} \left(\left(\sum_{k=0}^{31} x1[m, j \times 32 + k] \cdot x2[j \times 32 + k, n]\right) \cdot x1Scale[m, \lfloor j/2 \rfloor, j \bmod 2] \cdot x2Scale[\lfloor j/2 \rfloor, n, j \bmod 2]\right)
    $$

    Where K is the K-axis length of the matrix multiplication, and x1Scale and x2Scale are MX quantization scale factors encoded in torch.float8_e8m0fnu. The formula is for the b-th batch slice (the batch index is omitted); x1Scale is indexed by [m, b, floor(j/2), j mod 2]; x2Scale is indexed by [b, floor(j/2), n, j mod 2] when perm_x2 is [0, 1, 2], and by [b, n, floor(j/2), j mod 2] when perm_x2 is [0, 2, 1]. The intermediate results of the matrix multiplication are scaled and accumulated in groups of 32 elements along the K axis.

  - FP8 (K-C) quantization:

    $$
    y[m, n] = \left(\sum_{k=0}^{K-1} x1[m, k] \cdot x2[k, n]\right) \cdot x1Scale[m] \cdot x2Scale[n]
    $$

  - HIFP8 quantization:

    $$
    y[m, n] = \left(\sum_{k=0}^{K-1} x1[m, k] \cdot x2[k, n]\right) \cdot x2Scale[n]
    $$

    Where x1 and x2 are HIFLOAT8 data, and x2Scale is the Fixpipe per-channel dequantization scale factor.

  - INT8 W8A8 (K-C):

    $$
    y[m, b, n] = \mathrm{bf16}\left(\mathrm{fp32}\left(\sum_{k} x1[m, b, k] \cdot x2[b, k, n]\right) \cdot x1Scale[m, b] \cdot x2Scale[b, n]\right)
    $$

    dtype supports only 27 (torch.bfloat16). perm_x2 supports only [0, 1, 2].

  - HIFP4 quantization:

    $$
    y[m, n] = \sum_{j=0}^{\lceil K/64 \rceil-1} \left(\left(\sum_{k=0}^{63} x1[m, j \times 64 + k] \cdot x2[j \times 64 + k, n]\right) \cdot x1Scale[m, j, 0] \cdot x2Scale[j, n, 0]\right)
    $$

    Where K is the K-axis length of the matrix multiplication, and x1Scale/x2Scale are scale factors encoded in hifloat4_scale. The formula is for the b-th batch slice (the batch index is omitted); x1Scale is indexed by [m, b, j, 0]; x2Scale is indexed by [b, j, n, 0] when perm_x2 is [0, 1, 2], and by [b, n, j, 0] when perm_x2 is [0, 2, 1]. K must be a multiple of 64.

- Example: Assume that the shape of x1 is (M, B, K), the shape of x2 is (B, K, N), and the shape of output y is (M, B, N).

## Function Prototype

```python
cann_ops_nn.transpose_quant_batch_mat_mul(
    x1,
    x2,
    *,
    dtype,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    group_sizes=None,
    perm_x1=None,
    perm_x2=None,
    perm_y=None,
    batch_split_factor=None,
    x1_dtype=None,
    x2_dtype=None,
    x1_scale_dtype=None,
    x2_scale_dtype=None,
) -> Tensor
```

## Parameters

| Parameter | Type | Optional/Required | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| x1 | Tensor | Required | Left matrix in the matrix multiplication, with shape (M, B, K). In MXFP4 use cases, the last dimension of the tensor is the physical length K/2 after FP4 packing. In HIFP8 use cases, the storage type is torch.uint8, and x1_dtype is set to HIFLOAT8. | torch.float8_e4m3fn/torch.float8_e5m2/torch.int8; in MXFP4 and HIFP8 use cases, the actual storage type (for example, torch.uint8), with the logical type specified through x1_dtype | 3D, (M, B, K) |
| x2 | Tensor | Required | Right matrix in the matrix multiplication, with the same data type and K-axis length as x1. The shape is (B, K, N) when perm_x2 is [0, 1, 2]; (B, N, K) when perm_x2 is [0, 2, 1]. In MXFP4 use cases, the last dimension of the tensor is the physical length (N/2 or K/2) after FP4 packing. | Same as x1 | 3D |
| dtype | int | Required | Data type enumeration value of output y: 1 indicates torch.float16, 27 indicates torch.bfloat16, and 34 indicates HIFLOAT8 (supported only in T-C quantization; carried as torch.uint8 on the torch side). | int64 | - |
| bias | Tensor | Optional | Bias added after the matrix multiplication. Reserved parameter, currently not supported. You must pass in None. | - | - |
| x1_scale | Tensor | Optional | Quantization scale factor of x1. Required in MX use cases; required in FP8 (K-C) use cases as a per-token scale factor; required for INT8 W8A8 with shape (M, B); not used in HIFP8 use cases and must be None. | MX: torch.float8_e8m0fnu; FP8 and INT8 W8A8: torch.float32 | MX: 4D, (M, B, K/64, 2); FP8: 1D, (M,); INT8 W8A8: 2D, (M, B) |
| x2_scale | Tensor | Optional | Quantization scale factor of x2. Required in MX use cases; required in FP8 (K-C) use cases as a per-channel scale factor; required for INT8 W8A8 with shape (B, N); required in HIFP8 use cases as a per-channel FIXPIPE dequantization scale factor. | MX: torch.float8_e8m0fnu; FP8 and INT8 W8A8: torch.float32; HIFP8: torch.uint64 or torch.int64 (interpreted bitwise as uint64) | MX: 4D, (B, K/64, N, 2) when perm_x2 is [0, 1, 2], and (B, N, K/64, 2) when perm_x2 is [0, 2, 1]; FP8: 1D, (N,); INT8 W8A8: 2D, (B, N); HIFP8: 1D, (N,) |
| group_sizes | List[int] | Optional | Quantization group sizes [groupSizeM, groupSizeN, groupSizeK], each element with a value range of [0, 65535]. In MX quantization use cases, groupSizeM and groupSizeN only support 0 or 1 (when the value is 0, the API infers it according to the shape of the scale), and groupSizeK only supports 32; in FP8 (K-C) use cases, pass [0, 0, 0]; in HIFP8 use cases, pass [0, 0, 0]. | int64 | - |
| perm_x1 | List[int] | Optional | Transpose order of x1. Only [1, 0, 2] is supported. Default value: [1, 0, 2]. | int64 | - |
| perm_x2 | List[int] | Optional | Transpose order of x2. [0, 1, 2] and [0, 2, 1] are supported. Default value: [0, 1, 2]. FP8 (K-C) and INT8 W8A8 quantization modes support only [0, 1, 2]. | int64 | - |
| perm_y | List[int] | Optional | Transpose order of the output matrix. Only [1, 0, 2] is supported. Default value: [1, 0, 2]. | int64 | - |
| batch_split_factor | int | Optional | Split size of dimension B of the output matrix. Currently only the value 1 is supported. Default value: 1. | int64 | - |
| x1_dtype | int | Optional | Data type enumeration value of x1. When not passed, it is auto-inferred according to the data type of x1. In MXFP4 use cases, this parameter must be passed in and set to torch_npu.float4_e2m1fn_x2; in HIFP8 use cases, this parameter must be passed in and set to torch_npu.hifloat8. | int64 | - |
| x2_dtype | int | Optional | Data type enumeration value of x2. When not passed, it is auto-inferred according to the data type of x2. In MXFP4 use cases, this parameter must be passed in and set to torch_npu.float4_e2m1fn_x2; in HIFP8 use cases, this parameter must be passed in and set to torch_npu.hifloat8. | int64 | - |
| x1_scale_dtype | int | Optional | Data type enumeration value of x1_scale. When not passed, it is auto-inferred according to the data type of x1_scale. | int64 | - |
| x2_scale_dtype | int | Optional | Data type enumeration value of x2_scale. When not passed, it is auto-inferred according to the data type of x2_scale. | int64 | - |

## Return Values

| Output | Output Type | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- |
| y | Tensor | Output of the quantized matrix multiplication. When dtype is 34, the output is HIFLOAT8 (supported only in T-C quantization), carried as torch.uint8 on the torch side and must be parsed as HIFLOAT8 manually. | torch.float16 when dtype is 1, torch.bfloat16 when dtype is 27, and torch.uint8 when dtype is 34 | (M, B, N) |

## Constraints

- This API supports both single-operator mode and TorchAir graph mode.
- Graph mode (TorchAir) supports four quantization modes (MX, FP8 (K-C), HIFP8, and HIFP4; INT8 W8A8 is not included). The four modes share the same GE Converter, which dispatches automatically based on the input/scale data types: MXFP8 (torch.float8_e4m3fn + torch.float8_e8m0fnu scale) and MXFP4 (torch.uint8 + x1_dtype/x2_dtype set to float4_e2m1fn_x2 + torch.float8_e8m0fnu scale) can be used in the same graph; FP8 (K-C, torch.float32 scale), HIFP8 (x1_dtype/x2_dtype set to hifloat8 + torch.uint64/int64 scale), and HIFP4 (x1_dtype/x2_dtype set to hifloat4 + hifloat4_scale) are also supported by this Converter. In graph mode, x1_dtype/x2_dtype must still be passed for MXFP4, HIFP8, and HIFP4, with the same semantics as in single-operator mode.
- x1 and x2 must be NPU tensors; x1_scale and x2_scale must be passed according to the quantization mode requirements (see "Mode-Specific Constraints" below).
- Only 3D tensors are supported: the shape of x1 is (M, B, K), the shape of x2 is (B, K, N) or (B, N, K), the batch and K dimensions of x1 and x2 must be the same, and batch dimension broadcasting is not supported.
- perm_x1 only supports [1, 0, 2]; perm_y only supports [1, 0, 2]; perm_x2 supports [0, 1, 2] and [0, 2, 1] (the FP8 (K-C) quantization mode supports only [0, 1, 2]).
- batch_split_factor currently supports only the value 1 (validated by Tiling in single-operator mode and by the GE Converter during conversion in graph mode).
- bias is a reserved parameter and is currently not supported.
- Empty tensors are not supported.
- When dtype is 34, the output is HIFLOAT8 (supported only in T-C quantization), carried as torch.uint8 on the torch side and must be parsed as HIFLOAT8 manually.

Mode-specific constraints:

- **MX quantization mode**:
  - x1 and x2 must have the same data type: torch.float8_e4m3fn in MXFP8 use cases and torch.uint8 in MXFP4 use cases.
  - x1_scale and x2_scale must have the data type torch.float8_e8m0fnu.
  - K only supports multiples of 64.
  - The shape of x1_scale must be (M, B, K/64, 2); the shape of x2_scale must be (B, K/64, N, 2) when perm_x2 is [0, 1, 2] and (B, N, K/64, 2) when perm_x2 is [0, 2, 1]. The last dimension must be 2.
  - group_sizes must be explicitly passed in, groupSizeM and groupSizeN must be 0 or 1, and groupSizeK must be 32.
  - In MXFP4 use cases, data is stored with two FLOAT4_E2M1 values packed together (the last dimension of the tensor is the physical length, which is half of the logical length): the last dimension of x1 is K/2; the last dimension of x2 is N/2 when perm_x2 is [0, 1, 2] and K/2 when perm_x2 is [0, 2, 1]. In this case, the FP4 type cannot be automatically inferred from the actual storage type of the tensor (such as torch.uint8). Specify torch_npu.float4_e2m1fn_x2 through x1_dtype and x2_dtype.
  - Only x2 supports the FRACTAL_NZ format (MXFP8).
- **FP8 (K-C) quantization mode**:
  - x1 and x2 support torch.float8_e4m3fn and torch.float8_e5m2 in any combination.
  - x1_scale must be torch.float32 with shape (M,); x2_scale must be torch.float32 with shape (N,).
  - K supports only 512, and N supports only 128.
  - group_sizes must be [0, 0, 0].
- **HIFP8 quantization mode**:
  - x1 and x2 are stored as torch.uint8, and x1_dtype and x2_dtype must be set to torch_npu.hifloat8.
  - x2_scale must be torch.uint64 or torch.int64 with shape (N,). Both are interpreted as 64-bit **bit patterns**; int64 does not use numeric semantics. The **lower 32 bits of each element store the torch.float32 bit pattern** (1.0 is encoded as 0x000000003F800000), and the upper 32 bits are meaningless. Do not pass integer values with numeric semantics (for example, pass 2 as the scale), otherwise 2 will be reinterpreted as the denormal bit pattern of float32, causing incorrect results without any warning.
  - Pass None for x1_scale; this parameter does not participate in the computation.
  - There are no special alignment constraints on K and N (they only need to be positive). perm_x2 supports [0, 1, 2] and [0, 2, 1].
  - x2 supports the FRACTAL_NZ format (the same as MXFP8; in the viewshape perspective of converting x2 from NZ, the shape remains unchanged, and only the physical layout differs).
  - dtype supports 1 (fp16), 27 (bf16), and 34 (HIFLOAT8); when dtype=34 (T-C), the output is HIFLOAT8, carried as torch.uint8 on the torch side and must be parsed as HIFLOAT8 manually. Both NZ and non-NZ x2 are supported.
  - group_sizes must be [0, 0, 0].
- **INT8 W8A8 (K-C, Atlas A2/A3 only)**:
  - x1 and x2 are of type torch.int8.
  - x1_scale and x2_scale must be torch.float32. The shape of x1_scale is (M, B), and the shape of x2_scale is (B, N).
  - K is a multiple of 32, and N is a multiple of 16. On Atlas A2, B*K must be less than 65536.
  - perm_x2 supports only [0, 1, 2]. batch_split_factor is 1. bias must be None.
  - dtype supports only 27 (torch.bfloat16). When x2 is FRACTAL_NZ, use the WeightNz API.
- **HIFP4 quantization mode (Ascend 960PR/DT only, CANN 9.3.0+)**:
  - x1 and x2 carry 4-bit packed data as torch.uint8, and x1_dtype and x2_dtype must be set to hifloat4.
  - x1_scale and x2_scale are torch.float32 (4 bytes per element), and x1_scale_dtype and x2_scale_dtype must be set to hifloat4_scale.
  - The shape of x1_scale is (M, B, ceil(K/64), 1); the shape of x2_scale is (B, ceil(K/64), N, 1) when perm_x2 is [0, 1, 2] and (B, N, ceil(K/64), 1) when perm_x2 is [0, 2, 1].
  - K must be a multiple of 64.
  - The output supports only float16/bfloat16.

## Deterministic Computation

Defaults to a deterministic computation.

## Example

- Single-operator mode call (eager)

  - MXFP8 use case example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 16, 128, 256
    x1 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(B, K, N).to(torch.float8_e4m3fn).npu()
    x1_scale = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=27,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=[1, 1, 32],
    )
    print(y.shape, y.dtype)
    ```

  - MXFP4 use case example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 16, 128, 256
    # FP4 is stored in the torch_npu.float4_e2m1fn_x2 format (two FP4 elements are packed together), and the last dimension of the tensor is the physical length (half of the logical length).
    x1 = torch.randint(0, 256, (M, B, K // 2), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 256, (B, K, N // 2), dtype=torch.uint8).npu()
    x1_scale = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=27,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=[1, 1, 32],
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
    )
    print(y.shape, y.dtype)
    ```

  - FP8 (K-C) use case example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 2, 512, 128
    x1 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(B, K, N).to(torch.float8_e5m2).npu()  # e4m3 and e5m2 can be combined arbitrarily
    x1_scale = torch.rand(M).to(torch.float32).npu()       # per-token (M,)
    x2_scale = torch.rand(N).to(torch.float32).npu()       # per-channel (N,)

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=1,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=[0, 0, 0],
    )
    print(y.shape, y.dtype)
    ```

  - HIFP8 use case example:

    ```python
    import numpy as np
    import torch
    import torch_npu
    import cann_ops_nn

    M, B, K, N = 64, 16, 128, 96
    # HIFLOAT8 is stored as uint8, and the logical type is specified through x1_dtype/x2_dtype.
    x1 = torch.randint(0, 128, (M, B, K), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 128, (B, K, N), dtype=torch.uint8).npu()
    # x2_scale is a 64-bit per-channel encoding: the lower 32 bits of each element store the float32 bit pattern (1.0=0x000000003F800000).
    # You can pass torch.uint64 or torch.int64. Both are interpreted bitwise, not numerically (do not pass integer values such as 2 as the scale).
    f32_bits = np.full(N, np.float32(1.0).view(np.uint32), dtype=np.uint32)
    x2_scale = torch.from_numpy(f32_bits.astype(np.uint64)).npu()
    # Construction of int64 (equivalent to the uint64 bit pattern above):
    # x2_scale = torch.from_numpy(f32_bits.astype(np.uint64).view(np.int64)).npu()

    y = cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=1,
        x2_scale=x2_scale,
        group_sizes=[0, 0, 0],
        x1_dtype=torch_npu.hifloat8,
        x2_dtype=torch_npu.hifloat8,
    )
    print(y.shape, y.dtype)
    ```

- Graph mode (TorchAir) call

  Graph mode uses the same API parameters and constraints as single-operator mode (for example, batch_split_factor supports only 1; see "Constraints"). During execution, TorchAir converts the operator into the `TransposeQuantBatchMatMul` graph operator through the GE Converter.

  - FP8 (K-C) use case example:

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2, x1_scale, x2_scale):
        return cann_ops_nn.transpose_quant_batch_mat_mul(
            x1,
            x2,
            dtype=1,
            x1_scale=x1_scale,
            x2_scale=x2_scale,
            group_sizes=[0, 0, 0],
        )

    M, B, K, N = 64, 2, 512, 128
    x1 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(B, K, N).to(torch.float8_e5m2).npu()
    x1_scale = torch.rand(M).to(torch.float32).npu()
    x2_scale = torch.rand(N).to(torch.float32).npu()
    y = func(x1, x2, x1_scale, x2_scale)
    print(y.shape, y.dtype)
    ```

  - HIFP8 use case example:

    ```python
    import numpy as np
    import torch
    import torch_npu
    import cann_ops_nn

    @torch.compile(backend="npu")
    def func(x1, x2, x2_scale):
        return cann_ops_nn.transpose_quant_batch_mat_mul(
            x1,
            x2,
            dtype=1,
            x2_scale=x2_scale,
            group_sizes=[0, 0, 0],
            x1_dtype=torch_npu.hifloat8,
            x2_dtype=torch_npu.hifloat8,
        )

    M, B, K, N = 64, 16, 128, 96
    x1 = torch.randint(0, 128, (M, B, K), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 128, (B, K, N), dtype=torch.uint8).npu()
    f32_bits = np.full(N, np.float32(1.0).view(np.uint32), dtype=np.uint32)
    x2_scale = torch.from_numpy(f32_bits.astype(np.uint64)).npu()
    y = func(x1, x2, x2_scale)
    print(y.shape, y.dtype)
    ```

  - MXFP8 and MXFP4 mixed use case example:

    ```python
    import torch
    import torch_npu
    import torchair
    import cann_ops_nn


    class MixedMX(torch.nn.Module):
        def forward(self, x1_mxfp8, x2_mxfp8, s1_mxfp8, s2_mxfp8,
                    x1_mxfp4, x2_mxfp4, s1_mxfp4, s2_mxfp4):
            y_mxfp8 = cann_ops_nn.transpose_quant_batch_mat_mul(
                x1_mxfp8, x2_mxfp8, dtype=27,
                x1_scale=s1_mxfp8, x2_scale=s2_mxfp8,
                group_sizes=[1, 1, 32],
            )
            y_mxfp4 = cann_ops_nn.transpose_quant_batch_mat_mul(
                x1_mxfp4, x2_mxfp4, dtype=27,
                x1_scale=s1_mxfp4, x2_scale=s2_mxfp4,
                group_sizes=[1, 1, 32],
                x1_dtype=torch_npu.float4_e2m1fn_x2,
                x2_dtype=torch_npu.float4_e2m1fn_x2,
            )
            return y_mxfp8, y_mxfp4


    M, B, K, N = 64, 16, 128, 256
    # Inputs and scales of both paths are constructed, converted, and moved to the NPU outside the graph.
    x1_mxfp8 = torch.randn(M, B, K).to(torch.float8_e4m3fn).npu()
    x2_mxfp8 = torch.randn(B, K, N).to(torch.float8_e4m3fn).npu()
    s1_mxfp8 = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    s2_mxfp8 = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()
    # Two FP4 elements are packed together, and the physical last dimension is half of the logical length.
    x1_mxfp4 = torch.randint(0, 256, (M, B, K // 2), dtype=torch.uint8).npu()
    x2_mxfp4 = torch.randint(0, 256, (B, K, N // 2), dtype=torch.uint8).npu()
    s1_mxfp4 = torch.ones(M, B, K // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    s2_mxfp4 = torch.ones(B, K // 64, N, 2, dtype=torch.float8_e8m0fnu).npu()
    inputs = (x1_mxfp8, x2_mxfp8, s1_mxfp8, s2_mxfp8,
              x1_mxfp4, x2_mxfp4, s1_mxfp4, s2_mxfp4)
    model = torch.compile(
        MixedMX().npu().eval(),
        backend=torchair.get_npu_backend(),
        fullgraph=True,
        dynamic=False,
    )
    y_mxfp8, y_mxfp4 = model(*inputs)
    torch.npu.synchronize()
    print(y_mxfp8.shape, y_mxfp8.dtype, y_mxfp4.shape, y_mxfp4.dtype)
    ```
