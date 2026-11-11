# AscendDequant

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :--- | :------: |
| <term>Ascend 950PR/950DT series</term> | √ |
| <term>Atlas A3 series</term> | × |
| <term>Atlas A2 series</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference series</term> | × |
| <term>Atlas training series</term> | × |

> The AICore configurations registered in the operator definition are `ascend950`, `ascend350`, `ascend960dt`.

## Function

- Operator function: dequantizes the INT32 input `x` with `deq_scale` and writes `y` (element-wise, broadcast supported).

- Formulas:

    $$
    s = reinterpret\_f32(low\_32\_bits(deq\_scale))
    $$

    $$
    acc = cast\_to\_fp32(x) * s
    $$

    $$
    acc = relu\_flag\ ?\ \max(acc, 0)\ :\ acc
    $$

    $$
    acc = sqrt\_mode\ ?\ acc * s\ :\ acc
    $$

    $$
    y = cast\_to\_dst\_type(acc)
    $$

  Notes:

  - For a UINT64 `deq_scale`, the low 32 bits carry the IEEE-754 bit pattern of the fp32 scale; the high 32 bits are ignored.
  - `sqrt_mode=true` means "multiply by the same scale once more" (i.e. s²), not a square root.
  - The ReLU of `relu_flag` is applied between the two multiplications.
  - A FLOAT16 output is rounded only once (RINT); a FLOAT32 output skips the narrowing cast.

## Parameters

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :--- | :--- | :--- | :--- | :--- |
| x | Input | The tensor to dequantize, `x` in the formulas. Its shape equals the output `y`; supports 1 to 8 dimensions and empty tensors (any dimension is 0). | INT32 | ND |
| deq_scale | Input | The dequantization scale, `s` in the formulas. Its shape must be **right-aligned broadcastable** to `x` (rank ≤ rank(x); every aligned axis equals the corresponding axis of `x` or is 1). | UINT64 | ND |
| sqrt_mode | Optional attr | When true, multiplies by the same scale once more (s²). Default false. | BOOL | - |
| relu_flag | Optional attr | When true, applies `max(0, ·)` between the two multiplications. Default false. | BOOL | - |
| dtype | Optional attr | Output data type: 0 for FLOAT32, 1 for FLOAT16. Default 1. It must match the actual dtype of `y`. | INT | - |
| y | Output | The dequantized result, `y` in the formulas. Its shape equals the input `x` exactly. | FLOAT16, FLOAT32 | ND |

## Data Type Combinations

| x | deq_scale | y | dtype |
| :--- | :--- | :--- | :--- |
| INT32 | UINT64 | FLOAT16 | 1 |
| INT32 | UINT64 | FLOAT32 | 0 |

## Constraints

- `deq_scale` follows **right-aligned broadcast** semantics (the same as numpy broadcasting): its rank must not exceed that of `x`, and after right alignment every axis must either equal the corresponding axis of `x` or be 1; otherwise a shape-related error is reported.
- The shape of the output `y` must equal the input `x` exactly, and its dtype must match the `dtype` attribute.
- Empty tensors are supported: when any dimension of `x` is 0 no computation is launched (`usedCoreNum=0`, blockDim=1, the kernel returns immediately).
- `sqrt_mode` is not mutually exclusive with the `deq_scale` dtype; with UINT64 `sqrt_mode=true` is supported as well (the result is multiplied by the scale once more).
- The operator is purely element-wise. The implementation uses **ND positional semantics** and performs no format-dependent layout derivation; the NHWC/NCHW/NCDHW/NDHWC entries registered in the operator definition are interface registration only and are computed exactly like ND.
- No aclnn interface is provided (`ACLNNTYPE aclnn_exclude`); only graph mode is supported.
