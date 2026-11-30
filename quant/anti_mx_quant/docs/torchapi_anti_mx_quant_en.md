# anti_mx_quant

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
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

- Description: Dequantizes the FLOAT4/FLOAT8 tensor produced by `npu_dynamic_mx_quant` into FLOAT16/BFLOAT16/FLOAT32 along the trailing axis. It is the inverse of `npu_dynamic_mx_quant` and wraps `aclnnAntiMxQuantV2`.
- Compatibility: keeps the `axis`, `dst_type`, and `src_type` semantics of `torch_npu.npu_anti_mx_quant` and only adds `block_size`; omitting `block_size` preserves the original V1 behavior.

- Formula:

  $$
  X_{dq} = X_q \times scale
  $$

  - For FLOAT8_E8M0 (OCP MX), `scale = 2^(byte - 127)`;
  - For FLOAT8_E4M3FN (NVFP4), `scale` is the E4M3FN value. Only FLOAT4_E2M1 input is supported.

## Function Prototype

```python
cann_ops_nn.anti_mx_quant(
    x,
    mxscale,
    *,
    axis=-1,
    dst_type=15,
    src_type=292,
    block_size=None,
) -> Tensor
```

## Parameters

| Parameter | Type | Optional/Required | Description |
| --------- | ---- | ----------------- | ----------- |
| x | Tensor | Required | Input to dequantize. FLOAT4 is passed as packed uint8 (two elements per byte; the last dim is half the logical element count) and specified by `src_type`; FLOAT8 uses its torch dtype. Ranks 1-7. |
| mxscale | Tensor | Required | Block scale produced by `npu_dynamic_mx_quant`. Raw uint8 bytes are interpreted by `block_size`: 16 means FLOAT8_E4M3FN, otherwise FLOAT8_E8M0. Rank is rank(x)+1; the last two dims are [ceil(ceil(x.shape[-1]/block_size)/2), 2], where x.shape[-1] is the logical element count. |
| axis | int | Optional | Dequantization axis, only -1 or rank(x)-1. Defaults to -1. |
| dst_type | int | Optional | Output dtype: 5=FLOAT16, 6=FLOAT32, 15=BFLOAT16. Defaults to 15. |
| src_type | int | Optional | Input x dtype: 291=FLOAT8_E5M2, 292=FLOAT8_E4M3FN, 296=FLOAT4_E2M1, 297=FLOAT4_E1M2. Defaults to 292. FLOAT4 requires packed, contiguous uint8 x. |
| block_size | int | Optional | Dequantization block size. Defaults to None, which uses aclnnAntiMxQuant (V1) auto inference (FLOAT8_E8M0→32, FLOAT8_E4M3FN→16). An explicit 32/64/16 uses aclnnAntiMxQuantV2. FP8 + FLOAT8_E8M0 supports 32/64; FLOAT4 + FLOAT8_E8M0 requires 32; NVFP4 requires 16. |

## Returns

| Output | Type | Description |
| ------ | ---- | ----------- |
| y | Tensor | Dequantized result with float16/float32/bfloat16 dtype and the logical shape of x. |

## Constraints

- x and mxscale must be NPU tensors on the same device.
- x rank is 1-7; mxscale rank is rank(x)+1.
- FLOAT8 x dtype must match `src_type`; FLOAT4 x must be packed uint8 and contiguous.
- FLOAT8_E4M3FN scale requires FLOAT4_E2M1 x and block_size=16.
- FLOAT4 with FLOAT8_E8M0 requires block_size=32.
- FLOAT8 with FLOAT8_E8M0 supports block_size 32 or 64.
- When `block_size` is omitted, V1 auto inference is preserved; NVFP4 (FLOAT8_E4M3FN scale) requires an explicit 16.
- With an explicit `block_size`, V2 is preferred. If V2 is unavailable, block32/block16 can fall back to V1 according to the scale dtype, while block64 requires V2.
- Empty tensors are supported.
- Eager mode is supported.

## Determinism

Deterministic computation is enabled by default.

## Example

```python
import torch
import torch_npu
import cann_ops_nn

x = torch.randn(4, 128, dtype=torch.bfloat16).npu()

# FP8 E4M3 + E8M0
x_q, mxscale = torch_npu.npu_dynamic_mx_quant(
    x, axis=-1, dst_type=292, block_size=32
)
y = cann_ops_nn.anti_mx_quant(
    x_q, mxscale, axis=-1, dst_type=15, src_type=292
)

# NVFP4
x_q, mxscale = torch_npu.npu_dynamic_mx_quant(
    x, axis=-1, dst_type=296, block_size=16, scale_alg=3
)
y = cann_ops_nn.anti_mx_quant(
    x_q, mxscale, axis=-1, dst_type=15, src_type=296, block_size=16
)
```
