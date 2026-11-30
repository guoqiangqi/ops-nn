# aclnnAntiMxQuantV2

## Description

`aclnnAntiMxQuantV2` is the V2 form of `aclnnAntiMxQuant` with a required `blocksize` argument:

- FP8 (FLOAT8_E4M3FN / FLOAT8_E5M2) + FLOAT8_E8M0 scale: `blocksize = 32` or `64`;
- FP4 (FLOAT4_E2M1 / FLOAT4_E1M2) + FLOAT8_E8M0 scale: `blocksize = 32`;
- NVFP4 (FLOAT4_E2M1 + FLOAT8_E4M3FN scale): `blocksize = 16`.

Other semantics, dtype combinations, tail-axis and empty-tensor behavior are identical to V1.

## Input combinations (x and mxscale)

| Case | x dtype | mxscale dtype | blocksize | Notes |
| ---- | ------- | ------------- | --------- | ----- |
| MXFP8 E4M3 | FLOAT8_E4M3FN | FLOAT8_E8M0 | 32 / 64 | E8M0 scale is a power of two |
| MXFP8 E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | 32 / 64 | E8M0 scale is a power of two |
| MXFP4 E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | 32 | OCP MX output |
| MXFP4 E1M2 | FLOAT4_E1M2 | FLOAT8_E8M0 | 32 | OCP MX output |
| NVFP4 | FLOAT4_E2M1 | FLOAT8_E4M3FN | 16 | only E2M1 pairs with E4M3FN scale |

Rejected combinations (return 161002):

- FLOAT8_* + FLOAT8_E4M3FN scale;
- FLOAT4_E1M2 + FLOAT8_E4M3FN scale;
- NVFP4 with blocksize != 16;
- FLOAT4 + FLOAT8_E8M0 with blocksize = 64.

## Prototype

```cpp
aclnnStatus aclnnAntiMxQuantV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *mxscale,
  int64_t          axis,
  int64_t          dstType,
  int64_t          blocksize,
  const aclTensor *y,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnAntiMxQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## Parameters

| Parameter | Direction | Type | Description |
| --------- | --------- | ---- | ----------- |
| x | input | FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 | Input tensor, rank 1-7, tail axis only |
| mxscale | input | FLOAT8_E8M0/FLOAT8_E4M3FN | Block scale, rank 2-8; E4M3FN only with E2M1 |
| axis | attr | INT64 | `-1` or `rank(x)-1` |
| dstType | attr | INT64 | 0=FLOAT32, 1=FLOAT16, 27=BFLOAT16 |
| blocksize | attr | INT64 | Dequantization block size, see rules above |
| y | output | FLOAT16/BFLOAT16/FLOAT32 | Same shape as x |

## mxscale shape

```
mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2
mxscale.shape[-1]          = 2
rank(mxscale)              = rank(x) + 1
```

## Difference from V1

| Item | V1 | V2 |
| ---- | -- | -- |
| blocksize | implicit (E8M0=32, E4M3FN=16) | required |
| FP8 block64 | not supported | supported |
| FP4 + E8M0 | 32 | 32 |
| NVFP4 | 16 | 16 |
