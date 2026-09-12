# aclnnSwigluGroupQuantGrad

`aclnnSwigluGroupQuantGrad` computes the weighted clipped SwiGLU backward result and optionally performs CuBALS dual-axis MX quantization.

## Interface

```cpp
aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor *gradY, const aclTensor *x, const aclTensor *weightOptional,
    const aclTensor *yOriginOptional, const aclTensor *groupIndexOptional,
    double clampLimit, int64_t dim, double alpha, double bias, bool interleaved,
    int64_t quantMode, int64_t dstType, int64_t blocksize,
    const aclTensor *gradXOut, const aclTensor *gradWeightOut,
    const aclTensor *y1Out, const aclTensor *y1ScaleOut,
    const aclTensor *y2Out, const aclTensor *y2ScaleOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupQuantGrad(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

## Constraints

- Ascend950; `x` and `gradY` currently support FP16/BF16 and must have the same dtype.
- `interleaved` supports only `false`; `blocksize` is fixed to 32.
- `quantMode=-1` preserves the original backward path; `quantMode=5` enables dual-axis MX.
- The MX path supports `dstType=35` (FP8 E5M2) and `dstType=36` (FP8 E4M3FN).
- `groupIndex` is one-dimensional INT64 in count mode. Every element is a group size and its sum is `keep`; quantization on axis -2 never crosses a group boundary.
- `weight` and `yOrigin` must be supplied together. `weight` and `gradWeight` are FP32.

## Output layout

For merged input view `[T, 2H]`, only prefix `[0, keep)` participates. `gradX` retains the original `x` shape and its tail is zero. In quant mode, `y1/y2` are `[keep, 2H]`, `mxscale1` is `[keep, ceil(2H/64), 2]`, and `mxscale2` is `[sum_g ceil(groupSize[g]/64), 2H, 2]`. The second scale layout is compact and has no inter-group padding rows.
