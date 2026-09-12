# aclnnSwigluGroupDualQuantBackward

`aclnnSwigluGroupDualQuantBackward` computes the weighted clipped SwiGLU backward result and optionally performs CuBLAS-style dual-axis MX quantization.

## Interface

```cpp
aclnnStatus aclnnSwigluGroupDualQuantBackwardGetWorkspaceSize(
    const aclTensor *gradY, const aclTensor *x, const aclTensor *weightOptional,
    const aclTensor *yOriginOptional, const aclTensor *groupIndexOptional,
    double clampLimit, int64_t dim, double alpha, double bias, bool interleaved,
    int64_t quantMode, int64_t dstType, int64_t blocksize,
    const aclTensor *gradXOut, const aclTensor *gradWeightOut,
    const aclTensor *y1Out, const aclTensor *y1ScaleOut,
    const aclTensor *y2Out, const aclTensor *y2ScaleOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupDualQuantBackward(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

## Constraints

- Ascend950; `x` and `gradY` currently support FP16/BF16 and must have the same dtype.
- `interleaved` supports only `false`; `blocksize` is fixed to 32.
- `quantMode=-1` preserves the original backward path; `quantMode=5` enables dual-axis MX.
- The MX path supports `dstType=36` (FP8 E4M3FN) and `dstType=35` (FP8 E5M2), using only the CuBLAS scale algorithm.
- `groupIndex` is one-dimensional INT64. For `quantMode=-1` it uses the original count mode. For `quantMode=5` it uses cumulative endpoints, must be non-decreasing, and its last value must equal `T`; axis -2 quantization never crosses a group boundary.
- `weight` and `yOrigin` must be supplied together. `weight` and `gradWeight` are FP32.

## Output layout

For merged input view `[T, 2H]`, `quantMode=5` computes SwiGLU backward for all `T` rows; `groupIndex` affects only grouped axis -2 quantization. `gradX` retains the original `x` shape. In MX mode, `y1/y2` are `[T, 2H]`, `mxscale1` is `[T, ceil(2H/64), 2]`, and grouped `mxscale2` is `[floor(T/64) + G, 2H, 2]`. Group `g` starts at scale row `floor(group_start/64) + g`; gap rows are padding and are excluded from accuracy comparison, matching `grouped_dynamic_mx_quant`.
