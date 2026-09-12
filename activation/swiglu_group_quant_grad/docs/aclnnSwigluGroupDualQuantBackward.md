# aclnnSwigluGroupDualQuantBackward

This API is an additional ACLNN entry point in the existing `swiglu_group_quant_grad` operator project. It reuses the `SwigluGroupQuantGrad` OpDef and kernel implementation.

## Interface

```cpp
aclnnStatus aclnnSwigluGroupDualQuantBackwardGetWorkspaceSize(
    const aclTensor *gradY, const aclTensor *x, const aclTensor *weightOptional,
    const aclTensor *yOriginOptional, const aclTensor *groupIndexOptional,
    double clampLimit, int64_t dim, double alpha, double bias, bool interleaved,
    int64_t quantMode, int64_t dstType, int64_t blockSize,
    const aclTensor *gradXOut, const aclTensor *gradWeightOutOptional,
    const aclTensor *y1Out, const aclTensor *mxscale1Out,
    const aclTensor *y2Out, const aclTensor *mxscale2Out,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupDualQuantBackward(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

## Routing and constraints

- `quantMode=-1` reuses the original backward path. `groupIndex` uses count mode and the four MX outputs are empty.
- `quantMode=5` runs weighted clipped SwiGLU backward followed by CuBLAS-style dual-axis MX quantization.
- In MX mode, SwiGLU backward processes all `T` rows. `groupIndex` is used only by axis -2 quantization and contains non-decreasing cumulative endpoints ending at `T`.
- MX mode supports Ascend950, FP16/BF16, `dim=-1`, `interleaved=false`, block size 32, FP8 E4M3FN (`dstType=36`) and FP8 E5M2 (`dstType=35`).
- `weight` is FP32 with shape `gradY.shape[:-1] + [1]`; `weight` and `yOrigin` must be supplied together.

For `groupIndex` with `G` cumulative endpoints, `mxscale2` has shape `[floor(T/64)+G, 2H, 2]`. Padding scale rows between groups are not valid data.
