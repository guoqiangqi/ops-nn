# aclnnSwigluGroupQuantBackward

This API is an generated ACLNN entry point of the standalone `swiglu_backward_group_quant_with_dual_axis` operator. It uses the `SwigluGroupQuantBackward` OpDef and dual-axis MX kernel implementation.

## Interface

```cpp
aclnnStatus aclnnSwigluGroupQuantBackwardGetWorkspaceSize(
    const aclTensor *gradY, const aclTensor *x,
    const aclTensor *weightOptional, const aclTensor *yOriginOptional,
    const aclTensor *groupIndexOptional,
    double clampLimit, double alpha, double bias,
    int64_t quantMode, int64_t dstType,
    const aclTensor *y1Out, const aclTensor *scale1Out,
    const aclTensor *y2Out, const aclTensor *scale2Out,
    const aclTensor *gradWeightOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupQuantBackward(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

## Routing and constraints

- `quantMode=1` runs weighted clipped SwiGLU backward followed by CuBLAS-style dual-axis MX quantization; other values are unsupported.
- In MX mode, SwiGLU backward processes all `T` rows. `groupIndex` is used only by axis -2 quantization and contains strictly increasing cumulative endpoints ending at `T`.
- MX mode supports Ascend950, two-dimensional x/gradY with shape [T, 2H], FP16/BF16 input, block size 32, FP8 E4M3FN (dstType=36) and FP8 E5M2 (dstType=35).
- weight supports FP16, BF16 and FP32 with shape [T]; weight and yOrigin must be supplied together.

For `groupIndex` with `G` cumulative endpoints, `mxscale2` has shape `[floor(T/64)+G, 2H, 2]`. Padding scale rows between groups are not valid data.
