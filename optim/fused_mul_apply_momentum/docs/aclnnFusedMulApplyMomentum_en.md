# aclnnFusedMulApplyMomentum

Supported on Ascend 950PR/950DT products. Updates var and accum using the FusedMulApplyMomentum formula and writes both results back to the caller's tensor views.

## Interface

```cpp
aclnnStatus aclnnFusedMulApplyMomentumGetWorkspaceSize(
    aclTensor* varRef, aclTensor* accumRef, const aclTensor* lr,
    const aclTensor* x1, const aclTensor* momentum, const aclTensor* x2,
    bool useNesterov, bool useLocking, uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnFusedMulApplyMomentum(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

Call the first function to obtain the workspace size and executor, allocate the workspace, then call the second function. Keep the input data and workspace valid until execution on the stream completes.

## Parameters and constraints

| Parameter | Direction | Description |
|---|---|---|
| varRef | Input/output | Parameter updated in its original view. |
| accumRef | Input/output | Momentum buffer; same logical shape and dtype as varRef. |
| lr | Input | Single-element learning-rate tensor. |
| x1 | Input | Gradient component; same logical shape and dtype as varRef. |
| momentum | Input | Single-element momentum coefficient tensor. |
| x2 | Input | Single-element gradient scaling tensor. |
| useNesterov | Attribute | false selects standard momentum; true selects Nesterov. |
| useLocking | Attribute | Retained for compatibility; provides no additional synchronization across streams or calls. |
| workspaceSize / executor | Output | Workspace size and executor returned by the first function. |

- All six tensor pointers are required. All dtypes must be FLOAT16 or all FLOAT; format is ND. The interface does not cast input dtypes.
- varRef, accumRef and x1 must have identical logical shapes. Only the three single-element parameters broadcast. A single-element tensor can be zero-dimensional or any shape whose element count is one.
- Noncontiguous views, including transposes, stepped slices and nonzero offsets, are supported. Strides must be nonnegative and all accessed elements must lie within the declared storage.
- Neither writable view may overlap itself. The storage-span intervals of varRef and accumRef must be disjoint. Interleaved writable views whose span intervals intersect are outside the supported scope.
- Only elements inside the two writable views are updated; other parent-storage elements remain unchanged. lr, x1, momentum and x2 are not updated.
- Valid empty main tensors produce empty outputs. Empty inputs do not bypass required-pointer, dtype, shape or single-element parameter checks.
- No additional 2^31-element or 4-GiB rejection threshold is introduced. Executable size depends on available device memory and framework representation limits.
- Precision follows the original kernel: FP16 intermediate tensor results are rounded at FP16 boundaries; output dtype matches input dtype.

## Error returns

- 161001: a required tensor, workspaceSize or executor pointer is null.
- 161002: unsupported dtype/format, incompatible main shapes, a non-single-element scalar parameter, or invalid view bounds/overlap.
- Other execution errors use the actual runtime return code.

The direct kernel interface continues to receive contiguous tensors. This ACLNN interface prepares noncontiguous inputs and writes results back to the views; device-side performance measurements must include these operations.
