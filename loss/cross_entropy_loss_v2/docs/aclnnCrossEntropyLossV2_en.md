# aclnnCrossEntropyLossV2

Unreduced hard-label cross entropy with loss in the logits dtype and FP32 row LSE, without a dense log-probability output.

| Parameter | Shape | Type | Description |
|---|---|---|---|
| input | [N,C] | BF16 / FP16 / FP32 | logits |
| target | [N] | INT32 / INT64 | hard labels / 硬标签 |
| loss | [N] | same as input / 同 input | per-row loss / 逐行损失 |
| lse | [N] | FP32 | logsumexp(input, dim=1) |

```cpp
aclnnStatus aclnnCrossEntropyLossV2GetWorkspaceSize(
    const aclTensor* input, const aclTensor* target, int64_t ignoreIndex,
    const aclTensor* loss, const aclTensor* lse,
    uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnCrossEntropyLossV2(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

## Constraints

- Ascend950 only; no A2/A3 registration. Contiguous ND tensors, matching row counts.
- `N=0` returns empty outputs; `C>0` for nonempty input. Dimensions must fit INT32.
- `ignore_index=-100` by default. Ignored loss/gradient are zero, including NaN upstream.
- Other invalid labels produce NaN rather than an out-of-bounds read.
- No class weights, label smoothing, reduction or z-loss. Use the original operator for these features.
- Standard ACLNN workspace/executor lifecycle applies; use the generated headers as the ABI authority.

```text
max = row_max(float(input))
sum = row_sum(exp(float(input) - max))
lse = max + log(sum)
raw_loss = -((float(input[target]) - max) - log(sum))
loss = cast_input_dtype(raw_loss)
```

The original full-row or split-C reduction and subtraction order are preserved. Loss is cast once to the logits dtype and written directly, matching the original CE output type and rounding. It is not widened back to FP32. LSE remains independently FP32.

There is no log_prob output descriptor, empty placeholder or global-memory allocation. Full-row kernels may use bounded UB-local log-probability scratch. The two original kernel headers only change three access specifiers, without changing original arithmetic or ABI.

[Design and validation](design.md)
