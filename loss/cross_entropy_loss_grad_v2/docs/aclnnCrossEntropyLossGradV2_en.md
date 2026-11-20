# aclnnCrossEntropyLossGradV2

Explicit unreduced hard-label CE gradient from logits and FP32 row LSE.

| Parameter | Shape | Type | Description |
|---|---|---|---|
| input | [N,C] | BF16 / FP16 / FP32 | logits |
| target | [N] | INT32 / INT64 | hard labels / 硬标签 |
| grad_loss | [N] | FP32 | upstream gradient / 上游梯度 |
| lse | [N] | FP32 | forward LSE / 前向统计量 |
| x_grad | [N,C] | same as input / 同 input | output / 输出 |

```cpp
aclnnStatus aclnnCrossEntropyLossGradV2GetWorkspaceSize(
    const aclTensor* input, const aclTensor* target,
    const aclTensor* gradLoss, const aclTensor* lse, int64_t ignoreIndex,
    const aclTensor* xGrad, uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnCrossEntropyLossGradV2(void* workspace, uint64_t workspaceSize,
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
p = exp(float(input) - lse[:, None])
x_grad = cast_input_dtype((p - one_hot(target)) * grad_loss[:, None])
```

FP32 pointwise math with a single final output cast. The operator consumes supplied LSE; it does not recompute LSE. Exact full-input aliasing is supported; partial overlap is rejected by the Python out binding.

Gradients need not be bitwise equal to the original log_prob-based gradient: that path first rounds log_prob to input dtype. This version instead uses FP32 LSE. The forward loss compatibility rule is not a gradient bitwise claim.

[Forward design and validation](../../cross_entropy_loss_v2/docs/design.md)

Forward loss follows the logits dtype; this explicit backward interface still takes FP32 grad_loss and LSE. Use torch.ones_like(lse) for unit upstream gradients.
