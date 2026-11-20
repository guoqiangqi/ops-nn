# aclnnCrossEntropyLossGradV2

使用 logits、逐行 FP32 LSE 和上游梯度计算未归约硬标签交叉熵梯度。

| 参数 | 形状 | 类型 | 说明 |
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

## 约束

- 仅 Ascend950；不注册 A2/A3。输入输出为连续 ND，行数一致。
- `N=0` 输出为空；非空输入要求 `C>0`。各维度不超过 INT32 上限。
- `ignore_index` 默认 -100；忽略行 loss/梯度为零，即使上游梯度为 NaN。
- 其他越界标签输出 NaN，不进行越界访存。
- 不支持类别权重、标签平滑、mean/sum 或 z-loss；这些功能继续使用原算子。
- 按标准 ACLNN 两段式接口管理 workspace、executor 和 stream；ABI 以生成头文件为准。

```text
p = exp(float(input) - lse[:, None])
x_grad = cast_input_dtype((p - one_hot(target)) * grad_loss[:, None])
```

逐点计算使用 FP32，最后一次转换为输入类型。直接使用传入 LSE，不重算 LSE。Python out 包装支持输出与整个 input 精确重合，拒绝部分重叠。

梯度不承诺与旧版逐位一致：旧版先把 log_prob 舍入成输入类型，再用于反向；V2 改用 FP32 LSE。前向 loss 兼容规则不能推导为梯度逐位一致。

[Forward design and validation](../../cross_entropy_loss_v2/docs/design.md)

前向 loss 类型随 logits；本显式反向接口的 grad_loss 和 LSE 仍为 FP32。全 1 上游梯度应使用 torch.ones_like(lse)。
