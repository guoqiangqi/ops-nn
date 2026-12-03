# aclnnCrossEntropyLossV2

计算未归约硬标签交叉熵，loss 类型与 logits 相同，逐行 LSE 为 FP32，不输出完整 log_prob。

| 参数 | 形状 | 类型 | 说明 |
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

## 约束

- 仅 Ascend950；不注册 A2/A3。输入输出为连续 ND，行数一致。
- `N=0` 输出为空；非空输入要求 `C>0`。各维度不超过 INT32 上限。
- `ignore_index` 默认 -100；忽略行 loss/梯度为零，即使上游梯度为 NaN。
- 其他越界标签输出 NaN，不进行越界访存。
- 不支持类别权重、标签平滑、mean/sum 或 z-loss；这些功能继续使用原算子。
- 按标准 ACLNN 两段式接口管理 workspace、executor 和 stream；ABI 以生成头文件为准。

```text
max = row_max(float(input))
sum = row_sum(exp(float(input) - max))
lse = max + log(sum)
raw_loss = -((float(input[target]) - max) - log(sum))
loss = cast_input_dtype(raw_loss)
```

保留原算子的整行／C 轴分块归约和减法次序。loss 只在最后转换为 logits 类型并直接写出，与原 CE 的输出类型及舍入保持一致，不再转回 FP32。LSE 独立保持 FP32。

没有 log_prob 输出描述、空占位输出或完整 GM 分配。整行 kernel 仍可使用有界 UB 局部 log-probability 临时量。原 kernel 两个头文件仅修改三处访问限定符，不改旧计算或 ABI。

[Design and validation](design.md)
