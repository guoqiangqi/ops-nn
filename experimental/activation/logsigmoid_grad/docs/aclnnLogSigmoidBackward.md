# LogSigmoidBackward

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- `aclnnLogSigmoidBackward`：计算 `aclnnLogSigmoid(self)` 对 `self` 的反向梯度。
- `experimental/activation/logsigmoid_grad` 目录对外导出的 ACLNN 接口名与当前实现保持一致。

计算公式：

```text
t = exp(-abs(self))
s = 1,           if self < 0
s = t,           if self >= 0
gradInput = gradOutput * s / (1 + t)
```

## ACLNN API

```cpp
aclnnStatus aclnnLogSigmoidBackwardGetWorkspaceSize(
    const aclTensor *gradOutput,
    const aclTensor *self,
    const aclTensor *buffer,
    aclTensor *gradInput,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnLogSigmoidBackward(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) | 非连续 Tensor |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| `gradOutput` | 输入 | 上游梯度 | `float16`、`float32`、条件支持 `bfloat16` | `ND` | 与 `self`、`gradInput` 相同 | Supported |
| `self` | 输入 | 前向输入 | `float16`、`float32`、条件支持 `bfloat16` | `ND` | 与 `gradOutput`、`gradInput` 相同 | Supported |
| `buffer` | 输入 | 保留入参，当前未参与数学计算 | 建议与 `self` 保持一致 | `ND` | 建议与 `self` 相同 | Supported |
| `gradInput` | 输出 | `self` 的反向梯度输出 | 与 `gradOutput`、`self` 相同 | `ND` | 与 `gradOutput`、`self` 相同 | Supported |

## Constraints

- `gradOutput`、`self`、`gradInput` 的 `dtype` 必须完全一致。
- `gradOutput`、`self`、`gradInput` 的 `shape` 必须完全一致。
- `buffer` 在当前 ACLNN 首段仅要求非空；推荐调用方传入与 `self` 同 dtype、同 shape 的 Tensor。
- 支持标量、空 Tensor 和 1 到 8 维 Tensor；低精度路径在 kernel 内升精度到 `float32` 计算。
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> 额外支持 `bfloat16`。

## 返回值

- `ACLNN_SUCCESS`：调用成功
- `ACLNN_ERR_PARAM_NULLPTR`：存在空指针输入
- `ACLNN_ERR_PARAM_INVALID`：参数、dtype 或 shape 校验失败
- `ACLNN_ERR_INNER_CREATE_EXECUTOR` / `ACLNN_ERR_INNER_NULLPTR`：内部执行器或中间张量构造失败

## Example

参考 `examples/test_aclnn_logsigmoid_grad.cpp`。
