# aclnnModulateBackward

## 功能说明

ModulateGrad 是前向 Modulate 算子的反向梯度算子。接收上游回传的 `grad_output` 与前向输入 `input`、可选的 `scale`/`shift`，计算对 `input`、`scale`、`shift` 三个参数的梯度。

算子公式（与 Kernel 实际实现一致）：
- `grad_input = grad_output * scale`（has_scale）/ `grad_output`（no scale）
- `grad_scale = sum_l(grad_output * input)`（has_scale）
- `grad_shift = sum_l(grad_output)`（has_shift）

## 产品支持情况

| 芯片类型 | 支持情况 |
|---------|---------|
| Ascend910B | ✅ |
| Ascend910_93 | ✅ |
| Ascend950PR | ✅ |

## 函数原型

```cpp
aclnnStatus aclnnModulateBackwardGetWorkspaceSize(
    const aclTensor* grad_output,
    const aclTensor* input,
    const aclTensor* scale,
    const aclTensor* shift,
    const aclTensor* grad_input,
    const aclTensor* grad_scale,
    const aclTensor* grad_shift,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnModulateBackward(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, const aclrtStream stream);
```

## 参数说明

| 参数名 | 类型 | 方向 | 说明 |
|--------|------|------|------|
| grad_output | aclTensor* | 输入 | 上游梯度，shape [B, L, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND，支持非连续 |
| input | aclTensor* | 输入 | 前向输入，shape [B, L, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND，支持非连续 |
| scale | aclTensor* | 输入(可选) | 缩放系数，shape [B, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND，可为空 |
| shift | aclTensor* | 输入(可选) | 平移系数，shape [B, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND，可为空 |
| grad_input | aclTensor* | 输出 | 对 input 的梯度，shape [B, L, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND |
| grad_scale | aclTensor* | 输出(可选) | 对 scale 的梯度，shape [B, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND，可为空 |
| grad_shift | aclTensor* | 输出(可选) | 对 shift 的梯度，shape [B, D]，数据类型 FLOAT16/BFLOAT16/FLOAT，Format ND，可为空 |
| workspaceSize | uint64_t* | 输出 | workspace 大小 |
| executor | aclOpExecutor** | 输出 | op 执行器 |

## 约束说明

- grad_output 与 input 的 shape 必须一致，均为 3 维 [B, L, D]
- scale/shift 必须为 2 维 [B, D]，其中 B = grad_output.shape[0]，D = grad_output.shape[2]
- scale/shift 可独立缺失；grad_output/input 为空 tensor 时 scale/shift 必须也为空
- 所有 tensor 的 dtype 必须一致
- 算子在 aclnn 层统一提升到 FP32 计算，结果 Cast 回原 dtype

## 返回值说明

- **ACLNN_SUCCESS**: 计算成功
- **ACLNN_ERR_PARAM_NULLPTR**: grad_output/input/grad_input 为空指针
- **ACLNN_ERR_PARAM_INVALID**: dtype 不支持、维度不匹配等参数校验失败
- **ACLNN_ERR_INNER_NULL_POINTER**: 内部空指针错误

## 调用示例

待开发阶段补充。
