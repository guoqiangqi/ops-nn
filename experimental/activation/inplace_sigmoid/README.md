# InplaceSigmoid

## 功能说明

`InplaceSigmoid` 对输入 Tensor 原地执行 Sigmoid 计算，结果直接写回输入 Tensor。

计算公式：

```text
selfRef = 1 / (1 + exp(-selfRef))
```

本实验算子位于 `experimental/activation/inplace_sigmoid`，参考 `activation/sigmoid` 的两段式 ACLNN 调用结构，仅导出原地接口。

## ACLNN 接口

```cpp
aclnnStatus aclnnInplaceSigmoidGetWorkspaceSize(
    aclTensor *selfRef,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnInplaceSigmoid(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

## 参数说明

| 参数 | 输入/输出 | 支持类型 | 格式 | 说明 |
| --- | --- | --- | --- | --- |
| `selfRef` | 输入/输出 | `FLOAT`、`FLOAT16`、`BFLOAT16`、`INT16`、`INT8`、`UINT8` | `ND` | 计算结果原地写回 |

## 约束说明

- 支持 `0-8` 维 Tensor。
- 支持空 Tensor。
- 支持非连续 Tensor。
- 不支持广播。
- 整型路径使用浮点中间计算后 Cast 回原 dtype，结果以任务书 TBE 对标为准。

## 目录说明

| 路径 | 说明 |
| --- | --- |
| `docs/DESIGN.md` | 设计文档 |
| `docs/aclnnInplaceSigmoid.md` | ACLNN 接口文档 |
| `examples/test_aclnn_inplace_sigmoid.cpp` | 调用样例 |
| `op_host` | 算子定义、InferShape、Tiling、ACLNN 接口 |
| `op_kernel` | Ascend C Kernel |
| `tests` | UT/ST 与 golden |
