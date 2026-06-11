# aclnnInplaceSigmoid

## 功能说明

`aclnnInplaceSigmoid` 对输入 Tensor 执行 Sigmoid 计算，并将结果原地写回输入 Tensor。

计算公式：

```text
selfRef = 1 / (1 + exp(-selfRef))
```

## 函数原型

```cpp
aclnnStatus aclnnInplaceSigmoidGetWorkspaceSize(
    aclTensor *selfRef,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

```cpp
aclnnStatus aclnnInplaceSigmoid(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度 | 非连续 Tensor |
| --- | --- | --- | --- | --- | --- | --- |
| `selfRef` | 输入/输出 | 原地计算的输入输出 Tensor | `FLOAT`、`FLOAT16`、`BFLOAT16`、`INT16`、`INT8`、`UINT8` | `ND` | `0-8` | 支持 |
| `workspaceSize` | 输出 | 返回 Device 侧 workspace 大小 | - | - | - | - |
| `executor` | 输出 | 返回 op 执行器 | - | - | - | - |
| `workspace` | 输入 | Device 侧 workspace 地址 | - | - | - | - |
| `stream` | 输入 | 执行任务的 stream | - | - | - | - |

## 返回值

| 返回码 | 说明 |
| --- | --- |
| `ACLNN_SUCCESS` | 成功 |
| `ACLNN_ERR_PARAM_NULLPTR` | `selfRef`、`workspaceSize` 或 `executor` 为空 |
| `ACLNN_ERR_PARAM_INVALID` | dtype 不支持或维度大于 8 |

## 约束说明

- 支持空 Tensor。
- 不支持广播。
- 原地计算后 `selfRef` 的 shape 和 dtype 保持不变。
