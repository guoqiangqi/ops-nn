# aclnnScatterAdd

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 功能说明

`aclnnScatterAdd` 将 `updates` 中的数据按 `indices` 指定的第 0 维位置累加到 `varRef`，结果写回 `varRef`。该接口对齐内置 TBE `ops_legacy/dynamic/scatter_add.py` 的 ND 场景。

计算规则如下：

```text
out = varRef
flat_indices = flatten(indices)
update_slices = reshape(updates, [numel(indices)] + varRef.shape[1:])
for i in range(numel(indices)):
    out[flat_indices[i], ...] += update_slices[i, ...]
```

## 函数原型

每个算子分为两段式接口，先调用 `aclnnScatterAddGetWorkspaceSize` 获取 workspace 大小和执行器，再调用 `aclnnScatterAdd` 执行计算。

```cpp
aclnnStatus aclnnScatterAddGetWorkspaceSize(
    aclTensor *varRef,
    const aclTensor *indices,
    const aclTensor *updates,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

```cpp
aclnnStatus aclnnScatterAdd(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度约束 |
|:--|:--|:--|:--|:--|:--|
| varRef | 输入/输出 | 被更新的 Tensor，计算结果原地写回该 Tensor。 | FLOAT16、FLOAT、INT32 | ND | 1-8 维 |
| indices | 输入 | 更新目标在 `varRef` 第 0 维上的索引。 | INT32、INT64 | ND | 1-8 维 |
| updates | 输入 | 待累加数据。 | 与 `varRef` 相同 | ND | `updates.shape = indices.shape + varRef.shape[1:]` |
| workspaceSize | 输出 | 返回 Device 侧 workspace 大小。 | - | - | - |
| executor | 输出 | 返回算子执行器。 | - | - | - |

`aclnnScatterAdd` 的参数说明：

| 参数名 | 输入/输出 | 描述 |
|:--|:--|:--|
| workspace | 输入 | Device 侧 workspace 地址。 |
| workspaceSize | 输入 | workspace 大小，由第一段接口返回。 |
| executor | 输入 | 第一段接口返回的执行器。 |
| stream | 输入 | 执行任务的 stream。 |

## 约束说明

- 支持 ND 格式。
- `updates` 的前缀 shape 必须等于 `indices.shape`。
- `updates` 的后缀 shape 必须等于 `varRef.shape[1:]`。
- `varRef` 与 `updates` 数据类型必须一致。
- 当前实现不要求支持 double；任务验收不要求 int64 数据类型作为数据 Tensor。`indices` 的 INT64 支持保留，用于兼容内置 TBE 行为和现有测试。
- 暂不支持广播。
- 当 `varRef` 第 0 维为 0 时，`indices` 必须为空。

## 实现说明

TBE 参考实现路径：

```text
/home/developer/Ascend/cann-8.5.2/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/scatter_add.py
```

本实现保留 TBE 的 dtype、shape 和 ND 语义。`FLOAT`、`FLOAT16`、`INT32` 场景统一使用按 `indices` 分核的 atomic batch 快路径，避免每个核重复扫描完整 `indices`。当 UB 可以同时容纳两份 batch buffer 时，大 case 使用 ping-pong 双缓冲流水，将下一批 `indices/updates` 的 GM->UB 搬运与当前批 UB->GM atomic 写回交叠。

## 调用示例

参考 `experimental/index/scatter_add/examples/test_aclnn_scatter_add.cpp`。
