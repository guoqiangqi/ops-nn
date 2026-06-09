# aclnnScatterAdd

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 功能说明

`aclnnScatterAdd` 将 `src` 中的数据按 `index` 指定的位置，沿 `dim` 维逐元素累加到 `self`，结果写入 `out`。

计算规则如下：

```text
out = self
for each coordinate coord in index:
    target = coord
    target[dim] = index[coord]
    out[target] += src[coord]
```

## 函数原型

每个算子分为两段式接口，先调用 `aclnnScatterAddGetWorkspaceSize` 获取 workspace 大小和执行器，再调用 `aclnnScatterAdd` 执行计算。

```cpp
aclnnStatus aclnnScatterAddGetWorkspaceSize(
    const aclTensor *self,
    int64_t dim,
    const aclTensor *index,
    const aclTensor *src,
    aclTensor *out,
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
| self | 输入 | 被更新的 Tensor。 | FLOAT16、FLOAT、INT32 | ND | 1-8 维 |
| dim | 输入 | 指定 scatter add 的维度，支持负数维度。 | INT64 | - | `[-self.dim(), self.dim() - 1]` |
| index | 输入 | 更新目标在 `self` 指定 `dim` 维上的索引。 | INT32、INT64 | ND | 1-8 维 |
| src | 输入 | 待累加数据。 | 与 `self` 相同 | ND | 1-8 维 |
| out | 输出 | 计算结果，shape 与 `self` 一致。 | 与 `self` 相同 | ND | 1-8 维 |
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
- `self`、`index`、`src`、`out` 均为 1-8 维。
- `out` 的 shape 必须与 `self` 一致。
- `dim` 必须在 `[-self.dim(), self.dim() - 1]` 范围内。
- `index` 和 `src` 需要与 `self` 同 rank。
- `index` 各维 shape 必须小于等于 `src` 对应维 shape；非 `dim` 维上，`index` 各维 shape 必须小于等于 `self` 对应维 shape。
- 兼容 dim 为 0 的 ND slice 输入：`src.shape = index.shape + self.shape[1:]`。
- `self` 与 `src`、`out` 数据类型必须一致。
- 当前实现不要求支持 double；任务验收不要求 int64 数据类型作为数据 Tensor。`indices` 的 INT64 支持保留，用于兼容内置 TBE 行为和现有测试。
- 暂不支持广播。
- 当 `self.shape[dim]` 为 0 时，`index` 必须为空。

## 实现说明

本实现保留内置算子的 dtype、shape 和 ND 语义。`FLOAT`、`FLOAT16`、`INT32` 场景统一使用按 `indices` 分核的 atomic batch 快路径，避免每个核重复扫描完整 `indices`。当 UB 可以同时容纳两份 batch buffer 时，大 case 使用 ping-pong 双缓冲流水，将下一批 `indices/updates` 的 GM->UB 搬运与当前批 UB->GM atomic 写回交叠。

## 调用示例

参考 `experimental/index/scatter_add/examples/test_aclnn_scatter_add.cpp`。
