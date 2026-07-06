# aclnnScatterMaxWithArgmax

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                          |    √  |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能：沿第0维执行 scatter max 操作，同时记录每个位置最大值来自哪个 update（argmax 索引）。功能等同于 `torch_scatter.scatter_max(src=updates, index=indices, dim=0)`。

$$
y[indices[i],...] = \max(y[indices[i],...], updates[i,...])
$$

初始化时 y 为 -3.4e+38（float32 最小有限值），argmax 为 M（表示"无更新"标记值）。仅当 updates[i] 严格大于当前值时才更新（GT 比较），保证相同输入产生相同输出（确定性）。

## 约束说明

- 输入 x 支持 1D ~ 8D。
- `updates.shape[0]` 必须等于 `indices.shape[0]`（M 一致）。
- `updates.shape[1:]` 必须等于 `x.shape[1:]`（除第0维外其余维度一致）。
- `x.shape[0]` 必须 >= max(indices)（索引不越界）。
- 仅支持 float32/int32 数据类型组合。
- 确定性保证：相同输入产生相同输出（GT 严格大于比较，相等时保留先到索引）。
- 未被 indices 指到的位置，y 输出 -3.4e+38，argmax 输出 M。
