# INTrainingUpdateV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |

## 功能说明

- 算子功能：INTrainingUpdateV2 是 Instance Normalization（实例归一化）训练前向的 update 阶段算子，与 [INTrainingReduceV2](../in_training_reduce_v2/README.md) 配对使用。调用方提供特征 `x` 与预聚合的 `sum`、`square_sum`；本算子直接由统计输入计算当前均值与有偏方差（不重新执行空间规约），对 `x` 归一化，可选施加 `gamma/beta` 仿射，并可选按 `momentum` 用显式 `mean/variance` 更新历史统计量，输出 `y`、`batch_mean`、`batch_variance`。
- 计算公式（FLOAT32 中间量，`r = x.size / sum.size = R`，`v = max(square_sum/r - mu^2, +0)` 且 NaN 保真）：

  $$
  mu = sum / r,\quad v = \max(square\_sum / r - mu^2,\ +0),\quad \widehat v = (r==1)\ ?\ 0\ :\ v \cdot r / (r-1)
  $$

  $$
  y = \big((x - mu) \cdot \gamma_{eff}\big) / \sqrt{v + \epsilon} + \beta_{eff}
  $$

  其中缺省 `gamma_eff=1`、`beta_eff=0`（实现不做常量折叠，逐操作保留单位乘/零加）；提供 `mean/variance` 时 `batch_mean = momentum*mu + (1-momentum)*mean`，`batch_variance = momentum*\widehat v + (1-momentum)*variance`，否则 `batch_mean=mu`、`batch_variance=\widehat v`。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 待归一化特征；所有维度必须大于 0 | FLOAT16、FLOAT32 | NCHW/NHWC（4D）、NCDHW/NDHWC（5D） |
| sum | 输入 | 预聚合和 Σx，shape 为 T(F)（保留 N/C，空间维为 1） | FLOAT32 | ND |
| square_sum | 输入 | 预聚合平方和 Σx²，shape 与 sum 完全相同 | FLOAT32 | ND |
| gamma | 输入（optional） | 仿射缩放，shape 为 A(F,B)，B∈{1,N}；与 beta 成对提供或成对缺省 | FLOAT32 | ND |
| beta | 输入（optional） | 仿射偏移；与 gamma 成对提供或成对缺省 | FLOAT32 | ND |
| mean | 输入（optional） | 显式历史均值，shape 为 T(F)；与 variance 成对提供或成对缺省 | FLOAT32 | ND |
| variance | 输入（optional） | 显式历史方差，shape 为 T(F) | FLOAT32 | ND |
| momentum | 属性 | 历史更新中当前统计量的权重，默认 0.1 | FLOAT32 | - |
| epsilon | 属性 | 加到有偏方差后的稳定项，默认 0.00001 | FLOAT32 | - |
| y | 输出 | 归一化（可选仿射）结果，shape/format/dtype 与 x 一致 | FLOAT16、FLOAT32 | 同 x |
| batch_mean | 输出 | 当前均值或更新后的均值，shape 为 T(F) | FLOAT32 | ND |
| batch_variance | 输出 | 当前无偏方差（R=1 时为 0）或更新后的方差，shape 为 T(F) | FLOAT32 | ND |

其中 T(F)：NCHW `[N,C,1,1]`、NHWC `[N,1,1,C]`、NCDHW `[N,C,1,1,1]`、NDHWC `[N,1,1,1,C]`；A(F,B) 将 T(F) 的 N 维替换为 B。

## 约束说明

- 仅支持 Ascend 950PR/Ascend 950DT（DAV_3510 / arch35），不提供 A2/A3 路径。
- `x/y` 仅 FLOAT16 或 FLOAT32 且同 dtype；所有统计、仿射、历史状态输入及两个统计输出恒 FLOAT32。
- 所有实际输入使用同一逻辑 format；rank 只能是 4（NCHW/NHWC）或 5（NCDHW/NDHWC）。
- 空 Tensor、任一 0 维、rank 0~3 或大于 5 返回 `shape_mismatch`；`sum/square_sum` shape 不同或不等于 T(F)、仿射输入不为 A(F,1)/A(F,N) 同样返回 `shape_mismatch`。
- `gamma/beta`、`mean/variance` 必须各自同时提供或同时缺省；半组输入返回 `null_input` 且不启动 Kernel。
- dtype 组合不在两种完整支持组合内返回 `dtype_not_supported`。
- `R=1` 时无偏方差显式为 0（`y` 仍按有偏方差与 epsilon 计算）。
- NaN 不清洗，按公式传播到受影响实例；算子不验证 `sum/square_sum` 与 `x` 的数据来源一致性。
- 相同输入/属性/平台要求 bitwise 可复现；无跨核归约、无随机数、workspace 恒为 0。
- 本算子不提供 aclnn 单算子接口（`ACLNNTYPE=aclnn_exclude`），仅支持 GE 图模式调用。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式接口  | [test_geir_in_training_update_v2](examples/arch35/test_geir_in_training_update_v2.cpp) | 通过 GE 图模式构建 INTrainingUpdateV2 算子图并执行 RunGraph 验证（含 NumPy 语义 golden 对比）。 |
