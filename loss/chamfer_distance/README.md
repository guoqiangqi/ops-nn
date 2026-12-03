# ChamferDistance

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：计算两组二维点集之间的倒角距离（Chamfer Distance）。对第一组中的每个点，在第二组中找到距它最近的点，输出该最近距离与最近点的下标；再对称地对第二组做一遍。距离为平方欧氏距离，不开根。

- 计算公式：

  设点集按坐标平面分离存放，$xyz[0]$为全部x坐标、$xyz[1]$为全部y坐标，$B$为batch数、$N$为每个点集的点数。记第$b$个batch中第$i$个点为$p_{b,i}=(x_{b,i}, y_{b,i})$，则：

  $$
  d(b, i, j) = (x^1_{b,i} - x^2_{b,j})^2 + (y^1_{b,i} - y^2_{b,j})^2
  $$

  $$
  \text{dist1}_{b,i} = \min_{j} d(b, i, j), \quad \text{idx1}_{b,i} = \arg\min_{j} d(b, i, j)
  $$

  $$
  \text{dist2}_{b,j} = \min_{i} d(b, i, j), \quad \text{idx2}_{b,j} = \arg\min_{i} d(b, i, j)
  $$

  其中：

  - batch之间相互独立，两组点集的点数$N$必须相同。
  - 存在并列最小值时，取下标最小者。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述                                                         | 数据类型        | 数据格式 |
| ------ | -------------- | ------------------------------------------------------------ | --------------- | -------- |
| xyz1   | 输入           | 第一组二维点集，shape为$(2, B, N)$：xyz1[0]为全部x坐标、xyz1[1]为全部y坐标。 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| xyz2   | 输入           | 第二组二维点集，shape与数据类型均与xyz1一致。                 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| dist1  | 输出           | xyz1中每个点到xyz2的最小平方距离，shape为$(B, N)$，数据类型与xyz1一致。 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| dist2  | 输出           | xyz2中每个点到xyz1的最小平方距离，shape为$(B, N)$，数据类型与xyz1一致。 | FLOAT16、FLOAT、BFLOAT16 | ND       |
| idx1   | 输出           | dist1对应的最近点下标，取值范围为$[0, N)$，shape为$(B, N)$。   | INT32           | ND       |
| idx2   | 输出           | dist2对应的最近点下标，取值范围为$[0, N)$，shape为$(B, N)$。   | INT32           | ND       |

## 约束说明

- xyz1的shape固定为3维且首维为2，首维是x、y两个坐标平面，不是点的坐标维度。
- xyz2的shape与数据类型必须与xyz1一致，即两组点集的batch数与点数相同。
- dist1、dist2的数据类型与xyz1一致；idx1、idx2的数据类型固定为INT32。
- 输出的shape由xyz1的第1、2维决定，即$(B, N)$。
- BFLOAT16仅<term>Ascend 950PR&950DT系列产品</term>支持，其余产品的数据类型支持FLOAT16、FLOAT。
- xyz1的$B$或$N$为0时（两组点集同时为空），dist1、dist2、idx1、idx2输出对应的空Tensor，算子正常返回。
- 坐标取值含inf或nan时，按IEEE规则参与比较与传播，不做拦截。

## 非法输入与错误诊断

以下说明适用于本目录的 Ascend 950PR&950DT Host 实现。校验失败时，InferShape 或 Tiling 回调返回 `ge::GRAPH_FAILED`，并通过 ErrorManager 上报对应的 `EZ` 诊断码。

| 非法输入 | 检查阶段 | 算子诊断码 | 修正方式 |
| --- | --- | --- | --- |
| xyz1 的秩不为 3 | InferShape 或 Tiling | `EZ0011` | 使用形状 `(2, B, N)` |
| xyz1 的类型不是 FLOAT、FLOAT16 或 BFLOAT16 | Tiling | `EZ0019` | 使用支持的输入类型 |
| xyz2 与 xyz1 的类型不同 | Tiling | `EZ0019` | 两个输入使用相同类型 |
| xyz1 首维不为 2 | Tiling | `EZ0009` | 首维使用两个坐标平面 |
| xyz2 与 xyz1 的形状不同 | Tiling | `EZ0009` | 两个输入使用相同形状 |
| 运行时 B 或 N 为负数 | Tiling | `EZ0009` | 运行时提供已确定的非负维度 |
| 非空输入的 N 大于 2147483648，导致 N−1 无法用 INT32 表示 | Tiling | `EZ0015` | 减小每组点数 |
| 输入容量 `2 * B * N * sizeof(dtype)` 超出 INT64 范围 | Tiling | `EZ0015` | 减小输入容量 |

图模式下，GE 可以在进入算子回调前按注册的类型、格式或图描述拒绝输入，此时以 GE 返回状态及首条框架诊断为准。输出形状和类型由推导及注册产生。未知维度属于图构建描述，运行时负维度校验针对已落定的输入。

`EZ` 诊断码与调用接口的返回状态分别核对，不能将 `ge::GRAPH_FAILED` 或某个 `EZ` 码直接换算为固定的 `ACL_ERROR_*` 返回码。L2 用例应记录执行入口、预期拒绝阶段、接口返回状态以及日志中的首条诊断。命中上表的算子检查时，按对应码核对；框架提前拒绝时，按实际框架诊断核对。B 或 N 为 0、坐标含 Inf/NaN 按上述约束处理。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| 图模式调用 | [test_geir_chamfer_distance.cpp](examples/test_geir_chamfer_distance.cpp) | 通过[算子IR](./op_graph/chamfer_distance_proto.h)构图方式调用ChamferDistance算子。 |
