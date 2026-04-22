# IndexCheck

## 产品支持情况

| 产品                                           | 是否支持 |
| :------------------------------------------- | :--: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |   √  |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |   √  |

## 功能说明

- 算子功能：检查索引是否越界。当索引超出边界值范围时，算子会通过assert报错终止程序。
- 应用场景：用于aclnnIndex、aclnnIndexPutImpl等接口中，在执行索引操作前进行索引合法性检查，对齐竞品行为。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| bounds | 输入 | 各维度的边界值（即各维度的size），长度需与indices列表中tensor个数一致。 | INT64 | - |
| indices | 输入 | 索引张量列表，列表中每个张量按顺序对应bounds中的一个边界值。 | INT32、INT64 | ND |

## 约束说明

- bounds的长度不能超过8。
- bounds的长度需要等于indices列表中tensor的个数。
- indices列表中每个tensor必须非空，且形状完全一致。
- indices中的索引值支持负数，负数索引会被转换为正数索引。
- 若索引越界，算子会通过assert报错终止程序。

## 调用说明

| 调用方式    | 调用样例                                                               | 说明                                                                |
| ------- | ------------------------------------------------------------------ | ----------------------------------------------------------------- |
| aclnn调用 | [test\_aclnn\_index\_check](./examples/test_aclnn_index_check.cpp) | 通过[aclnnIndexCheck](./docs/aclnnIndexCheck.md)接口方式调用IndexCheck算子。 |
