# IndexCheck

## 产品支持情况

| 产品                                           | 是否支持 |
| :------------------------------------------- | :--: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |   √  |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |   √  |

## 功能说明

- 算子功能：检查索引是否越界。当索引超出输入张量对应维度的有效范围时，算子会通过assert报错终止程序。
- 应用场景：用于aclnnIndex、aclnnIndexPutImpl等接口中，在执行索引操作前进行索引合法性检查，对齐竞品行为。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| self | 输入 | 输入张量，用于获取shape信息以确定索引的合法范围。 | FLOAT、FLOAT16、INT32、INT64、BOOL、UINT8、INT8、UINT16、INT16、UINT32、UINT64、DOUBLE、BFLOAT16、COMPLEX64、COMPLEX128 | ND |
| indices | 输入 | 索引张量列表，列表中每个张量按顺序对应self的一个维度。 | INT32、INT64 | ND |

## 约束说明

- indices列表中每个tensor必须非空，且形状完全一致。
- indices列表中tensor的个数需要等于self的维度数。
- indices中的索引值支持负数，负数索引会被转换为正数索引。
- 若索引越界，算子会通过assert报错终止程序。

## 调用说明

| 调用方式    | 调用样例                                                               | 说明                                                                |
| ------- | ------------------------------------------------------------------ | ----------------------------------------------------------------- |
| aclnn调用 | [test\_aclnn\_index\_check](./examples/test_aclnn_index_check.cpp) | 通过[aclnnIndexCheck](./docs/aclnnIndexCheck.md)接口方式调用IndexCheck算子。 |

