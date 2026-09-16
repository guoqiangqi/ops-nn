# aclnn 索引类接口中的 IndexCheck 通路

## 功能说明

IndexCheck 是索引类 aclnn 二级接口内部使用的 L0 辅助算子，不提供独立的公开两段式 aclnn API。它在执行索引操作前检查索引值是否位于对应边界内；越界时触发硬件异常并终止执行。

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 输入说明

| 参数名 | 描述 | 数据类型 | 数据格式 | 维度约束 |
|:---|:---|:---|:---|:---|
| bounds | 每个 indices Tensor 对应的边界值。 | INT64 | ND | 必须为1维，长度为1～8，并等于 indices 列表长度。 |
| indices | 待检查的索引 Tensor 列表。 | INT32、INT64 | ND | 列表不能为空且最多包含8个Tensor；每个Tensor为0～8维。 |

## 约束说明

- indices 列表内所有 Tensor 的数据类型必须一致。
- indices Tensor 可以为空；空 Tensor 不执行索引值检查。
- 支持动态Shape和动态Rank，不支持9维及以上的 indices Tensor。
- 负索引按 `index + bound` 进行修正；修正后的值必须满足 `0 <= index < bound`。
- 本算子没有输出，合法输入完成检查后直接返回。
