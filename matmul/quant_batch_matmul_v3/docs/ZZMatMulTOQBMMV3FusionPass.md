# ZZMatMulTOQBMMV3FusionPass

## 融合模式

该融合将符合图融合pattern的MatMul/MatMulV2/MatMulV3、BatchMatMul/BatchMatMulV2/BatchMatMulV3算子转换为QuantBatchMatmulV3算子，并插入scale为1.0的常量作为QuantBatchMatmulV3的scale输入。转换后bias输入原样透传，transpose_x1/transpose_x2（BatchMatMul系列的adj_x1/adj_x2）属性原样保留，输出y的数据类型保持不变。

![](../../../docs/zh/figures/ZZMatMulTOQBMMV3FusionPass_1.png)

## 使用约束

- 输入x1支持的数据类型：HIFLOAT8；或x1、x2为INT8且输出y为INT32，该组合仅适用于Ascend 950PR/Ascend 950DT。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
