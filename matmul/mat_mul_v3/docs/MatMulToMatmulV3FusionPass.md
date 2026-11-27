# MatMulToMatmulV3FusionPass

## 融合模式

该融合将符合图融合pattern的MatMulV2/MatMul、BatchMatMulV2/BatchMatMul的算子转换为MatMulV3/BatchMatMulV3算子。

![](../../../docs/zh/figures/matmul_to_matmul_v3_fusion_pass_1.png)

## 使用约束

- 输入x1、x2支持的数据类型：FLOAT16、BFLOAT16、FLOAT32、INT8、INT32。
- 当x1、x2中一方为INT8，另一方为FLOAT16、BFLOAT16、FLOAT32时，在INT8一侧插入Cast算子，将INT8输入转换为另一侧的数据类型后再接入MatMulV3/BatchMatMulV3，输出y的数据类型与另一侧保持一致。
- 当x1、x2均为INT32（仅限非batch的MatMul/MatMulV2）时，不插入Cast算子，INT32输入直接接入MatMulV3，输出y的数据类型为INT32，由vector FMA以整数直接乘实现（乘积取低32位、加法回绕累加，模2^32整数算术，与CPU侧INT32矩阵乘逐位一致）。要求输入格式为ND；bias支持INT32或无bias。
- 单侧为INT32的混合数据类型（如INT32与FLOAT32）不融合，维持原图路径。
- BatchMatMul/BatchMatMulV2的INT32输入：在输入侧插入Cast算子转换为FLOAT32后接入BatchMatMulV3，输出侧插入Cast算子转回INT32（对齐canndev原vector实现的fp32近似语义，中间结果绝对值超过2^24时丢低位，与非batch MatMulV3的模2^32精确整数语义不同）。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
