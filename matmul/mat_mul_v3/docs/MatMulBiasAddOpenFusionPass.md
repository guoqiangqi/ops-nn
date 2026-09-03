# MatMulBiasAddOpenFusionPass

## 融合模式

将MatMul/MatMulV2/BatchMatMul/BatchMatMulV2算子和biasadd/add算子融合为MatMul/MatMulV2/BatchMatMulV2算子。

![](../../../docs/zh/figures/MatMulBiasAddFusionPass_1.png)

融合为

![](../../../docs/zh/figures/MatMulBiasAddFusionPass_2.png)

## 使用约束

- MatMul节点的输出只能有一个消费者。
- bias只支持一维：Add算子的两个输入中，MatMul输出之外的那个输入（即bias）维度必须为1，不支持多维bias。
- bias的数值大小与MatMul或MatMulV2/BatchMatMul/BatchMatMulV2输出的倒数第一维的数值大小保持一致，不支持broadcast。
- MatMul/MatMulV2的输出维度为2。
- 如果融合前的BiasAdd/Add是fp16计算，那么融合之后bias会在matmul内部使用fp32相加，会导致结果精度变化（精度提升），关闭MatMulBiasAddOpenFusionPass后则不会出现以上精度变化。

## 支持的型号

<!-- npu="950" id1 -->

Ascend 950PR/Ascend 950DT

<!-- end id1 -->
