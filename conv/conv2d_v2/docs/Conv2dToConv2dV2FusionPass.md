# Conv2dToConv2dV2FusionPass

## 融合模式

该融合规则将Conv2D算子转换为Conv2DV2算子，融合后的Conv2DV2算子与原Conv2D算子输入、输出以及属性完全一致。

![Conv2dToConv2dV2FusionPass融合示意图](../../../docs/zh/figures/Conv2dToConv2dV2FusionPass_1.png)

## 使用约束

- 支持的平台为 Ascend 950 系列产品。
- 支持的数据类型如下：Fp32、BF16、FP16、HIFloat8（HIFloat8场景bias为Fp32）。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
