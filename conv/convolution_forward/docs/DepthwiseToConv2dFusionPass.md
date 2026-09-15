# DepthwiseToConv2dFusionPass

## 融合模式

该融合规则将DepthwiseConv2D算子转换为Conv2D算子。

![DepthwiseToConv2dFusionPass融合示意图](../../../docs/zh/figures/DepthwiseToConv2dFusionPass_1.png)

## 使用约束

- x（fmap）的原始shape维度必须为4D。
- x的格式只支持NCHW或NHWC。
- x的通道数不能为-1（未知）。
- 动态shape支持能力与型号相关：
  - Ascend 950系列产品：静态、动态shape场景均支持。
  - 其他型号：仅支持x为动态shape的场景，且x的通道维度（C）必须为已知值。

## 支持的型号

<!-- npu="910b" id2 -->
Atlas A2 训练系列产品/Atlas A2 推理系列产品
<!-- end id2 -->

<!-- npu="A3" id3 -->
Atlas A3 训练系列产品/Atlas A3 推理系列产品
<!-- end id3 -->

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
