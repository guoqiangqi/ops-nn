# MatmulToGemmOpFusionPass

## 融合模式

该融合将符合图融合pattern的MatMulV3/MatMulV2/MatMul的算子转换为GemmV2或GemmV3算子。Milan平台转换为GemmV2，David平台转换为GemmV3。

![](../../../docs/zh/figures/MatmulToGemmOpFusionPass_1.png)

## 使用约束

- MatMul和AssignAdd节点之间的Cast节点可以不存在，支持不带Cast节点的匹配。
- MatMul类型包括MatMul/MatMulV2/MatMulV3。
- MatMul节点的输入dtype：Milan平台仅支持float16和bfloat16；David平台支持float16、float32和bfloat16。
- AssignAdd节点输入dtype仅支持float32。
- 不建议关闭，关闭后可能会影响网络精度。
- Milan平台仅支持白名单中的shape进行融合，白名单shape如下（格式为shapeA_shapeB_transA_transB）：
  - 4096_12288_4096_6144_1_0
  - 4096_1536_4096_12288_1_0
  - 4096_16640_4096_12288_1_0
  - 4096_4608_4096_12288_1_0
  - 4096_6144_4096_12288_1_0
  - 4096_10240_5120_10240_0_1
  - 4096_3840_3840_10240_0_0
  - 4096_3840_4096_10240_1_0
  - 4096_10240_4096_5120_1_0
  - 4096_5120_4096_10240_1_0
  - 4096_1280_4096_10240_1_0

## 支持的型号

<!-- npu="910b" id1 -->
Atlas A2 训练系列产品/Atlas A2 推理系列产品
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 训练系列产品/Atlas A3 推理系列产品
<!-- end id2 -->

<!-- npu="950" id3 -->
Ascend 950PR/Ascend 950DT
<!-- end id3 -->
