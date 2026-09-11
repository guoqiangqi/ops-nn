# DepthwiseDwMulFusionPass

## 融合模式

该融合规则为DepthwiseConv2DBackpropFilter卷积算子调用Conv2DBackpropFilter算子，输出添加Transpose/Reshape算子，将Conv2DBackpropFilter的输出转换成DepthwiseConv2DBackpropFilter对应的输出格式。

![](../../../docs/zh/figures/DepthwiseDwMulFusionPass_1.png)

融合后：

![](../../../docs/zh/figures/DepthwiseDwMulFusionPass_2.png)

## 使用约束

该融合在filter format为NCHW时依次添加Reshape、Transpose算子，filter format为HWCN时添加Reshape算子。

该融合规则不能关闭。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
