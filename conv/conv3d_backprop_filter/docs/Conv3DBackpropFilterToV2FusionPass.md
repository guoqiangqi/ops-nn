# Conv3DBackpropFilterToV2FusionPass

## 融合模式

该融合将符合图融合pattern的Conv3DBackpropFilter算子改为Conv3DBackpropFilterV2算子。过程中对满足约束条件的输出加入Transpose算子。

![](../../../docs/zh/figures/Conv3DBackpropFilterToV2FusionPass_1.png)

融合后：

![](../../../docs/zh/figures/Conv3DBackpropFilterToV2FusionPass_2.png)

## 使用约束

- 该融合规则在满足条件（Din\*Cout\*Cin < 16 \*32 \*32）时对输出format为NDHWC/DHWCN且shape已知的输出新增Transpose算子。
- 该融合规则不能关闭。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
