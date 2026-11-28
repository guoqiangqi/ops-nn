# Conv2DTQuantProcessFusionPass

## 融合模式

该融合规则为Conv2DTranspose算子量化场景，当输入x和filter是INT8类型时，对bias值做量化部署和修正。

融合前：

![](../../../docs/zh/figures/Conv2DTQuantProcessFusionPass_1.png)

融合后：

![](../../../docs/zh/figures/Conv2DTQuantProcessFusionPass_2.png)

## 使用场景（不外发）

Conv2DTranspose算子输入为INT8的量化场景，对Bias的值进行量化修正，以提升量化场景精度。

## 使用约束

该融合规则不能关闭。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
