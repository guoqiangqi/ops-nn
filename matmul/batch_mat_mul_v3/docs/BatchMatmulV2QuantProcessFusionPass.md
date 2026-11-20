# BatchMatmulV2QuantProcessFusionPass

## 融合模式

量化推理场景下，网络中存在AscendQuant->BatchMatMulV2->AscendDequant的量化链路。该融合在BatchMatMulV2前插入QuantBiasOptimization主机（Host CPU）算子，由其在图编译期将FP域的weight/bias预量化为INT8/INT32，消除运行期的bias量化计算。AscendQuant、AscendDequant与AscendWeightQuant保留原位，量化链路的输入输出关系不变。融合前的图结构如下图所示。

![融合前：AscendQuant、BatchMatMulV2、AscendDequant量化链路](../../../docs/zh/figures/batch_matmulv2_quant_process_fusion_pass_1.png)

融合后的图结构如下图所示：QuantBiasOptimization算子接收weight常量、bias（无bias输入时自动补零）与deq_scale，其输出接管BatchMatMulV2的bias位；同时AscendQuant的offset属性取整后写入BatchMatMulV2的offset_x属性，BatchMatMulV2配合预量化后的bias直接执行量化计算。

![融合后：插入QuantBiasOptimization预量化weight/bias](../../../docs/zh/figures/batch_matmulv2_quant_process_fusion_pass_2.png)

## 使用约束

- BatchMatMulV2的x1输入须来自AscendQuant算子，且BatchMatMulV2的输出须连接AscendDequant算子的x输入，否则不触发融合。
- BatchMatMulV2的weight输入须为2维，否则不触发融合。
- weight输入来自AscendQuant算子（双重量化场景）时，不触发融合，同时weight输入的Format会被置为HWCN。
- weight输入Tensor的shape存在未知维度（动态shape）时，不触发融合。
- AscendDequant的deq_scale输入须为常量Tensor且shape为一维，否则不触发融合。
- AscendQuant的offset属性须为int32可表示的有限值（融合时取整后写入BatchMatMulV2的offset_x属性），否则不触发融合。
- BatchMatMulV2的weight输入支持两种形态：weight常量直接输入，或weight常量经AscendWeightQuant量化后输入；AscendWeightQuant的dst_type属性（INT8/INT4）作为预量化的目标数据类型。
- bias输入可选：BatchMatMulV2无bias输入时，融合自动创建长度为N（weight的N维，weight带转置属性时取其第0维）的全零bias参与预量化。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
