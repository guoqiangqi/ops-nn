# FusedMatMulFusionPass

## 融合模式

该融合将MatMul类算子与其后处理算子（Relu/AscendQuant）融合为FusedMatMul算子，消除MatMul与后处理算子之间中间结果的存储与搬运。该融合按芯片能力自动分发为两种融合模式：mmad指令不支持s8s4数据类型的芯片（Ascend 950PR&950DT系列、Atlas A2/A3系列产品）执行融合模式一，mmad指令支持s8s4数据类型的芯片（如部分Atlas A2系列产品）执行融合模式二。

融合模式一：将MatMul/MatMulV2/MatMulV3/BatchMatMul/BatchMatMulV2/BatchMatMulV3算子（可选带bias输入）与其唯一下游的Relu算子融合为FusedMatMul算子，融合后fused_op_type为"relu"。MatMul的转置属性（transpose_x1/transpose_x2或adj_x1/adj_x2）传递给FusedMatMul的transpose_x1/transpose_x2属性。如下图所示。

![融合模式一：MatMul类算子与Relu融合为FusedMatMul](../../../docs/zh/figures/fused_matmul_fusion_pass_1.png)

融合模式二：将MatMulV3/BatchMatMulV3算子（可选带bias输入）与其后处理算子链融合为FusedMatMul算子，支持的后处理算子链及融合结果如下：

- MatMulV3/BatchMatMulV3 + Relu：融合后fused_op_type为"relu"。如下图所示。

![融合模式二：MatMulV3/BatchMatMulV3与Relu融合为FusedMatMul](../../../docs/zh/figures/fused_matmul_fusion_pass_2.png)

- MatMulV3/BatchMatMulV3 + AscendQuant：融合后fused_op_type为"quant"，AscendQuant的scale/offset属性构建为FusedMatMul的x3输入。如下图所示。

![融合模式二：MatMulV3/BatchMatMulV3与AscendQuant融合为FusedMatMul](../../../docs/zh/figures/fused_matmul_fusion_pass_3.png)

- MatMulV3/BatchMatMulV3 + Relu + AscendQuant：融合后fused_op_type为"relu_quant"，Relu与AscendQuant均被吸收进FusedMatMul，x3输入由AscendQuant的scale/offset属性构建，FusedMatMul的输出继承AscendQuant的输出（INT8）。如下图所示。

![融合模式二：MatMulV3/BatchMatMulV3与Relu、AscendQuant融合为FusedMatMul](../../../docs/zh/figures/fused_matmul_fusion_pass_4.png)

>[!NOTE]说明
>融合模式二的后处理链[Relu, AscendQuant]（Relu在前）与[AscendQuant, Relu]（AscendQuant在前）两种连接顺序均支持。[Relu, AscendQuant]顺序下，若Relu的输出同时被其他节点消费，则仅融合Relu部分（fused_op_type为"relu"），AscendQuant及其下游节点保留在图中。

## 使用约束

- MatMul节点带offset_w输入时，不触发融合。
- MatMul节点的输出须构成单链路：融合模式一下，MatMul节点输出必须仅连接一个Relu节点；融合模式二下，MatMul节点输出仅连接后处理链的首个算子，且链上每个算子仅允许一个下游节点。
- x1、x2的Format仅支持ND、NCHW、NHWC、HWCN、CHWN、NDHWC、NCDHW、DHWCN、DHWNC。
- x1、x2、输出及bias（若存在）的数据类型须一致。
- bias（若存在）的最后一维须与MatMul输出shape的最后一维（N）一致。
- 融合模式一支持的MatMul算子类型：MatMul、MatMulV2、MatMulV3、BatchMatMul、BatchMatMulV2、BatchMatMulV3。
- 融合模式一的数据类型仅支持如下组合：
  - 输入输出均为FLOAT16。
  - 输入输出均为BFLOAT16。
  - 输入输出均为FLOAT32。
<!-- npu="950" id4 -->
- Ascend 950PR&950DT系列产品下，融合模式一的FLOAT32场景须开启HF32计算模式（MatMulV3通过opImplMode属性开启hf32，BatchMatMulV3通过enable_hf32属性开启，或通过ge.exec.allow_hf32编译选项开启），否则不触发融合。
<!-- end id4 -->
<!-- npu="910b,A3" id5 -->
- Atlas A2/A3系列产品下，融合模式一的FLOAT32场景无HF32要求。
<!-- end id5 -->
- 融合模式一的bias的shape仅支持[N]或[1, N]。
- 融合模式一下，BatchMatMul/BatchMatMulV2/BatchMatMulV3的x1与x2的batch维须完全一致；batch维不一致（广播）场景，仅当x1不带转置属性、x2的总batch为1、且x1各batch维与M维的乘积不超过int32最大值时，才触发融合。
- 融合模式二支持的MatMul算子类型：MatMulV3、BatchMatMulV3。
- 融合模式二的后处理算子链仅支持[Relu]、[AscendQuant]、[Relu, AscendQuant]与[AscendQuant, Relu]。
- 融合模式二的数据类型仅支持FLOAT16，即x1、x2、输出及bias均为FLOAT16。
- 融合模式二下，force_fp16精度模式中整条链路（MatMul及后处理算子的输入输出）均为FLOAT32时，可按FLOAT16融合，图编译流程会补充必要的类型转换节点；节点带_keep_dtype属性或通过customize_dtypes配置了数据类型时，不降低精度，不触发融合。
- 融合模式二的bias的shape仅支持一维[N]。
- 融合模式二不支持动态shape场景。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->

<!-- npu="910b" id2 -->
Atlas A2系列产品
<!-- end id2 -->

<!-- npu="A3" id3 -->
Atlas A3系列产品
<!-- end id3 -->
