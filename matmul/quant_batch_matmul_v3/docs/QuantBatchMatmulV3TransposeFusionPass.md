# QuantBatchMatmulV3TransposeFusionPass

## 融合模式

该融合将QuantBatchMatmulV3算子x1和/或x2输入前的Transpose/TransposeD节点旁路，并对相应的transpose_x1/transpose_x2属性取反，将显式转置合入矩阵乘计算。属性原值为false时改为true，原值为true时改为false。

以下各图均将x1、x2及两路scale分别画出。为便于区分，图中x1_scale表示算子输入pertoken_scale（IR索引5），x2_scale表示算子输入scale（IR索引2），并非新增的算子参数。t1、t2分别表示融合前的transpose_x1、transpose_x2属性值，!表示取反。图中的源张量在融合前后为同一张量；各图均以满足使用约束为前提，仅展示相关数据支路，省略bias、offset、Transpose的perm输入和Reshape的shape输入。

### 仅融合x1侧转置

x1和x1_scale输入前均存在Transpose/TransposeD时，旁路这两个节点，transpose_x1取反。x2和x2_scale保持原连接，transpose_x2保持不变。

![仅融合x1及x1_scale转置，四路输入独立连接](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_1.png)

### 仅融合x2侧转置

x2和x2_scale输入前均存在Transpose/TransposeD时，旁路这两个节点，transpose_x2取反。x1和x1_scale保持原连接，transpose_x1保持不变。

![仅融合x2及x2_scale转置，四路输入独立连接](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_2.png)

### 同时融合两侧转置

x1、x2、x1_scale和x2_scale四路输入前均存在Transpose/TransposeD，且两侧均满足融合条件时，分别旁路四个节点，transpose_x1和transpose_x2均取反。

![两路数据和两路scale的四个转置分别融合](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_3.png)

### 普通scale的Reshape融合

x1、x2输入前为Transpose/TransposeD，两路scale输入前为等价转置的Reshape时，分别旁路两个Transpose/TransposeD和两个Reshape。静态普通scale的最后两维至少一维为1，具体识别条件见使用约束。图中展示两侧均满足条件的情形，也可仅融合满足条件的一侧。

![两路普通scale的Reshape分别随对应数据转置融合](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_4.png)

### MX scale的Reshape融合

以x2侧为例：x2输入前为Transpose/TransposeD，x2_scale为FLOAT8_E8M0，其Reshape将(1, N, 2)变为(N, 1, 2)。融合旁路x2的转置和x2_scale的Reshape，transpose_x2取反；x1及x1_scale保持原连接。x1侧满足相应条件时采用相同的处理逻辑。

![MX场景分别展示x1、x2及两个scale和三维Reshape](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_5.png)

### 保留Bitcast的转置融合

四路输入各自通过Transpose/TransposeD和Bitcast连接QuantBatchMatmulV3时，分别旁路Bitcast之前的转置节点，保留四个Bitcast，并对两路转置属性取反。实现更新Bitcast和QuantBatchMatmulV3的输入描述，保留Bitcast输出侧的数据类型。

![四路输入的转置分别融合并各自保留Bitcast](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_6.png)

各路输入不要求同时存在Bitcast，可以分别为直接输入或Bitcast输入。识别到Bitcast模式后，各路最多向前越过一个Bitcast查找候选节点；scale在Bitcast之前为满足条件的Reshape时，也按照对应的scale识别条件处理。平台限制和动态Reshape的适用边界见使用约束。

### 动态scale的Reshape融合

x1或x2存在未知维度时，按动态场景处理。以x2侧为例，融合旁路x2的Transpose/TransposeD及x2_scale的Reshape，transpose_x2取反；x1和x1_scale保持原连接。实现不执行静态Reshape的维度条件检查，输入图仍需保证scale转换的转置语义正确。

![动态场景中四路输入独立展示，仅处理x2侧转置与Reshape](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_7.png)

各图中的scale转换节点是所示场景的具体结构，不要求每一路scale都存在转换节点。只有相应数据输入的Transpose/TransposeD被融合时，才处理该路scale；pertoken_scale未连接时不处理该输入。被旁路的节点仍有其他数据使用者时保留，否则从图中删除。

## 使用约束

### 输入与转置要求

- x1和x2的原始shape维数均不得小于2，至少一路数据输入存在Transpose/TransposeD，否则不触发融合。数据输入前仅有Reshape不能触发融合。
- x1、x2的数据类型均支持INT8、INT4、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT8、FLOAT4_E2M1；输出数据类型支持INT8、FLOAT16、BF16、INT32、FLOAT32。实际组合还需满足目标产品的算子约束。
- 支持动态shape；x1或x2的shape存在未知维度时，按动态场景处理。
- 数据转置应表达矩阵最后两维的交换，scale转换应与该路量化布局对应。当前实现按节点类型识别Transpose/TransposeD，没有额外校验perm，不能据此认为任意维度置换均可等价融合。
- pertoken_scale是可选输入，未连接时不处理该路scale。
- 平台的Intrinsic_mmad支持s8s4，且四路输入中识别到Bitcast前接Transpose/TransposeD或符合识别条件的scale Reshape时，跳过整个QuantBatchMatmulV3节点的本次融合。仅存在与这些模式无关的Bitcast不会触发该限制。
- 当前实现先识别Bitcast模式，再更新当前QuantBatchMatmulV3的动态标志。因此，仅scale支路为动态Reshape接Bitcast、且没有其他支路触发Bitcast模式识别时，不能保证该Reshape被融合；图中的动态Reshape示例不包含Bitcast。

### scale的Reshape要求

scale输入前的Reshape按以下条件识别。静态场景还要求能够读取Reshape的输入、输出描述，以及对应QuantBatchMatmulV3输入shape至少为2维。

| 场景 | 识别条件 |
| ---- | ---- |
| 静态通用条件 | 对应QuantBatchMatmulV3输入shape的最后两维至少一维为1，此判断不限制scale的数据类型 |
| 静态MX附加条件 | 数据类型为FLOAT8_E8M0，Reshape输入、输出均为3维，前两维互换且其中至少一维为1，例如(1, N, 2)变为(N, 1, 2) |
| 动态shape | 实现将对应scale输入前的Reshape作为候选，不执行上述静态shape条件检查 |

静态场景满足通用条件或MX附加条件之一即可；MX附加条件未命中时仍会检查通用条件。图中MX示例的末维2来自量化布局，当前Reshape识别分支本身不额外校验末维为2。上述条件是候选识别逻辑，输入图仍需保证Reshape与量化scale的转置语义一致。该规则不单独匹配或删除Shape、Gather、Pack等动态shape计算链。

### 维度与平台限制

令outer为融合前QuantBatchMatmulV3对应数据输入原始shape的倒数第二维，inner为最后一维。普通规则分别判断x1和x2，可只融合其中一路。

| 输入 | 允许融合转置的条件，满足任一项即可 |
| ---- | ---- |
| x1 | outer ≤ 65535；平台的Intrinsic_data_move_l12bt支持bf16 |
| x2 | outer ≤ 65535；平台的Intrinsic_data_move_l12bt支持bf16；x2格式为FRACTAL_NZ |

同一实现还注册QuantBatchMatmulV3TransposeLimitFusionPass，作为维度受限场景的补充规则。平台不支持上述l12bt bf16能力，且某一路满足0 < outer ≤ 65535、inner > 65535时，该补充规则处理该路转置。平台支持该能力时，补充规则不进行融合。它与本节的普通规则使用相同的数据类型、转置及scale检查。

### 版本要求

- 编译时GE_COMPILER_VERSION_NUM需不小于90100000，两个转置规则才会注册。
- 运行时查询到的ge-compiler版本号需不小于90100000，否则返回GRAPH_NOT_CHANGED。
- 满足版本要求时，规则在kCompatibleInherited阶段执行。

## 支持的型号

产品的数据类型与格式支持范围参见[QuantBatchMatmulV3算子说明](../README.md)。本规则按平台指令能力判断融合条件，算子支持某产品并不表示该产品支持本规则的全部融合模式。

<!-- npu="910b" id1 -->
Atlas A2 训练系列产品/Atlas A2 推理系列产品
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 训练系列产品/Atlas A3 推理系列产品
<!-- end id2 -->

<!-- npu="950" id3 -->
Ascend 950PR/Ascend 950DT
<!-- end id3 -->
