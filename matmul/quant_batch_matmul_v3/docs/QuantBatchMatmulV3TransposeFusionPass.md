# QuantBatchMatmulV3TransposeFusionPass

## 融合模式

该融合将QuantBatchMatmulV3算子x1和/或x2输入前的Transpose/TransposeD节点旁路，并对相应的transpose_x1/transpose_x2属性取反，将显式转置合入矩阵乘计算。属性原值为false时改为true，原值为true时改为false。

融合模式一：数据输入直接连接Transpose/TransposeD。当某一路数据输入的转置被融合时，同时处理该路scale输入前的Transpose/TransposeD或满足条件的Reshape。x1对应pertoken_scale，x2对应scale。如下图所示。

![直接输入场景的转置融合](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_1.png)

融合模式二：Transpose/TransposeD与QuantBatchMatmulV3之间存在Bitcast。融合时旁路Bitcast之前的转置节点，保留Bitcast，更新Bitcast和QuantBatchMatmulV3的输入描述，并保留Bitcast输出侧的数据类型。scale输入前存在Bitcast时采用相同的处理方式。各路输入可以分别为直接输入或Bitcast输入。如下图所示。

![保留Bitcast的转置融合](../../../docs/zh/figures/quant_bmm_v3_transpose_fusion_2.png)

图中以一路数据及其对应scale为例，另一数据输入、bias和offset省略。scale前的转换节点是可选的；只有相应数据输入的Transpose/TransposeD被融合时，才处理该路scale。被旁路的节点仍有其他数据使用者时会保留，否则从图中删除。

## 使用约束

### 输入与转置要求

- x1和x2的原始shape维数均不得小于2，至少一路数据输入存在Transpose/TransposeD，否则不触发融合。数据输入前仅有Reshape不能触发融合。
- x1、x2的数据类型均支持INT8、INT4、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT8、FLOAT4_E2M1；输出数据类型支持INT8、FLOAT16、BF16、INT32、FLOAT32。实际组合还需满足目标产品的算子约束。
- 支持动态shape；x1或x2的shape存在未知维度时，按动态场景处理。
- 数据转置应表达矩阵最后两维的交换，scale转换应与该路量化布局对应。当前实现按节点类型识别Transpose/TransposeD，没有额外校验perm，不能据此认为任意维度置换均可等价融合。
- pertoken_scale是可选输入，未连接时不处理该路scale。
- 平台的Intrinsic_mmad支持s8s4时，不执行包含Bitcast的转置融合。

### scale的Reshape要求

scale输入前的Reshape按以下条件识别。

| 场景 | 识别条件 |
| ---- | ---- |
| 静态普通scale | 对应QuantBatchMatmulV3输入shape至少为2维，且最后两维至少一维为1 |
| 静态MX scale | 数据类型为FLOAT8_E8M0，Reshape输入、输出均为3维，前两维互换且其中至少一维为1，例如(1, N, 2)变为(N, 1, 2) |
| 动态shape | 实现将对应scale输入前的Reshape作为候选，不执行上述静态shape条件检查 |

上述条件是当前实现的识别逻辑，输入图仍需保证Reshape与量化scale的转置语义一致。该规则不单独匹配或删除Shape、Gather、Pack等动态shape计算链。

### 维度与平台限制

令outer为融合前QuantBatchMatmulV3对应数据输入原始shape的倒数第二维，inner为最后一维。普通规则分别判断x1和x2，可只融合其中一路。

| 输入 | 允许融合转置的条件，满足任一项即可 |
| ---- | ---- |
| x1 | outer ≤ 65535；平台的Intrinsic_data_move_l12bt支持bf16 |
| x2 | outer ≤ 65535；平台的Intrinsic_data_move_l12bt支持bf16；x2格式为FRACTAL_NZ |

同一实现还注册QuantBatchMatmulV3TransposeLimitFusionPass，作为维度受限场景下不可关闭的补充规则。平台不支持上述l12bt bf16能力，且某一路满足0 < outer ≤ 65535、inner > 65535时，该补充规则处理该路转置。平台支持该能力时，补充规则不进行融合。它与本节的普通规则使用相同的数据类型、转置及scale检查。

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

## 实现与验证参考

- [融合规则实现](../op_graph/fusion_pass/quant_batch_matmul_v3_transpose_fusion_pass.cpp)：包含输入检查、转置与scale识别、属性取反、边重连及无数据使用者节点清理。
- [单元测试](../tests/ut/op_graph/test_quant_batch_matmul_v3_transpose_fusion_pass.cpp)及[测试数据](../tests/ut/op_graph/test_quant_batch_matmul_v3_transpose_fusion_pass.csv)：覆盖单路/双路转置、Bitcast、动态Reshape、MX scale及维度受限补充规则，检查融合状态、节点数量和转置属性。
