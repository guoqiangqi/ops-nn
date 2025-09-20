# 算子清单

> 说明：
> - 算子目录：每个目录承载每个算子所有的交付件，包括代码实现、example、文档等。
> - 算子IR（Intermediate Representation）：表示算子原型，描述了算子输入、输出、属性等信息，包括数据类型、shape、数据格式等。算子清单中有部分算子定义了IR，表明可通过IR构图方式调用算子。
> - 算子执行位置：算子库中大部分算子运行在AI Core上，少部分算子运行在AI CPU上。默认情况下，项目中提到的算子一般指AI Core算子。
> - 关于AI Core和AI CPU的介绍请参见[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中“概念原理和术语 > 硬件架构与数据处理原理”。

算子清单如下：

|  算子分类 |  算子目录   |    算子IR    |   算子执行位置   |     说明     |
| -------- |--------------|----------|-------|-----------------|
| conv   | [conv3d_v2](../../conv/conv3d_v2/README.md)  | [Conv3DV2](../../conv/conv3d_v2/op_graph/conv3d_v2_proto.h)   | AI Core  | 实现 3D 卷积功能  |
| control   |      |     |           |            |
| foreach   |      |     |           |            |
| fusedop   |      |     |           |            |
| index   |      |     |           |            |
| loss   |      |     |           |            |
| matmul   | [batch_mat_mul_v3](../../matmul/batch_mat_mul_v3/README.md)  | [BatchMatMulV3](../../matmul/batch_mat_mul_v3/op_graph/batch_mat_mul_v3_proto.h)  | AI Core  | 带batch的矩阵乘算子           |
| matmul   | [fused_mat_mul](../../matmul/fused_mat_mul/README.md)  | [FusedMatMul](../../matmul/fused_mat_mul/op_graph/fused_mat_mul_proto.h)  | AI Core  |            |
| matmul   | [gemm_v2](../../matmul/gemm_v2/README.md)  | [GemmV2](../../matmul/gemm_v2/op_graph/gemm_v2_proto.h)  | AI Core  | 带累加的矩阵乘算子           | 
| matmul   | [gemm_v3](../../matmul/gemm_v3/README.md)  | [GemmV3](../../matmul/gemm_v3/op_graph/gemm_v3_proto.h)  | AI Core  | 带累加的矩阵乘算子           | 
| matmul   | [mat_mul_v3](../../matmul/mat_mul_v3/README.md)  | [MatMulV3](../../matmul/mat_mul_v3/op_graph/gemm_v3_proto.h)  | AI Core  | 通用矩阵乘算子          |
| matmul   | [quant_batch_matmul_v3](../../matmul/quant_batch_matmul_v3/README.md)  | [QuantBatchMatmulV3](../../matmul/quant_batch_matmul_v3/op_graph/quant_batch_matmul_v3_proto.h)  | AI Core  | 全量化矩阵乘算子           |
| matmul   | [quant_batch_matmul_v4](../../matmul/quant_batch_matmul_v4/README.md)  | [QuantBatchMatmulV4](../../matmul/quant_batch_matmul_v4/op_graph/quant_batch_matmul_v4_proto.h)  | AI Core  | 全量化矩阵乘算子           |
| matmul   | [transpose_batch_mat_mul](../../matmul/transpose_batch_mat_mul/README.md)  | [TransposeBatchMatMul](../../matmul/transpose_batch_mat_mul/op_graph/transpose_batch_mat_mul_proto.h)  | AI Core  | 爱因斯坦乘算子           |
| matmul   | [weight_quant_batch_matmul_v2](../../matmul/weight_quant_batch_matmul_v2/README.md)  | [WeightQuantBatchMatmulV2](../../matmul/weight_quant_batch_matmul_v2/op_graph/weight_quant_batch_matmul_v2_proto.h)  | AI Core  | 伪量化矩阵乘算子           |
| norm   |      |     |           |            |
| optim   |      |     |           |            |
| pooling   |      |     |           |            |
| quant   |      |     |           |            |
| rnn   |      |     |           |            |
