# 算子清单

> 说明：
> - 算子目录：每个目录承载每个算子所有的交付件，包括代码实现、example、文档等。
> - 算子IR（Intermediate Representation）：表示算子原型，描述了算子输入、输出、属性等信息，包括数据类型、shape、数据格式等。算子清单中有部分算子定义了IR，表明可通过IR构图方式调用算子。
> - 算子执行位置：算子库中大部分算子运行在AI Core上，少部分算子运行在AI CPU上。默认情况下，项目中提到的算子一般指AI Core算子。
> - 关于AI Core和AI CPU的介绍请参见[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中“概念原理和术语 > 硬件架构与数据处理原理”。

算子清单如下：

|  算子分类 |  算子目录   |    算子IR    |   算子执行位置   |     说明     |
| -------- |--------------|----------|-------|-----------------|
|	activation	|	[celu_v2](../../activation/celu_v2/README.md)	|	[	CeluV2](../../activation/celu_v2/op_graph/celu_v2_proto.h)	|	AI Core	|		|
|	activation	|	[elu](../../activation/elu/README.md)	|	[	Elu](../../activation/elu/op_graph/elu_proto.h)	|	AI Core	|		|
|	activation	|	[elu_grad_v2](../../activation/elu_grad_v2/README.md)	|	[	EluGradV2](../../activation/elu_grad_v2/op_graph/elu_grad_v2_proto.h)	|	AI Core	|		|
|	activation	|	[fast_gelu](../../activation/fast_gelu/README.md)	|	[	FastGelu](../../activation/fast_gelu/op_graph/fast_gelu_proto.h)	|	AI Core	|		|
|	activation	|	[fast_gelu_grad](../../activation/fast_gelu_grad/README.md)	|	[	FastGeluGrad](../../activation/fast_gelu_grad/op_graph/fast_gelu_grad_proto.h)	|	AI Core	|		|
|	activation	|	[fatrelu_mul](../../activation/fatrelu_mul/README.md)	|	[	FatreluMul](../../activation/fatrelu_mul/op_graph/fatrelu_mul_proto.h)	|	AI Core	|		|
|	activation	|	[gelu_grad](../../activation/gelu_grad/README.md)	|	[	GeluGrad](../../activation/gelu_grad/op_graph/gelu_grad_proto.h)	|	AI Core	|		|
|	activation	|	[gelu_grad_v2](../../activation/gelu_grad_v2/README.md)	|	[	GeluGradV2](../../activation/gelu_grad_v2/op_graph/gelu_grad_v2_proto.h)	|	AI Core	|		|
|	activation	|	[gelu_mul](../../activation/gelu_mul/README.md)	|	[	GeluMul](../../activation/gelu_mul/op_graph/gelu_mul_proto.h)	|	AI Core	|		|
|	activation	|	[gelu_quant](../../activation/gelu_quant/README.md)	|	[	GeluQuant](../../activation/gelu_quant/op_graph/gelu_quant_proto.h)	|	AI Core	|		|
|	activation	|	[gelu_v2](../../activation/gelu_v2/README.md)	|	[	GeluV2](../../activation/gelu_v2/op_graph/gelu_v2_proto.h)	|	AI Core	|		|
|	activation	|	[ge_glu_grad_v2](../../activation/ge_glu_grad_v2/README.md)	|	[	GeGluGradV2](../../activation/ge_glu_grad_v2/op_graph/ge_glu_grad_v2_proto.h)	|	AI Core	|		|
|	activation	|	[ge_glu_v2](../../activation/ge_glu_v2/README.md)	|	[	GeGluV2](../../activation/ge_glu_v2/op_graph/ge_glu_v2_proto.h)	|	AI Core	|		|
|	activation	|	[hardtanh_grad](../../activation/hardtanh_grad/README.md)	|	[	HardtanhGrad](../../activation/hardtanh_grad/op_graph/hardtanh_grad_proto.h)	|	AI Core	|		|
|	activation	|	[hard_shrink](../../activation/hard_shrink/README.md)	|	[	HardShrink](../../activation/hard_shrink/op_graph/hard_shrink_proto.h)	|	AI Core	|		|
|	activation	|	[hard_shrink_grad](../../activation/hard_shrink_grad/README.md)	|	[	HardShrinkGrad](../../activation/hard_shrink_grad/op_graph/hard_shrink_grad_proto.h)	|	AI Core	|		|
|	activation	|	[hard_sigmoid](../../activation/hard_sigmoid/README.md)	|	[	HardSigmoid](../../activation/hard_sigmoid/op_graph/hard_sigmoid_proto.h)	|	AI Core	|		|
|	activation	|	[hard_sigmoid_grad](../../activation/hard_sigmoid_grad/README.md)	|	[	HardSigmoidGrad](../../activation/hard_sigmoid_grad/op_graph/hard_sigmoid_grad_proto.h)	|	AI Core	|		|
|	activation	|	[hard_swish](../../activation/hard_swish/README.md)	|	[	HardSwish](../../activation/hard_swish/op_graph/hard_swish_proto.h)	|	AI Core	|		|
|	activation	|	[hard_swish_grad](../../activation/hard_swish_grad/README.md)	|	[	HardSwishGrad](../../activation/hard_swish_grad/op_graph/hard_swish_grad_proto.h)	|	AI Core	|		|
|	activation	|	[heaviside](../../activation/heaviside/README.md)	|	[	Heaviside](../../activation/heaviside/op_graph/heaviside_proto.h)	|	AI Core	|		|
|	activation	|	[logsigmoid](../../activation/logsigmoid/README.md)	|	[	Logsigmoid](../../activation/logsigmoid/op_graph/logsigmoid_proto.h)	|	AI Core	|		|
|	activation	|	[logsigmoid_grad](../../activation/logsigmoid_grad/README.md)	|	[	LogsigmoidGrad](../../activation/logsigmoid_grad/op_graph/logsigmoid_grad_proto.h)	|	AI Core	|		|
|	activation	|	[logsoftmax_grad](../../activation/logsoftmax_grad/README.md)	|	[	LogsoftmaxGrad](../../activation/logsoftmax_grad/op_graph/logsoftmax_grad_proto.h)	|	AI Core	|		|
|	activation	|	[logsoftmax_v2](../../activation/logsoftmax_v2/README.md)	|	[	LogsoftmaxV2](../../activation/logsoftmax_v2/op_graph/logsoftmax_v2_proto.h)	|	AI Core	|		|
|	activation	|	[mish_grad](../../activation/mish_grad/README.md)	|	[	MishGrad](../../activation/mish_grad/op_graph/mish_grad_proto.h)	|	AI Core	|		|
|	activation	|	[prelu](../../activation/prelu/README.md)	|	[	Prelu](../../activation/prelu/op_graph/prelu_proto.h)	|	AI Core	|		|
|	activation	|	[relu](../../activation/relu/README.md)	|	[	Relu](../../activation/relu/op_graph/relu_proto.h)	|	AI Core	|		|
|	activation	|	[selu](../../activation/selu/README.md)	|	[	Selu](../../activation/selu/op_graph/selu_proto.h)	|	AI Core	|		|
|	activation	|	[selu_grad](../../activation/selu_grad/README.md)	|	[	SeluGrad](../../activation/selu_grad/op_graph/selu_grad_proto.h)	|	AI Core	|		|
|	activation	|	[shrink](../../activation/shrink/README.md)	|	[	Shrink](../../activation/shrink/op_graph/shrink_proto.h)	|	AI Core	|		|
|	activation	|	[sigmoid_grad](../../activation/sigmoid_grad/README.md)	|	[	SigmoidGrad](../../activation/sigmoid_grad/op_graph/sigmoid_grad_proto.h)	|	AI Core	|		|
|	activation	|	[silu_grad](../../activation/silu_grad/README.md)	|	[	SiluGrad](../../activation/silu_grad/op_graph/silu_grad_proto.h)	|	AI Core	|		|
|	activation	|	[softmax_grad](../../activation/softmax_grad/README.md)	|	[	SoftmaxGrad](../../activation/softmax_grad/op_graph/softmax_grad_proto.h)	|	AI Core	|		|
|	activation	|	[softmax_v2](../../activation/softmax_v2/README.md)	|	[	SoftmaxV2](../../activation/softmax_v2/op_graph/softmax_v2_proto.h)	|	AI Core	|		|
|	activation	|	[softplus_v2](../../activation/softplus_v2/README.md)	|	[	SoftplusV2](../../activation/softplus_v2/op_graph/softplus_v2_proto.h)	|	AI Core	|		|
|	activation	|	[softplus_v2_grad](../../activation/softplus_v2_grad/README.md)	|	[	SoftplusV2Grad](../../activation/softplus_v2_grad/op_graph/softplus_v2_grad_proto.h)	|	AI Core	|		|
|	activation	|	[softshrink](../../activation/softshrink/README.md)	|	[	Softshrink](../../activation/softshrink/op_graph/softshrink_proto.h)	|	AI Core	|		|
|	activation	|	[softshrink_grad](../../activation/softshrink_grad/README.md)	|	[	SoftshrinkGrad](../../activation/softshrink_grad/op_graph/softshrink_grad_proto.h)	|	AI Core	|		|
|	activation	|	[squared_relu](../../activation/squared_relu/README.md)	|	[	SquaredRelu](../../activation/squared_relu/op_graph/squared_relu_proto.h)	|	AI Core	|		|
|	activation	|	[swish](../../activation/swish/README.md)	|	[	Swish](../../activation/swish/op_graph/swish_proto.h)	|	AI Core	|		|
|	activation	|	[swish_grad](../../activation/swish_grad/README.md)	|	[	SwishGrad](../../activation/swish_grad/op_graph/swish_grad_proto.h)	|	AI Core	|		|
|	activation	|	[swi_glu](../../activation/swi_glu/README.md)	|	[	SwiGlu](../../activation/swi_glu/op_graph/swi_glu_proto.h)	|	AI Core	|		|
|	activation	|	[swi_glu_grad](../../activation/swi_glu_grad/README.md)	|	[	SwiGluGrad](../../activation/swi_glu_grad/op_graph/swi_glu_grad_proto.h)	|	AI Core	|		|
| conv   | [conv3d_v2](../../conv/conv3d_v2/README.md)  | [Conv3DV2](../../conv/conv3d_v2/op_graph/conv3d_v2_proto.h)   | AI Core  | 简单说明各个算子的描述  |
| control   |      |     |           |            |
|	foreach	|	[foreach_abs](../../foreach/foreach_abs/README.md)	|	[	ForeachAbs](../../foreach/foreach_abs/op_graph/foreach_abs_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_acos](../../foreach/foreach_acos/README.md)	|	[	ForeachAcos](../../foreach/foreach_acos/op_graph/foreach_acos_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_addcdiv_list](../../foreach/foreach_addcdiv_list/README.md)	|	[	ForeachAddcdivList](../../foreach/foreach_addcdiv_list/op_graph/foreach_addcdiv_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_addcdiv_scalar](../../foreach/foreach_addcdiv_scalar/README.md)	|	[	ForeachAddcdivScalar](../../foreach/foreach_addcdiv_scalar/op_graph/foreach_addcdiv_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_addcdiv_scalar_list](../../foreach/foreach_addcdiv_scalar_list/README.md)	|	[	ForeachAddcdivScalarList](../../foreach/foreach_addcdiv_scalar_list/op_graph/foreach_addcdiv_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_addcmul_list](../../foreach/foreach_addcmul_list/README.md)	|	[	ForeachAddcmulList](../../foreach/foreach_addcmul_list/op_graph/foreach_addcmul_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_addcmul_scalar](../../foreach/foreach_addcmul_scalar/README.md)	|	[	ForeachAddcmulScalar](../../foreach/foreach_addcmul_scalar/op_graph/foreach_addcmul_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_addcmul_scalar_list](../../foreach/foreach_addcmul_scalar_list/README.md)	|	[	ForeachAddcmulScalarList](../../foreach/foreach_addcmul_scalar_list/op_graph/foreach_addcmul_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_add_list](../../foreach/foreach_add_list/README.md)	|	[	ForeachAddList](../../foreach/foreach_add_list/op_graph/foreach_add_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_add_scalar](../../foreach/foreach_add_scalar/README.md)	|	[	ForeachAddScalar](../../foreach/foreach_add_scalar/op_graph/foreach_add_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_add_scalar_list](../../foreach/foreach_add_scalar_list/README.md)	|	[	ForeachAddScalarList](../../foreach/foreach_add_scalar_list/op_graph/foreach_add_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_asin](../../foreach/foreach_asin/README.md)	|	[	ForeachAsin](../../foreach/foreach_asin/op_graph/foreach_asin_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_atan](../../foreach/foreach_atan/README.md)	|	[	ForeachAtan](../../foreach/foreach_atan/op_graph/foreach_atan_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_copy](../../foreach/foreach_copy/README.md)	|	[	ForeachCopy](../../foreach/foreach_copy/op_graph/foreach_copy_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_cos](../../foreach/foreach_cos/README.md)	|	[	ForeachCos](../../foreach/foreach_cos/op_graph/foreach_cos_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_cosh](../../foreach/foreach_cosh/README.md)	|	[	ForeachCosh](../../foreach/foreach_cosh/op_graph/foreach_cosh_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_div_list](../../foreach/foreach_div_list/README.md)	|	[	ForeachDivList](../../foreach/foreach_div_list/op_graph/foreach_div_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_div_scalar](../../foreach/foreach_div_scalar/README.md)	|	[	ForeachDivScalar](../../foreach/foreach_div_scalar/op_graph/foreach_div_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_div_scalar_list](../../foreach/foreach_div_scalar_list/README.md)	|	[	ForeachDivScalarList](../../foreach/foreach_div_scalar_list/op_graph/foreach_div_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_erf](../../foreach/foreach_erf/README.md)	|	[	ForeachErf](../../foreach/foreach_erf/op_graph/foreach_erf_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_erfc](../../foreach/foreach_erfc/README.md)	|	[	ForeachErfc](../../foreach/foreach_erfc/op_graph/foreach_erfc_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_exp](../../foreach/foreach_exp/README.md)	|	[	ForeachExp](../../foreach/foreach_exp/op_graph/foreach_exp_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_expm1](../../foreach/foreach_expm1/README.md)	|	[	ForeachExpm1](../../foreach/foreach_expm1/op_graph/foreach_expm1_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_lerp_list](../../foreach/foreach_lerp_list/README.md)	|	[	ForeachLerpList](../../foreach/foreach_lerp_list/op_graph/foreach_lerp_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_lerp_scalar](../../foreach/foreach_lerp_scalar/README.md)	|	[	ForeachLerpScalar](../../foreach/foreach_lerp_scalar/op_graph/foreach_lerp_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_log](../../foreach/foreach_log/README.md)	|	[	ForeachLog](../../foreach/foreach_log/op_graph/foreach_log_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_log10](../../foreach/foreach_log10/README.md)	|	[	ForeachLog10](../../foreach/foreach_log10/op_graph/foreach_log10_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_log1p](../../foreach/foreach_log1p/README.md)	|	[	ForeachLog1p](../../foreach/foreach_log1p/op_graph/foreach_log1p_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_log2](../../foreach/foreach_log2/README.md)	|	[	ForeachLog2](../../foreach/foreach_log2/op_graph/foreach_log2_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_maximum_list](../../foreach/foreach_maximum_list/README.md)	|	[	ForeachMaximumList](../../foreach/foreach_maximum_list/op_graph/foreach_maximum_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_maximum_scalar](../../foreach/foreach_maximum_scalar/README.md)	|	[	ForeachMaximumScalar](../../foreach/foreach_maximum_scalar/op_graph/foreach_maximum_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_maximum_scalar_list](../../foreach/foreach_maximum_scalar_list/README.md)	|	[	ForeachMaximumScalarList](../../foreach/foreach_maximum_scalar_list/op_graph/foreach_maximum_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_minimum_list](../../foreach/foreach_minimum_list/README.md)	|	[	ForeachMinimumList](../../foreach/foreach_minimum_list/op_graph/foreach_minimum_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_minimum_scalar](../../foreach/foreach_minimum_scalar/README.md)	|	[	ForeachMinimumScalar](../../foreach/foreach_minimum_scalar/op_graph/foreach_minimum_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_minimum_scalar_list](../../foreach/foreach_minimum_scalar_list/README.md)	|	[	ForeachMinimumScalarList](../../foreach/foreach_minimum_scalar_list/op_graph/foreach_minimum_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_mul_list](../../foreach/foreach_mul_list/README.md)	|	[	ForeachMulList](../../foreach/foreach_mul_list/op_graph/foreach_mul_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_mul_scalar](../../foreach/foreach_mul_scalar/README.md)	|	[	ForeachMulScalar](../../foreach/foreach_mul_scalar/op_graph/foreach_mul_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_mul_scalar_list](../../foreach/foreach_mul_scalar_list/README.md)	|	[	ForeachMulScalarList](../../foreach/foreach_mul_scalar_list/op_graph/foreach_mul_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_neg](../../foreach/foreach_neg/README.md)	|	[	ForeachNeg](../../foreach/foreach_neg/op_graph/foreach_neg_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_non_finite_check_and_unscale](../../foreach/foreach_non_finite_check_and_unscale/README.md)	|	[	ForeachNonFiniteCheckAndUnscale](../../foreach/foreach_non_finite_check_and_unscale/op_graph/foreach_non_finite_check_and_unscale_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_norm](../../foreach/foreach_norm/README.md)	|	[	ForeachNorm](../../foreach/foreach_norm/op_graph/foreach_norm_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_pow_list](../../foreach/foreach_pow_list/README.md)	|	[	ForeachPowList](../../foreach/foreach_pow_list/op_graph/foreach_pow_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_pow_scalar](../../foreach/foreach_pow_scalar/README.md)	|	[	ForeachPowScalar](../../foreach/foreach_pow_scalar/op_graph/foreach_pow_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_pow_scalar_and_tensor](../../foreach/foreach_pow_scalar_and_tensor/README.md)	|	[	ForeachPowScalarAndTensor](../../foreach/foreach_pow_scalar_and_tensor/op_graph/foreach_pow_scalar_and_tensor_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_pow_scalar_list](../../foreach/foreach_pow_scalar_list/README.md)	|	[	ForeachPowScalarList](../../foreach/foreach_pow_scalar_list/op_graph/foreach_pow_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_reciprocal](../../foreach/foreach_reciprocal/README.md)	|	[	ForeachReciprocal](../../foreach/foreach_reciprocal/op_graph/foreach_reciprocal_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_round_off_number](../../foreach/foreach_round_off_number/README.md)	|	[	ForeachRound_offNumber](../../foreach/foreach_round_off_number/op_graph/foreach_round_off_number_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sigmoid](../../foreach/foreach_sigmoid/README.md)	|	[	ForeachSigmoid](../../foreach/foreach_sigmoid/op_graph/foreach_sigmoid_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sign](../../foreach/foreach_sign/README.md)	|	[	ForeachSign](../../foreach/foreach_sign/op_graph/foreach_sign_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sin](../../foreach/foreach_sin/README.md)	|	[	ForeachSin](../../foreach/foreach_sin/op_graph/foreach_sin_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sinh](../../foreach/foreach_sinh/README.md)	|	[	ForeachSinh](../../foreach/foreach_sinh/op_graph/foreach_sinh_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sqrt](../../foreach/foreach_sqrt/README.md)	|	[	ForeachSqrt](../../foreach/foreach_sqrt/op_graph/foreach_sqrt_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sub_list](../../foreach/foreach_sub_list/README.md)	|	[	ForeachSubList](../../foreach/foreach_sub_list/op_graph/foreach_sub_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sub_scalar](../../foreach/foreach_sub_scalar/README.md)	|	[	ForeachSubScalar](../../foreach/foreach_sub_scalar/op_graph/foreach_sub_scalar_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_sub_scalar_list](../../foreach/foreach_sub_scalar_list/README.md)	|	[	ForeachSubScalarList](../../foreach/foreach_sub_scalar_list/op_graph/foreach_sub_scalar_list_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_tan](../../foreach/foreach_tan/README.md)	|	[	ForeachTan](../../foreach/foreach_tan/op_graph/foreach_tan_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_tanh](../../foreach/foreach_tanh/README.md)	|	[	ForeachTanh](../../foreach/foreach_tanh/op_graph/foreach_tanh_proto.h)	|	AI Core	|		|
|	foreach	|	[foreach_zero_inplace](../../foreach/foreach_zero_inplace/README.md)	|	[	ForeachZeroInplace](../../foreach/foreach_zero_inplace/op_graph/foreach_zero_inplace_proto.h)	|	AI Core	|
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
| matmul   |      |     |           |            |
|	norm	|	[add_layer_norm](../../norm/add_layer_norm/README.md)	|	[	AddLayerNorm](../../norm/add_layer_norm/op_graph/add_layer_norm_proto.h)	|	AI Core	|		|
|	norm	|	[add_layer_norm_grad](../../norm/add_layer_norm_grad/README.md)	|	[	AddLayerNormGrad](../../norm/add_layer_norm_grad/op_graph/add_layer_norm_grad_proto.h)	|	AI Core	|		|
|	norm	|	[add_layer_norm_quant](../../norm/add_layer_norm_quant/README.md)	|	[	AddLayerNormQuant](../../norm/add_layer_norm_quant/op_graph/add_layer_norm_quant_proto.h)	|	AI Core	|		|
|	norm	|	[add_rms_norm](../../norm/add_rms_norm/README.md)	|	[	AddRmsNorm](../../norm/add_rms_norm/op_graph/add_rms_norm_proto.h)	|	AI Core	|		|
|	norm	|	[add_rms_norm_cast](../../norm/add_rms_norm_cast/README.md)	|	[	AddRmsNormCast](../../norm/add_rms_norm_cast/op_graph/add_rms_norm_cast_proto.h)	|	AI Core	|		|
|	norm	|	[add_rms_norm_dynamic_quant](../../norm/add_rms_norm_dynamic_quant/README.md)	|	[	AddRmsNormDynamicQuant](../../norm/add_rms_norm_dynamic_quant/op_graph/add_rms_norm_dynamic_quant_proto.h)	|	AI Core	|		|
|	norm	|	[add_rms_norm_dynamic_quant_v2](../../norm/add_rms_norm_dynamic_quant_v2/README.md)	|	[	AddRmsNormDynamicQuantV2](../../norm/add_rms_norm_dynamic_quant_v2/op_graph/add_rms_norm_dynamic_quant_v2_proto.h)	|	AI Core	|		|
|	norm	|	[add_rms_norm_quant](../../norm/add_rms_norm_quant/README.md)	|	[	AddRmsNormQuant](../../norm/add_rms_norm_quant/op_graph/add_rms_norm_quant_proto.h)	|	AI Core	|		|
|	norm	|	[batch_norm_elemt](../../norm/batch_norm_elemt/README.md)	|	[	BatchNormElemt](../../norm/batch_norm_elemt/op_graph/batch_norm_elemt_proto.h)	|	AI Core	|		|
|	norm	|	[batch_norm_grad_v3](../../norm/batch_norm_grad_v3/README.md)	|	[	BatchNormGradV3](../../norm/batch_norm_grad_v3/op_graph/batch_norm_grad_v3_proto.h)	|	AI Core	|		|
|	norm	|	[batch_norm_v3](../../norm/batch_norm_v3/README.md)	|	[	BatchNormV3](../../norm/batch_norm_v3/op_graph/batch_norm_v3_proto.h)	|	AI Core	|		|
|	norm	|	[deep_norm](../../norm/deep_norm/README.md)	|	[	DeepNorm](../../norm/deep_norm/op_graph/deep_norm_proto.h)	|	AI Core	|		|
|	norm	|	[deep_norm_grad](../../norm/deep_norm_grad/README.md)	|	[	DeepNormGrad](../../norm/deep_norm_grad/op_graph/deep_norm_grad_proto.h)	|	AI Core	|		|
|	norm	|	[dua_quantize_add_layer_norm](../../norm/dua_quantize_add_layer_norm/README.md)	|	[	DuaQuantizeAddLayerNorm](../../norm/dua_quantize_add_layer_norm/op_graph/dua_quantize_add_layer_norm_proto.h)	|	AI Core	|		|
|	norm	|	[gemma_rms_norm](../../norm/gemma_rms_norm/README.md)	|	[	GemmaRmsNorm](../../norm/gemma_rms_norm/op_graph/gemma_rms_norm_proto.h)	|	AI Core	|		|
|	norm	|	[group_norm_grad](../../norm/group_norm_grad/README.md)	|	[	GroupNormGrad](../../norm/group_norm_grad/op_graph/group_norm_grad_proto.h)	|	AI Core	|		|
|	norm	|	[group_norm_silu](../../norm/group_norm_silu/README.md)	|	[	GroupNormSilu](../../norm/group_norm_silu/op_graph/group_norm_silu_proto.h)	|	AI Core	|		|
|	norm	|	[group_norm_swish](../../norm/group_norm_swish/README.md)	|	[	GroupNormSwish](../../norm/group_norm_swish/op_graph/group_norm_swish_proto.h)	|	AI Core	|		|
|	norm	|	[group_norm_swish_grad](../../norm/group_norm_swish_grad/README.md)	|	[	GroupNormSwishGrad](../../norm/group_norm_swish_grad/op_graph/group_norm_swish_grad_proto.h)	|	AI Core	|		|
|	norm	|	[inplace_add_layer_norm](../../norm/inplace_add_layer_norm/README.md)	|	[	InplaceAddLayerNorm](../../norm/inplace_add_layer_norm/op_graph/inplace_add_layer_norm_proto.h)	|	AI Core	|		|
|	norm	|	[inplace_add_rms_norm](../../norm/inplace_add_rms_norm/README.md)	|	[	InplaceAddRmsNorm](../../norm/inplace_add_rms_norm/op_graph/inplace_add_rms_norm_proto.h)	|	AI Core	|		|
|	norm	|	[instance_norm_v3](../../norm/instance_norm_v3/README.md)	|	[	InstanceNormV3](../../norm/instance_norm_v3/op_graph/instance_norm_v3_proto.h)	|	AI Core	|		|
|	norm	|	[kv_rms_norm_rope_cache](../../norm/kv_rms_norm_rope_cache/README.md)	|	[	KvRmsNormRopeCache](../../norm/kv_rms_norm_rope_cache/op_graph/kv_rms_norm_rope_cache_proto.h)	|	AI Core	|		|
|	norm	|	[layer_norm_grad_v3](../../norm/layer_norm_grad_v3/README.md)	|	[	LayerNormGradV3](../../norm/layer_norm_grad_v3/op_graph/layer_norm_grad_v3_proto.h)	|	AI Core	|		|
|	norm	|	[layer_norm_v4](../../norm/layer_norm_v4/README.md)	|	[	LayerNormV4](../../norm/layer_norm_v4/op_graph/layer_norm_v4_proto.h)	|	AI Core	|		|
|	norm	|	[masked_softmax_with_rel_pos_bias](../../norm/masked_softmax_with_rel_pos_bias/README.md)	|	[	MaskedSoftmaxWithRelPosBias](../../norm/masked_softmax_with_rel_pos_bias/op_graph/masked_softmax_with_rel_pos_bias_proto.h)	|	AI Core	|		|
|	norm	|	[norm_common](../../norm/norm_common/README.md)	|	[	NormCommon](../../norm/norm_common/op_graph/norm_common_proto.h)	|	AI Core	|		|
|	norm	|	[quantized_batch_norm](../../norm/quantized_batch_norm/README.md)	|	-											|	AI Core	|		|
|	norm	|	[quantize_add_layer_norm](../../norm/quantize_add_layer_norm/README.md)	|	[	QuantizeAddLayerNorm](../../norm/quantize_add_layer_norm/op_graph/quantize_add_layer_norm_proto.h)	|	AI Core	|		|
|	norm	|	[renorm](../../norm/renorm/README.md)	|	[	Renorm](../../norm/renorm/op_graph/renorm_proto.h)	|	AI Core	|		|
|	norm	|	[rms_norm](../../norm/rms_norm/README.md)	|	[	RmsNorm](../../norm/rms_norm/op_graph/rms_norm_proto.h)	|	AI Core	|		|
|	norm	|	[rms_norm_grad](../../norm/rms_norm_grad/README.md)	|	[	RmsNormGrad](../../norm/rms_norm_grad/op_graph/rms_norm_grad_proto.h)	|	AI Core	|		|
|	norm	|	[rms_norm_quant](../../norm/rms_norm_quant/README.md)	|	-											|	AI Core	|		|
|	norm	|	[sync_batch_norm_backward_elemt](../../norm/sync_batch_norm_backward_elemt/README.md)	|	[	SyncBatchNormBackwardElemt](../../norm/sync_batch_norm_backward_elemt/op_graph/sync_batch_norm_backward_elemt_proto.h)	|	AI Core	|		|
|	norm	|	[sync_batch_norm_backward_reduce](../../norm/sync_batch_norm_backward_reduce/README.md)	|	[	SyncBatchNormBackwardReduce](../../norm/sync_batch_norm_backward_reduce/op_graph/sync_batch_norm_backward_reduce_proto.h)	|	AI Core	|		|
| optim   |      |     |           |            |
| pooling   |      |     |           |            |
|	quant	|	[ascend_anti_quant_v2](../../quant/ascend_anti_quant_v2/README.md)	|	[	AscendAntiQuantV2](../../quant/ascend_anti_quant_v2/op_graph/ascend_anti_quant_v2_proto.h)	|	AI Core	|		|
|	quant	|	[ascend_quant_v2](../../quant/ascend_quant_v2/README.md)	|	[	AscendQuantV2](../../quant/ascend_quant_v2/op_graph/ascend_quant_v2_proto.h)	|	AI Core	|		|
|	quant	|	[common](../../quant/common/README.md)	|	[	Common](../../quant/common/op_graph/common_proto.h)	|	AI Core	|		|
|	quant	|	[dequant_bias](../../quant/dequant_bias/README.md)	|	[	Dequant_bias](../../quant/dequant_bias/op_graph/dequant_bias_proto.h)	|	AI Core	|		|
|	quant	|	[dequant_swiglu_quant](../../quant/dequant_swiglu_quant/README.md)	|	[	DequantSwigluQuant](../../quant/dequant_swiglu_quant/op_graph/dequant_swiglu_quant_proto.h)	|	AI Core	|		|
|	quant	|	[dynamic_quant](../../quant/dynamic_quant/README.md)	|	[	DynamicQuant](../../quant/dynamic_quant/op_graph/dynamic_quant_proto.h)	|	AI Core	|		|
|	quant	|	[dynamic_quant_update_scatter](../../quant/dynamic_quant_update_scatter/README.md)	|	[	DynamicQuantUpdateScatter](../../quant/dynamic_quant_update_scatter/op_graph/dynamic_quant_update_scatter_proto.h)	|	AI Core	|		|
|	quant	|	[dynamic_quant_update_scatter_v2](../../quant/dynamic_quant_update_scatter_v2/README.md)	|	[	DynamicQuantUpdateScatterV2](../../quant/dynamic_quant_update_scatter_v2/op_graph/dynamic_quant_update_scatter_v2_proto.h)	|	AI Core	|		|
|	quant	|	[dynamic_quant_v2](../../quant/dynamic_quant_v2/README.md)	|	[	DynamicQuantV2](../../quant/dynamic_quant_v2/op_graph/dynamic_quant_v2_proto.h)	|	AI Core	|		|
|	quant	|	[fake_quant_affine_cachemask](../../quant/fake_quant_affine_cachemask/README.md)	|	[	FakeQuantAffineCachemask](../../quant/fake_quant_affine_cachemask/op_graph/fake_quant_affine_cachemask_proto.h)	|	AI Core	|		|
|	quant	|	[flat_quant](../../quant/flat_quant/README.md)	|	[	FlatQuant](../../quant/flat_quant/op_graph/flat_quant_proto.h)	|	AI Core	|		|
|	quant	|	[group_quant](../../quant/group_quant/README.md)	|	[	GroupQuant](../../quant/group_quant/op_graph/group_quant_proto.h)	|	AI Core	|		|
|	quant	|	[quantize](../../quant/quantize/README.md)	|	[	Quantize](../../quant/quantize/op_graph/quantize_proto.h)	|	AI Core	|		|
|	quant	|	[swi_glu_quant](../../quant/swi_glu_quant/README.md)	|	[	Swi_gluQuant](../../quant/swi_glu_quant/op_graph/swi_glu_quant_proto.h)	|	AI Core	|		|
|	quant	|	[trans_quant_param_v2](../../quant/trans_quant_param_v2/README.md)	|	[	TransQuantParamV2](../../quant/trans_quant_param_v2/op_graph/trans_quant_param_v2_proto.h)	|	AI Core	|		|
| rnn   |      |     |           |            |


