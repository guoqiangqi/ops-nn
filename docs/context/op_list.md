# 算子列表

> 说明：
> - **算子目录**：目录名为算子名小写下划线形式，每个目录承载该算子所有交付件，包括代码实现、example、文档等，目录介绍参见[目录结构](./quick_op_develop.md#目录结构)。
> - **算子执行位置**：大部分算子运行在AI Core上，少部分算子运行在AI CPU上。默认情况下，项目中提到的算子一般指AI Core算子。
> - 关于AI Core和AI CPU详细介绍请参见[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中“概念原理和术语 > 硬件架构与数据处理原理”。

项目提供的所有算子分类和算子列表如下：

|  算子分类 |  算子目录   |       算子执行位置   |     说明     |
| -------- |--------------|-------|-----------------|
|	activation	|	[celu_v2](../../activation/celu_v2/README.md)	|		AI Core	|		|
|	activation	|	[elu](../../activation/elu/README.md)	|		AI Core	|		|
|	activation	|	[elu_grad_v2](../../activation/elu_grad_v2/README.md)	|		AI Core	|		|
|	activation	|	[fast_gelu](../../activation/fast_gelu/README.md)	|		AI Core	|		|
|	activation	|	[fast_gelu_grad](../../activation/fast_gelu_grad/README.md)	|		AI Core	|		|
|	activation	|	[fatrelu_mul](../../activation/fatrelu_mul/README.md)	|		AI Core	|		|
|	activation	|	[gelu_grad](../../activation/gelu_grad/README.md)	|		AI Core	|		|
|	activation	|	[gelu_grad_v2](../../activation/gelu_grad_v2/README.md)	|		AI Core	|		|
|	activation	|	[gelu_mul](../../activation/gelu_mul/README.md)	|		AI Core	|		|
|	activation	|	[gelu_quant](../../activation/gelu_quant/README.md)	|		AI Core	|		|
|	activation	|	[gelu_v2](../../activation/gelu_v2/README.md)	|		AI Core	|		|
|	activation	|	[ge_glu_grad_v2](../../activation/ge_glu_grad_v2/README.md)	|		AI Core	|		|
|	activation	|	[ge_glu_v2](../../activation/ge_glu_v2/README.md)	|		AI Core	|		|
|	activation	|	[hardtanh_grad](../../activation/hardtanh_grad/README.md)	|		AI Core	|		|
|	activation	|	[hard_shrink](../../activation/hard_shrink/README.md)	|		AI Core	|		|
|	activation	|	[hard_shrink_grad](../../activation/hard_shrink_grad/README.md)	|		AI Core	|		|
|	activation	|	[hard_sigmoid](../../activation/hard_sigmoid/README.md)	|		AI Core	|		|
|	activation	|	[hard_sigmoid_grad](../../activation/hard_sigmoid_grad/README.md)	|			AI Core	|		|
|	activation	|	[hard_swish](../../activation/hard_swish/README.md)	|		AI Core	|		|
|	activation	|	[hard_swish_grad](../../activation/hard_swish_grad/README.md)	|		AI Core	|		|
|	activation	|	[heaviside](../../activation/heaviside/README.md)	|		AI Core	|		|
|	activation	|	[logsigmoid](../../activation/logsigmoid/README.md)	|		AI Core	|		|
|	activation	|	[logsigmoid_grad](../../activation/logsigmoid_grad/README.md)	|		AI Core	|		|
|	activation	|	[logsoftmax_grad](../../activation/logsoftmax_grad/README.md)	|		AI Core	|		|
|	activation	|	[logsoftmax_v2](../../activation/logsoftmax_v2/README.md)	|		AI Core	|		|
|	activation	|	[mish_grad](../../activation/mish_grad/README.md)	|		AI Core	|		|
|	activation	|	[prelu](../../activation/prelu/README.md)	|		AI Core	|		|
|	activation	|	[relu](../../activation/relu/README.md)	|		AI Core	|		|
|	activation	|	[selu](../../activation/selu/README.md)	|		AI Core	|		|
|	activation	|	[selu_grad](../../activation/selu_grad/README.md)	|		AI Core	|		|
|	activation	|	[shrink](../../activation/shrink/README.md)	|		AI Core	|		|
|	activation	|	[sigmoid_grad](../../activation/sigmoid_grad/README.md)	|		AI Core	|		|
|	activation	|	[silu_grad](../../activation/silu_grad/README.md)	|		AI Core	|		|
|	activation	|	[softmax_grad](../../activation/softmax_grad/README.md)	|		AI Core	|		|
|	activation	|	[softmax_v2](../../activation/softmax_v2/README.md)	|		AI Core	|		|
|	activation	|	[softplus_v2](../../activation/softplus_v2/README.md)	|		AI Core	|		|
|	activation	|	[softplus_v2_grad](../../activation/softplus_v2_grad/README.md)	|		AI Core	|		|
|	activation	|	[softshrink](../../activation/softshrink/README.md)	|		AI Core	|		|
|	activation	|	[softshrink_grad](../../activation/softshrink_grad/README.md)	|		AI Core	|		|
|	activation	|	[squared_relu](../../activation/squared_relu/README.md)	|		AI Core	|		|
|	activation	|	[swish](../../activation/swish/README.md)	|		AI Core	|		|
|	activation	|	[swish_grad](../../activation/swish_grad/README.md)	|		AI Core	|		|
|	activation	|	[swi_glu](../../activation/swi_glu/README.md)	|		AI Core	|		|
|	activation	|	[swi_glu_grad](../../activation/swi_glu_grad/README.md)	|		AI Core	|		|
| conv   | [conv3d_v2](../../conv/conv3d_v2/README.md)  |  AI Core  |   |
|   control | [assert](../../control/assert/README.md)  |  AI CPU  |   |
|	foreach	|	[foreach_abs](../../foreach/foreach_abs/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_acos](../../foreach/foreach_acos/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_addcdiv_list](../../foreach/foreach_addcdiv_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_addcdiv_scalar](../../foreach/foreach_addcdiv_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_addcdiv_scalar_list](../../foreach/foreach_addcdiv_scalar_list/README.md)		|	AI Core	|		|
|	foreach	|	[foreach_addcmul_list](../../foreach/foreach_addcmul_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_addcmul_scalar](../../foreach/foreach_addcmul_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_addcmul_scalar_list](../../foreach/foreach_addcmul_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_add_list](../../foreach/foreach_add_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_add_scalar](../../foreach/foreach_add_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_add_scalar_list](../../foreach/foreach_add_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_asin](../../foreach/foreach_asin/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_atan](../../foreach/foreach_atan/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_copy](../../foreach/foreach_copy/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_cos](../../foreach/foreach_cos/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_cosh](../../foreach/foreach_cosh/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_div_list](../../foreach/foreach_div_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_div_scalar](../../foreach/foreach_div_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_div_scalar_list](../../foreach/foreach_div_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_erf](../../foreach/foreach_erf/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_erfc](../../foreach/foreach_erfc/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_exp](../../foreach/foreach_exp/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_expm1](../../foreach/foreach_expm1/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_lerp_list](../../foreach/foreach_lerp_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_lerp_scalar](../../foreach/foreach_lerp_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_log](../../foreach/foreach_log/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_log10](../../foreach/foreach_log10/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_log1p](../../foreach/foreach_log1p/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_log2](../../foreach/foreach_log2/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_maximum_list](../../foreach/foreach_maximum_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_maximum_scalar](../../foreach/foreach_maximum_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_maximum_scalar_list](../../foreach/foreach_maximum_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_minimum_list](../../foreach/foreach_minimum_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_minimum_scalar](../../foreach/foreach_minimum_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_minimum_scalar_list](../../foreach/foreach_minimum_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_mul_list](../../foreach/foreach_mul_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_mul_scalar](../../foreach/foreach_mul_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_mul_scalar_list](../../foreach/foreach_mul_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_neg](../../foreach/foreach_neg/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_non_finite_check_and_unscale](../../foreach/foreach_non_finite_check_and_unscale/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_norm](../../foreach/foreach_norm/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_pow_list](../../foreach/foreach_pow_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_pow_scalar](../../foreach/foreach_pow_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_pow_scalar_and_tensor](../../foreach/foreach_pow_scalar_and_tensor/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_pow_scalar_list](../../foreach/foreach_pow_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_reciprocal](../../foreach/foreach_reciprocal/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_round_off_number](../../foreach/foreach_round_off_number/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sigmoid](../../foreach/foreach_sigmoid/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sign](../../foreach/foreach_sign/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sin](../../foreach/foreach_sin/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sinh](../../foreach/foreach_sinh/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sqrt](../../foreach/foreach_sqrt/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sub_list](../../foreach/foreach_sub_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sub_scalar](../../foreach/foreach_sub_scalar/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_sub_scalar_list](../../foreach/foreach_sub_scalar_list/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_tan](../../foreach/foreach_tan/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_tanh](../../foreach/foreach_tanh/README.md)	|		AI Core	|		|
|	foreach	|	[foreach_zero_inplace](../../foreach/foreach_zero_inplace/README.md)	|		AI Core	|
| fusedop   |      |     |           |            |
| index   |      |     |           |            |
| loss   |      |     |           |            |
| matmul   | [batch_mat_mul_v3](../../matmul/batch_mat_mul_v3/README.md)  |  AI Core  | 带batch的矩阵乘算子           |
| matmul   | [fused_mat_mul](../../matmul/fused_mat_mul/README.md)  |  AI Core  |            |
| matmul   | [gemm_v2](../../matmul/gemm_v2/README.md)  |  AI Core  | 带累加的矩阵乘算子           | 
| matmul   | [gemm_v3](../../matmul/gemm_v3/README.md)  |  AI Core  | 带累加的矩阵乘算子           | 
| matmul   | [mat_mul_v3](../../matmul/mat_mul_v3/README.md)  |  AI Core  | 通用矩阵乘算子          |
| matmul   | [quant_batch_matmul_v3](../../matmul/quant_batch_matmul_v3/README.md)  | AI Core  | 全量化矩阵乘算子           |
| matmul   | [quant_batch_matmul_v4](../../matmul/quant_batch_matmul_v4/README.md)  |  AI Core  | 全量化矩阵乘算子           |
| matmul   | [transpose_batch_mat_mul](../../matmul/transpose_batch_mat_mul/README.md)  |    AI Core  | 爱因斯坦乘算子           |
| matmul   | [weight_quant_batch_matmul_v2](../../matmul/weight_quant_batch_matmul_v2/README.md)  |  AI Core  | 伪量化矩阵乘算子           |
| matmul   |      |     |           |            |
|	norm	|	[add_layer_norm](../../norm/add_layer_norm/README.md)	|		AI Core	|		|
|	norm	|	[add_layer_norm_grad](../../norm/add_layer_norm_grad/README.md)	|		AI Core	|		|
|	norm	|	[add_layer_norm_quant](../../norm/add_layer_norm_quant/README.md)	|		AI Core	|		|
|	norm	|	[add_rms_norm](../../norm/add_rms_norm/README.md)	|		AI Core	|		|
|	norm	|	[add_rms_norm_cast](../../norm/add_rms_norm_cast/README.md)	|		AI Core	|		|
|	norm	|	[add_rms_norm_dynamic_quant](../../norm/add_rms_norm_dynamic_quant/README.md)	|		AI Core	|		|
|	norm	|	[add_rms_norm_dynamic_quant_v2](../../norm/add_rms_norm_dynamic_quant_v2/README.md)	|		AI Core	|		|
|	norm	|	[add_rms_norm_quant](../../norm/add_rms_norm_quant/README.md)	|		AI Core	|		|
|	norm	|	[batch_norm_elemt](../../norm/batch_norm_elemt/README.md)	|		AI Core	|		|
|	norm	|	[batch_norm_grad_v3](../../norm/batch_norm_grad_v3/README.md)	|		AI Core	|		|
|	norm	|	[batch_norm_v3](../../norm/batch_norm_v3/README.md)	|		AI Core	|		|
|	norm	|	[deep_norm](../../norm/deep_norm/README.md)	|		AI Core	|		|
|	norm	|	[deep_norm_grad](../../norm/deep_norm_grad/README.md)	|		AI Core	|		|
|	norm	|	[dua_quantize_add_layer_norm](../../norm/dua_quantize_add_layer_norm/README.md)	|		AI Core	|		|
|	norm	|	[gemma_rms_norm](../../norm/gemma_rms_norm/README.md)	|		AI Core	|		|
|	norm	|	[group_norm_grad](../../norm/group_norm_grad/README.md)	|		AI Core	|		|
|	norm	|	[group_norm_silu](../../norm/group_norm_silu/README.md)	|		AI Core	|		|
|	norm	|	[group_norm_swish](../../norm/group_norm_swish/README.md)	|		AI Core	|		|
|	norm	|	[group_norm_swish_grad](../../norm/group_norm_swish_grad/README.md)	|		AI Core	|		|
|	norm	|	[inplace_add_layer_norm](../../norm/inplace_add_layer_norm/README.md)	|		AI Core	|		|
|	norm	|	[inplace_add_rms_norm](../../norm/inplace_add_rms_norm/README.md)	|		AI Core	|		|
|	norm	|	[instance_norm_v3](../../norm/instance_norm_v3/README.md)	|		AI Core	|		|
|	norm	|	[kv_rms_norm_rope_cache](../../norm/kv_rms_norm_rope_cache/README.md)	|		AI Core	|		|
|	norm	|	[layer_norm_grad_v3](../../norm/layer_norm_grad_v3/README.md)	|		AI Core	|		|
|	norm	|	[layer_norm_v4](../../norm/layer_norm_v4/README.md)	|		AI Core	|		|
|	norm	|	[masked_softmax_with_rel_pos_bias](../../norm/masked_softmax_with_rel_pos_bias/README.md)	|		AI Core	|		|
|	norm	|	[norm_common](../../norm/norm_common/README.md)	|		AI Core	|		|
|	norm	|	[quantized_batch_norm](../../norm/quantized_batch_norm/README.md)	|	AI Core	|		|
|	norm	|	[quantize_add_layer_norm](../../norm/quantize_add_layer_norm/README.md)	|		AI Core	|		|
|	norm	|	[renorm](../../norm/renorm/README.md)	|		AI Core	|		|
|	norm	|	[rms_norm](../../norm/rms_norm/README.md)	|		AI Core	|		|
|	norm	|	[rms_norm_grad](../../norm/rms_norm_grad/README.md)	|		AI Core	|		|
|	norm	|	[rms_norm_quant](../../norm/rms_norm_quant/README.md)	|		AI Core	|		|
|	norm	|	[sync_batch_norm_backward_elemt](../../norm/sync_batch_norm_backward_elemt/README.md)	|		AI Core	|		|
|	norm	|	[sync_batch_norm_backward_reduce](../../norm/sync_batch_norm_backward_reduce/README.md)	|		AI Core	|		|
| optim   |      |     |           |            |
| pooling   |      |     |           |            |
|	quant	|	[ascend_anti_quant_v2](../../quant/ascend_anti_quant_v2/README.md)	|		AI Core	|		|
|	quant	|	[ascend_quant_v2](../../quant/ascend_quant_v2/README.md)	|		AI Core	|		|
|	quant	|	[common](../../quant/common/README.md)	|		AI Core	|		|
|	quant	|	[dequant_bias](../../quant/dequant_bias/README.md)	|		AI Core	|		|
|	quant	|	[dequant_swiglu_quant](../../quant/dequant_swiglu_quant/README.md)	|		AI Core	|		|
|	quant	|	[dynamic_quant](../../quant/dynamic_quant/README.md)	|		AI Core	|		|
|	quant	|	[dynamic_quant_update_scatter](../../quant/dynamic_quant_update_scatter/README.md)	|		AI Core	|		|
|	quant	|	[dynamic_quant_update_scatter_v2](../../quant/dynamic_quant_update_scatter_v2/README.md)	|		AI Core	|		|
|	quant	|	[dynamic_quant_v2](../../quant/dynamic_quant_v2/README.md)	|		AI Core	|		|
|	quant	|	[fake_quant_affine_cachemask](../../quant/fake_quant_affine_cachemask/README.md)	|		AI Core	|		|
|	quant	|	[flat_quant](../../quant/flat_quant/README.md)	|		AI Core	|		|
|	quant	|	[group_quant](../../quant/group_quant/README.md)	|		AI Core	|		|
|	quant	|	[quantize](../../quant/quantize/README.md)	|		AI Core	|		|
|	quant	|	[swi_glu_quant](../../quant/swi_glu_quant/README.md)	|		AI Core	|		|
|	quant	|	[trans_quant_param_v2](../../quant/trans_quant_param_v2/README.md)	|		AI Core	|		|
| rnn   |      |     |           |            |


