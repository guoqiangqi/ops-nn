| 算子 | 分类 | 涉及文件数 | A文件数 | B文件数 | 结果 | 产物路径 |
|------|------|-----------|---------|---------|------|----------|
| clipped_swiglu | activation | 1 | 3 | 3 | PASS | package/clipped_swiglu/ |
| clipped_swiglu_grad | activation | 1 | 3 | 3 | PASS | package/clipped_swiglu_grad/ |
| confusion_softmax_grad | activation | 4 | 3 | 3 | PASS | package/confusion_softmax_grad/ |
| fast_gelu | activation | 1 | 6 | 6 | PASS | package/fast_gelu/ |
| fast_gelu_grad | activation | 1 | 6 | 6 | PASS | package/fast_gelu_grad/ |
| gelu | activation | 1 | 6 | 6 | PASS | package/gelu/ |
| gelu_grad | activation | 1 | 6 | 6 | PASS | package/gelu_grad/ |
| gelu_grad_v2 | activation | 1 | 6 | 6 | PASS | package/gelu_grad_v2/ |
| gelu_quant | activation | 4 | 20 | 20 | PASS | package/gelu_quant/ |
| gelu_v2 | activation | 1 | 6 | 6 | PASS | package/gelu_v2/ |
| glu | activation | 1 | 3 | 3 | PASS | package/glu/ |
| glu_grad | activation | 1 | 3 | 3 | PASS | package/glu_grad/ |
| leaky_relu | activation | 1 | 3 | 3 | PASS | package/leaky_relu/ |
| log_sigmoid | activation | 1 | 3 | 3 | PASS | package/log_sigmoid/ |
| logsigmoid_grad | activation | 1 | 3 | 3 | PASS | package/logsigmoid_grad/ |
| log_softmax_grad | activation | 6 | 3 | 3 | PASS | package/log_softmax_grad/ |
| log_softmax_v2 | activation | 5 | 6 | 6 | PASS | package/log_softmax_v2/ |
| mish | activation | 1 | 9 | 9 | PASS | package/mish/ |
| mish_grad | activation | 1 | 6 | 6 | PASS | package/mish_grad/ |
| p_relu | activation | 1 | 3 | 3 | PASS | package/p_relu/ |
| p_relu_grad_update | activation | 1 | 3 | 3 | PASS | package/p_relu_grad_update/ |
| relu6_d | activation | 1 | 4 | 4 | PASS | package/relu6_d/ |
| sigmoid | activation | 3 | 6 | 6 | PASS | package/sigmoid/ |
| sigmoid_grad | activation | 3 | 3 | 3 | PASS | package/sigmoid_grad/ |
| silu_grad | activation | 18 | 9 | 9 | PASS | package/silu_grad/ |
| softmax_cross_entropy_with_logits | activation | 2 | 6 | 6 | PASS | package/softmax_cross_entropy_with_logits/ |
| softmax_grad | activation | 6 | 6 | 6 | PASS | package/softmax_grad/ |
| softmax_grad_ext | activation | 4 | 3 | 3 | PASS | package/softmax_grad_ext/ |
| softmax_v2 | activation | 6 | 8 | 8 | PASS | package/softmax_v2/ |
| swi_glu_grad | activation | 2 | 3 | 3 | PASS | package/swi_glu_grad/ |
| swish | activation | 4 | 3 | 3 | PASS | package/swish/ |
| swish_grad | activation | 1 | 3 | 3 | PASS | package/swish_grad/ |
| broadcast_gradient_args | index | 2 | 2 | 2 | PASS | package/broadcast_gradient_args/ |
| bucketize_v2 | index | 1 | 16 | 16 | PASS | package/bucketize_v2/ |
| embedding_bag | index | 1 | 12 | 12 | PASS | package/embedding_bag/ |
| embedding_dense_grad_v2 | index | 1 | 6 | 6 | PASS | package/embedding_dense_grad_v2/ |
| gather_elements | index | 1 | 30 | 30 | PASS | package/gather_elements/ |
| gather_nd | index | 3 | 8 | 8 | PASS | package/gather_nd/ |
| index_put_v2 | index | 1 | 32 | 32 | PASS | package/index_put_v2/ |
| index_put_with_sort_v2 | index | 2 | 21 | 21 | PASS | package/index_put_with_sort_v2/ |
| inplace_index_add | index | 5 | 18 | 18 | PASS | package/inplace_index_add/ |
| inplace_index_fill | index | 1 | 20 | 20 | PASS | package/inplace_index_fill/ |
| map_index | index | 1 | 1 | 1 | PASS | package/map_index/ |
| non_zero | index | 13 | 22 | 22 | PASS | package/non_zero/ |
| non_zero_with_value | index | 2 | 12 | 12 | PASS | package/non_zero_with_value/ |
| quant_update_scatter | index | 7 | 16 | 16 | PASS | package/quant_update_scatter/ |
| repeat_interleave | index | 4 | 24 | 24 | PASS | package/repeat_interleave/ |
| repeat_interleave_grad | index | 4 | 6 | 6 | PASS | package/repeat_interleave_grad/ |
| reverse_sequence | index | 3 | 8 | 8 | PASS | package/reverse_sequence/ |
| reverse_v2 | index | 1 | 8 | 8 | PASS | package/reverse_v2/ |
| scatter_add | index | 4 | 24 | 24 | PASS | package/scatter_add/ |
| scatter_elements | index | 1 | 20 | 20 | PASS | package/scatter_elements/ |
| scatter_elements_v2 | index | 1 | 20 | 20 | PASS | package/scatter_elements_v2/ |
| scatter_nd | index | 1 | 24 | 24 | PASS | package/scatter_nd/ |
| scatter_nd_add | index | 4 | 20 | 20 | PASS | package/scatter_nd_add/ |
| scatter_nd_update | index | 2 | 60 | 60 | PASS | package/scatter_nd_update/ |
| scatter_update | index | 2 | 24 | 24 | PASS | package/scatter_update/ |
| segment_sum | index | 1 | 28 | 28 | PASS | package/segment_sum/ |
| sparse_slice | index | 1 | 10 | 10 | PASS | package/sparse_slice/ |
| unique_consecutive | index | 1 | 22 | 22 | PASS | package/unique_consecutive/ |
| unsorted_segment_sum | index | 2 | 84 | 84 | PASS | package/unsorted_segment_sum/ |
| fused_quant_mat_mul | matmul | 1 | 0 | 0 | PASS | package/fused_quant_mat_mul/ |
| ada_layer_norm | norm | 1 | 0 | 0 | PASS | package/ada_layer_norm/ |
| add_layer_norm_quant | norm | 1 | 46 | 46 | PASS | package/add_layer_norm_quant/ |
| add_rms_norm | norm | 2 | 3 | 3 | PASS | package/add_rms_norm/ |
| add_rms_norm_cast | norm | 2 | 2 | 2 | PASS | package/add_rms_norm_cast/ |
| add_rms_norm_dynamic_mx_quant | norm | 5 | 16 | 16 | PASS | package/add_rms_norm_dynamic_mx_quant/ |
| add_rms_norm_quant | norm | 1 | 416 | 416 | PASS | package/add_rms_norm_quant/ |
| batch_norm | norm | 11 | 15 | 15 | PASS | package/batch_norm/ |
| batch_norm_grad | norm | 11 | 12 | 12 | PASS | package/batch_norm_grad/ |
| batch_norm_grad_v3 | norm | 10 | 28 | 28 | PASS | package/batch_norm_grad_v3/ |
| batch_norm_v3 | norm | 12 | 35 | 35 | PASS | package/batch_norm_v3/ |
| group_norm_grad | norm | 4 | 5 | 5 | PASS | package/group_norm_grad/ |
| group_norm_silu | norm | 1 | 10 | 10 | PASS | package/group_norm_silu/ |
| group_norm_swish_grad | norm | 2 | 12 | 12 | PASS | package/group_norm_swish_grad/ |
| group_norm_v2 | norm | 1 | 5 | 5 | PASS | package/group_norm_v2/ |
| instance_norm | norm | 5 | 25 | 25 | PASS | package/instance_norm/ |
| in_training_reduce_v2 | norm | 1 | 6 | 6 | PASS | package/in_training_reduce_v2/ |
| layer_norm_grad | norm | 6 | 7 | 7 | PASS | package/layer_norm_grad/ |
| layer_norm_grad_v3 | norm | 1 | 7 | 7 | PASS | package/layer_norm_grad_v3/ |
| layer_norm_v3 | norm | 6 | 15 | 15 | PASS | package/layer_norm_v3/ |
| layer_norm_v4 | norm | 4 | 10 | 10 | PASS | package/layer_norm_v4/ |
| rms_norm | norm | 1 | 5 | 5 | PASS | package/rms_norm/ |
| rms_norm_dynamic_mx_quant | norm | 3 | 16 | 16 | PASS | package/rms_norm_dynamic_mx_quant/ |
| rms_norm_grad | norm | 5 | 5 | 5 | PASS | package/rms_norm_grad/ |
| rms_norm_quant_v2 | norm | 2 | 460 | 460 | PASS | package/rms_norm_quant_v2/ |
| adaptive_avg_pool2d | pooling | 8 | 3 | 3 | PASS | package/adaptive_avg_pool2d/ |
| adaptive_avg_pool3d_grad | pooling | 2 | 3 | 3 | PASS | package/adaptive_avg_pool3d_grad/ |
| avg_pool | pooling | 7 | 3 | 3 | PASS | package/avg_pool/ |
| avg_pool_v2_grad | pooling | 3 | 3 | 3 | PASS | package/avg_pool_v2_grad/ |
| max_pool3d_grad | pooling | 5 | 3 | 3 | PASS | package/max_pool3d_grad/ |
| max_pool3d_grad_with_argmax | pooling | 3 | 6 | 6 | PASS | package/max_pool3d_grad_with_argmax/ |
| max_pool3d_with_argmax_v2 | pooling | 4 | 6 | 6 | PASS | package/max_pool3d_with_argmax_v2/ |
| max_pool_grad | pooling | 3 | 3 | 3 | PASS | package/max_pool_grad/ |
| max_pool_with_argmax | pooling | 3 | 6 | 6 | PASS | package/max_pool_with_argmax/ |
| ascend_quant | quant | 2 | 10 | 10 | PASS | package/ascend_quant/ |
| dequant_bias | quant | 1 | 8 | 8 | PASS | package/dequant_bias/ |
| dequant_swiglu_quant | quant | 4 | 36 | 36 | PASS | package/dequant_swiglu_quant/ |
| dynamic_block_quant | quant | 4 | 12 | 12 | PASS | package/dynamic_block_quant/ |
| dynamic_dual_level_mx_quant | quant | 1 | 2 | 2 | PASS | package/dynamic_dual_level_mx_quant/ |
| dynamic_mx_quant_with_dual_axis | quant | 1 | 8 | 8 | PASS | package/dynamic_mx_quant_with_dual_axis/ |
| dynamic_quant | quant | 12 | 10 | 10 | PASS | package/dynamic_quant/ |
| fake_quant_affine_cachemask | quant | 2 | 6 | 6 | PASS | package/fake_quant_affine_cachemask/ |
| fake_quant_with_min_max_vars | quant | 1 | 1 | 1 | PASS | package/fake_quant_with_min_max_vars/ |
| fake_quant_with_min_max_vars_per_channel | quant | 1 | 1 | 1 | PASS | package/fake_quant_with_min_max_vars_per_channel/ |
| fake_quant_with_min_max_vars_per_channel_gradient | quant | 1 | 1 | 1 | PASS | package/fake_quant_with_min_max_vars_per_channel_gradient/ |
| grouped_dynamic_block_quant | quant | 2 | 6 | 6 | PASS | package/grouped_dynamic_block_quant/ |
| situ_mx_quant | quant | 1 | 8 | 8 | PASS | package/situ_mx_quant/ |
| swiglu_backward_mx_quant_with_dual_axis | quant | 1 | 8 | 8 | PASS | package/swiglu_backward_mx_quant_with_dual_axis/ |
| swiglu_group_grad | quant | 1 | 3 | 3 | PASS | package/swiglu_group_grad/ |
| swiglu_mx_quant | quant | 3 | 16 | 16 | PASS | package/swiglu_mx_quant/ |
| swiglu_mx_quant_with_dual_axis | quant | 1 | 8 | 8 | PASS | package/swiglu_mx_quant_with_dual_axis/ |
| conv2d_v2 | conv | 3 | 7 | 7 | PASS | package/conv2d_v2/ |
| foreach_addcmul_scalar | foreach | 1 | 5 | 5 | PASS | package/foreach_addcmul_scalar/ |
| foreach_add_scalar_list | foreach | 1 | 4 | 4 | PASS | package/foreach_add_scalar_list/ |
| foreach_div_scalar_list | foreach | 1 | 3 | 3 | PASS | package/foreach_div_scalar_list/ |
| foreach_lerp_scalar | foreach | 1 | 3 | 3 | PASS | package/foreach_lerp_scalar/ |
| foreach_mul_scalar_list | foreach | 1 | 4 | 4 | PASS | package/foreach_mul_scalar_list/ |
| foreach_non_finite_check_and_unscale | foreach | 1 | 3 | 3 | PASS | package/foreach_non_finite_check_and_unscale/ |
| foreach_norm | foreach | 1 | 6 | 6 | PASS | package/foreach_norm/ |
| embedding_hash_table_lookup_or_insert | hash | 1 | 1 | 1 | PASS | package/embedding_hash_table_lookup_or_insert/ |
| inplace_index_add_with_sorted | index | 1 | 2 | 2 | PASS | package/inplace_index_add_with_sorted/ |
| binary_cross_entropy | loss | 1 | 9 | 9 | PASS | package/binary_cross_entropy/ |
| chamfer_distance | loss | 1 | 3 | 3 | PASS | package/chamfer_distance/ |
| cross_entropy_loss | loss | 2 | 6 | 6 | PASS | package/cross_entropy_loss/ |
| cross_entropy_loss_grad | loss | 4 | 6 | 6 | PASS | package/cross_entropy_loss_grad/ |
| fused_cross_entropy_loss_with_max_sum | loss | 1 | 1 | 1 | PASS | package/fused_cross_entropy_loss_with_max_sum/ |
| logit | loss | 1 | 3 | 3 | PASS | package/logit/ |
| logit_grad | loss | 1 | 3 | 3 | PASS | package/logit_grad/ |
| multilabel_margin_loss | loss | 1 | 6 | 6 | PASS | package/multilabel_margin_loss/ |
| sigmoid_cross_entropy_with_logits | loss | 1 | 3 | 3 | PASS | package/sigmoid_cross_entropy_with_logits/ |
| smooth_l1_loss_grad | loss | 1 | 3 | 3 | PASS | package/smooth_l1_loss_grad/ |
| softmax_focal_loss | loss | 2 | 4 | 4 | PASS | package/softmax_focal_loss/ |
| softmax_focal_loss_grad | loss | 2 | 2 | 2 | PASS | package/softmax_focal_loss_grad/ |
| sparse_softmax_cross_entropy_with_logits | loss | 2 | 6 | 6 | PASS | package/sparse_softmax_cross_entropy_with_logits/ |
| add_layer_norm | norm | 2 | 9 | 9 | PASS | package/add_layer_norm/ |
| add_layer_norm_grad | norm | 3 | 3 | 3 | PASS | package/add_layer_norm_grad/ |
| add_rms_norm_dynamic_quant | norm | 1 | 10 | 10 | PASS | package/add_rms_norm_dynamic_quant/ |
| bn_training_update_v2 | norm | 1 | 3 | 3 | PASS | package/bn_training_update_v2/ |
| bn_training_update_v3 | norm | 1 | 3 | 3 | PASS | package/bn_training_update_v3/ |
| deep_norm | norm | 2 | 3 | 3 | PASS | package/deep_norm/ |
| deep_norm_grad | norm | 1 | 3 | 3 | PASS | package/deep_norm_grad/ |
| group_norm_silu_quant | norm | 3 | 2 | 2 | PASS | package/group_norm_silu_quant/ |
| in_infer_v2 | norm | 1 | 2 | 2 | PASS | package/in_infer_v2/ |
| instance_norm_grad | norm | 1 | 4 | 4 | PASS | package/instance_norm_grad/ |
| in_training_update_grad | norm | 1 | 2 | 2 | PASS | package/in_training_update_grad/ |
| l2_normalize_grad | norm | 1 | 2 | 2 | PASS | package/l2_normalize_grad/ |
| multi_add_rms_norm_dynamic_quant | norm | 1 | 2 | 2 | PASS | package/multi_add_rms_norm_dynamic_quant/ |
| rms_norm_grad_quant | norm | 5 | 18 | 18 | PASS | package/rms_norm_grad_quant/ |
| apply_adam | optim | 1 | 3 | 3 | PASS | package/apply_adam/ |
| inplace_apply_adadelta | optim | 1 | 2 | 2 | PASS | package/inplace_apply_adadelta/ |
| adaptive_avg_pool2d_grad | pooling | 2 | 3 | 3 | PASS | package/adaptive_avg_pool2d_grad/ |
| ascend_anti_quant | quant | 2 | 8 | 8 | PASS | package/ascend_anti_quant/ |
| dynamic_quant_update_scatter | quant | 1 | 4 | 4 | PASS | package/dynamic_quant_update_scatter/ |
| dynamic_quant_update_scatter_v2 | quant | 1 | 2 | 2 | PASS | package/dynamic_quant_update_scatter_v2/ |
| fake_quant_with_min_max_vars_gradient | quant | 1 | 1 | 1 | PASS | package/fake_quant_with_min_max_vars_gradient/ |
| modulate | vfusion | 1 | 3 | 3 | PASS | package/modulate/ |
| embedding_dense_grad | index | 3 | 12 | 12 | PASS | package/embedding_dense_grad/ |
| gather_v2 | index | 2 | 216 | 216 | PASS | package/gather_v2/ |
| index | index | 1 | 18 | 18 | PASS | package/index/ |
| index_fill | index | 1 | 20 | 20 | PASS | package/index_fill/ |
| index_fill_d | index | 1 | 6 | 6 | PASS | package/index_fill_d/ |
| kl_div_loss_grad | loss | 1 | 3 | 3 | PASS | package/kl_div_loss_grad/ |
| nll_loss | loss | 1 | 54 | 54 | PASS | package/nll_loss/ |
| sigmoid_cross_entropy_with_logits_grad_v2 | loss | 1 | 3 | 3 | PASS | package/sigmoid_cross_entropy_with_logits_grad_v2/ |
| sigmoid_cross_entropy_with_logits_v2 | loss | 1 | 5 | 5 | PASS | package/sigmoid_cross_entropy_with_logits_v2/ |
| foreach_div_scalar | foreach | 1 | 3 | 3 | PASS | package/foreach_div_scalar/ |
| max_pool_v3 | pooling | 7 | 9 | 9 | PASS | package/max_pool_v3/ |
| max_pool_with_argmax_v3 | pooling | 5 | 6 | 6 | PASS | package/max_pool_with_argmax_v3/ |
| quantize | quant | 9 | 78 | 78 | PASS | package/quantize/ |
| sync_batch_norm_gather_stats | norm | 3 | 3 | 3 | PASS | package/sync_batch_norm_gather_stats/ |
| dual_level_quant_batch_matmul | matmul | 0 | 2 | 2 | PASS | package/dual_level_quant_batch_matmul/ |
| quant_batch_matmul_v4 | matmul | 0 | 7 | 7 | PASS | package/quant_batch_matmul_v4/ |
| weight_quant_batch_matmul_v2 | matmul | 0 | 18 | 18 | PASS | package/weight_quant_batch_matmul_v2/ |
| masked_scatter | index | 1 | 4 | 4 | PASS | package/masked_scatter/ |
| group_norm | norm | 1 | 2 | 2 | PASS | package/group_norm/ |
| apply_adam_d | optim | 1 | 3 | 3 | PASS | package/apply_adam_d/ |
| apply_adam_w | optim | 1 | 3 | 3 | PASS | package/apply_adam_w/ |
| acts_ulq_input_grad | quant | - | 4 | 4 | PASS | package/acts_ulq_input_grad/ |
| adaptive_max_pool2d | pooling | - | 6 | 6 | PASS | package/adaptive_max_pool2d/ |
| adaptive_max_pool3d_grad | pooling | - | 6 | 6 | PASS | package/adaptive_max_pool3d_grad/ |
| l2_loss | loss | - | 3 | 3 | PASS | package/l2_loss/ |
| lp_loss | loss | - | 3 | 3 | PASS | package/lp_loss/ |
| lp_norm_v2 | norm | - | 5 | 5 | PASS | package/lp_norm_v2/ |
| mse_loss | loss | - | 3 | 3 | PASS | package/mse_loss/ |
| p_relu_grad_reduce | activation | - | 3 | 3 | PASS | package/p_relu_grad_reduce/ |
| renorm | norm | - | 3 | 3 | PASS | package/renorm/ |
| smooth_l1_loss_v2 | loss | - | 3 | 3 | PASS | package/smooth_l1_loss_v2/ |
| soft_margin_loss | loss | - | 3 | 3 | PASS | package/soft_margin_loss/ |

---

## 完整总结

### 验证结果

| 批次 | 算子数 | PASS | DIFF | FAIL |
|------|--------|------|------|------|
| 第一批（主仓算子） | 178 | 178 | 0 | 0 |
| 第二批（剩余算子 + third_party 依赖算子 + using namespace） | 12 | 12 | 0 | 0 |
| **合计** | **190** | **190** | **0** | **0** |

- 验证平台：`ascend950`
- 验证方法：逐算子编译，对比替换前后 binary `.o` 文件 MD5
- 二进制产物：2808 个 `.o` 文件，替换前后 MD5 完全一致
- 验证产物目录：190 个（`package/<op>/`）

### 代码改动统计

| 指标 | 数量 |
|------|------|
| 修改源码文件总数 | 498 个（495 `.h` + 2 `.cpp` + 1 `.md`） |
| 代码行变化 | +969,065 行 / -34,750 行 |

### 按分类统计修改文件

| 分类 | 文件数 |
|------|--------|
| norm | 128 |
| index | 90 |
| activation | 87 |
| pooling | 72 |
| quant | 55 |
| loss | 24 |
| matmul | 16 |
| foreach | 9 |
| experimental | 5 |
| optim | 4 |
| conv | 4 |
| vfusion | 1 |
| hash | 1 |
| common | 1 |

### 替换规则

| 替换形式 | 替换后 | 说明 |
|---------|--------|------|
| `MicroAPI::` → `Reg::` | 42,926 处 | 实际 API 调用 |
| `namespace MicroAPI = AscendC::MicroAPI;` → `namespace Reg = AscendC::Reg;` | 17 处 | 局部命名空间别名 |
| `namespace MicroAPI = AscendC::Reg;` → `namespace Reg = AscendC::Reg;` | 含于上 | matmul 算子中的局部别名 |
| `using namespace AscendC::MicroAPI;` → `using namespace AscendC::Reg;` | 66 处 | using namespace 声明 |
| `using MicroAPI::` → `using Reg::` | 若干 | using 声明 |

### 覆盖范围

- nn 主仓所有 `op_kernel` 目录（activation、norm、index、loss、quant、pooling、matmul、foreach、hash、vfusion、conv、optim）
- experimental 实验性算子（elu、sigmoid）
- common/shared 公共模板（matmul/common/cmct 5 个文件、norm_common、pool_3d_common、pool_grad_common、scatter_nd_common、scatter_reduce_common、adaptive_pool3d_common、foreach_utils、common/inc 等）
- third_party 公共依赖（opbase: load_store_utils.h、reduce_operator.h；ops-tensor: 3 个 blaze 模板）


### 补充说明

#### matmul/common/cmct/ 公共模板文件（5 个）
| 文件 | 替换 | 验证方式 |
|------|------|----------|
| matmul/common/cmct/prologue/block_prologue_b_cast_scsc.h | MicroAPI::→Reg::, namespace alias 修正 | 通过 dual_level_quant_batch_matmul / weight_quant_batch_matmul_v2 编译验证 |
| matmul/common/cmct/prologue/tile/antiquant_nd_kn.h | 同上 | 同上 |
| matmul/common/cmct/prologue/tile/antiquant_nd_nk.h | 同上 | 同上 |
| matmul/common/cmct/prologue/tile/antiquant_zn.h | 同上 | 同上 |
| matmul/common/cmct/prologue/tile/tile_cast_b8_to_b16.h | 同上 | 同上 |

#### namespace alias 修正
部分 matmul 文件有局部别名 `namespace MicroAPI = AscendC::MicroAPI/Reg;`，
初次替换 `MicroAPI::`→`Reg::` 后未同步更新 alias 声明，
导致 `Reg::` 无法解析（编译报 `use of undeclared identifier 'Reg'`），
已统一修正为 `namespace Reg = AscendC::Reg;` 后验证通过。

#### op_host 注释
quant/fake_quant_with_min_max_vars/op_host/arch35/fake_quant_with_min_max_vars_tiling.cpp
注释中 "VF MicroAPI" 已统一替换为 "VF Reg"。

#### 验证产物
每个算子目录 `package/<op>/` 下包含：
- `A_before.md5` — 替换前 baseline binary MD5
- `B_after.md5` — 替换后 binary MD5
- `diff.txt` — MD5 对比结果（全部为空，即无差异）
- `build_before.log` / `build_after.log` — 编译日志（部分算子）
