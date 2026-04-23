# ops-nn 仓库 OP_LOGE 统计报告

生成时间: 2025-01-24
统计范围: D:/cann/ops-nn

---

## 一、总体统计

| 大类目录 | OP_LOGE 总数 | 算子数量 |
|----------|--------------|----------|
| **conv** | **1102** | 14 |
| **matmul** | **1053** | 27 |
| **activation** | **663** | 62 |
| **index** | **1249** | 60 |
| **loss** | **576** | 30 |
| **norm** | **1303** | 56 |
| **pooling** | **839** | 23 |
| **quant** | **847** | 26 |
| **rnn** | **221** | 6 |
| **foreach** | **253** | 17 |
| **optim** | **214** | 14 |
| **hash** | **62** | 5 |
| **experimental** | **511** | 9 (子目录汇总) |
| **common** | **174** | - |
| **总计** | **~7046** | ~310 |

---

## 二、各目录详细统计

### 1. conv 目录 (1102个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| convolution_backward | 195 |
| conv3d_backprop_input_v2 | 194 |
| convolution_forward | 190 |
| conv3d_v2 | 172 |
| conv2d_v2 | 127 |
| common | 123 |
| conv3d_backprop_filter_v2 | 98 |
| deformable_offsets | 43 |
| deformable_offsets_grad | 38 |
| deformable_conv2d | 36 |
| extend_conv_transpose | 29 |
| conv3d_transpose_v2 | 27 |
| extend_conv2d | 21 |
| quant_conv3d | 9 |

---

### 2. matmul 目录 (1053个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| quant_batch_matmul_v3 | 250 |
| weight_quant_batch_matmul_v2 | 132 |
| quant_batch_matmul_v4 | 92 |
| mat_mul_v3 | **70 (已整改)** |
| quant_matmul_reduce_sum | 58 |
| dual_level_quant_batch_matmul | 55 |
| batch_mat_mul_v3 | 55 |
| sparse4to2quant_matmul | 51 |
| common | 48 |
| transpose_batch_mat_mul | 48 |
| transpose_quant_batch_mat_mul | 45 |
| rotate_quant | 39 |
| fused_mat_mul | 36 |
| sparse_tensor_dense_mat_mul | 35 |
| quant_batch_matmul_inplace_add | 35 |
| fused_linear_cross_entropy_loss_grad | 23 |
| fused_quant_mat_mul | 22 |
| convert_weight_to_int4_pack | 16 |
| weight_quant_batch_matmul | 15 |
| fused_linear_online_max_sum | 15 |
| quant_matmul | 14 |
| gemm_v3 | 9 |
| batch_matmul_quant | 8 |
| quant_matmul_dequant | 7 |
| addmv | 6 |
| gemm | 3 |

---

### 3. index 目录 (1249个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| gather_v2 | 109 |
| gather_elements | 51 |
| scatter_elements | 50 |
| quant_update_scatter | 50 |
| scatter_add | 40 |
| scatter_nd_update | 37 |
| unsorted_segment_sum | 36 |
| scatter | 36 |
| repeat_interleave_grad | 32 |
| scatter_list | 31 |
| top_k_top_p_sample_v2 | 30 |
| reverse_sequence | 30 |
| repeat_interleave | 30 |
| embedding_bag | 30 |
| index | 29 |
| scatter_nd_add | 28 |
| reverse_v2 | 28 |
| inplace_index_add | 27 |
| sparse_slice | 25 |
| inplace_scatter_add | 25 |
| embedding | 25 |
| embedding_dense_grad_v2 | 24 |
| scatter_update | 23 |
| scatter_elements_v2 | 23 |
| map_index | 23 |
| top_k_top_p_sample | 21 |
| sorted_sparse_segment_mean_grad | 21 |
| sparse_to_dense | 19 |
| scatter_nd | 19 |
| unique_consecutive | 18 |
| apply_top_k_top_p_with_sorted | 18 |
| gather_nd | 17 |
| gather_elements_v2 | 16 |
| masked_scatter_with_position | 15 |
| concat_offset | 15 |
| inplace_index_fill | 14 |
| index_fill_d | 13 |
| broadcast_gradient_args | 13 |
| scatter_add_with_sorted | 12 |
| linear_index_v2 | 12 |
| embedding_dense_grad | 12 |
| unsorted_segment_common | 11 |
| index_put_with_sort_v2 | 11 |
| index_put_v2 | 11 |
| non_zero | 10 |
| masked_scatter | 10 |
| inplace_index_add_with_sorted | 10 |
| tf_scatter_add | 9 |
| linear_index | 9 |
| segment_sum | 8 |
| index_fill | 7 |
| expand_into_jagged_permute | 6 |
| unsorted_segment_min | 4 |
| matrix_inverse | 3 |
| where | 2 |
| sparse_segment_mean | 2 |
| unique_with_counts_ext2 | 1 |
| median_dim | 1 |
| index_put_with_sort | 1 |
| index_put | 1 |

---

### 4. activation 目录 (663个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| gelu_quant | 64 |
| ge_glu_grad_v2 | 31 |
| ge_glu_v2 | 24 |
| softmax_v2 | 22 |
| softmax_cross_entropy_with_logits | 21 |
| gelu_grad_v2 | 20 |
| elu_grad_v2 | 20 |
| relu_v2 | 18 |
| glu | 18 |
| log_sigmoid | 17 |
| swish_grad | 16 |
| softmax_grad | 16 |
| clipped_swiglu | 16 |
| gelu_v2 | 15 |
| elu | 15 |
| hardtanh_grad | 14 |
| fast_gelu_grad | 14 |
| fast_gelu | 14 |
| gelu_grad | 13 |
| swish | 12 |
| relu_grad_v2 | 12 |
| relu | 12 |
| mish_grad | 12 |
| leaky_relu_grad | 12 |
| leaky_relu | 11 |
| erfinv | 11 |
| elu_grad | 11 |
| sigmoid_grad | 10 |
| sigmoid | 10 |
| p_relu | 10 |
| mish | 10 |
| hard_swish | 10 |
| gelu | 10 |
| swi_glu | 9 |
| softplus_v2 | 8 |
| hard_swish_grad | 8 |
| softplus | 7 |
| log_softmax_v2 | 7 |
| gelu_mul | 7 |
| fatrelu_mul | 7 |
| swi_glu_grad | 6 |
| log_softmax_grad | 6 |
| silu_grad | 5 |
| p_relu_grad_reduce | 5 |
| logsigmoid_grad | 5 |
| shrink | 4 |
| hard_swish_grad_v2 | 4 |
| hard_sigmoid | 4 |
| celu_v2 | 4 |
| softshrink | 3 |
| relu_grad | 3 |
| p_relu_grad_update | 3 |
| hard_shrink_grad | 3 |
| threshold | 2 |
| softshrink_grad | 2 |
| selu | 2 |
| heaviside | 2 |
| confusion_softmax_grad | 2 |
| threshold_grad_v2_d | 1 |
| softplus_v2_grad | 1 |
| hard_sigmoid_grad | 1 |
| hard_shrink | 1 |

---

### 5. norm 目录 (1303个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| group_norm_grad | 110 |
| batch_norm_v3 | 109 |
| add_layer_norm | 82 |
| batch_norm_grad | 70 |
| add_layer_norm_quant | 68 |
| add_rms_norm_dynamic_quant | 67 |
| rms_norm_grad | 58 |
| group_norm_silu | 57 |
| quantized_batch_norm | 56 |
| add_rms_norm_dynamic_mx_quant | 55 |
| sync_batch_norm_gather_stats | 54 |
| multi_add_rms_norm_dynamic_quant | 52 |
| instance_norm | 49 |
| rms_norm_quant_v2 | 39 |
| rms_norm_dynamic_mx_quant | 39 |
| batch_norm | 39 |
| add_rms_norm_quant | 33 |
| lp_norm_v2 | 32 |
| batch_norm_grad_v3 | 31 |
| ada_layer_norm_grad | 31 |
| layer_norm_v4 | 29 |
| layer_norm_grad_v3 | 29 |
| group_norm_silu_quant | 29 |
| add_rms_norm_cast | 29 |
| rms_norm_quant | 27 |
| group_norm_v2 | 26 |
| add_rms_norm | 25 |
| renorm | 23 |
| layer_norm_v3 | 22 |
| add_layer_norm_grad | 22 |
| add_rms_norm_dynamic_quant_v2 | 20 |
| sync_batch_norm_backward_reduce | 19 |
| rms_norm | 18 |
| sync_batch_norm_backward_elemt | 17 |
| masked_softmax_with_rel_pos_bias | 17 |
| layer_norm_grad | 17 |
| deep_norm_grad | 17 |
| layer_norm_quant | 16 |
| deep_norm | 14 |
| group_norm_swish | 11 |
| group_norm | 11 |
| sync_bn_training_update | 9 |
| softmax_grad_ext | 7 |
| bn_training_reduce | 7 |
| instance_norm_v3 | 6 |
| batch_norm_elemt | 6 |
| sync_batch_norm_gather_stats_with_counts | 5 |
| ada_layer_norm_quant | 5 |
| add_rms_norm_quant_v2 | 4 |
| ada_layer_norm | 4 |
| group_norm_swish_grad | 3 |
| ada_layer_norm_v2 | 3 |
| quantize_add_layer_norm | 2 |
| gemma_rms_norm | 2 |
| layer_norm | 1 |
| dua_quantize_add_layer_norm | 1 |

---

### 6. pooling 目录 (839个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| max_pool3d_grad_with_argmax | 131 |
| max_pool3d_with_argmax_v2 | 90 |
| avg_pool3_d | 78 |
| max_pool_v3 | 73 |
| avg_pool_v2 | 62 |
| avg_pool3_d_grad | 54 |
| avg_pool | 52 |
| adaptive_avg_pool3d_grad | 48 |
| max_pool3d_grad | 42 |
| adaptive_max_pool3d_grad | 38 |
| adaptive_avg_pool2d | 36 |
| adaptive_max_pool3d | 34 |
| adaptive_pool3d_common | 26 |
| max_pool_with_argmax_v3 | 25 |
| adaptive_max_pool2d | 23 |
| adaptive_avg_pool3d | 21 |
| max_pool_with_argmax | 15 |
| avg_pool_v2_grad | 15 |
| avg_pool_grad | 14 |
| max_pool3_d | 12 |
| max_pool_grad_with_argmax | 10 |
| pool_3d_common | 9 |
| max_pool_grad_with_argmax_v3 | 9 |
| max_pool_v2 | 6 |

---

### 7. quant 目录 (847个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| dequant_swiglu_quant | 147 |
| ascend_quant_v2 | 92 |
| dynamic_quant | 88 |
| grouped_dynamic_mx_quant | 64 |
| ascend_anti_quant_v2 | 49 |
| dynamic_block_quant | 44 |
| dynamic_mx_quant | 43 |
| swiglu_mx_quant | 42 |
| group_quant | 42 |
| swiglu_mx_quant_with_dual_axis | 40 |
| quantize | 34 |
| dynamic_quant_update_scatter | 34 |
| flat_quant | 30 |
| dynamic_block_mx_quant | 30 |
| dynamic_mx_quant_with_dual_axis | 27 |
| dynamic_dual_level_mx_quant | 26 |
| grouped_dynamic_block_quant | 25 |
| ifmr | 21 |
| dynamic_quant_update_scatter_v2 | 19 |
| ascend_quant | 17 |
| dequant_bias | 15 |
| fake_quant_affine_cachemask | 14 |
| trans_quant_param_v2 | 9 |
| trans_quant_param | 9 |
| swi_glu_quant | 2 |
| dynamic_quant_v2 | 2 |

---

### 8. loss 目录 (576个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| cross_entropy_loss | 38 |
| cross_entropy_loss_grad | 36 |
| smooth_l1_loss_v2 | 34 |
| nll_loss | 33 |
| ctc_loss_v2_grad | 33 |
| lp_loss | 32 |
| kl_div_loss_grad | 32 |
| binary_cross_entropy_grad | 31 |
| smooth_l1_loss_grad_v2 | 30 |
| nll_loss_grad | 28 |
| binary_cross_entropy | 28 |
| ctc_loss_v3 | 26 |
| ctc_loss_v2 | 25 |
| mse_loss | 23 |
| mse_loss_grad | 22 |
| sparse_softmax_cross_entropy_with_logits | 19 |
| l1_loss_grad | 19 |
| ctc_loss_v3_grad | 19 |
| sigmoid_cross_entropy_with_logits | 13 |
| sigmoid_cross_entropy_with_logits_grad_v2 | 8 |
| multilabel_margin_loss | 8 |
| mse_loss_v2 | 6 |
| mse_loss_grad_v2 | 6 |
| cross_v2 | 6 |
| l2_loss | 4 |
| fused_cross_entropy_loss_with_max_sum | 4 |
| soft_margin_loss_grad | 3 |
| soft_margin_loss | 3 |
| chamfer_distance_grad | 3 |
| sigmoid_cross_entropy_with_logits_v2 | 2 |

---

### 9. rnn 目录 (221个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| dynamic_rnn | 74 |
| dynamic_rnnv2 | 55 |
| bidirection_lstm | 34 |
| single_layer_lstm_grad | 31 |
| thnn_fused_lstm_cell_grad | 21 |
| thnn_fused_lstm_cell | 6 |

---

### 10. foreach 目录 (253个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| foreach_utils | 166 |
| foreach_non_finite_check_and_unscale | 20 |
| foreach_minimum_scalar | 9 |
| foreach_maximum_scalar | 9 |
| foreach_addcdiv_scalar | 6 |
| foreach_sub_scalar | 5 |
| foreach_sub_list | 5 |
| foreach_add_list | 5 |
| foreach_round_off_number | 4 |
| foreach_pow_scalar | 4 |
| foreach_mul_scalar | 4 |
| foreach_div_scalar | 4 |
| foreach_addcmul_scalar | 4 |
| foreach_add_scalar | 4 |
| foreach_pow_scalar_and_tensor | 2 |
| foreach_norm | 2 |

---

### 11. optim 目录 (214个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| advance_step | 40 |
| apply_adam_w_v2 | 34 |
| apply_adam_d | 19 |
| apply_adagrad_d | 19 |
| apply_adam | 18 |
| adam_apply_one_with_decay_assign | 18 |
| apply_momentum | 14 |
| apply_adam_w | 13 |
| apply_gradient_descent | 11 |
| apply_adam_w_quant | 11 |
| apply_ftrl | 10 |
| adam_apply_one_with_decay | 10 |
| adam_apply_one | 10 |
| apply_fused_ema_adam | 9 |

---

### 12. hash 目录 (62个)

| 算子 | OP_LOGE 数量 |
|------|--------------|
| embedding_hash_table_import | 24 |
| embedding_hash_table_apply_adam_w | 16 |
| embedding_hash_table_export | 9 |
| init_embedding_hash_table | 7 |
| embedding_hash_table_lookup_or_insert | 6 |

---

### 13. experimental 目录 (511个)

| 子目录 | OP_LOGE 数量 |
|--------|--------------|
| activation | 377 |
| norm | 40 |
| loss | 29 |
| matmul | 20 |
| optim | 17 |
| index | 14 |
| pooling | 9 |
| foreach | 5 |

---

## 三、TOP 20 高频算子

| 排名 | 算子 | 目录 | OP_LOGE 数量 |
|------|------|------|--------------|
| 1 | quant_batch_matmul_v3 | matmul | 250 |
| 2 | convolution_backward | conv | 195 |
| 3 | conv3d_backprop_input_v2 | conv | 194 |
| 4 | convolution_forward | conv | 190 |
| 5 | dequant_swiglu_quant | quant | 147 |
| 6 | conv3d_v2 | conv | 172 |
| 7 | foreach_utils | foreach | 166 |
| 8 | group_norm_grad | norm | 110 |
| 9 | batch_norm_v3 | norm | 109 |
| 10 | gather_v2 | index | 109 |
| 11 | ascend_quant_v2 | quant | 92 |
| 12 | max_pool3d_with_argmax_v2 | pooling | 90 |
| 13 | dynamic_quant | quant | 88 |
| 14 | weight_quant_batch_matmul_v2 | matmul | 132 |
| 15 | add_layer_norm | norm | 82 |
| 16 | avg_pool3_d | pooling | 78 |
| 17 | max_pool_v3 | pooling | 73 |
| 18 | dynamic_rnn | rnn | 74 |
| 19 | max_pool3d_grad_with_argmax | pooling | 131 |
| 20 | conv2d_v2 | conv | 127 |

---

## 四、整改优先级建议

### 高优先级 (OP_LOGE > 100)

| 算子 | 数量 | 建议优先级 |
|------|------|------------|
| quant_batch_matmul_v3 | 250 | **最高** |
| convolution_backward | 195 | 高 |
| conv3d_backprop_input_v2 | 194 | 高 |
| convolution_forward | 190 | 高 |
| dequant_swiglu_quant | 147 | 高 |
| foreach_utils | 166 | 高 |
| weight_quant_batch_matmul_v2 | 132 | 高 |
| max_pool3d_grad_with_argmax | 131 | 高 |

### 中优先级 (OP_LOGE 50-100)

约 30 个算子，包括：
- conv2d_v2, conv3d_v2, conv3d_backprop_filter_v2
- batch_norm_v3, group_norm_grad
- quant_batch_matmul_v4, mat_mul_v3
- dynamic_quant, ascend_quant_v2
- gather_v2, gather_elements, scatter_elements

### 低优先级 (OP_LOGE < 50)

约 260 个算子

---

## 五、整改工作量预估

| 优先级 | 算子数量 | OP_LOGE 总数 | 预估整改率 | 预估工作量 |
|--------|----------|--------------|------------|------------|
| 高 | 8 | ~1400 | 70% | ~980 个 |
| 中 | 30 | ~1500 | 75% | ~1125 个 |
| 低 | 260 | ~4100 | 80% | ~3280 个 |
| **总计** | ~300 | ~7000 | **~75%** | **~5400 个** |

---

## 六、mat_mul_v3 已整改情况

| 指标 | 数量 |
|------|------|
| 原始 OP_LOGE | 72 |
| 已整改 | 54 |
| 整改率 | 75% |
| 状态 | **已完成** |

详见：`mat_mul_v3/unmatched_oploge_report.md`