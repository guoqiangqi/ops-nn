# tf_plugin 与 nn 仓（ops-nn）算子对照文档

## 1. 概述

- **扫描目录**：`canndev/ops/built-in/framework/tf_plugin`（TensorFlow 插件算子）
- **对照目录**：`ops-nn`（nn 仓算子）
- **匹配方式**：
  - **精确匹配**：tf_plugin 算子名与 ops-nn 算子目录名完全一致
  - **近似匹配**：同一算子因命名差异（如 `prelu`/`p_relu`、`avg_pool3d`/`avg_pool3_d`）或版本后缀差异（如 `conv2d`/`conv2d_v2`）未精确匹配，但实际对应同一算子

## 2. 统计汇总

| 项目 | 数量 |
|------|------|
| tf_plugin 算子总数 | 476 |
| ops-nn 算子总数 | 514 |
| **精确匹配算子数** | **105** |
| **近似匹配算子数** | **19** |
| **合计在 nn 仓中的算子数** | **124** |

## 3. 精确匹配算子（按 nn 仓分类）

共 105 个算子在 nn 仓中存在同名实现，按 nn 仓分类目录分组如下。

### 3.1 activation（激活函数）—— 26 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | elu | elu_plugin.cc |
| 2 | elu_grad | elu_grad_plugin.cc |
| 3 | fast_gelu | fast_gelu_plugin.cc |
| 4 | fast_gelu_grad | fast_gelu_grad_plugin.cc |
| 5 | fast_gelu_v2 | fast_gelu_v2_plugin.cc |
| 6 | gelu | gelu_plugin.cc |
| 7 | gelu_grad | gelu_grad_plugin.cc |
| 8 | leaky_relu | leaky_relu_plugin.cc |
| 9 | leaky_relu_grad | leaky_relu_grad_plugin.cc |
| 10 | log_softmax_grad | log_softmax_grad_plugin.cc |
| 11 | log_softmax_v2 | log_softmax_v2_plugin.cc |
| 12 | relu | relu_plugin.cc |
| 13 | relu_grad | relu_grad_plugin.cc |
| 14 | relu6 | relu6_plugin.cc |
| 15 | relu6_grad | relu6_grad_plugin.cc |
| 16 | selu | selu_plugin.cc |
| 17 | selu_grad | selu_grad_plugin.cc |
| 18 | sigmoid | sigmoid_plugin.cc |
| 19 | sigmoid_grad | sigmoid_grad_plugin.cc |
| 20 | softmax_cross_entropy_with_logits | softmax_cross_entropy_with_logits_plugin.cc |
| 21 | softmax_grad | softmax_grad_plugin.cc |
| 22 | softmax_v2 | softmax_v2_plugin.cc |
| 23 | softplus | softplus_plugin.cc |
| 24 | softplus_grad | softplus_grad_plugin.cc |
| 25 | softsign | softsign_plugin.cc |
| 26 | softsign_grad | softsign_grad_plugin.cc |

### 3.2 index（索引操作）—— 31 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | concat_offset | concat_offset_plugin.cc |
| 2 | data_format_dim_map | data_format_dim_map_plugin.cc |
| 3 | embedding | embedding_plugin.cc |
| 4 | gather_nd | gather_nd_plugin.cc |
| 5 | gather_v2 | gather_v2_plugin.cc |
| 6 | inplace_update | inplace_update_plugin.cc |
| 7 | reverse_sequence | reverse_sequence_plugin.cc |
| 8 | reverse_v2 | reverse_v2_plugin.cc |
| 9 | scatter_add | scatter_add_plugin.cc |
| 10 | scatter_div | scatter_div_plugin.cc |
| 11 | scatter_elements | scatter_elements_plugin.cc |
| 12 | scatter_max | scatter_max_plugin.cc |
| 13 | scatter_min | scatter_min_plugin.cc |
| 14 | scatter_mul | scatter_mul_plugin.cc |
| 15 | scatter_nd | scatter_nd_plugin.cc |
| 16 | scatter_nd_add | scatter_nd_add_plugin.cc |
| 17 | scatter_nd_max | scatter_nd_max_plugin.cc |
| 18 | scatter_nd_min | scatter_nd_min_plugin.cc |
| 19 | scatter_nd_sub | scatter_nd_sub_plugin.cc |
| 20 | scatter_nd_update | scatter_nd_update_plugin.cc |
| 21 | scatter_non_aliasing_add | scatter_non_aliasing_add_plugin.cc |
| 22 | scatter_sub | scatter_sub_plugin.cc |
| 23 | scatter_update | scatter_update_plugin.cc |
| 24 | segment_sum | segment_sum_plugin.cc |
| 25 | sparse_segment_sum_grad | sparse_segment_sum_grad_plugin.cc |
| 26 | tensor_scatter_update | tensor_scatter_update_plugin.cc |
| 27 | unsorted_segment_max | unsorted_segment_max_plugin.cc |
| 28 | unsorted_segment_min | unsorted_segment_min_plugin.cc |
| 29 | unsorted_segment_prod | unsorted_segment_prod_plugin.cc |
| 30 | unsorted_segment_sum | unsorted_segment_sum_plugin.cc |
| 31 | where | where_plugin.cc |

### 3.3 optim（优化器）—— 22 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | adam_apply_one_assign | adam_apply_one_assign_plugin.cc |
| 2 | adam_apply_one_with_decay_assign | adam_apply_one_with_decay_assign_plugin.cc |
| 3 | apply_adadelta | apply_adadelta_plugin.cc |
| 4 | apply_adam | apply_adam_plugin.cc |
| 5 | apply_add_sign | apply_add_sign_plugin.cc |
| 6 | apply_centered_rms_prop | apply_centered_rms_prop_plugin.cc |
| 7 | apply_ftrl | apply_ftrl_plugin.cc |
| 8 | apply_ftrl_v2 | apply_ftrl_v2_plugin.cc |
| 9 | apply_gradient_descent | apply_gradient_descent_plugin.cc |
| 10 | apply_keras_momentum | apply_keras_momentum_plugin.cc |
| 11 | apply_momentum | apply_momentum_plugin.cc |
| 12 | apply_proximal_adagrad | apply_proximal_adagrad_plugin.cc |
| 13 | apply_proximal_gradient_descent | apply_proximal_gradient_descent_plugin.cc |
| 14 | apply_rms_prop | apply_rms_prop_plugin.cc |
| 15 | lamb_apply_optimizer_assign | lamb_apply_optimizer_assign_plugin.cc |
| 16 | lamb_apply_weight_assign | lamb_apply_weight_assign_plugin.cc |
| 17 | sparse_apply_adadelta | sparse_apply_adadelta.cc |
| 18 | sparse_apply_adagrad_v2 | sparse_apply_adagrad_v2_plugin.cc |
| 19 | sparse_apply_ftrl | sparse_apply_ftrl_plugin.cc |
| 20 | sparse_apply_ftrl_v2 | sparse_apply_ftrl_v2_plugin.cc |
| 21 | sparse_apply_proximal_adagrad | sparse_apply_proximal_adagrad_plugin.cc |
| 22 | sparse_apply_rms_prop | sparse_apply_rms_prop.cc |

### 3.4 quant（量化）—— 9 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | ascend_dequant | ascend_dequant_plugin.cc |
| 2 | ascend_quant | ascend_quant_plugin.cc |
| 3 | fake_quant_with_min_max_args | fake_quant_with_min_max_args_plugin.cc |
| 4 | fake_quant_with_min_max_args_gradient | fake_quant_with_min_max_args_gradient_plugin.cc |
| 5 | fake_quant_with_min_max_vars | fake_quant_with_min_max_vars_plugin.cc |
| 6 | fake_quant_with_min_max_vars_gradient | fake_quant_with_min_max_vars_gradient_plugin.cc |
| 7 | fake_quant_with_min_max_vars_per_channel | fake_quant_with_min_max_vars_per_channel_plugin.cc |
| 8 | fake_quant_with_min_max_vars_per_channel_gradient | fake_quant_with_min_max_vars_per_channel_gradient_plugin.cc |
| 9 | ifmr | ifmr_plugin.cc |

### 3.5 norm（归一化）—— 7 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | batch_norm | batch_norm_plugin.cc |
| 2 | batch_norm_grad | batch_norm_grad_plugin.cc |
| 3 | bn_training_reduce | bn_training_reduce_plugin.cc |
| 4 | euclidean_norm | euclidean_norm_plugin.cc |
| 5 | instance_norm | instance_norm_plugin.cc |
| 6 | layer_norm | layer_norm_plugin.cc |
| 7 | layer_norm_grad | layer_norm_grad_plugin.cc |

### 3.6 pooling（池化）—— 6 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | avg_pool | avg_pool_plugin.cc |
| 2 | avg_pool_grad | avg_pool_grad_plugin.cc |
| 3 | max_pool_grad | max_pool_grad_plugin.cc |
| 4 | max_pool_grad_with_argmax | max_pool_grad_with_argmax_plugin.cc |
| 5 | max_pool_with_argmax | max_pool_with_argmax_plugin.cc |
| 6 | max_pool3d_grad | max_pool3d_grad_plugin.cc |

### 3.7 loss（损失函数）—— 2 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | l2_loss | l2_loss_plugin.cc |
| 2 | sparse_softmax_cross_entropy_with_logits | sparse_softmax_cross_entropy_with_logits_plugin.cc |

### 3.8 control（控制流）—— 1 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | assert | assert_plugin.cc |

### 3.9 rnn（循环神经网络）—— 1 个

| 序号 | 算子名 | tf_plugin 文件 |
|------|--------|----------------|
| 1 | dynamic_rnn | dynamic_rnn_plugin.cc |

## 4. 近似匹配算子（命名/版本差异）

以下 19 个 tf_plugin 算子在 nn 仓中存在对应实现，但因命名风格差异或版本后缀不同未精确匹配。每个 tf_plugin 算子注册的 TensorFlow 算子类型已通过源码确认。

| 序号 | tf_plugin 算子 | TF 注册类型 | tf_plugin 文件 | nn 仓算子 | nn 仓分类 | 差异说明 |
|------|----------------|-------------|----------------|-----------|-----------|----------|
| 1 | prelu | PRelu | prelu_plugin.cc | p_relu | activation | 命名差异（下划线） |
| 2 | conv2d | - | conv2d_plugin.cc | conv2d_v2 | conv | 版本后缀 |
| 3 | conv3d | - | conv3d_plugin.cc | conv3d_v2 | conv | 版本后缀 |
| 4 | conv3d_backprop_filter | - | conv3d_backprop_filter_plugin.cc | conv3d_backprop_filter_v2 | conv | 版本后缀 |
| 5 | conv3d_backprop_input | - | conv3d_backprop_input_plugin.cc | conv3d_backprop_input_v2 | conv | 版本后缀 |
| 6 | gather | Gather | gather_plugin.cc | gather_v2 | index | 版本后缀 |
| 7 | gather | Gather | gather_plugin.cc | gather_v3 | index | 版本后缀 |
| 8 | cross | Cross | cross_plugin.cc | cross_v2 | loss | 版本后缀 |
| 9 | apply_ada_max | ApplyAdaMax | apply_ada_max_plugin.cc | apply_adamax | optim | 命名差异（下划线） |
| 10 | apply_adagradv2 | - | apply_adagradv2_plugin.cc | apply_adagrad_v2d | optim | 命名+版本差异 |
| 11 | apply_adam_with_amsgrad | - | apply_adam_with_amsgrad_plugin.cc | apply_adam_with_amsgrad_v2 | optim | 版本后缀 |
| 12 | sparse_apply_adagrad | - | sparse_apply_adagrad_plugin.cc | sparse_apply_adagrad_v2 | optim | 版本后缀 |
| 13 | avg_pool3d | AvgPool3D | avg_pool3d.cc | avg_pool3_d | pooling | 命名差异（3d/3_d） |
| 14 | avg_pool3d_grad | - | avg_pool3d_grad_plugin.cc | avg_pool3_d_grad | pooling | 命名差异（3d/3_d） |
| 15 | max_pool | MaxPool | max_pool_plugin.cc | max_pool_v2 | pooling | 版本后缀 |
| 16 | max_pool | MaxPool | max_pool_plugin.cc | max_pool_v3 | pooling | 版本后缀 |
| 17 | max_pool3d | - | max_pool3d_plugin.cc | max_pool3_d | pooling | 命名差异（3d/3_d） |
| 18 | ascend_antiquant | AscendAntiQuant | ascend_antiquant_plugin.cc | ascend_anti_quant | quant | 命名差异（下划线） |
| 19 | ascend_antiquant | AscendAntiQuant | ascend_antiquant_plugin.cc | ascend_anti_quant_v2 | quant | 命名+版本差异 |

## 5. 说明

1. **数据来源**：tf_plugin 算子名取自 `tf_plugin` 目录下 `.cc` 文件名（去除 `_plugin.cc` 或 `.cc` 后缀）；nn 仓算子名取自 `ops-nn` 各分类目录下的算子子目录名。
2. **精确匹配**：算子名完全一致即视为匹配，共 105 个。已排除 `experimental/matmul`（该目录为实验性分类容器，非单一 `matmul` 算子实现）。
3. **近似匹配**：通过去除版本后缀（`_v2`/`_v3`/`_v4`）及统一命名变体（`antiquant`↔`anti_quant`、`ada_max`↔`adamax`、`prelu`↔`p_relu`、`3d`↔`3_d`）后匹配得到，共 19 组，并已通过源码中 `REGISTER_CUSTOM_OP` 注册的算子类型确认对应关系。
4. **未匹配算子**：tf_plugin 中剩余约 352 个算子在 nn 仓中未找到同名或近似实现，这些算子可能由 canndev 其他目录或框架内置实现，不在本文档范围内。
