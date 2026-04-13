# FusedBiasLeakyRelu UT 用例清单

## 概述

| 模块 | 用例数 | 说明 |
|------|--------|------|
| Tiling | 56 | 切分逻辑、TilingKey分支、缓冲模式、属性传递、边界条件 |
| InferShape | 10 | Shape推导正确性 |
| **合计** | **66** | |

---

## Tiling 用例 (56个)

### 迭代一：核心路径 (8个)

| # | 用例名 | 覆盖目标 |
|---|--------|---------|
| 1 | float16_small_shape_single_buffer | fp16小shape单缓冲基础切分 |
| 2 | float32_small_shape_single_buffer | fp32小shape单缓冲基础切分 |
| 3 | float16_large_shape_double_buffer | fp16大shape双缓冲 |
| 4 | float16_single_element | 单元素边界 |
| 5 | float32_blockfactor_alignment | blockFactor对齐(ubBlockSize=8) |
| 6 | float16_multidim_shape | 多维shape(3D) |
| 7 | float32_large_shape_double_buffer | fp32大shape双缓冲 |
| 8 | workspace_is_zero | workspace大小=0 |

### 迭代二：TilingKey分支覆盖 (24个)

| # | 用例名 | 覆盖目标 |
|---|--------|---------|
| 9 | tilingkey_fp16_single_vs_double | fp16单/双缓冲key不同 |
| 10 | tilingkey_fp32_single_vs_double | fp32单/双缓冲key不同 |
| 11 | tilingkey_fp16_vs_fp32_single_buffer | fp16 vs fp32单缓冲key不同 |
| 12 | tilingkey_fp16_vs_fp32_double_buffer | fp16 vs fp32双缓冲key不同 |
| 13 | tilingkey_all_four_branches_distinct | 4个TilingKey全部唯一 |
| 14 | double_buffer_boundary_fp16_below | fp16双缓冲阈值以下 |
| 15 | double_buffer_boundary_fp16_above | fp16双缓冲阈值以上 |
| 16 | double_buffer_boundary_fp32_below | fp32双缓冲阈值以下 |
| 17 | double_buffer_boundary_fp32_above | fp32双缓冲阈值以上 |
| 18 | double_buffer_boundary_tilingkey_switch_fp16 | 双缓冲边界TilingKey切换 |
| 19 | dtype_switch_ubfactor_difference | dtype切换ubFactor差异 |
| 20 | dtype_switch_blockfactor_alignment | dtype切换blockFactor对齐差异 |
| 21 | attr_negative_slope_zero | slope=0属性传递 |
| 22 | attr_scale_zero | scale=0属性传递 |
| 23 | attr_negative_slope_one | slope=1属性传递 |
| 24 | attr_negative_slope_very_small | slope=1e-6属性传递 |
| 25 | attr_large_scale | scale=1000属性传递 |
| 26 | single_core_fp16 | 单核(coreNum=1) |
| 27 | many_cores_small_data_fp16 | 多核小数据(24核) |
| 28 | core_count_8_fp32 | 8核切分 |
| 29 | smaller_ub_size_fp32 | 小UB尺寸 |
| 30 | float32_single_element | fp32单元素 |
| 31 | tilingkey_same_for_same_branch | 同分支TilingKey一致 |
| 32 | tail_core_processing_fp32 | 尾核元素数处理 |

### 迭代三：全覆盖 (24个)

| # | 用例名 | 覆盖目标 |
|---|--------|---------|
| 33 | empty_tensor_fp16 | 空tensor快速返回(fp16) |
| 34 | empty_tensor_fp32 | 空tensor快速返回(fp32) |
| 35 | empty_tensor_multidim | 空tensor多维shape |
| 36 | attr_negative_slope_negative | 负slope值 |
| 37 | attr_scale_negative | 负scale值 |
| 38 | attr_extreme_combination | 极端属性组合 |
| 39 | attr_default_values | 默认属性值(0.2/√2) |
| 40 | no_tail_exact_ubfactor_fp16 | 精确整除无尾次(fp16) |
| 41 | no_tail_exact_ubfactor_fp32 | 精确整除无尾次(fp32) |
| 42 | no_tail_double_buffer_exact_fp16 | 双缓冲精确整除 |
| 43 | small_tail_one_block_fp32 | 尾次仅1个block |
| 44 | very_large_totalnum_fp16 | 超大数据量(16M, fp16) |
| 45 | very_large_totalnum_fp32 | 超大数据量(16M, fp32) |
| 46 | aligned_totalnum_fp16 | 已对齐总元素数(fp16) |
| 47 | aligned_totalnum_fp32 | 已对齐总元素数(fp32) |
| 48 | exact_core_division_fp16 | 精确核数整除(fp16) |
| 49 | exact_core_division_fp32 | 精确核数整除(fp32) |
| 50 | tiling_5d_shape | 5维shape |
| 51 | tiling_8d_shape | 8维shape(最大维度) |
| 52 | empty_tensor_extreme_attrs | 空tensor+极端属性 |
| 53 | very_small_ub_size_fp32 | 极小UB(1024字节, fp32) |
| 54 | very_small_ub_size_fp16 | 极小UB(1024字节, fp16) |
| 55 | ub_capacity_invariant_fp16 | UB容量不变量检查 |
| 56 | blockfactor_covers_all_data | blockFactor全覆盖不变量 |

---

## InferShape 用例 (10个)

| # | 用例名 | 覆盖目标 |
|---|--------|---------|
| 1 | infershape_2d | 2D shape {1,1024} |
| 2 | infershape_1d | 1D shape {256} |
| 3 | infershape_4d | 4D shape {2,3,4,5} |
| 4 | infershape_single_element | 单元素 {1} |
| 5 | infershape_3d | 3D shape {2,3,4} |
| 6 | infershape_5d | 5D shape {2,3,4,5,6} |
| 7 | infershape_6d | 6D shape {1,2,3,4,5,6} |
| 8 | infershape_8d | 8D shape 最大维度 {2,2,2,2,2,2,2,2} |
| 9 | infershape_large_shape | 大shape {4096,4096} |
| 10 | infershape_degenerate_dims | 退化维度 {1,1,1,1024} |
