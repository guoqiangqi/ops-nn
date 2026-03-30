## ReluV3 验收

## 1. 算子编译成功截图

![image-20260328161307184](https://gitee.com/AD_Andy/typora-img/raw/master/image-20260328161307184.png)

## 2. 算子部署成功截图

![image-20260328162032403](https://gitee.com/AD_Andy/typora-img/raw/master/image-20260328162032403.png)

## 3. 算子样例运行成功截图（Aclnn调用）

![image-20260328162532827](https://gitee.com/AD_Andy/typora-img/raw/master/image-20260328162532827.png)

### Aclnn 测试用例说明

| case name               | dtype         | shape            | 关注点                       |
| ----------------------- | ------------- | ---------------- | ---------------------------- |
| `dtype_float32`         | `ACL_FLOAT`   | `{1,1,4,4,16}`   | dtype 覆盖（y/mask）         |
| `dtype_float16`         | `ACL_FLOAT16` | `{1,1,4,4,16}`   | dtype 覆盖（y/mask）         |
| `dtype_bfloat16`        | `ACL_BF16`    | `{1,1,4,4,16}`   | dtype 覆盖（y/mask）         |
| `dtype_int8`            | `ACL_INT8`    | `{1,1,4,4,16}`   | dtype 覆盖（y/mask）         |
| `dtype_int32`           | `ACL_INT32`   | `{1,1,4,4,16}`   | dtype 覆盖（y/mask）         |
| `dtype_uint8`           | `ACL_UINT8`   | `{1,1,4,4,16}`   | dtype 覆盖（y/mask）         |
| `shape_256`             | `ACL_FLOAT`   | `{1,1,1,1,256}`  | shape 覆盖                   |
| `shape_512`             | `ACL_FLOAT`   | `{1,1,1,2,256}`  | shape 覆盖                   |
| `shape_2048`            | `ACL_FLOAT`   | `{1,2,8,8,16}`   | shape 覆盖                   |
| `shape_16384`           | `ACL_FLOAT`   | `{1,4,16,16,16}` | shape 覆盖                   |
| `shape_2304`            | `ACL_FLOAT`   | `{1,1,3,3,256}`  | shape 覆盖                   |
| `perf_131072`           | `ACL_FLOAT`   | `{1,8,32,32,16}` | warmup + 重复 100 次耗时打印 |
| `boundary_all_zero`     | `ACL_FLOAT`   | `{1,1,4,4,16}`   | 全 0（mask 全 0）            |
| `boundary_all_positive` | `ACL_FLOAT`   | `{1,1,4,4,16}`   | 全正（y==x，mask 全 1）      |
| `boundary_all_negative` | `ACL_FLOAT`   | `{1,1,4,4,16}`   | 全负（y 全 0，mask 全 0）    |
| `boundary_fp16_all_neg` | `ACL_FLOAT16` | `{1,1,4,4,16}`   | fp16 全负边界                |
| `boundary_int8_all_neg` | `ACL_INT8`    | `{1,1,4,4,16}`   | int8 全负边界                |
| `shape_nonalign_48`     | `ACL_FLOAT`   | `{1,1,1,3,16}`   | element count 非 256 对齐    |
| `shape_nonalign_144`    | `ACL_FLOAT16` | `{1,1,3,3,16}`   | element count 非 256 对齐    |
| `shape_fp16_2048`       | `ACL_FLOAT16` | `{1,2,8,8,16}`   | 大 shape + dtype 交叉        |
| `shape_int8_2048`       | `ACL_INT8`    | `{1,2,8,8,16}`   | 大 shape + dtype 交叉        |
| `shape_bf16_2048`       | `ACL_BF16`    | `{1,2,8,8,16}`   | 大 shape + dtype 交叉        |



## 4. 算子 UT 测试成功截图

### 4.1 Host UT

![image-20260328162836465](https://gitee.com/AD_Andy/typora-img/raw/master/image-20260328162836465.png)

#### 4.1.1 Tiling Test 用例说明

| 用例（共 15 个） | 验证点 |
|---|---|
| `success_y_and_mask_same_shape_as_x` | `y`、`mask` 输出 shape 与 `x` 相同 |
| `fail_when_last_dim_not_multiple_of_8` | last dim 不是 8 倍数 → 失败 |
| `success_with_dynamic_unknown_dim_skips_static_checks` | 含 `-1` 动态维度 → 跳过静态校验，输出同 shape |
| `fail_when_input_rank_zero` | rank=0 → 失败 |
| `success_1d_shape` | 1D shape 成功 |
| `success_3d_shape` | 3D shape 成功 |
| `success_empty_tensor_with_zero_first_dim` | 空 tensor（首维=0，且满足约束）成功 |
| `fail_when_1d_last_dim_not_multiple_of_8` | 1D 且 last dim 非 8 倍数 → 失败 |
| `fail_when_3d_last_dim_not_multiple_of_8` | 3D 且 last dim 非 8 倍数 → 失败 |
| `fail_when_element_count_exceeds_limit` | 元素数超过上限 → 失败 |
| `success_5d_shape` | 5D shape 成功 |
| `success_element_count_exactly_at_limit` | 元素数等于上限 → 成功 |
| `success_last_dim_8_minimum_valid` | last dim=8（最小合法）成功 |
| `fail_when_element_count_exceeds_limit_by_one` | 元素数超过上限 1 → 失败 |

#### 4.1.2 InferShape Test 用例说明

| 用例（共 13 个） | 验证点（tiling 输出） |
|---|---|
| `float32_nonempty_sets_mode1_and_aligned_blocklen` | 非空：mode1；`blockLen%256==0`；`tmpBufMode=0`；`block_dim>0` |
| `float16_nonempty_sets_mode1_and_no_tmp_buffer` | 非空：mode1；`blockLen%256==0`；`tmpBufMode=0` |
| `empty_tensor_uses_mode0` | 空：mode0；`totalLength=0`；`blockLen=256`；`block_dim=1` |
| `bf16_uses_float_tmp_buffer_mode` | bf16：`tmpBufMode=1`（float tmp） |
| `int8_uses_float_and_half_tmp_buffers` | int8：`tmpBufMode=2`（float+half tmp） |
| `uint8_uses_float_and_half_tmp_buffers` | uint8：`tmpBufMode=2`（float+half tmp） |
| `int32_nonempty_sets_mode1_and_float_tmp_buffer` | int32：`tmpBufMode=1`（float tmp） |
| `empty_tensor_bf16_uses_float_tmp_buffer_in_mode0` | 空+bf16：mode0 仍 `tmpBufMode=1` |
| `empty_tensor_int32_uses_float_tmp_buffer_in_mode0` | 空+int32：mode0 仍 `tmpBufMode=1` |
| `empty_tensor_int8_uses_float_and_half_tmp_buffers_in_mode0` | 空+int8：mode0 仍 `tmpBufMode=2` |
| `large_tensor_distributes_across_multiple_cores` | 多核分配关系：`loopCount*blockNum+bigCoreCount==totalBlocks`，且 `blockNum<=CORE_NUM` |
| `tail_block_when_length_not_divisible_by_block_len` | 尾块：`tailElementCount>0 && tailElementCount<=blockLen` |
| `unsupported_dtype_fails` | 不支持 dtype → 失败 |

### 4.2 Kernel UT

![image-20260328163430458](https://gitee.com/AD_Andy/typora-img/raw/master/image-20260328163430458.png)

#### 4.2.1

| 用例（共 8 个） | 覆盖点 |
|---|---|
| `sch_mode_0_no_compute` | mode0：`totalLength=0` 不应写 `y/mask` |
| `sch_mode_1_float_relu_matches_max_with_zero` | mode1：`y=max(x,0)` + `mask==(x>0)` |
| `sch_mode_1_all_negative_input_output_all_zero_mask_all_false` | 全负：`y` 全 0 + mask 全 0 |
| `sch_mode_1_zero_boundary_mask_bit_is_false` | 全 0：mask bit 必须为 0（严格 `>`） |
| `sch_mode_1_multi_tile_correct_split` | 多 tile：`n=512, blockLen=256, loopCount=2` 分块正确 |
| `sch_mode_1_small_element_count_mask_dma_padding` | 小 n：`n=48`，mask 搬运/padding 下有效 bit 正确 |
| `sch_mode_1_all_positive_input_all_pass_through` | 全正：`y==x` + mask 全 1 |
| `sch_mode_1_bigcore_path_3_tiles` | 大核分支：`totalBlocks=3, loopCount=2, bigCoreCount=1` 路径正确 |

#### 4.2.2 

| 文件 | 用例（共 15 个） | 覆盖点 |
|---|---|---|
| `relu_v3_icpu_ut_half.cpp` | `sch_mode_1_relu_matches_max_with_zero` | half：`y`/mask 正确 |
|  | `sch_mode_1_all_negative_output_zero_mask_false` | half：全负边界 |
|  | `sch_mode_1_multi_tile_correct_split` | half：多 tile |
| `relu_v3_icpu_ut_bf16.cpp` | `sch_mode_1_relu_matches_max_with_zero` | bf16（`tmpBufMode=1`）：`y`/mask 正确 |
|  | `sch_mode_1_all_negative_output_zero_mask_false` | bf16：全负边界 |
|  | `sch_mode_1_multi_tile_correct_split` | bf16：多 tile |
| `relu_v3_icpu_ut_int8.cpp` | `sch_mode_1_relu_matches_max_with_zero` | int8（`tmpBufMode=2`）：基础正确性 |
|  | `sch_mode_1_boundary_int8_min_max` | int8：`-128/-1/0/1/127` 边界 |
|  | `sch_mode_1_multi_tile_correct_split` | int8：多 tile |
| `relu_v3_icpu_ut_uint8.cpp` | `sch_mode_1_relu_identity_and_gt_mask` | uint8（`tmpBufMode=2`）：`y` 恒等 + mask(`x>0`) |
|  | `sch_mode_1_boundary_zero_and_max` | uint8：`0/1/127/128/255` 边界 |
|  | `sch_mode_1_multi_tile_correct_split` | uint8：多 tile |
| `relu_v3_icpu_ut_int32.cpp` | `sch_mode_1_relu_matches_max_with_zero` | int32（`tmpBufMode=1`）：基础正确性 |
|  | `sch_mode_1_boundary_large_values` | int32：`INT32_MIN/INT32_MAX/±16777217` 边界 |
|  | `sch_mode_1_multi_tile_correct_split` | int32：多 tile |
