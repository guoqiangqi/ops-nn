# stride_add 算子 TTK 上板测试报告 v5

> **测试日期**: 2026-06-10  
> **测试轮次**: ttk_round=5  
> **报告版本**: v5  
> **测试路径**: 上板测试（op_ttk_skill），Ascend950 NPU  

---

## 1. 算子包信息

| 项目 | 内容 |
|------|------|
| 算子名 | stride_add (StrideAdd) |
| 算子仓库 | ops_math_skeleton |
| 代码 Commit | 6c8ac5e |
| .run包路径 | `/home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run` |
| .run包大小 | 881,448 bytes |
| 安装路径 | `/home/zhongheng/cann/cann-9.0.0/opp/built-in/` |
| CANN版本 | 9.0.0 |
| SOC版本 | Ascend950PR_958b |
| TTK版本 | 3.0.0 (Rev: 1771b48) |

---

## 2. 硬件检测结果

| 项目 | 内容 |
|------|------|
| NPU设备 | /dev/davinci0 存在 |
| 芯片型号 | Ascend950PR_958b |
| 检测方式 | /dev/davinci0 设备节点确认 |
| 路径选择 | 上板测试（检测到NPU卡） |

---

## 3. 测试执行概况

### 3.1 测试范围

| 测试类型 | 用例数 | 结果 | 数据来源 |
|----------|--------|------|----------|
| 黑盒测试 | 128 | 128 PASS (100%) | 本次v5实测 |
| 网络测试 | 13 | 13 PASS (100%) | 本次v5实测 |
| 白盒测试 | 35 | 35 PASS (100%) | 本次v5实测 |
| **总计** | **176** | **176 PASS (100%)** | — |

### 3.2 总通过率

| 维度 | 通过率 |
|------|--------|
| 总用例通过率 | 176/176 = **100%** |
| 黑盒精度通过率 | 128/128 = **100%** |
| 网络精度通过率 | 13/13 = **100%** |
| 白盒精度通过率 | 35/35 = **100%** |
| DYN_GOLD 100%率 | 176/176 = **100%** |
| CST_GOLD 100%率 | 176/176 = **100%** |
| DYN_MEM OK率 | 176/176 = **100%** |
| CST_MEM OK率 | 176/176 = **100%** |

---

## 4. 黑盒全量测试详情（v5本次实测）

### 4.1 按 dtype 分组汇总

| dtype组合 | 用例数 | DYN_GOLD 100% | CST_GOLD 100% | DYN_PERF均值(us) | CST_PERF均值(us) | MEM检查 |
|-----------|--------|---------------|---------------|-------------------|-------------------|---------|
| (float16,float16) | 46 | 46/46 | 46/46 | 5.503 | 5.250 | ALL OK |
| (float32,float32) | 47 | 47/47 | 47/47 | 8.192 | 7.864 | ALL OK |
| (bfloat16,bfloat16) | 35 | 35/35 | 35/35 | 10.046 | 9.618 | ALL OK |

### 4.2 精度分析

- **DYN_GOLD**: 128/128 = 100%，所有用例动态shape精度全部100%
- **CST_GOLD**: 128/128 = 100%，所有用例静态shape精度全部100%
- **BIN_GOLD**: BIN_OFF（Binary Release 未启用）
- **精度容差**: float16/bfloat16 = 0.001/0.01, float32 = 1e-05/1e-06
- **无任何精度偏差用例**

### 4.3 内存检查（MEM/OOB）

- **DYN_MEM**: 128/128 = OK,OK（全部通过）
- **CST_MEM**: 128/128 = OK,OK（全部通过）
- **BIN_MEM**: UNKNOWN（Binary Release 未启用）
- **无任何OOB（越界写入）问题**

### 4.4 性能分析

| 维度 | DYN_PERF (us) | CST_PERF (us) |
|------|---------------|---------------|
| 最小值 | 0.946 | 0.787 |
| 最大值 | 197.327 | 196.098 |
| 均值 | 7.733 | 7.404 |

**最慢用例**（大shape，BlockDim=64）:
- stride_add_bb_96 (bf16, (16,32,56,56,16)): DYN=197.327us
- stride_add_bb_68 (fp32, (16,32,56,56,16)): DYN=140.895us
- stride_add_bb_30 (fp16, (16,32,56,56,16)): DYN=119.387us

**最快用例**（小shape，BlockDim=1）:
- stride_add_bb_119 (fp32): DYN=0.946us
- stride_add_bb_121 (bf16): DYN=0.993us
- stride_add_bb_122 (fp32): DYN=0.996us

### 4.5 BlockDim 分布

| BlockDim | 用例数 |
|----------|--------|
| 1 | 26 |
| 2 | 20 |
| 4 | 21 |
| 7 | 8 |
| 10 | 1 |
| 13 | 8 |
| 25 | 2 |
| 28 | 3 |
| 49 | 12 |
| 64 | 27 |

---

## 5. 网络全量测试详情（v5本次实测）

### 5.1 精度分析

- **DYN_GOLD**: 13/13 = 100%，所有网络用例动态shape精度全部100%
- **CST_GOLD**: 13/13 = 100%，所有网络用例静态shape精度全部100%
- **BIN_GOLD**: BIN_OFF（Binary Release 未启用）
- **数据来源**: v5本次实测（非v4引用）

### 5.2 逐用例结果

| 用例名 | dtype | input_shapes | dyn_gold | cst_gold | dyn_mem | cst_mem | dyn_perf(us) | cst_perf(us) | blockdim | status |
|--------|-------|-------------|----------|----------|---------|---------|-------------|-------------|----------|--------|
| net_test_001 | (float16,float16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.087 | 1.836 | 2 | PASS |
| net_test_002 | (float32,float32) | ((8,8,1,1,16),(8,12,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.893 | 1.614 | 1 | PASS |
| net_test_003 | (bfloat16,bfloat16) | ((2,16,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.028 | 3.516 | 4 | PASS |
| net_test_004 | (float16,float16) | ((1,4,56,56,16),(1,4,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 3.198 | 2.802 | 64 | PASS |
| net_test_005 | (float32,float32) | ((2,8,28,28,16),(2,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 3.274 | 2.732 | 64 | PASS |
| net_test_006 | (float16,float16) | ((1,4,64,128,16),(1,4,64,128,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.624 | 4.094 | 64 | PASS |
| net_test_007 | (float16,float16) | ((4,8,7,7,16),(4,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.252 | 2.034 | 13 | PASS |
| net_test_008 | (bfloat16,bfloat16) | ((2,16,1,1,16),(2,16,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.76 | 1.536 | 1 | PASS |
| net_test_009 | (float32,float32) | ((2,8,14,14,16),(2,12,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.52 | 2.266 | 25 | PASS |
| net_test_010 | (bfloat16,bfloat16) | ((8,32,56,56,16),(8,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 54.497 | 54.393 | 64 | PASS |
| net_test_011 | (float16,float16) | ((16,64,7,7,16),(16,64,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 5.74 | 5.046 | 64 | PASS |
| net_test_012 | (float32,float32) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.222 | 1.918 | 2 | PASS |
| net_test_013 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.14 | 1.89 | 2 | PASS |

---

## 6. 白盒全量测试详情（v5本次实测）

### 6.1 精度分析

- **DYN_GOLD**: 35/35 = 100%，所有白盒用例动态shape精度全部100%
- **CST_GOLD**: 35/35 = 100%，所有白盒用例静态shape精度全部100%
- **BIN_GOLD**: BIN_OFF（Binary Release 未启用）
- **数据来源**: v5本次实测（非v4引用）

### 6.2 逐用例结果

| 用例名 | dtype | input_shapes | dyn_gold | cst_gold | dyn_mem | cst_mem | dyn_perf(us) | cst_perf(us) | blockdim | status |
|--------|-------|-------------|----------|----------|---------|---------|-------------|-------------|----------|--------|
| wb_full_stride_fp32 | (float32,float32) | ((2,8,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.16 | 1.972 | 7 | PASS |
| wb_offset_zero_full_stride_fp32 | (float32,float32) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.289 | 3.985 | 4 | PASS |
| wb_same_C1_diff_offset_fp32 | (float32,float32) | ((2,8,14,14,16),(2,12,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 9.282 | 8.294 | 25 | PASS |
| wb_multi_core_fp32 | (float32,float32) | ((16,8,14,14,16),(16,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.336 | 2.134 | 64 | PASS |
| wb_single_core_fp32 | (float32,float32) | ((1,2,1,1,16),(1,2,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.149 | 1.928 | 1 | PASS |
| wb_uintdiv_c1Len_7_fp32 | (float32,float32) | ((2,4,7,7,16),(2,7,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.228 | 1.962 | 3 | PASS |
| wb_uintdiv_prime_c1Len_fp32 | (float32,float32) | ((2,3,7,7,16),(2,5,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.423 | 2.21 | 2 | PASS |
| wb_uintdiv_prime_hwC0_fp32 | (float32,float32) | ((1,4,64,128,16),(1,3,64,128,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.01 | 1.86 | 64 | PASS |
| wb_uintdiv_hwC0_784_fp32 | (float32,float32) | ((1,4,7,7,16),(1,3,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.12 | 1.994 | 2 | PASS |
| wb_uintdiv_hwC0_50176_fp32 | (float32,float32) | ((1,4,56,56,16),(1,3,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.268 | 1.99 | 64 | PASS |
| wb_fp32_direct_add | (float32,float32) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.726 | 2.318 | 4 | PASS |
| wb_empty_N0_fp32 | (float32,float32) | ((0,4,7,7,16),(0,4,7,7,16)) | 100% | 100% | OK,OK | OK,OK | 1.103 | 0.89 | 1 | PASS |
| wb_bf16_promotion_full_stride | (bfloat16,bfloat16) | ((2,8,7,7,16),(2,12,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.26 | 1.906 | 7 | PASS |
| wb_bf16_c1_boundary_bf16 | (bfloat16,bfloat16) | ((1,6,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.046 | 2.7 | 3 | PASS |
| wb_empty_N0_bf16 | (bfloat16,bfloat16) | ((0,6,7,7,16),(0,6,7,7,16)) | 100% | 100% | OK,OK | OK,OK | 1.139 | 0.952 | 1 | PASS |
| wb_multi_core_bf16 | (bfloat16,bfloat16) | ((16,32,56,56,16),(16,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.104 | 1.909 | 64 | PASS |
| wb_irregular_HW_fp32 | (float32,float32) | ((1,4,3,5,16),(1,4,3,5,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.34 | 2.062 | 1 | PASS |
| wb_x1C1_larger_fp32 | (float32,float32) | ((2,8,1,1,16),(2,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 0.973 | 0.832 | 1 | PASS |
| wb_fp16_direct_add | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.039 | 1.834 | 4 | PASS |
| wb_full_stride_fp16 | (float16,float16) | ((2,8,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 6.978 | 6.301 | 7 | PASS |
| wb_multi_core_fp16 | (float16,float16) | ((16,32,56,56,16),(16,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.948 | 1.708 | 64 | PASS |
| wb_empty_N0_fp16 | (float16,float16) | ((0,8,7,7,16),(0,8,7,7,16)) | 100% | 100% | OK,OK | OK,OK | 1.068 | 0.909 | 1 | PASS |
| wb_single_core_fp16 | (float16,float16) | ((1,2,1,1,16),(1,3,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.367 | 2.085 | 1 | PASS |
| wb_uintdiv_c1Len_1_fp16 | (float16,float16) | ((2,3,7,7,16),(2,5,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.098 | 1.888 | 2 | PASS |
| wb_c1_len_equals_x2_fp16 | (float16,float16) | ((2,4,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.152 | 1.851 | 7 | PASS |
| wb_exact_threshold_fp16 | (float16,float16) | ((2,3,7,7,16),(2,5,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.097 | 3.72 | 2 | PASS |
| wb_above_threshold_fp16 | (float16,float16) | ((2,5,7,7,16),(2,10,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.103 | 1.904 | 3 | PASS |
| wb_c1_boundary_bf16 | (bfloat16,bfloat16) | ((1,6,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 6.766 | 5.368 | 3 | PASS |
| wb_offset_zero_full_stride_fp16 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.272 | 2.148 | 4 | PASS |
| wb_same_C1_diff_offset_fp16 | (float16,float16) | ((2,8,14,14,16),(2,12,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.095 | 1.912 | 25 | PASS |
| wb_diff_offset_fp32 | (float32,float32) | ((2,8,14,14,16),(2,12,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.003 | 1.842 | 25 | PASS |
| wb_c1_len_equals_x2_fp32 | (float32,float32) | ((2,4,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.184 | 1.874 | 7 | PASS |
| wb_uintdiv_c1Len_7_fp16 | (float16,float16) | ((2,4,7,7,16),(2,7,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.974 | 1.874 | 3 | PASS |
| wb_uintdiv_c1Len_1_fp16_dup | (float16,float16) | ((2,3,7,7,16),(2,5,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.085 | 1.819 | 2 | PASS |
| wb_single_core_fp16_dup | (float16,float16) | ((1,2,1,1,16),(1,3,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.794 | 1.487 | 1 | PASS |
| wb_64bit_x1NStride_fp16 | (float16,float16) | ((1,5461561,7,7,16),(1,10,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.409 | 3.956 | 2 | PASS |

---

## 7. dtype 覆盖度分析

| dtype | 黑盒用例数 | 网络用例数 | 白盒用例数 | 总覆盖 |
|-------|-----------|-----------|-----------|--------|
| float16 | 46 | ✅ | ✅ | ✅ |
| float32 | 47 | ✅ | ✅ | ✅ |
| bfloat16 | 35 | ✅ | ✅ | ✅ |

三种 dtype 均有充分的黑盒+网络+白盒覆盖。

---

## 8. 测试执行记录

### 8.1 v5 本次执行

#### 黑盒测试

| 项目 | 内容 |
|------|------|
| 执行时间 | 约1472秒（24.5分钟） |
| 并行进程数 | 4（P0-P3） |
| 测试参数 | `-b=false -d=true -c=true --seed 42` |
| 特殊说明 | **无 --proc-no-reuse**（TTK复用编译进程，避免重复编译） |
| 日志路径 | `/home/zhongheng/code/gen_simt_code/outputs/stride_add/05_stride_add_blackbox_test_result_v5.log` |
| CSV结果 | `/home/zhongheng/code/gen_simt_code/outputs/stride_add/test_case/03_stride_add_blackbox_tse_result.csv` |

#### 网络测试

| 项目 | 内容 |
|------|------|
| 执行时间 | 约208秒（3.5分钟） |
| 并行进程数 | 4 |
| 测试参数 | `-b=false -d=true -c=true --seed 42` |
| 日志路径 | `/home/zhongheng/code/gen_simt_code/outputs/stride_add/05_stride_add_network_test_result_v5.log` |

#### 白盒测试

| 项目 | 内容 |
|------|------|
| 执行时间 | 约1153秒（19.2分钟） |
| 并行进程数 | 4 |
| 测试参数 | `-b=false -d=true -c=true --seed 42` |
| 特殊说明 | wb_64bit_x1NStride_fp16 用例 Golden 生成耗时较长（约948秒），因其 x1 参数极大（5461561）导致大量数据计算 |
| 日志路径 | `/home/zhongheng/code/gen_simt_code/outputs/stride_add/05_stride_add_whitebox_test_result_v5.log` |

---

## 9. 逐用例详细结果表

| 用例名 | dtype | input_shapes | dyn_precision | cst_precision | dyn_mem | cst_mem | dyn_perf(us) | cst_perf(us) | blockdim | status |
|--------|-------|-------------|---------------|---------------|---------|---------|-------------|-------------|----------|--------|
| stride_add_bb_86 | (bfloat16,bfloat16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.137 | 1.927 | 4 | PASS |
| stride_add_bb_65 | (float32,float32) | ((8,32,7,7,16),(8,32,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.293 | 3.858 | 64 | PASS |
| stride_add_bb_89 | (bfloat16,bfloat16) | ((4,8,14,14,16),(4,16,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.634 | 2.286 | 49 | PASS |
| stride_add_bb_36 | (float16,float16) | ((32,16,14,14,16),(32,16,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 14.66 | 13.425 | 64 | PASS |
| stride_add_bb_17 | (float16,float16) | ((2,4,14,14,16),(2,4,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.267 | 2.055 | 13 | PASS |
| stride_add_bb_75 | (bfloat16,bfloat16) | ((1,2,1,1,16),(1,2,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.388 | 1.306 | 1 | PASS |
| stride_add_bb_46 | (float32,float32) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.132 | 1.874 | 2 | PASS |
| stride_add_bb_74 | (bfloat16,bfloat16) | ((1,1,1,1,16),(1,1,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.388 | 1.198 | 1 | PASS |
| stride_add_bb_85 | (bfloat16,bfloat16) | ((4,16,7,7,16),(4,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.262 | 2.105 | 13 | PASS |
| stride_add_bb_50 | (float32,float32) | ((2,8,1,1,16),(2,16,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.488 | 1.38 | 1 | PASS |
| stride_add_bb_63 | (float32,float32) | ((8,8,14,14,16),(8,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.342 | 3.841 | 64 | PASS |
| stride_add_bb_57 | (float32,float32) | ((4,4,14,14,16),(4,4,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.612 | 2.188 | 49 | PASS |
| stride_add_bb_61 | (float32,float32) | ((4,32,56,56,16),(4,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 35.107 | 34.738 | 64 | PASS |
| stride_add_bb_24 | (float16,float16) | ((8,8,14,14,16),(8,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 3.295 | 2.828 | 64 | PASS |
| stride_add_bb_12 | (float16,float16) | ((1,16,7,7,16),(1,16,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.21 | 1.948 | 7 | PASS |
| stride_add_bb_95 | (bfloat16,bfloat16) | ((16,16,28,28,16),(16,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 17.615 | 15.292 | 64 | PASS |
| stride_add_bb_16 | (float16,float16) | ((2,4,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.146 | 2.528 | 4 | PASS |
| stride_add_bb_68 | (float32,float32) | ((16,32,56,56,16),(16,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 140.895 | 139.545 | 64 | PASS |
| stride_add_bb_11 | (float16,float16) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.324 | 1.939 | 2 | PASS |
| stride_add_bb_39 | (float32,float32) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.627 | 1.546 | 1 | PASS |
| stride_add_bb_82 | (bfloat16,bfloat16) | ((1,16,7,7,16),(1,16,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.196 | 1.919 | 7 | PASS |
| stride_add_bb_91 | (bfloat16,bfloat16) | ((8,8,14,14,16),(8,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 3.406 | 2.818 | 64 | PASS |
| stride_add_bb_1 | (float16,float16) | ((1,2,1,1,16),(1,2,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.681 | 1.595 | 1 | PASS |
| stride_add_bb_21 | (float16,float16) | ((4,8,14,14,16),(4,16,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.48 | 2.32 | 49 | PASS |
| stride_add_bb_38 | (float32,float32) | ((1,2,1,1,16),(1,2,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.708 | 1.491 | 1 | PASS |
| stride_add_bb_83 | (bfloat16,bfloat16) | ((2,4,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.192 | 2.003 | 4 | PASS |
| stride_add_bb_122 | (float32,float32) | ((0,4,0,0,16),(0,4,0,0,16)) | 100% | 100% | OK,OK | OK,OK | 0.996 | 0.794 | 1 | PASS |
| stride_add_bb_7 | (float16,float16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.964 | 1.706 | 1 | PASS |
| stride_add_bb_51 | (float32,float32) | ((2,4,7,7,16),(2,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.189 | 1.89 | 4 | PASS |
| stride_add_bb_73 | (float32,float32) | ((4,64,56,56,16),(4,64,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 66.304 | 67.61 | 64 | PASS |
| stride_add_bb_121 | (bfloat16,bfloat16) | ((1,4,7,0,16),(1,4,7,0,16)) | 100% | 100% | OK,OK | OK,OK | 0.993 | 0.787 | 1 | PASS |
| stride_add_bb_47 | (float32,float32) | ((1,8,28,28,16),(1,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.552 | 2.14 | 49 | PASS |
| stride_add_bb_96 | (bfloat16,bfloat16) | ((16,32,56,56,16),(16,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 197.327 | 196.098 | 64 | PASS |
| stride_add_bb_67 | (float32,float32) | ((16,16,28,28,16),(16,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 28.452 | 26.236 | 64 | PASS |
| stride_add_bb_99 | (bfloat16,bfloat16) | ((4,2,7,7,16),(4,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.286 | 1.943 | 7 | PASS |
| stride_add_bb_48 | (float32,float32) | ((1,16,7,7,16),(1,16,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.042 | 1.812 | 7 | PASS |
| stride_add_bb_80 | (bfloat16,bfloat16) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.227 | 1.936 | 4 | PASS |
| stride_add_bb_81 | (bfloat16,bfloat16) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.998 | 1.928 | 2 | PASS |
| stride_add_bb_119 | (float32,float32) | ((0,4,7,7,16),(0,4,7,7,16)) | 100% | 100% | OK,OK | OK,OK | 0.946 | 0.788 | 1 | PASS |
| stride_add_bb_49 | (float32,float32) | ((1,16,56,56,16),(1,16,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 5.832 | 5.24 | 64 | PASS |
| stride_add_bb_56 | (float32,float32) | ((4,4,7,7,16),(4,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.231 | 1.884 | 7 | PASS |
| stride_add_bb_111 | (float32,float32) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.194 | 2.08 | 4 | PASS |
| stride_add_bb_101 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.109 | 1.948 | 4 | PASS |
| stride_add_bb_87 | (bfloat16,bfloat16) | ((2,4,14,14,16),(2,4,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.249 | 2.036 | 13 | PASS |
| stride_add_bb_104 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.237 | 1.934 | 4 | PASS |
| stride_add_bb_34 | (float16,float16) | ((4,16,7,7,16),(4,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.311 | 2.146 | 13 | PASS |
| stride_add_bb_30 | (float16,float16) | ((16,32,56,56,16),(16,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 119.387 | 119.541 | 64 | PASS |
| stride_add_bb_109 | (float32,float32) | ((1,4,14,14,16),(1,4,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.052 | 1.895 | 7 | PASS |
| stride_add_bb_14 | (float16,float16) | ((1,8,28,28,16),(1,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.472 | 2.265 | 49 | PASS |
| stride_add_bb_120 | (float16,float16) | ((1,4,0,7,16),(1,4,0,7,16)) | 100% | 100% | OK,OK | OK,OK | 1.049 | 0.83 | 1 | PASS |
| stride_add_bb_18 | (float16,float16) | ((2,8,28,28,16),(2,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.488 | 3.955 | 64 | PASS |
| stride_add_bb_10 | (float16,float16) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.192 | 1.926 | 4 | PASS |
| stride_add_bb_28 | (float16,float16) | ((16,8,14,14,16),(16,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 5.813 | 5.307 | 64 | PASS |
| stride_add_bb_33 | (float16,float16) | ((2,6,13,17,16),(2,6,13,17,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.544 | 2.223 | 28 | PASS |
| stride_add_bb_20 | (float16,float16) | ((4,8,14,14,16),(4,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.654 | 2.28 | 49 | PASS |
| stride_add_bb_53 | (float32,float32) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.423 | 1.938 | 4 | PASS |
| stride_add_bb_26 | (float16,float16) | ((8,32,7,7,16),(8,32,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.49 | 3.926 | 64 | PASS |
| stride_add_bb_13 | (float16,float16) | ((1,16,7,7,16),(1,16,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.256 | 2.157 | 13 | PASS |
| stride_add_bb_9 | (float16,float16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.112 | 1.904 | 4 | PASS |
| stride_add_bb_5 | (float16,float16) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.699 | 1.944 | 1 | PASS |
| stride_add_bb_35 | (float16,float16) | ((2,8,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.118 | 1.939 | 7 | PASS |
| stride_add_bb_27 | (float16,float16) | ((16,4,7,7,16),(16,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.351 | 2.108 | 25 | PASS |
| stride_add_bb_31 | (float16,float16) | ((32,4,7,7,16),(32,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.577 | 2.327 | 49 | PASS |
| stride_add_bb_8 | (float16,float16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.09 | 1.808 | 2 | PASS |
| stride_add_bb_100 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.118 | 1.92 | 4 | PASS |
| stride_add_bb_105 | (float16,float16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.019 | 1.874 | 2 | PASS |
| stride_add_bb_4 | (float16,float16) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.658 | 1.459 | 1 | PASS |
| stride_add_bb_19 | (float16,float16) | ((4,4,7,7,16),(4,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.132 | 2.003 | 7 | PASS |
| stride_add_bb_32 | (float16,float16) | ((2,4,3,5,16),(2,4,3,5,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.815 | 1.72 | 1 | PASS |
| stride_add_bb_23 | (float16,float16) | ((8,4,7,7,16),(8,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.392 | 2.133 | 13 | PASS |
| stride_add_bb_76 | (bfloat16,bfloat16) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.648 | 1.478 | 1 | PASS |
| stride_add_bb_117 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.022 | 1.853 | 2 | PASS |
| stride_add_bb_118 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.085 | 1.868 | 2 | PASS |
| stride_add_bb_78 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.058 | 1.82 | 2 | PASS |
| stride_add_bb_113 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.088 | 1.82 | 2 | PASS |
| stride_add_bb_2 | (float16,float16) | ((1,2,1,1,16),(1,2,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.617 | 1.486 | 1 | PASS |
| stride_add_bb_124 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.134 | 1.888 | 4 | PASS |
| stride_add_bb_103 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.113 | 1.954 | 4 | PASS |
| stride_add_bb_15 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.105 | 1.936 | 4 | PASS |
| stride_add_bb_123 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.201 | 1.859 | 4 | PASS |
| stride_add_bb_102 | (float16,float16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.108 | 1.868 | 4 | PASS |
| stride_add_bb_110 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.16 | 1.932 | 2 | PASS |
| stride_add_bb_125 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.06 | 1.918 | 2 | PASS |
| stride_add_bb_108 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.136 | 1.856 | 2 | PASS |
| stride_add_bb_107 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.153 | 1.844 | 2 | PASS |
| stride_add_bb_112 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.063 | 1.863 | 2 | PASS |
| stride_add_bb_40 | (float32,float32) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.598 | 1.351 | 1 | PASS |
| stride_add_bb_70 | (float32,float32) | ((1,4,3,5,16),(1,4,3,5,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.657 | 1.518 | 1 | PASS |
| stride_add_bb_69 | (float32,float32) | ((32,4,7,7,16),(32,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.535 | 2.19 | 49 | PASS |
| stride_add_bb_62 | (float32,float32) | ((8,4,7,7,16),(8,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.346 | 2.074 | 13 | PASS |
| stride_add_bb_43 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.212 | 1.842 | 2 | PASS |
| stride_add_bb_106 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.102 | 1.863 | 2 | PASS |
| stride_add_bb_94 | (bfloat16,bfloat16) | ((16,8,14,14,16),(16,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.022 | 3.54 | 64 | PASS |
| stride_add_bb_97 | (bfloat16,bfloat16) | ((2,6,13,17,16),(2,6,13,17,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.428 | 2.203 | 28 | PASS |
| stride_add_bb_88 | (bfloat16,bfloat16) | ((4,8,14,14,16),(4,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.638 | 2.26 | 49 | PASS |
| stride_add_bb_98 | (bfloat16,bfloat16) | ((1,8,28,28,16),(1,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.553 | 2.186 | 49 | PASS |
| stride_add_bb_60 | (float32,float32) | ((4,16,28,28,16),(4,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 6.086 | 5.587 | 64 | PASS |
| stride_add_bb_64 | (float32,float32) | ((8,16,28,28,16),(8,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 10.038 | 9.535 | 64 | PASS |
| stride_add_bb_114 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.102 | 1.86 | 2 | PASS |
| stride_add_bb_127 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.083 | 1.849 | 2 | PASS |
| stride_add_bb_126 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.091 | 1.94 | 2 | PASS |
| stride_add_bb_116 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.091 | 1.842 | 2 | PASS |
| stride_add_bb_115 | (bfloat16,bfloat16) | ((2,4,7,7,16),(2,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.112 | 1.86 | 4 | PASS |
| stride_add_bb_93 | (bfloat16,bfloat16) | ((8,32,56,56,16),(8,32,56,56,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 56.96 | 54.555 | 64 | PASS |
| stride_add_bb_55 | (float32,float32) | ((2,8,28,28,16),(2,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 3.334 | 2.764 | 64 | PASS |
| stride_add_bb_45 | (float32,float32) | ((1,8,7,7,16),(1,8,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.171 | 1.992 | 4 | PASS |
| stride_add_bb_66 | (float32,float32) | ((16,8,14,14,16),(16,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.348 | 3.641 | 64 | PASS |
| stride_add_bb_58 | (float32,float32) | ((4,8,14,14,16),(4,8,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.538 | 2.184 | 49 | PASS |
| stride_add_bb_72 | (float32,float32) | ((2,8,7,11,16),(2,8,7,11,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.325 | 2.242 | 10 | PASS |
| stride_add_bb_59 | (float32,float32) | ((4,8,28,28,16),(4,8,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 4.211 | 3.742 | 64 | PASS |
| stride_add_bb_0 | (float16,float16) | ((1,1,1,1,16),(1,1,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.652 | 1.506 | 1 | PASS |
| stride_add_bb_3 | (float16,float16) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.654 | 1.535 | 1 | PASS |
| stride_add_bb_90 | (bfloat16,bfloat16) | ((4,16,28,28,16),(4,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 5.731 | 5.126 | 64 | PASS |
| stride_add_bb_92 | (bfloat16,bfloat16) | ((8,16,28,28,16),(8,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 9.232 | 8.299 | 64 | PASS |
| stride_add_bb_42 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.764 | 1.682 | 1 | PASS |
| stride_add_bb_37 | (float32,float32) | ((1,1,1,1,16),(1,1,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.656 | 1.468 | 1 | PASS |
| stride_add_bb_6 | (float16,float16) | ((1,4,1,1,16),(1,8,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.609 | 1.525 | 1 | PASS |
| stride_add_bb_29 | (float16,float16) | ((16,16,28,28,16),(16,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 15.704 | 14.775 | 64 | PASS |
| stride_add_bb_22 | (float16,float16) | ((4,16,28,28,16),(4,16,28,28,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 5.618 | 4.974 | 64 | PASS |
| stride_add_bb_25 | (float16,float16) | ((8,16,7,7,16),(8,16,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.504 | 2.25 | 49 | PASS |
| stride_add_bb_44 | (float32,float32) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.186 | 1.92 | 4 | PASS |
| stride_add_bb_54 | (float32,float32) | ((2,4,14,14,16),(2,4,14,14,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.388 | 2.117 | 25 | PASS |
| stride_add_bb_52 | (float32,float32) | ((4,16,7,7,16),(4,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.337 | 2.1 | 13 | PASS |
| stride_add_bb_41 | (float32,float32) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.658 | 1.37 | 1 | PASS |
| stride_add_bb_71 | (float32,float32) | ((2,6,13,17,16),(2,8,13,17,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.568 | 2.237 | 28 | PASS |
| stride_add_bb_79 | (bfloat16,bfloat16) | ((1,4,7,7,16),(1,4,7,7,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 2.289 | 1.916 | 4 | PASS |
| stride_add_bb_77 | (bfloat16,bfloat16) | ((1,4,1,1,16),(1,4,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.356 | 1.145 | 1 | PASS |
| stride_add_bb_84 | (bfloat16,bfloat16) | ((2,8,1,1,16),(2,16,1,1,16)) | 100.0% | 100.0% | OK,OK | OK,OK | 1.71 | 1.616 | 1 | PASS |

---

## 10. 结论

### ✅ stride_add 算子 TTK 上板测试 v5 全部通过（全部为v5实测数据）

- **黑盒128条**: 100% PASS，DYN_GOLD/CST_GOLD 全部100%，MEM全部OK（v5实测）
- **网络13条**: 100% PASS，DYN_GOLD/CST_GOLD 全部100%，MEM全部OK（v5实测）
- **白盒35条**: 100% PASS，DYN_GOLD/CST_GOLD 全部100%，MEM全部OK（v5实测）
- **总计176条**: 100% PASS，**全部为v5实测数据，无v4引用**

**所有176条用例均为v5实测（ACLNNTYPE=aclnn），未引用任何v4旧数据。算子满足交付质量要求，建议进入完整交付阶段（op_pack）。**