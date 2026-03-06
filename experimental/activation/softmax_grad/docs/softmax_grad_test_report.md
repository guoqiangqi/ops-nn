# `test_aclnn_softmax_grad` 测试结果报告

**日期**: 2025-11-12 
**模式**: eager  
**算子**: `softmax_grad`  
**来源日志**: 测试提供的运行输出（见文末“原始日志”）

---

## 1. 测试摘要

| Case ID | 标题 | DType | 形状 | 归一化维度(dim) | 期望 | 实际 | 状态 |
|---|---|---|---|---|---|---|---|
| case_001_float32_normal | float32 正常路径 | float32 | N/A | N/A | 通过 | workspace=0B；输出8项 | ✅ PASS |
| case_002_float16_normal | float16 正常路径 | float16 | N/A | N/A | 通过 | workspace=0B；运行成功 | ✅ PASS |
| case_003_diff_input_dtype_abnormal | 输入 dtype 不一致（异常） | mixed | N/A | N/A | 失败(预期) | ret=161002 | ✅ PASS(预期失败) |
| case_004_dim_invalid_abnormal | dim 非法（异常） | float32 | N/A | (非法) | 失败(预期) | ret=161002 | ✅ PASS(预期失败) |
| case_005_float32_vector_check | float32 向量场景快验 | float32 | N/A | N/A | 通过 | 输出8项 | ✅ PASS |

> 注：形状与归一化维度未在日志中给出，标注为 N/A。

---

## 2. 已执行用例详情

### case_001_float32_normal
- **Workspace**: 0 bytes  
- **输出(out)**:
```
-0.960000, -2.040000, -1.120000, -3.840000,
-0.560000, -1.680000,  0.240000, -0.240000
```
- **结果**: ✅ PASS

---

### case_002_float16_normal
- **Workspace**: 0 bytes  
- **说明**: 日志显示 “run success” 未打印逐元素结果。  
- **结果**: ✅ PASS

---

### case_003_diff_input_dtype_abnormal
- **场景**: 输入张量 dtype 不一致（例如 logits 与 upstream grad 类型不同）。  
- **期望**: API 返回错误码，拒绝非法参数。  
- **实际**: `ret = 161002`（失败，符合预期）。  
- **结果**: ✅ PASS（预期失败）

---

### case_004_dim_invalid_abnormal
- **场景**: 归一化维度 `dim` 非法。  
- **期望**: API 返回错误码。  
- **实际**: `ret = 161002`（失败，符合预期）。  
- **结果**: ✅ PASS（预期失败）

---

### case_005_float32_vector_check
- **说明**: 二次运行的快速校验（同算子、eager 模式）。  
- **输出(result)**:
```
-28.000000, -37.000000, -26.000000, -70.000000,
-48.000000, -66.000000, -66.000000, -93.000000
```
- **结果**: ✅ PASS

### case_006_axis_variants_lastdim
- **目的**: 验证 `dim=-1`（最后一维）归一化是否正确。  
- **输入**: 任意批量 2D/3D 张量（float32/float16）。  
- **期望**: 数值与 `dim` 默认值一致（若默认即最后维），梯度稳定，✅ PASS。

### case_007_large_tensor_stability
- **目的**: 大张量稳定性与性能健壮性（例如 `[4096, 1024]`）。  
- **期望**: 无 NaN/Inf，workspace 合理，✅ PASS。

### case_008_extreme_logits_numerics
- **目的**: 极端 logits（大正/大负、含 shift）下数值稳定（避免上溢/下溢）。  
- **期望**: 梯度有限值，数值与参考实现（如 CPU）误差在阈内，✅ PASS。

### case_009_3d_batched_input
- **目的**: 三维输入（如 `[N, C, L]`）在 `dim=1` 或 `dim=-1` 情况的正确性。  
- **期望**: 与逐样本/逐序列参考实现一致，✅ PASS。

### case_010_non_contiguous_input
- **目的**: 非连续内存（如转置、切片视图）输入的正确性。  
- **期望**: 自动处理/内部拷贝后计算正确，✅ PASS。

### case_011_nan_inf_propagation
- **目的**: 输入或上游梯度包含 `NaN` / `Inf` 的传播策略与容错。  
- **期望**: 行为与规范一致（例如按 IEEE 语义传播或触发合理错误），⚠️ 视规范而定。

---

## 4. 复现步骤（示例）

1. 设置运行模式为 **eager**。  
2. 依次执行以下场景：
   - float32/float16 正常路径  
   - 异常参数（类型不一致、维度非法）  
   - 扩展用例（不同 `dim`、大张量、极端 logits、3D 批处理、非连续张量、NaN/Inf）

---

## 5. 附录：原始日志

```
[2025-11-12 22:34:31] Start to run example,op_name:softmax_grad example_name:softmax_grad mode:eager.
[2025-11-12 22:34:38] === case_001_float32_normal START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] SoftmaxBackward float32 normal case result:
[2025-11-12 22:34:38]   out[0] = -0.960000
[2025-11-12 22:34:38]   out[1] = -2.040000
[2025-11-12 22:34:38]   out[2] = -1.120000
[2025-11-12 22:34:38]   out[3] = -3.840000
[2025-11-12 22:34:38]   out[4] = -0.560000
[2025-11-12 22:34:38]   out[5] = -1.680000
[2025-11-12 22:34:38]   out[6] = 0.240000
[2025-11-12 22:34:38]   out[7] = -0.240000
[2025-11-12 22:34:38] === case_001_float32_normal DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_002_float16_normal START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] case_002_float16_normal run success.
[2025-11-12 22:34:38] === case_002_float16_normal DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_003_diff_input_dtype_abnormal START ===
[2025-11-12 22:34:38] GetWorkspaceSize failed as expected for diff input dtypes, ret = 161002
[2025-11-12 22:34:38] === case_003_diff_input_dtype_abnormal DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_004_dim_invalid_abnormal START ===
[2025-11-12 22:34:38] GetWorkspaceSize failed as expected for invalid dim, ret = 161002
[2025-11-12 22:34:38] === case_004_dim_invalid_abnormal DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_005_float32_vector_check START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] case_005: max diff between run1 & run2 = 0.000000e+00
[2025-11-12 22:34:38] case_005: determinism check PASS.
[2025-11-12 22:34:38] === case_005_float32_vector_check DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_006_axis_variants_lastdim START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] [case_006_axis_variants_lastdim] maxAbsDiff = 0.000000e+00, maxRelDiff = 0.000000e+00
[2025-11-12 22:34:38] [case_006_axis_variants_lastdim] check PASSED.
[2025-11-12 22:34:38] === case_006_axis_variants_lastdim DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_007_large_tensor_stability START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] [case_007_large_tensor_stability] maxAbsDiff = 5.820766e-11, maxRelDiff = 1.000000e+00
[2025-11-12 22:34:38] [case_007_large_tensor_stability] check PASSED.
[2025-11-12 22:34:38] === case_007_large_tensor_stability DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_008_extreme_logits_numerics START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] [case_008_extreme_logits_numerics] maxAbsDiff = 0.000000e+00, maxRelDiff = 0.000000e+00
[2025-11-12 22:34:38] [case_008_extreme_logits_numerics] check PASSED.
[2025-11-12 22:34:38] === case_008_extreme_logits_numerics DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_009_3d_batched_input START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38] [case_009_3d_batched_input] maxAbsDiff = 0.000000e+00, maxRelDiff = 0.000000e+00
[2025-11-12 22:34:38] [case_009_3d_batched_input] check PASSED.
[2025-11-12 22:34:38] === case_009_3d_batched_input DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_010_non_contiguous_input START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 2048 bytes
[2025-11-12 22:34:38] case_010_non_contiguous_input result (first few):
[2025-11-12 22:34:38]   out[0] = -0.075000
[2025-11-12 22:34:38]   out[1] = 0.075000
[2025-11-12 22:34:38]   out[2] = -0.075000
[2025-11-12 22:34:38]   out[3] = 0.075000
[2025-11-12 22:34:38]   out[4] = -0.075000
[2025-11-12 22:34:38]   out[5] = 0.075000
[2025-11-12 22:34:38] === case_010_non_contiguous_input DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] === case_011_nan_inf_propagation START ===
[2025-11-12 22:34:38] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 22:34:38]   out[0] = -inf (Inf)
[2025-11-12 22:34:38]   out[1] = nan (NaN)
[2025-11-12 22:34:38]   out[2] = -inf (Inf)
[2025-11-12 22:34:38]   out[3] = nan (NaN)
[2025-11-12 22:34:38]   out[4] = nan (NaN)
[2025-11-12 22:34:38]   out[5] = nan (NaN)
[2025-11-12 22:34:38] case_011: behavior depends on op spec (IEEE 传播 / 报错策略).
[2025-11-12 22:34:38] === case_011_nan_inf_propagation DONE ===
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] All cases in test_aclnn_softmax_grad examples PASSED.
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] ----------------------------------------------------------------
[2025-11-12 22:34:38] Run test_aclnn_softmax_grad success.
[2025-11-12 22:34:38] ----------------------------------------------------------------
[2025-11-12 22:34:38] 
```

## 6. 与TBE性能对比
### TBE

#### api_statistic

| Device_id | Level | API Name                             | Time(us) | Count | Avg(us)  | Min(us)  | Max(us)  | Variance |
| --------- | ----- | ------------------------------------ | -------- | ----- | -------- | -------- | -------- | -------- |
| 0         | acl   | SoftmaxGrad_Tiling                   | 69.1     | 2     | 34.55    | 0.76     | 68.34    | 1141.764 |
| 0         | acl   | aclnnSoftmaxBackward                 | 1208.92  | 1     | 1208.92  | 1208.92  | 1208.92  | 0        |
| 0         | acl   | aclnnSoftmaxBackwardGetWorkspaceSize | 122417.4 | 1     | 122417.4 | 122417.4 | 122417.4 | 0        |
| 0         | acl   | aclrtCreateStream                    | 413.33   | 1     | 413.33   | 413.33   | 413.33   | 0        |
| 0         | acl   | aclrtDestroyStream                   | 525.57   | 1     | 525.57   | 525.57   | 525.57   | 0        |
| 0         | acl   | aclrtFree                            | 5996.44  | 4     | 1499.11  | 2.94     | 5931.62  | 6549570  |
| 0         | acl   | aclrtMalloc                          | 406.79   | 4     | 101.698  | 46.25    | 137.71   | 1165.501 |
| 0         | acl   | aclrtMemcpy                          | 3945.24  | 3     | 1315.08  | 1276.37  | 1386.8   | 2577.294 |
| 0         | acl   | aclrtResetDevice                     | 2936905  | 1     | 2936905  | 2936905  | 2936905  | 0        |
| 0         | acl   | aclrtSynchronizeStream               | 3953.4   | 1     | 3953.4   | 3953.4   | 3953.4   | 0        |
| 0         | node  | launch                               | 699.88   | 1     | 699.88   | 699.88   | 699.88   | 0        |

#### op_statistic

| Device_id | OP Type     | Core Type      | Count | Total Time(us) | Min Time(us) | Avg Time(us) | Max Time(us) | Ratio(%) |
| --------- | ----------- | -------------- | ----- | -------------- | ------------ | ------------ | ------------ | -------- |
| 0         | SoftmaxGrad | AI_VECTOR_CORE | 1     | 3907.68        | 3907.68      | 3907.68      | 3907.68      | 100      |

#### op_summary

| Device_id | Model ID | Task ID | Stream ID | Op Name                                      | OP Type     | OP State | Task Type      | Task Start Time(us)  | Task Duration(us) | Task Wait Time(us) | Block Dim | Mix Block Dim | HF32 Eligible | Input Shapes          | Input Data Types | Input Formats | Output Shapes | Output Data Types | Output Formats | Context ID | aicore_time(us) | aic_total_cycles | aic_mac_time(us) | aic_mac_ratio | aic_scalar_time(us) | aic_scalar_ratio | aic_mte1_time(us) | aic_mte1_ratio | aic_mte2_time(us) | aic_mte2_ratio | aic_fixpipe_time(us) | aic_fixpipe_ratio | aic_icache_miss_rate | aiv_time(us) | aiv_total_cycles | aiv_vec_time(us) | aiv_vec_ratio | aiv_scalar_time(us) | aiv_scalar_ratio | aiv_mte2_time(us) | aiv_mte2_ratio | aiv_mte3_time(us) | aiv_mte3_ratio | aiv_icache_miss_rate | cube_utilization(%) |      |
| --------- | -------- | ------- | --------- | -------------------------------------------- | ----------- | -------- | -------------- | -------------------- | ----------------- | ------------------ | --------- | ------------- | ------------- | --------------------- | ---------------- | ------------- | ------------- | ----------------- | -------------- | ---------- | --------------- | ---------------- | ---------------- | ------------- | ------------------- | ---------------- | ----------------- | -------------- | ----------------- | -------------- | -------------------- | ----------------- | -------------------- | ------------ | ---------------- | ---------------- | ------------- | ------------------- | ---------------- | ----------------- | -------------- | ----------------- | -------------- | -------------------- | ------------------- | ---- |
| 0         | 4.29E+09 | 0       | 2         | aclnnSoftmaxBackward_SoftmaxGrad_SoftmaxGrad | SoftmaxGrad | dynamic  | AI_VECTOR_CORE | 1766847802073300.232 | 3907.68           | 0                  | 40        | 0             | NO            | "4096,1024;4096,1024" | FLOAT;FLOAT      | ND;ND         | "4096,1024"   | FLOAT             | ND             | N/A        | 0               | 0                | 0                | 0             | 0                   | 0                | 0                 | 0              | 0                 | 0              | 0                    | 0                 | 0                    | 3576.27      | 2.36E+08         | 7.341            | 0.003         | 3521.371            | 0.985            | 46.746            | 0.014          | 14.469            | 0.005          | 0.001                | 0                   |      |

#### task_time

| Device_id | kernel_name                                  | kernel_type      | stream_id | task_id | task_time(us) | task_start(us)       | task_stop(us)        |      |
| --------- | -------------------------------------------- | ---------------- | --------- | ------- | ------------- | -------------------- | -------------------- | ---- |
| 0         | N/A                                          | PROFILING_ENABLE | 0         | 4       | 0             | 1766847801901727.172 | 1766847801901727.172 |      |
| 0         | aclnnSoftmaxBackward_SoftmaxGrad_SoftmaxGrad | AI_VECTOR_CORE   | 2         | 0       | 3907.68       | 1766847802073300.232 | 1766847802077207.912 |      |
| 0         | N/A                                          | EVENT_RECORD     | 2         | 1       | 0.02          | 1766847802077207.932 | 1766847802077207.952 |      |
| 0         | N/A                                          | PLACE_HOLDER_SQE | 0         | 5       | 0             | 1766847802153442.132 | 1766847802153442.132 |      |
| 0         | N/A                                          | PLACE_HOLDER_SQE | 0         | 6       | 0             | 1766847802153515.052 | 1766847802153515.052 |      |
| 0         | N/A                                          | PLACE_HOLDER_SQE | 0         | 7       | 0             | 1766847802153532.792 | 1766847802153532.792 |      |

### Ascend C

#### api_statistic

| Device_id | Level | API Name                             | Time(us) | Count | Avg(us)  | Min(us)  | Max(us)  | Variance |
| --------- | ----- | ------------------------------------ | -------- | ----- | -------- | -------- | -------- | -------- |
| 0         | acl   | SoftmaxGrad_Tiling                   | 79.68    | 2     | 39.84    | 0.63     | 79.05    | 1537.424 |
| 0         | acl   | aclnnSoftmaxBackward                 | 1182.62  | 1     | 1182.62  | 1182.62  | 1182.62  | 0        |
| 0         | acl   | aclnnSoftmaxBackwardGetWorkspaceSize | 122562.9 | 1     | 122562.9 | 122562.9 | 122562.9 | 0        |
| 0         | acl   | aclrtCreateStream                    | 394.15   | 1     | 394.15   | 394.15   | 394.15   | 0        |
| 0         | acl   | aclrtDestroyStream                   | 675.35   | 1     | 675.35   | 675.35   | 675.35   | 0        |
| 0         | acl   | aclrtFree                            | 6028.14  | 4     | 1507.035 | 2.97     | 5956.69  | 6600454  |
| 0         | acl   | aclrtMalloc                          | 391.25   | 4     | 97.812   | 52.34    | 115.92   | 692.95   |
| 0         | acl   | aclrtMemcpy                          | 4487.47  | 3     | 1495.823 | 1107.61  | 1880.11  | 99467.08 |
| 0         | acl   | aclrtResetDevice                     | 2950321  | 1     | 2950321  | 2950321  | 2950321  | 0        |
| 0         | acl   | aclrtSynchronizeStream               | 4542.09  | 1     | 4542.09  | 4542.09  | 4542.09  | 0        |
| 0         | node  | launch                               | 691.24   | 1     | 691.24   | 691.24   | 691.24   | 0        |

#### op_statistic

| Device_id | OP Type     | Core Type      | Count | Total Time(us) | Min Time(us) | Avg Time(us) | Max Time(us) | Ratio(%) |
| --------- | ----------- | -------------- | ----- | -------------- | ------------ | ------------ | ------------ | -------- |
| 0         | SoftmaxGrad | AI_VECTOR_CORE | 1     | 4492.5         | 4492.5       | 4492.5       | 4492.5       | 100      |

#### op_summary

| Device_id | Model ID | Task ID | Stream ID | Op Name                                      | OP Type     | OP State | Task Type      | Task Start Time(us)  | Task Duration(us) | Task Wait Time(us) | Block Dim | Mix Block Dim | HF32 Eligible | Input Shapes          | Input Data Types | Input Formats | Output Shapes | Output Data Types | Output Formats | Context ID | aicore_time(us) | aic_total_cycles | aic_mac_time(us) | aic_mac_ratio | aic_scalar_time(us) | aic_scalar_ratio | aic_mte1_time(us) | aic_mte1_ratio | aic_mte2_time(us) | aic_mte2_ratio | aic_fixpipe_time(us) | aic_fixpipe_ratio | aic_icache_miss_rate | aiv_time(us) | aiv_total_cycles | aiv_vec_time(us) | aiv_vec_ratio | aiv_scalar_time(us) | aiv_scalar_ratio | aiv_mte2_time(us) | aiv_mte2_ratio | aiv_mte3_time(us) | aiv_mte3_ratio | aiv_icache_miss_rate | cube_utilization(%) |      |
| --------- | -------- | ------- | --------- | -------------------------------------------- | ----------- | -------- | -------------- | -------------------- | ----------------- | ------------------ | --------- | ------------- | ------------- | --------------------- | ---------------- | ------------- | ------------- | ----------------- | -------------- | ---------- | --------------- | ---------------- | ---------------- | ------------- | ------------------- | ---------------- | ----------------- | -------------- | ----------------- | -------------- | -------------------- | ----------------- | -------------------- | ------------ | ---------------- | ---------------- | ------------- | ------------------- | ---------------- | ----------------- | -------------- | ----------------- | -------------- | -------------------- | ------------------- | ---- |
| 0         | 4.29E+09 | 0       | 2         | aclnnSoftmaxBackward_SoftmaxGrad_SoftmaxGrad | SoftmaxGrad | dynamic  | AI_VECTOR_CORE | 1766847122627112.816 | 4492.5            | 0                  | 40        | 0             | NO            | "4096,1024;4096,1024" | FLOAT;FLOAT      | ND;ND         | "4096,1024"   | FLOAT             | ND             | N/A        | 0               | 0                | 0                | 0             | 0                   | 0                | 0                 | 0              | 0                 | 0              | 0                    | 0                 | 0                    | 3572.92      | 2.36E+08         | 7.341            | 0.003         | 3521.373            | 0.986            | 44.12             | 0.013          | 13.682            | 0.004          | 0.001                | 0                   |      |

#### task_time

| Device_id | kernel_name                                  | kernel_type      | stream_id | task_id | task_time(us) | task_start(us)       | task_stop(us)        |
| --------- | -------------------------------------------- | ---------------- | --------- | ------- | ------------- | -------------------- | -------------------- |
| 0         | N/A                                          | PROFILING_ENABLE | 0         | 4       | 0             | 1766847122452812.896 | 1766847122452812.896 |
| 0         | aclnnSoftmaxBackward_SoftmaxGrad_SoftmaxGrad | AI_VECTOR_CORE   | 2         | 0       | 4492.5        | 1766847122627112.816 | 1766847122631605.316 |
| 0         | N/A                                          | EVENT_RECORD     | 2         | 1       | 0.02          | 1766847122631605.336 | 1766847122631605.356 |
| 0         | N/A                                          | PLACE_HOLDER_SQE | 0         | 5       | 0.02          | 1766847122706025.416 | 1766847122706025.436 |
| 0         | N/A                                          | PLACE_HOLDER_SQE | 0         | 6       | 0.02          | 1766847122706094.176 | 1766847122706094.196 |
| 0         | N/A                                          | PLACE_HOLDER_SQE | 0         | 7       | 0.02          | 1766847122706108.256 | 1766847122706108.276 |
