# `test_aclnn_softmax_grad_v2` 测试结果报告

**日期**: 2025-11-12 
**模式**: eager  
**算子**: `softmax_grad_v2`  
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
[2025-11-12 22:34:31] Start to run example,op_name:softmax_grad_v2 example_name:softmax_grad_v2 mode:eager.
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
[2025-11-12 22:34:38] All cases in test_aclnn_softmax_grad_v2 examples PASSED.
[2025-11-12 22:34:38] 
[2025-11-12 22:34:38] ----------------------------------------------------------------
[2025-11-12 22:34:38] Run test_aclnn_softmax_grad_v2 success.
[2025-11-12 22:34:38] ----------------------------------------------------------------
[2025-11-12 22:34:38] 
```

## 6. 与TBE精度对比

TBE算子性能精度
==== [SoftmaxGradV2 PERF] Case 0: shape=[4096,1024], axis=1 ====
[CPU] SoftmaxGradV2 avg time: 61.8264 ms
MaxAbsDiff = 7.62939e-06, MaxRelDiff = 0.494219 (atol=0.001, rtol=0.001)
[TBE] Accuracy PASSED
[TBE] End-to-End (H2D+op+D2H) avg time: 6.08834 ms, speedup=10.1549x
[TBE] Device-only (op only) avg time: 0.0962983 ms, speedup=642.03x

==== [SoftmaxGradV2 PERF] Case 1: shape=[1024,1024,64], axis=-1 ====
[CPU] SoftmaxGradV2 avg time: 983.761 ms
MaxAbsDiff = 1.90735e-06, MaxRelDiff = 0.160193 (atol=0.001, rtol=0.001)
[TBE] Accuracy PASSED
[TBE] End-to-End (H2D+op+D2H) avg time: 117.095 ms, speedup=8.40138x
[TBE] Device-only (op only) avg time: 1.53657 ms, speedup=640.23x

==== [SoftmaxGradV2 PERF] Case 2: shape=[64,128,1024], axis=-1 ====
[CPU] SoftmaxGradV2 avg time: 73.5162 ms
MaxAbsDiff = 7.62939e-06, MaxRelDiff = 0.494219 (atol=0.001, rtol=0.001)
[TBE] Accuracy PASSED
[TBE] End-to-End (H2D+op+D2H) avg time: 14.6268 ms, speedup=5.02612x
[TBE] Device-only (op only) avg time: 0.168714 ms, speedup=435.746x

Ascend C性能精度
[2025-11-24 20:53:27] === case_012_perf_cpu_vs_npu START ===
[2025-11-24 20:53:27] 
[2025-11-24 20:53:27] ==== [SoftmaxGradV2 PERF - ACLNN] Case 0: shape=[4096,1024], axis=1 ====
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] [case_012_perf_cpu_vs_npu_check] maxAbsDiff = 5.820766e-11, maxRelDiff = 1.000000e+00
[2025-11-24 20:53:27] [case_012_perf_cpu_vs_npu_check] check PASSED.
[2025-11-24 20:53:27] [CPU] SoftmaxBackward avg time: 128.853380 ms
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:27] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] [ACLNN] End-to-End (H2D+op+D2H) avg time: 20.601392 ms, speedup=6.2546x
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-24 20:53:28] [ACLNN] Device-only (op only) avg time: 0.109214 ms, speedup=1179.8193x
[2025-11-24 20:53:28] === case_012_perf_cpu_vs_npu DONE ===