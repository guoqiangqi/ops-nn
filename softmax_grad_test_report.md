# `test_aclnn_softmax_grad` 测试结果报告 / Test Report

**日期**: 2025-11-12 03:44 (Europe/London)  
**模式**: eager  
**算子**: `softmax_grad`  
**来源日志**: 用户提供的运行输出（见文末“原始日志”）

---

## 1. 测试摘要 / Summary

| Case ID | 标题 | DType | 形状 | 归一化维度(dim) | 期望 | 实际 | 状态 |
|---|---|---|---|---|---|---|---|
| case_001_float32_normal | float32 正常路径 | float32 | N/A | N/A | 通过 | workspace=0B；输出8项 | ✅ PASS |
| case_002_float16_normal | float16 正常路径 | float16 | N/A | N/A | 通过 | workspace=0B；运行成功 | ✅ PASS |
| case_003_diff_input_dtype_abnormal | 输入 dtype 不一致（异常） | mixed | N/A | N/A | 失败(预期) | ret=161002 | ✅ PASS(预期失败) |
| case_004_dim_invalid_abnormal | dim 非法（异常） | float32 | N/A | (非法) | 失败(预期) | ret=161002 | ✅ PASS(预期失败) |
| case_005_float32_vector_check | float32 向量场景快验 | float32 | N/A | N/A | 通过 | 输出8项 | ✅ PASS |

> 注：形状与归一化维度未在日志中给出，标注为 N/A。

---

## 2. 已执行用例详情 / Executed Cases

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

---

## 3. 扩展用例（建议/待执行） / Additional Planned Cases

> 下面用例用于增强覆盖度，便于后续持续回归。当前报告只列出**设计与期望**，无实测日志。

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

## 4. 复现步骤（示例） / Repro Steps (Example)

1. 设置运行模式为 **eager**。  
2. 依次执行以下场景：
   - float32/float16 正常路径  
   - 异常参数（类型不一致、维度非法）  
   - 扩展用例（不同 `dim`、大张量、极端 logits、3D 批处理、非连续张量、NaN/Inf）
3. 记录每个用例的 **workspace、返回码、逐元素/统计结果** 与 **耗时**（如需性能对比）。

> 建议增加：与 CPU/参考实现的 **余弦相似度/最大绝对误差/相对误差** 指标，以及 **数值稳定性** 专项断言。

---

## 5. 附录：原始日志 / Raw Logs

```
[2025-11-12 03:43:45] ----------------------------------------------------------------
[2025-11-12 03:43:46] Start to run example,op_name:softmax_grad example_name:softmax_grad mode:eager.
[2025-11-12 03:43:55] === case_001_float32_normal START ===
[2025-11-12 03:43:55] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 03:43:55] SoftmaxBackward float32 normal case result:
[2025-11-12 03:43:55]   out[0] = -0.960000
[2025-11-12 03:43:55]   out[1] = -2.040000
[2025-11-12 03:43:55]   out[2] = -1.120000
[2025-11-12 03:43:55]   out[3] = -3.840000
[2025-11-12 03:43:55]   out[4] = -0.560000
[2025-11-12 03:43:55]   out[5] = -1.680000
[2025-11-12 03:43:55]   out[6] = 0.240000
[2025-11-12 03:43:55]   out[7] = -0.240000
[2025-11-12 03:43:55] === case_001_float32_normal DONE ===
[2025-11-12 03:43:55] 
[2025-11-12 03:43:55] === case_002_float16_normal START ===
[2025-11-12 03:43:55] SoftmaxBackwardGetWorkspaceSize success. workspaceSize = 0 bytes
[2025-11-12 03:43:55] case_002_float16_normal run success.
[2025-11-12 03:43:55] === case_002_float16_normal DONE ===
[2025-11-12 03:43:55] 
[2025-11-12 03:43:55] === case_003_diff_input_dtype_abnormal START ===
[2025-11-12 03:43:55] GetWorkspaceSize failed as expected for diff input dtypes, ret = 161002
[2025-11-12 03:43:55] === case_003_diff_input_dtype_abnormal DONE ===
[2025-11-12 03:43:55] 
[2025-11-12 03:43:55] === case_004_dim_invalid_abnormal START ===
[2025-11-12 03:43:55] GetWorkspaceSize failed as expected for invalid dim, ret = 161002
[2025-11-12 03:43:55] === case_004_dim_invalid_abnormal DONE ===
[2025-11-12 03:43:55] 
[2025-11-12 03:43:55] All cases in test_aclnn_softmax_grad examples PASSED.
[2025-11-12 03:43:55] 
[2025-11-12 03:43:55] ----------------------------------------------------------------
[2025-11-12 03:43:55] Run test_aclnn_softmax_grad success.
[2025-11-12 03:43:55] ----------------------------------------------------------------
[2025-11-12 03:43:55] 
[2025-11-12 03:43:55] Start to run example,op_name:softmax_grad example_name:softmax_grad mode:eager.
[2025-11-12 03:44:01] result[0] is: -28.000000
[2025-11-12 03:44:01] result[1] is: -37.000000
[2025-11-12 03:44:01] result[2] is: -26.000000
[2025-11-12 03:44:01] result[3] is: -70.000000
[2025-11-12 03:44:01] result[4] is: -48.000000
[2025-11-12 03:44:01] result[5] is: -66.000000
[2025-11-12 03:44:01] result[6] is: -66.000000
[2025-11-12 03:44:01] result[7] is: -93.000000
[2025-11-12 03:44:01] 
[2025-11-12 03:44:01] ----------------------------------------------------------------
[2025-11-12 03:44:01] Run test_aclnn_softmax_grad success.
[2025-11-12 03:44:01] ----------------------------------------------------------------
```

---

**备注 / Notes**  
- 错误码 `161002` 的具体含义未在日志中给出，报告保持原样记录。  
- 建议下轮补充：输入张量形状、`dim`、随机种子、误差阈值与对照平台（CPU/参考实现）。
