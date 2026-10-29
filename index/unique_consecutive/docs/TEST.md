# UniqueConsecutive Golden/ACLNN/E2E 通路补齐 — 测试设计

> 真值源：REQUIREMENTS.md（参考域）、DESIGN.md（机制决策）。本文档定义用例矩阵与验证执行步骤。

## 1. 用例矩阵总览

| 入口 | 文件 | 用例组 | 数量（约） | 目标 |
|------|------|--------|-----------|------|
| Kernel | ttk_kernel_unique_consecutive_st.csv（现有，不动） | 回归抽样 | 80 条存量，抽样重跑 | 数值行为不回归 |
| ACLNN | ttk_aclnn_unique_consecutive_st.csv（新增） | A/B/C | ~28 | GOLDEN.01/13 |
| E2E | ttk_torch_eager_unique_consecutive.csv（新增） | D/E | ~26 | GOLDEN.01/13 |

## 2. ACLNN 用例清单

张量顺序（C header）：`self, valueOut, inverseOut, countsOut`；`output_tensor_indexes="(1,2,3)"`。

### A 组 — AiCore 派发域（本目录 kernel，dim=1000，returnInverse=False）

| 用例名 | dtype(self/valueOut) | inverse/counts dtype | shape(self) | 容量(value/inverse/counts) | returnCounts | 备注 |
|--------|---------------------|---------------------|-------------|---------------------------|--------------|------|
| uc_aclnn_i8_counts | int8 | int64 | (37,) | (37,)/(37,)/(37,) | True | 基础 |
| uc_aclnn_i16_counts | int16 | int64 | (513,) | 同 N | True | 513 跨界 |
| uc_aclnn_i32_counts | int32 | int64 | (1025,) | 同 N | True | 1025 跨界 |
| uc_aclnn_i64_counts | int64 | int64 | (65,) | 同 N | True | |
| uc_aclnn_i64_largeint | int64 | int64 | (8,) | 同 N | True | large_integer 模式（>2^53） |
| uc_aclnn_u8_counts | uint8 | int64 | (255,) | 同 N | True | |
| uc_aclnn_u16_counts | uint16 | int64 | (513,) | 同 N | True | |
| uc_aclnn_u32_counts | uint32 | int64 | (1025,) | 同 N | True | |
| uc_aclnn_u64_counts | uint64 | int64 | (65,) | 同 N | True | |
| uc_aclnn_u64_largeint | uint64 | int64 | (8,) | 同 N | True | large_integer 模式 |
| uc_aclnn_f16_counts | float16 | int64 | (129,) | 同 N | True | |
| uc_aclnn_f16_nan | float16 | int64 | (12,) | 同 N | True | nan_seg 模式 |
| uc_aclnn_bf16_counts | bfloat16 | int64 | (33,) | 同 N | True | |
| uc_aclnn_bf16_zero | bfloat16 | int64 | (10,) | 同 N | True | signed_zero 模式 |
| uc_aclnn_f32_counts | float32 | int64 | (517,) | 同 N | True | |
| uc_aclnn_f32_zero | float32 | int64 | (10,) | 同 N | True | signed_zero 模式 |
| uc_aclnn_f32_nan | float32 | int64 | (12,) | 同 N | True | nan_seg 模式 |
| uc_aclnn_i8_values | int8 | int64 | (37,) | 同 N | False | 关闭 counts（值输出） |
| uc_aclnn_bf16_values | bfloat16 | int64 | (33,) | 同 N | False | |
| uc_aclnn_i64_values | int64 | int64 | (65,) | 同 N | False | |
| uc_aclnn_rank2_counts | int32 | int64 | (6,7) | (42,)/(42,)/(42,) | True | 多维展平 |
| uc_aclnn_i32c32_counts | int32 | int32 | (1025,) | 同 N | True | out_idx=INT32 分支 |
| uc_aclnn_i64c32_counts | int64 | int32 | (65,) | 同 N | True | 同上 |
| uc_aclnn_empty_bf16 | bfloat16 | int64 | (0,) | (0,)/(0,)/(0,) | True | 空输入 |
| uc_aclnn_empty_i64 | int64 | int64 | (0,) | 同 | True | 空输入 |

### B 组 — AICPU 派发（属性扩展；单列归属，不属本 kernel 交付域）

| 用例名 | dtype | 属性 | 说明 |
|--------|-------|------|------|
| uc_aclnn_inv_flatten | int64 | returnInverse=True, dim=1000 | flatten+inverse |
| uc_aclnn_inv_counts | int64 | returnInverse=True, returnCounts=True, dim=1000 | 全开 |
| uc_aclnn_dim0 | float32 | dim=0 | 指定 dim (3,5) |
| uc_aclnn_dim1 | int64 | dim=1 | 指定 dim (4,9) |
| uc_aclnn_dim_neg | float32 | dim=-1 | 负 dim (2,3,4) |
| uc_aclnn_dim_inv_counts | float32 | returnInverse=True, returnCounts=True, dim=1 | 组合 |

### C 组 — AICPU 派发（dtype 扩展；记录实际支持）

| 用例名 | dtype | 属性 |
|--------|-------|------|
| uc_aclnn_f64 | float64 | dim=1000, counts |
| uc_aclnn_bool | bool | dim=1000, counts |
| uc_aclnn_c64 | complex64 | dim=1000, counts |
| uc_aclnn_c128 | complex128 | dim=1000, counts |

## 3. E2E 用例清单（api_name=torch.unique_consecutive）

### D 组 — dtype 域与开关组合（dim=None）

| 用例名 | dtype | return_inverse | return_counts | 备注 |
|--------|-------|----------------|---------------|------|
| uc_e2e_i8_all | int8 | True | True | |
| uc_e2e_i16_all | int16 | True | True | |
| uc_e2e_i32_all | int32 | True | True | |
| uc_e2e_i64_all | int64 | True | True | |
| uc_e2e_i64_largeint | int64 | False | True | large_integer 模式 |
| uc_e2e_u8_all | uint8 | True | True | |
| uc_e2e_u16_all | uint16 | True | True | |
| uc_e2e_u32_all | uint32 | True | True | |
| uc_e2e_u64_all | uint64 | True | True | |
| uc_e2e_u64_largeint | uint64 | False | True | large_integer 模式 |
| uc_e2e_f16_all | float16 | True | True | |
| uc_e2e_f16_nan | float16 | False | True | nan_seg 模式 |
| uc_e2e_bf16_all | bfloat16 | True | True | |
| uc_e2e_bf16_zero | bfloat16 | False | True | signed_zero 模式 |
| uc_e2e_f32_all | float32 | True | True | |
| uc_e2e_f32_nan | float32 | False | True | nan_seg 模式 |
| uc_e2e_f32_zero | float32 | False | True | signed_zero 模式 |
| uc_e2e_i64_values | int64 | False | False | 单返回（结构对齐） |
| uc_e2e_i64_inv | int64 | True | False | 双返回 |
| uc_e2e_i64_counts | int64 | False | True | 双返回 |
| uc_e2e_empty_i64 | int64 | True | True | 空输入 (0,) |
| uc_e2e_order_i32 | int32 | True | True | order_pattern 模式（非相邻重复） |

### E 组 — dim 指定（NPU 分支派发核对）

| 用例名 | dtype | dim | shape |
|--------|-------|-----|-------|
| uc_e2e_dim0_f32 | float32 | 0 | (3,5) |
| uc_e2e_dim1_i64 | int64 | 1 | (4,9) |
| uc_e2e_dim_neg_f32 | float32 | -1 | (2,3,4) |
| uc_e2e_dim1_inv_counts_f32 | float32 | 1 | (4,9)，全开关 |

## 4. 验证执行步骤（证据要求）

| 步骤 | 命令/方法 | 通过判据 | 证据 |
|------|----------|---------|------|
| V1 CPU 数学验证 | 独立脚本：手算样例集（[1,1,2,2,1]；NaN 段；±0；大整数；空输入）核对共享核心 + torch 官方对照 | 全部一致 | docs/verification/V1_cpu_math.md + 脚本输出 |
| V2 Loader 验证 | `get_spec_attr` 三 key × {golden,tolerance,third_party,customize_inputs} | 全命中 | docs/verification/V2_loader.md |
| V3 CSV 校验 | `ttk aclnn/e2e -i <csv> --validate` | 全用例合法 | 命令输出 |
| V4 ACLNN golden 自检 | `ttk aclnn ... --no-prof`（生成 golden 不上 NPU） | golden 生成无异常 | 命令输出 |
| V5 NPU Kernel 回归 | `ttk kernel -i 现有 csv -t <抽样>` | PASS 不回归 | 执行日志 |
| V6 NPU ACLNN | `ttk aclnn -i 新 csv` | A 组逐输出 binary_equal PASS；B/C 组记录派发与结果 | 执行日志+派发记录 |
| V7 NPU E2E | `ttk e2e -i 新 csv` | D/E 组逐输出 PASS（不支持组合记录原因） | 执行日志 |
| V8 third_party CPU 直调 | 竞品类本机实例化调用 vs torch 官方 | 数值一致 | docs/verification/V8_thirdparty_cpu.md |
| V9 比较器自检 | 对 V6/V7 通过用例的 golden 加扰动/删/换输出 | 必须 FAIL | docs/verification/V9_negative.md |

## 5. spec.yaml 测试映射

本任务无独立 spec.yaml（非算子功能开发）；dtype/边界/tolerance 真值源 = REQUIREMENTS.md §4/§7（由 Kernel def.cpp/tiling 与 ACLNN/E2E 公开接口交叉核实），TEST.md 用例矩阵与其一一对应：
- dtype 11 种（A/D 组全覆盖）← Kernel OpDef DataTypeXY 去重
- 边界：空输入（A/D 组）、NaN/±0（模式化用例）、大整数（i64/u64 >2^53）、非相邻重复（order_pattern）
- tolerance：binary_equal 全 dtype（DESIGN §2.3）
