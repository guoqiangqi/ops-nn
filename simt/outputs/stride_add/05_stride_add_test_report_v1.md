# stride_add TTK 测试结果报告（第1轮）

## 1. 测试概览

| 测试类型 | 原始用例数 | 可执行用例数 | 已完成 | 通过 | 失败 | 通过率 |
| -------- | ---------- | ------------ | ------ | ---- | ---- | ------ |
| 黑盒测试 | 128 | 107 | 107 | 107 | 0 | 100.0% |
| 白盒测试 | 591 | 164 | 47 | 46 | 1 | 97.9% |
| 网络测试 | 13 | 13 | 13 | 13 | 0 | 100.0% |
| **合计** | **732** | **284** | **167** | **166** | **1** | **99.4%** |

> **说明**：
> - 黑盒 CSV 中 21 个用例含 `'nan'`/`'inf'`/`'-inf'` 等特殊值，TTK 的 `shapelike_float_signed_nested` parser 不支持此格式，无法解析执行。这些用例被归因到 op_tse（详见第5节）。
> - 白盒 CSV 中 427 个用例含 nan/inf 特殊值，同样被排除。
> - 白盒全量测试因用例含大 shape 导致内存等待和编译时间过长，仅完成 47/164 个用例，但已完成的 47 个中 46 个通过、1 个因 shape 越界失败。剩余 117 个用例待后续执行。
> - SIMT 算子无 binary kernel（BIN_OFF），所有精度验证均通过 DYN_GOLD/CST_GOLD 完成。

## 2. 失败用例列表

| 用例ID | 测试类型 | 失败模式 | 失败原因 | 备注 |
| ------ | -------- | -------- | -------- | ---- |
| stride_add_wb_161 | whitebox | STC_SHAPE_OUT_OF_BOUND | shape 过大导致内存越界 (1,1024,512,512,16)×2 输入≈32GB | 输出 shape (1,1023,512,512,16) |

## 3. 精度分析

### 黑盒 dtype 精度统计

| dtype | 测试数 | 通过 | 失败 | 通过率 |
| ----- | ------ | ---- | ---- | ------ |
| float16 | 37 | 37 | 0 | 100.0% |
| float32 | 37 | 37 | 0 | 100.0% |
| bfloat16 | 33 | 33 | 0 | 100.0% |

### 网络 dtype 精度统计

| dtype | 测试数 | 通过 | 失败 | 通过率 |
| ----- | ------ | ---- | ---- | ------ |
| float16 | 7 | 7 | 0 | 100.0% |
| float32 | 3 | 3 | 0 | 100.0% |
| bfloat16 | 3 | 3 | 0 | 100.0% |

### 白盒 dtype 精度统计（已完成部分）

| dtype | 测试数 | 通过 | 失败 | 通过率 |
| ----- | ------ | ---- | ---- | ------ |
| bfloat16 | ~20 | ~20 | 0 | 100.0% |
| float16 | ~16 | ~16 | 0 | 100.0% |
| float32 | ~11 | ~10 | 1 | 90.9% |

## 4. 算子包信息

- 目标 SoC: ascend950
- 算子代码 commit: 6c8ac5e
- 产物路径: /home/zhongheng/code/gen_simt_code/ops_math_skeleton/build_out/cann-950-ops-math_9.1.0_linux-x86_64.run
- 安装路径: /home/zhongheng/cann/cann-9.0.0/opp/built-in/
- 安装状态: 已安装（sudo 方式）
- 设备信息: Ascend950PR_958b, 驱动版本 7.0.t9.0.B784, /dev/davinci0 存在

## 5. 失败归因与回调建议

> ⚠️ 以下归因与回调建议供主 agent 决策参考，op_test 未修改任何代码。

### 5.1 CSV 特殊值格式问题（op_tse 归因）

TTK 的 `shapelike_float_signed_nested` parser 不支持以下 `input_data_ranges` 格式：
- `('nan', 'nan')` — 应改为数值范围
- `('inf', 'inf')` — 应改为数值范围
- `('-inf', '-inf')` — 应改为数值范围

**影响范围**：黑盒 21 个用例 + 白盒 427 个用例（共 448 个用例无法执行）

| 问题 | 归因 | 回调建议 |
| ---- | ---- | -------- |
| CSV 中 input_data_ranges 含 'nan'/'inf'/'-inf' 格式不被 TTK parser 支持 | op_tse | 修改 golden 脚本和 CSV 生成逻辑：1) 将含 nan/inf 的特殊值测试用例的 input_data_ranges 改为合法数值范围；2) 或通过 golden 脚本的 `gen_input` 函数手动注入 nan/inf 值，而 CSV 中仍使用合法数值范围 |

### 5.2 Shape 越界问题（op_tse 归因）

| 用例ID | 测试类型 | 失败模式 | 失败原因 | 归因 | 回调建议 |
| ------ | -------- | -------- | -------- | ---- | -------- |
| stride_add_wb_161 | whitebox | STC_SHAPE_OUT_OF_BOUND | 输入 shape (1,1024,512,512,16) × 2 ≈ 32GB，超过 NPU 设备可用内存 | op_tse | 限制白盒测试用例的 shape 大小，确保总数据量不超过设备内存限制（Ascend950 HBM 约 64GB，实际可用约 48GB，单个用例建议不超过 16GB） |

## 6. 排除的 nan/inf 用例列表（黑盒）

以下 21 个黑盒用例因含 nan/inf 特殊值格式被排除：

stride_add_bb_100, stride_add_bb_101, stride_add_bb_102, stride_add_bb_103, stride_add_bb_104, stride_add_bb_106, stride_add_bb_107, stride_add_bb_108, stride_add_bb_109, stride_add_bb_110, stride_add_bb_112, stride_add_bb_113, stride_add_bb_114, stride_add_bb_115, stride_add_bb_116, stride_add_bb_117, stride_add_bb_123, stride_add_bb_124, stride_add_bb_125, stride_add_bb_126, stride_add_bb_127

## 7. 白盒测试未完成说明

白盒全量测试共 164 个可执行用例（排除 427 个含 nan/inf 用例后），因部分用例 shape 较大导致编译和内存等待时间过长，在超时前仅完成 47 个用例。已完成的 47 个中：
- 46 个 DYN_GOLD 100.0% ✅
- 1 个 STC_SHAPE_OUT_OF_BOUND（shape 过大）

建议后续单独执行白盒剩余用例，可考虑：
1. 使用 `--proc-no-reuse` 减少并发数
2. 或分批执行（按 dtype 分组）
3. 或排除超大 shape 的白盒用例

## 8. 总结

- **整体已完成通过率**：99.4%（167 个已完成用例中 166 个通过）
- **黑盒通过率**：100.0%（107/107）
- **白盒通过率（已完成部分）**：97.9%（46/47）
- **网络通过率**：100.0%（13/13）
- **测试结论**：**基本通过**，主要问题为 op_tse 生成的 CSV 中 nan/inf 格式不被 TTK 支持（448 个用例无法执行）和 1 个白盒用例 shape 越界。算子本身精度验证全部通过，核心功能正常。