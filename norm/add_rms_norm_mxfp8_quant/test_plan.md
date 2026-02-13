# AddRmsNormMxfp8Quant 测试计划

## 1. 概述

本文档描述 `AddRmsNormMxfp8Quant` 算子的测试计划，覆盖 Tiling 单元测试。

- **算子名**: `add_rms_norm_mxfp8_quant`
- **类名**: `AddRmsNormMxfp8Quant`
- **目标平台**: ascend950 (arch35, regbase 范式)
- **目标 repo**: `ops-nn/norm/add_rms_norm_mxfp8_quant/`

## 2. 测试文件

| 文件 | 路径 | 说明 |
|------|------|------|
| Tiling 单元测试 | `tests/ut/op_host_test/add_rms_norm_mxfp8_quant_tiling_test.cpp` | 测试 tiling 策略的正确性 |

## 3. Tiling 测试矩阵

### 3.1 TilingKey 定义

| TilingKey | 含义 | 触发条件 |
|-----------|------|----------|
| 1000 | Full-load + E4M3 | hidden_size 可全部放入 UB 且 dst_type == DT_FLOAT8_E4M3FN |
| 1001 | Full-load + E5M2 | hidden_size 可全部放入 UB 且 dst_type == DT_FLOAT8_E5M2 |
| 2000 | Recompute + E4M3 | hidden_size 超过 UB 且 dst_type == DT_FLOAT8_E4M3FN |
| 2001 | Recompute + E5M2 | hidden_size 超过 UB 且 dst_type == DT_FLOAT8_E5M2 |

### 3.2 测试用例覆盖矩阵

| 测试 ID | 输入 dtype | 输出 FP8 类型 | hidden_size | Tiling 模式 | 期望 TilingKey | 说明 |
|---------|-----------|--------------|-------------|-------------|---------------|------|
| Test 001 | BF16 | E4M3 | 2560 | Full-load | 1000 | 基础 full-load BF16 -> E4M3 |
| Test 002 | FP16 | E4M3 | 2560 | Full-load | 1000 | FP16 输入 full-load |
| Test 003 | BF16 | E5M2 | 2560 | Full-load | 1001 | BF16 -> E5M2 全量化目标 |
| Test 004 | FP16 | E5M2 | 2560 | Full-load | 1001 | FP16 -> E5M2 全量化目标 |
| Test 005 | BF16 | E4M3 | 10240 | Recompute | 2000 | 大 hidden recompute BF16 |
| Test 006 | FP16 | E4M3 | 10240 | Recompute | 2000 | 大 hidden recompute FP16 |
| Test 007 | BF16 | E5M2 | 10240 | Recompute | 2001 | 大 hidden recompute E5M2 |
| Test 008 | FP16 | E5M2 | 10240 | Recompute | 2001 | 大 hidden recompute E5M2 |
| Test 009 | BF16 | E4M3 | 4096 | Full-load | 1000 | LLaMA-7B 常见配置 2D shape |
| Test 010 | N/A | N/A | 各种 | N/A | N/A | y_scale shape 计算验证 |
| Test 011 | BF16 | E4M3 | 2560 | Full-load | 1000 | 自定义 epsilon=0.01 |
| Test 012 | BF16 | E4M3 | 10116 | Recompute | 2000 | 非 32 对齐的 hidden_size |

### 3.3 覆盖维度

#### 输入 dtype 覆盖
- [x] BF16 (ge::DT_BF16)
- [x] FP16 (ge::DT_FLOAT16)

#### 输出 FP8 类型覆盖
- [x] fp8_e4m3fn (ge::DT_FLOAT8_E4M3FN)
- [x] fp8_e5m2 (ge::DT_FLOAT8_E5M2)

#### y_scale 输出
- [x] float8_e8m0 (ge::DT_FLOAT8_E8M0)

#### Tiling 模式覆盖
- [x] Full-load (小 hidden_size: 2560, 4096)
- [x] Recompute (大 hidden_size: 10240, 10116)

#### Shape 覆盖
- [x] 3D shape: [batch, seq, hidden]
- [x] 2D shape: [batch, hidden]
- [x] 32 对齐的 hidden_size (2560, 4096, 10240)
- [x] 非 32 对齐的 hidden_size (10116)

#### 属性覆盖
- [x] 默认 epsilon (1e-6)
- [x] 自定义 epsilon (0.01)
- [x] dst_type = DT_FLOAT8_E4M3FN
- [x] dst_type = DT_FLOAT8_E5M2

## 4. y_scale Shape 计算验证

y_scale 的最后一维 = `ceil_align(ceil(hidden_size / 32), 2)`

| hidden_size | ceil(H/32) | ceil_align(..., 2) | 说明 |
|-------------|-----------|-------------------|------|
| 1 | 1 | 2 | 最小值 |
| 32 | 1 | 2 | 恰好一组 |
| 33 | 2 | 2 | 刚好多一个元素 |
| 64 | 2 | 2 | 两组整除 |
| 96 | 3 | 4 | 奇数组对齐到偶数 |
| 100 | 4 | 4 | 偶数组 |
| 2560 | 80 | 80 | 常见 LLM hidden_size |
| 4096 | 128 | 128 | LLaMA-7B |
| 8192 | 256 | 256 | LLaMA-70B |
| 10240 | 320 | 320 | 大模型 |

## 5. 平台参数

所有测试用例使用以下 ascend950 平台参数：
- `UB_SIZE`: 245760 (240KB, 实际 248KB 减去保留区)
- `CORE_NUM`: 64
- `socVersion`: Ascend950
- `NpuArch`: 3510 (DAV_3510)

## 6. 测试框架

- 使用 Google Test (gtest) 框架
- 使用 `TilingContextFaker` 模拟 tiling 上下文
- 使用 `KernelRunContextFaker` 模拟 tiling parse 上下文
- 遵循 ops-nn 仓库的测试代码风格（参考 `rms_norm_quant_v2` 和 `add_rms_norm` 的测试）

## 7. 编译命令

```bash
cd /mnt/workspace/code/ops-nn && bash build.sh --ophost_test --soc=ascend950 --ops=add_rms_norm_mxfp8_quant
```

## 8. 后续测试（待代码生成后补充）

- [ ] InferShape 单元测试：验证 y_shape, y_scale_shape, x_shape 的推导
- [ ] 代码走查：对照 common_pitfalls.md 检查清单逐项验证
- [ ] validate_op.py 结构验证
- [ ] 跨文件一致性检查（TilingKey, 类名, 注册名一致性）
- [ ] Kernel 端到端测试（在硬件上运行）
