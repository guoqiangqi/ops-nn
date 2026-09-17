# fused_linear_cross_entropy_loss_grad 黑盒执行清单

> 生成日期: 2026-07-22 | 迭代: 1 (C++ ST 测试) | 平台: A5 (ascend950/arch35)

## 1. 测试工程概览

| 项目 | 内容 |
|------|------|
| 算子名称 | `fused_linear_cross_entropy_loss_grad` |
| ACLNN 接口名 | `aclnnFusedLinearCrossEntropyLossGrad` |
| 测试文件 | `tests/st/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp` |
| 构建配置 | `tests/st/CMakeLists.txt` |
| 执行脚本 | `tests/st/run.sh` |
| 测试模式 | Mock (CPU golden) / Real (NPU + golden 比对) |
| 精度标准 | FP16: rtol=atol=1e-3; BF16: rtol=atol=1e-2 (来源: spec.yaml) |

## 2. L0 测试用例清单 (31 条)

### 2.1 dtype 矩阵覆盖 (L0_001~L0_016, 16 条)

8 组 dtype × 2 分支全覆盖:

| 用例 | 分支 | in/weight dtype | targetMask dtype | maskedTarget dtype | BT | V | H |
|------|------|-----------------|------------------|-------------------|-----|-----|-----|
| L0_001 | 高性能 | BF16 | BOOL | INT64 | 64 | 512 | 256 |
| L0_002 | 高性能 | BF16 | UINT8 | INT64 | 64 | 512 | 256 |
| L0_003 | 高性能 | FP16 | BOOL | INT64 | 64 | 512 | 256 |
| L0_004 | 高性能 | FP16 | UINT8 | INT64 | 64 | 512 | 256 |
| L0_005 | 高性能 | BF16 | BOOL | INT32 | 64 | 512 | 256 |
| L0_006 | 高性能 | BF16 | UINT8 | INT32 | 64 | 512 | 256 |
| L0_007 | 高性能 | FP16 | BOOL | INT32 | 64 | 512 | 256 |
| L0_008 | 高性能 | FP16 | UINT8 | INT32 | 64 | 512 | 256 |
| L0_009 | 省显存 | BF16 | BOOL | INT64 | 64 | 512 | 256 |
| L0_010 | 省显存 | BF16 | UINT8 | INT64 | 64 | 512 | 256 |
| L0_011 | 省显存 | FP16 | BOOL | INT64 | 64 | 512 | 256 |
| L0_012 | 省显存 | FP16 | UINT8 | INT64 | 64 | 512 | 256 |
| L0_013 | 省显存 | BF16 | BOOL | INT32 | 64 | 512 | 256 |
| L0_014 | 省显存 | BF16 | UINT8 | INT32 | 64 | 512 | 256 |
| L0_015 | 省显存 | FP16 | BOOL | INT32 | 64 | 512 | 256 |
| L0_016 | 省显存 | FP16 | UINT8 | INT32 | 64 | 512 | 256 |

### 2.2 极端输入 (L0_017~L0_019, 3 条)

| 用例 | 场景 | 预期 | spec extreme_inputs |
|------|------|------|---------------------|
| L0_017 | grad 全零 | zero_grad_propagation (输出全零) | grad all zeros |
| L0_018 | grad 全一 | matches_oracle (正常计算) | grad all ones |
| L0_019 | softmax 含 NaN | produces_nan (输出含 NaN) | softmax contains NaN |

### 2.3 边界条件正常路径 (L0_020~L0_022, 3 条)

| 用例 | 场景 | shape 特征 | spec boundary_condition |
|------|------|-----------|------------------------|
| L0_020 | BT=1 (最小 batch) | grad=[1], input=[1,128], weight=[128,128] | BT=1 |
| L0_021 | V=128 (最小词表) | weight=[128,256] | V=128 |
| L0_022 | grad 广播 (size-1) | grad=[1], input=[4,256], weight=[128,256] | broadcast_with_size_one |

### 2.4 特殊值覆盖 (L0_023~L0_029, 7 条)

| 用例 | 特殊值 | 分支 | shape |
|------|--------|------|-------|
| L0_023 | grad=Inf, input=Inf, logitsMax=Inf | 高性能 | 8×512×256 |
| L0_024 | grad=-Inf, input=-Inf, logitsMax=-Inf | 省显存 | 16×1024×512 |
| L0_025 | grad=NaN, input=NaN, weight=NaN, softmax=-Inf | 高性能 | 32×2048×1024 |
| L0_026 | grad=+0, input=+0, weight=+0 | 省显存 | 64×4096×2048 |
| L0_027 | grad=-0, input=-0, weight=-0 | 高性能 | 128×8192×4096 |
| L0_028 | input/weight=±65504 (FP16 max) | 省显存 | 256×16384×16 |
| L0_029 | input/weight=±3.389e38 (BF16 max) | 高性能 | 512×128×32 |

### 2.5 可选 tensor exist=False (L0_030~L0_031, 2 条)

| 用例 | 省略的 tensor | 分支 | 说明 |
|------|-------------|------|------|
| L0_030 | logitsMaxOptional | 高性能 | softmax 非空, logitsMax=nullptr |
| L0_031 | sumExpLogitsOptional | 高性能 | softmax 非空, sumExpLogits=nullptr |

## 3. CPU Golden 自测 (3 项)

| 自测 | 验证内容 | 结果 |
|------|---------|------|
| 自测 1 | 高性能分支 golden (手算 BT=2,V=3,H=2) | PASS |
| 自测 2 | 省显存分支 golden (手算 BT=2,V=2,H=2) | PASS |
| 自测 3 | zero_grad 不变量 (grad=0 → 输出=0) | PASS |

## 4. Mock 模式执行结果

| 指标 | 值 |
|------|-----|
| 编译 | PASS (g++ 11.4.0, C++17, -DUSE_MOCK_ACLNN) |
| CPU Golden 自测 | 3/3 PASS |
| L0 测试用例 | 31/31 PASS |
| 总通过率 | 100% |

## 5. 精度验收标准

| 输出 dtype | rtol | atol | metric | 来源 |
|-----------|------|------|--------|------|
| FP16 | 1.0e-3 | 1.0e-3 | max_relative | spec.yaml numerical_tolerance.per_dtype |
| BF16 | 1.0e-2 | 1.0e-2 | max_relative | spec.yaml numerical_tolerance.per_dtype |

## 6. 待执行项 (后续迭代)

| 项目 | 状态 | 说明 |
|------|------|------|
| L0 Real 模式 | 待执行 | 需 NPU 环境, 算子 A5 适配完成后执行 |
| L1 功能/精度用例 (500 条) | 待开发 | 迭代二 |
| L2 异常用例 (6 条) | 待开发 | 迭代二 |
| PyTorch 接入测试 | 待开发 | 独立 C 任务 |
