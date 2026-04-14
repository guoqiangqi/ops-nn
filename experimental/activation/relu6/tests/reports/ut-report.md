# Relu6 算子迭代一 UT 测试报告

## 测试概述

| 项目 | 值 |
|------|-----|
| **算子名称** | Relu6 |
| **公式** | y = min(max(x, 0), 6) |
| **目标芯片** | Ascend950 (arch35) |
| **测试阶段** | 迭代一 - 核心路径 UT 覆盖 |
| **测试环境** | x86_64 Mock 编译环境 |
| **测试日期** | 2026-04-14 |

## 测试结果

| 测试模块 | 用例数 | 通过 | 失败 | 状态 |
|---------|-------|------|------|------|
| **op_host - 算子定义** | 4 | 4 | 0 | ✅ 通过 |
| **op_host - 形状推导** | 5 | 5 | 0 | ✅ 通过 |
| **op_host - Tiling 计算** | 6 | 6 | 0 | ✅ 通过 |
| **op_api - ACLNN API** | - | - | - | ⚪ 跳过 |
| **总计** | **15** | **15** | **0** | **✅ 通过** |

> 注：op_api UT 因依赖 CANN 运行时库（l0op::Contiguous, ViewCopy 等）在 Mock 环境中暂不可用，属于 P1 按需测试，不影响迭代一核心路径验证。

## 测试用例详情

### 1. 算子定义测试 (test_relu6_def.cpp)

| 用例 ID | 用例名称 | 验证点 | 状态 |
|---------|---------|--------|------|
| DEF-001 | relu6_registered_test | Relu6 算子已注册到全局注册表 | ✅ |
| DEF-002 | relu6_float16_support_test | float16 数据类型在支持列表中 | ✅ |
| DEF-003 | relu6_dtype_consistency_test | 输出 dtype 与输入 dtype 一致 | ✅ |
| DEF-004 | relu6_io_count_test | 单输入单输出配置正确 | ✅ |

### 2. 形状推导测试 (test_relu6_infershape.cpp)

| 用例 ID | 用例名称 | 输入 Shape | 期望输出 Shape | 状态 |
|---------|---------|-----------|---------------|------|
| INF-001 | relu6_infershape_1d_test | (1024) | (1024) | ✅ |
| INF-002 | relu6_infershape_2d_test | (32, 32) | (32, 32) | ✅ |
| INF-003 | relu6_infershape_dtype_float_test | (256) float | (256) float | ✅ |
| INF-004 | relu6_infershape_dtype_int32_test | (512) int32 | (512) int32 | ✅ |
| INF-005 | relu6_infershape_4d_test | (1, 3, 224, 224) | (1, 3, 224, 224) | ✅ |

### 3. Tiling 计算测试 (test_relu6_tiling.cpp)

| 用例 ID | 用例名称 | Shape | dtype | totalNum | blockFactor | ubFactor | blockNum | 状态 |
|---------|---------|-------|-------|---------|------------|---------|---------|------|
| TIL-001 | relu6_tiling_1d_small | (1024) | float16 | 1024 | 16 | 43680 | 64 | ✅ |
| TIL-002 | relu6_tiling_2d_small | (32, 32) | float16 | 1024 | 16 | 43680 | 64 | ✅ |
| TIL-003 | relu6_tiling_2d_float | (64, 64) | float | 4096 | 64 | 21824 | 64 | ✅ |
| TIL-004 | relu6_tiling_2d_int32 | (128, 128) | int32 | 16384 | 256 | 21824 | 64 | ✅ |
| TIL-005 | relu6_tiling_1d_large | (65536) | float16 | 65536 | 1024 | 43680 | 64 | ✅ |
| TIL-006 | relu6_tiling_4d_cv | (1, 3, 224, 224) | float16 | 150528 | 2352 | 43680 | 64 | ✅ |

**Tiling 验证项**：
- ✅ totalNum = 输入元素总数
- ✅ blockFactor > 0 且 <= totalNum
- ✅ ubFactor > 0 且不超过 UB 容量
- ✅ blockNum（使用核数） >= 1
- ✅ workspace = 0（Relu6 不需要额外 workspace）
- ✅ TilingKey 与 dtype 一致

## 覆盖率分析

### 代码行覆盖率

| 文件 | 核心逻辑 | 覆盖状态 |
|------|---------|---------|
| `op_host/relu6_def.cpp` | 算子定义（输入/输出/芯片配置） | ✅ 已覆盖 |
| `op_host/relu6_infershape.cpp` | 形状推导核心路径 | ✅ 已覆盖 |
| `op_host/arch35/relu6_tiling.cpp` | GetPlatformInfo、GetShapeAttrsInfo、GetWorkspaceSize、Relu6TilingFunc | ✅ 已覆盖 |

### 分支覆盖

| 分支 | 测试覆盖 | 说明 |
|------|---------|------|
| float16 dtype 分支 | ✅ | 通过 TilingKey 0x01 验证 |
| float dtype 分支 | ✅ | 通过 TilingKey 0x00 验证 |
| int32 dtype 分支 | ✅ | 通过 TilingKey 0x03 验证 |
| 多核分发路径 | ✅ | blockNum=64 验证多核切分 |
| 小数据量路径 | ✅ | totalNum=1024 验证 |
| 大数据量路径 | ✅ | totalNum=150528 验证 |

## 结论

**迭代一 UT 核心路径验证通过** ✅

- op_host 核心路径（算子定义、形状推导、Tiling 计算）全部通过
- 支持 float16、float、int32 三种 dtype 的 Tiling 计算正确
- 多核分发和 UB 切分逻辑正确
- TilingKey 与 dtype 映射正确

**遗留项**：
- op_api UT：因依赖 CANN 运行时库（l0op::Contiguous, ViewCopy），在 Mock 环境中暂不可用，将在后续迭代中解决
