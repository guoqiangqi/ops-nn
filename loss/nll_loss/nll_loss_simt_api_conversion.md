# nll_loss SIMT API 转换报告

## 整改概述

算子路径：`/home/chenfeng/ops-nn/loss/nll_loss`
整改日期：2026-04-27

## API 使用统计

| C++ API | 出现次数 | 转换目标 |
|---------|---------|---------|
| `Simt::Cast<bfloat16_t, float, RoundMode::CAST_EVEN>` | 3处 | `__float2bfloat16_rn` |
| `Simt::Cast<half, float, RoundMode::CAST_EVEN>` | 3处 | `__float2half_rn` |
| `AscendC::asc_vf_call` | 16处 | `asc_vf_call`（移除命名空间前缀） |
| `AscendC::dim3` | 16处 | `dim3`（移除命名空间前缀） |

## 整改内容

### 头文件添加记录（强制添加）

| 头文件 | 是否添加 | 添加位置 | 行号 |
|-------|---------|---------|-----|
| `simt_api/asc_simt.h` | ✅ 已存在（无需添加） | namespace 外部 | 22 |
| `simt_api/asc_bf16.h` | ✅ 强制添加 | namespace 外部 | 23 |
| `simt_api/asc_fp16.h` | ✅ 强制添加 | namespace 外部 | 24 |

### API 替换记录

**文件1**：`op_kernel/arch35/nll_loss_simt.h`（Cast API）

| 原始 API | 新 API | 行号 |
|---------|-------|-----|
| `Simt::Cast<bfloat16_t, float, RoundMode::CAST_EVEN>` | `__float2bfloat16_rn` | 290, 292, 308 |
| `Simt::Cast<half, float, RoundMode::CAST_EVEN>` | `__float2half_rn` | 296, 298, 310 |

**文件2**：`op_kernel/arch35/nll_loss_simt.h`（命名空间前缀移除）

| 原始错误用法 | 正确用法 | 出现次数 |
|-------------|---------|---------|
| `AscendC::asc_vf_call` | `asc_vf_call` | 16处（行424-525） |
| `AscendC::dim3` | `dim3` | 16处（行424-525） |

### 整改前后对比

**整改前**：
```cpp
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

// Cast API
yGm_[0] = Simt::Cast<bfloat16_t, float, RoundMode::CAST_EVEN>((tmpSumGm_[0] / tmpWeightGm_[0]));
yGm_[0] = Simt::Cast<half, float, RoundMode::CAST_EVEN>((tmpSumGm_[0] / tmpWeightGm_[0]));

// ❌ 错误的命名空间用法
AscendC::asc_vf_call<SimtComputeNLLLoss4dNone<U, T>>(
    AscendC::dim3{static_cast<uint32_t>(THREAD_DIM)},
    ...
);
```

**整改后**：
```cpp
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_bf16.h"  // ✅ bf16 类型转换必需
#include "simt_api/asc_fp16.h"  // ✅ fp16/half 类型转换必需

// Cast API（已转换）
yGm_[0] = __float2bfloat16_rn((tmpSumGm_[0] / tmpWeightGm_[0]));
yGm_[0] = __float2half_rn((tmpSumGm_[0] / tmpWeightGm_[0]));

// ✅ 正确的命名空间用法（已移除 AscendC:: 前缀）
asc_vf_call<SimtComputeNLLLoss4dNone<U, T>>(
    dim3{static_cast<uint32_t>(THREAD_DIM)},
    ...
);
```

## 整改状态

| 检查项 | 状态 |
|-------|------|
| 头文件添加 | ✅ 完成 |
| Cast API 替换 | ✅ 完成（6处全部替换） |
| 命名空间前缀移除 | ✅ 完成（32处全部移除） |
| 原有错误用法清除 | ✅ 已清除 |

## 其他算子状态

根据 `file.txt` 列表扫描结果：

| 算子 | Simt API 使用情况 | 整改状态 |
|------|------------------|---------|
| ctc_loss_v2 | 已使用正确的 C API（无命名空间前缀） | ✅ 无需整改 |
| ctc_loss_v2_grad | 已使用正确的 C API（无命名空间前缀） | ✅ 无需整改 |
| deformable_offsets | 已使用正确的 C API（无命名空间前缀） | ✅ 无需整改 |
| deformable_offsets_grad | 已使用正确的 C API（无命名空间前缀） | ✅ 无需整改 |
| nll_loss | 已修复命名空间前缀问题 | ✅ 已完成整改 |
| nll_loss_grad | 已使用正确的 C API（无命名空间前缀） | ✅ 无需整改 |
| sparse_softmax_cross_entropy_with_logits | 已使用正确的 C API（无命名空间前缀） | ✅ 无需整改 |

## 备注

1. **Simt::UintDiv 保持原样**：根据技能文档，`Simt::UintDiv` 不存在对应的 C API，应保持原样不转换
2. **编译环境问题**：本次整改无法进行编译验证（ASC 包配置缺失），需在正确编译环境中验证
3. **头文件位置**：所有头文件已正确放在 namespace 外部
4. **命名空间前缀问题**：转换后的 C API 不应该带 `AscendC::` 前缀，已更新 SKILL.md 文档说明此规则