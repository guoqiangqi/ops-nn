# AddRmsNormQuantV2 开发日志

## 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | AddRmsNormQuantV2 |
| 算子路径 | ops-nn/norm/add_rms_norm_quant_v2 |
| 基于算子 | AddRmsNormQuant (V1) |
| 目标架构 | arch35 (Ascend 950 RegBase) |
| 创建时间 | 2026-06-04 |

## 需求概述

在 AddRmsNormQuant (V1) 算子基础上：
- **输入新增**: `output_res` 字段（通过 `betaOptional` 和 `rmsNormOut` 的组合隐式控制）
- **输出新增**: `res_out` (rmsNormOut)，可选输出，量化前的 RmsNorm 结果（不含 beta）
- **Kernel 实现**: 继承 V1 实现，增加量化前的 rmsnorm 输出（不含 beta 计算）
- **仅实现 arch35**（RegBase 架构）

## 计算公式

```
x = x1 + x2
y = RmsNorm(x, gamma)                    # rmsNormOut = y * gamma (不含 beta)
rmsNormOut = y * gamma                   # 可选输出，不含 beta
y_final = y * gamma + beta               # 含 beta 的完整 RmsNorm
y1 = quant(y_final, scales1, zp1)        # 量化输出 1
y2 = quant(y_final, scales2, zp2)        # 量化输出 2（可选）
```

## 开发状态

| 阶段 | 状态 | 开始时间 | 完成时间 |
|------|------|----------|----------|
| 1.1 开发准备 | ✅ | 2026-06-04 | 2026-06-04 |
| 1.2 需求分析 | ⬜ | - | - |
| 1.3 方案设计 | ⬜ | - | - |
| 1.4 测试设计 | ⬜ | - | - |
| 2.开发阶段 | ⬜ | - | - |
| 3.验收阶段 | ⬜ | - | - |
| 4.上库阶段 | ⬜ | - | - |

## 交付物清单

| 文件 | 路径 | 状态 |
|------|------|------|
| 开发日志 | docs/LOG.md | ✅ |
| 需求文档 | docs/REQUIREMENTS.md | ⬜ |
| ACLNN API 文档 | docs/aclnnAddRmsNormQuantV2.md | ✅ (已有) |
| 算子定义 | op_host/add_rms_norm_quant_v2_def.cpp | ✅ (已有) |
| ACLNN 接口 | op_host/op_api/aclnn_add_rms_norm_quant_v2.{h,cpp} | ✅ (已有) |
| Kernel 入口 | op_kernel/add_rms_norm_quant_v2.cpp | ✅ (已有，非 RegBase) |

## 开发记录

| 时间 | 阶段 | 摘要 |
|------|------|------|
| 2026-06-04 | 1.1 | 创建开发日志和问题记录目录，梳理现有 V2 骨架代码 |
