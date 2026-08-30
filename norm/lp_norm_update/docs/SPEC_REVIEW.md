# LpNormUpdate 规格评审

**状态**: ✅通过

**spec.yaml 路径**: `norm/lp_norm_update/docs/spec.yaml`
**REQUIREMENTS.md 路径**: `norm/lp_norm_update/docs/REQUIREMENTS.md`

## 14 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---|---|---|---|---|
| SPEC-CHIP-1 | ✓ | Ascend950PR、Ascend950DT | 运行环境与接口 | 集合相等 |
| SPEC-DAV-1 | ⚠ | v1 暂缓 | DAV_3510 / arch35 | 由 REQUIREMENTS/DESIGN 承载 |
| SPEC-DTYPE-1 | ✓ | FP16/FP32/BF16 三组同 dtype 输入输出 | 运行环境与接口 | 集合相等 |
| SPEC-DTYPE-2 | ✓ | `x.dtype_set` 覆盖三种 dtype | 运行环境与接口 | 无遗漏 |
| SPEC-IO-1 | ✓ | 输入 x，输出 y | 运行环境与接口 | 数量和名称一致 |
| SPEC-ATTR-1 | ✓ | p、epsilon | 运行环境与接口 | 名称、类型、默认值一致 |
| SPEC-ARG-1 | ⚠ | v1 暂缓 | GE IR 属性顺序 | schema 尚无 interface_binding |
| SPEC-ERROR-1 | ✓ | null/dtype/shape/attribute/OOM | 数学语义 | 覆盖 p、epsilon 和资源校验 |
| SPEC-PERF-1 | ⚠ | v1 暂缓 | 未给明确性能基线 | 由 DESIGN/测试计划承载 |
| SPEC-RES-1 | ⚠ | v1 暂缓 | 未给显式 workspace 上限 | 由 DESIGN 的 UB 预算承载 |
| SPEC-FORMULA-1 | ✓ | root 分支和 epsilon floor 引用 x | 数学语义 | p=0/1/±inf、p=2、通用 p 路径齐全 |
| SPEC-PARADIGM-1 | ✓ | Elementwise、DynamicShape、NumericalStable | 数学语义 | root + epsilon floor 为逐元素稳定化计算 |
| SPEC-LIFECYCLE-1 | ✓ | deprecated | 新图迁移到 UpdateV2 | 一致 |
| SPEC-INTERFACE-1 | ⚠ | v1 暂缓 | GEIR-only、无 aclnn | 由 REQUIREMENTS/DESIGN 承载 |

## 必看清单

- ✓ 公式数学意图：本算子只消费 Reduce 中间量，执行 root 和 epsilon 下限；`p=0` 保留历史恒等路径。
- ✓ tolerance 数值合理性：使用 `ops-precision-standard` 的 FP16/FP32/BF16 混合容差。
- ✓ boundary 覆盖：同 shape、rank-0、empty、p=0、有限负 p、负 epsilon、INT32 后继值、INT64_MAX、FP16/BF16 epsilon 差异。
- 不涉及 composition：单输入逐元素路径不声明 FusedComposite。
- ⚠ reference_oracle：没有单一公开 `torch.lp_norm_update`；golden 必须用 torch 原语拼接。
- ✓ 范式选择：Elementwise + DynamicShape + NumericalStable 与全部合法路径一致。
- ✓ 范式组合方式：p 只选择逐元素子路径，不切换基础范式，无需 `paradigm_groups`。

## 评审结论

9-stage 校验严格模式通过，stage 9 按缺失单一公开 oracle 的声明跳过。规格可进入设计。
