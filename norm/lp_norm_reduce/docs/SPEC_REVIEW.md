# LpNormReduce 规格评审

**状态**: ✅通过

**spec.yaml 路径**: `norm/lp_norm_reduce/docs/spec.yaml`
**REQUIREMENTS.md 路径**: `norm/lp_norm_reduce/docs/REQUIREMENTS.md`

## 14 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---|---|---|---|---|
| SPEC-CHIP-1 | ✓ | Ascend950PR、Ascend950DT | 运行环境 | 集合相等 |
| SPEC-DAV-1 | ⚠ | v1 暂缓 | DAV_3510 / arch35 | 由 REQUIREMENTS/DESIGN 承载 |
| SPEC-DTYPE-1 | ✓ | FP16/FP32/BF16 三组同 dtype 输入输出 | 接口与支持面 | 集合相等 |
| SPEC-DTYPE-2 | ✓ | `x.dtype_set` 含三种公开 dtype | 接口与支持面 | 无遗漏 |
| SPEC-IO-1 | ✓ | 输入 x，输出 y | 接口与支持面 | 数量和名称一致 |
| SPEC-ATTR-1 | ✓ | p、axes、keepdim、epsilon | 接口与支持面 | 名称、类型、默认值一致 |
| SPEC-ARG-1 | ⚠ | v1 暂缓 | GE IR 属性顺序 | schema 尚无 interface_binding |
| SPEC-ERROR-1 | ✓ | null/dtype/shape/attribute/OOM | 数学与边界 | 覆盖合法性检查所需语义错误 |
| SPEC-PERF-1 | ⚠ | v1 暂缓 | 未给明确性能基线 | 由 DESIGN/测试计划承载 |
| SPEC-RES-1 | ⚠ | v1 暂缓 | 未给显式 workspace 上限 | 由 DESIGN 的模板与 UB 校验承载 |
| SPEC-FORMULA-1 | ✓ | 分支公式引用 x 和全部数值属性 | 数学与边界 | reduce-only、sentinel、p=0/1/通用分支齐全 |
| SPEC-PARADIGM-1 | ✓ | Reduction、DynamicShape | 功能和动态能力 | 所有 p 分支都仍是归约，无独立 Elementwise 模式 |
| SPEC-LIFECYCLE-1 | ✓ | deprecated | 旧 ABI 兼容与迁移说明 | 与未来迁移到 V2 一致 |
| SPEC-INTERFACE-1 | ⚠ | v1 暂缓 | GEIR-only、无 aclnn | 由 REQUIREMENTS/DESIGN 承载 |

## 必看清单

- ✓ 公式数学意图：输出是 `sum(abs(x)^p)` 等 reduce-only 中间量，不含通用 `1/p` 次幂。
- ✓ tolerance 数值合理性：`p=0` 离散计数使用独立 `binary_equal` 专项；其他分支按三种 dtype 使用 `ops-precision-standard` 的混合容差，长度为 1 的一般浮点归约不要求逐位相等。
- ✓ boundary 覆盖：含轴长 1、rank-0、两类 empty、`±inf` 空归约拒绝、负轴/重复轴、越界、有限负 p、INT32 后继值和 INT64_MAX。
- 不涉及 composition：算子不是 FusedComposite，p 只切换同一 Reduction 范式内的数学分支。
- ⚠ reference_oracle：没有单一公开 `torch.lp_norm_reduce`；spec 显式 `absent=true`，测试必须用 torch 原语按契约拼接，不能用 numpy 纯公式。
- ✓ 范式选择：Reduction + DynamicShape 完整覆盖。
- ✓ 范式组合方式：各 p 分支均执行归约，不存在按属性切换到独立范式，无需 `paradigm_groups`。

## 评审结论

9-stage 校验严格模式通过，stage 9 因不存在单一公开 oracle 按声明跳过。规格可进入设计；
`reference_oracle.absent` 不豁免后续 torch 组合 golden 和三方精度验证。
