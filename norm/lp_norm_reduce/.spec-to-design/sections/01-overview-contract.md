## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始方案设计 | 2026-09-04 | raoliang_sac |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `lp_norm_reduce`（IR 名称 `LpNormReduce`） |
| 算子类别 | Reduction |
| 范式 | Reduction |
| 条件范式路由 | 无（spec.yaml 未定义 `paradigm_routing`，单一范式） |
| 支持数据类型 | 输入 x：float16 / float32 / bfloat16；输出 y 恒同输入 dtype（3 种组合，`promotion: same_as_first_input`）；FP16/BF16 输入内部升 FP32 累加（`accumulator_dtype: float32`），最终 cast 回原 dtype |
| 目标芯片 | Ascend950PR / Ascend950DT（仅 950，平台隔离红线；`requires_hccl: false`，无通信依赖） |
| 目标架构 | DAV_3510（arch35） |
| 编程框架 | AscendC |
| 调用形态 | 仅 GEIR 图模式（静态/动态 shape）；无 aclnn 公开接口，不适配 aclnn |
| 仓规划 | `ops-nn/norm/lp_norm_reduce/`（新建，工程结构参照 `norm/lp_norm_update/` + `norm/lp_norm_v2/`） |

### 1.2 算子功能

**功能定位**：lp_norm_reduce 是 Lp 范数归一化两段式计算链的**归约段（前段）**：

```text
x ──► LpNormReduce（本算子：y = Σ|x|^p）──► LpNormUpdate（开 p 次根 + epsilon 夹紧）──► 归一化结果
```

下游 LpNormUpdate 为同仓 `norm/lp_norm_update/`，两段分工为家族既定设计。按 Reduction 范式方法论，本算子属**纯归约段**（归约部分走 AR/ARA 场景判定，无广播变换段——变换部分是 LpNormUpdate 的应用层逻辑）。

**计算语义**（唯一真值源：spec.yaml `math_semantics.formula`）：对输入 x 在 axes 指定的轴上计算 `y = Σ|x|^p`。**不开 p 次根、不夹 epsilon**（功能红线：开根与 epsilon 夹紧是 LpNormUpdate 的职责；`epsilon` 属性仅为对齐 REG_OP 契约保留，不参与任何计算）。

按 Int 属性 p 的取值分派 7 个计算分支（TemplateNum，公式详见 §1.3）：

| 分支 | p 取值 | 语义 |
| --- | --- | --- |
| P_INF | 2147483647（INT_MAX，+inf 映射） | 绝对值最大（max） |
| P_NINF | -2147483648（INT_MIN，-inf 映射） | 绝对值最小（min） |
| P0 | 0 | 非零元素计数 |
| P1 | 1 | 绝对值和 |
| P2 | 2 | 平方和 |
| P3 | 3 | 立方和 |
| P_OTHER | 其他整数（≥4 及负 p） | 幂路径（Power） |

负 p 为 V1 公开契约（p ≥ 0）外的输入，无兼容义务，按数学正确方式处理：统一进 P_OTHER（与 arch35 V2 同款 `Vec::Power` 路径）；reduce 段内含 |x_i| = 0 时 Σ|x|^p = inf（0 的负幂），输出 inf，不报错（用户已批准，证据链见 REQUIREMENTS §4.5）。

**输入 / 输出**：

| 项 | 规格 |
| --- | --- |
| 输入 x | 任意阶 ND tensor（rank 0~8，支持 0 维标量输入），dtype FP16/FP32/BF16，layout ND |
| 输出 y | 归约结果；**dtype 恒等于输入 x**（V1 契约：无 V2 的 x=FP16→y=FP32 组合），format 沿用输入（ND），无别名（`aliasing: none`） |

shape 推导规则（与 canndev `LpNormReduceInfer` 一致，承接 spec `outputs[].shape_rule`）：

| 规则 | 说明 |
| --- | --- |
| axes 为空（{} 或未设置） | 全轴归约：keepdim=false 输出 0 维标量；keepdim=true 所有维保留为 1 |
| 负轴归一 | axis < 0 → axis + rank(x) |
| keepdim 语义 | true：归约维保留为 1；false：归约维删除 |
| 重复 axes | 不影响输出 shape（InferShape 层不排序不去重）；计算语义上按归一 + 去重后的有效轴集归约 |
| 动态 shape | 支持；axes 为空时输出 shape range 置空（canndev 同款行为） |
| 标量输入 | 0 维输入 + axes 空 → 输出 0 维标量；tiling/kernel 层 0 维 storage shape 按 1 维（shape {1}）处理（家族 `EnsureNotScalar` 先例） |

**属性**（名称与取值严格对齐 REG_OP 契约）：p（Int，默认 2）、axes（ListInt，默认 {}）、keepdim（Bool，默认 false）、epsilon（Float，默认 1e-12，reduce 段不参与计算）。

**精度机制**：FP16/BF16 输入先升 FP32 再计算（Abs/Mul/Power/Reduce 均在 FP32 域），最终 cast 回原 dtype（RINT）；±inf 分支（max/min）无累加误差，FP16 可直算。各 dtype 验收容差承接 spec `numerical_tolerance`（见 §5.2）。

**技术路线**（详见 §3.1，承接 DESIGN_PREP 路线决策）：复用 ops-nn 同仓 `norm/lp_norm_v2` 已在 arch35 落地验证的 atvoss `ReduceSch` 归约模板框架；本算子 DAG 为 V2 各分支去掉开根与 epsilon 夹紧尾节点的**前缀子集**，全部计算原语无新增，7 分支 TemplateNum 分派。

**调用形态与平台边界**（REQUIREMENTS §2/§3）：

- 仅 GEIR 图模式调用（GEIR 构图，支持静态/动态 shape，动态图 InferShape/InferDataType 由样例看护）；canndev 侧仅有 level0 内部组合接口，无公开 aclnn 入口，按用户规则**不适配 aclnn**，也不提供 torch_npu 单算子 / torch.compile 入图支持。
- 仅 Ascend950PR / Ascend950DT（DAV_3510/arch35）：OpDef 仅 `AddConfig("ascend950")`，kernel/tiling 代码仅放 `arch35/` 子目录，无 base（A2A3）kernel，不影响 A2/A3 平台行为。
- 契约注记：V1 将来由 LpNormReduceV2 替代（REG_OP 头注释原文）；本次开发目标仍为 V1，REG_OP 一字不改（直接复用 ops-nn 已有定义）。

### 1.3 数学公式

**记号**：

| 符号 | 含义 |
| --- | --- |
| x | 输入 ND tensor（dtype ∈ {float16, float32, bfloat16}，rank 0~8） |
| y | 输出（dtype 恒同 x） |
| p | 范数阶数，Int 属性（默认 2；±inf 经 INT_MAX / INT_MIN 映射传入） |
| axes | 归约轴列表，ListInt 属性（默认 {}，空 = 全轴归约） |
| keepdim | 归约维保留开关，Bool 属性（默认 false） |
| _ax | 有效归约轴集（见下） |

**有效归约轴集 `_ax`**：

- axes 为空（{} 或未设置）→ `_ax = None`，全轴归约；
- 否则先负轴归一再去重：`_ax = unique(normalize(axes))`，负轴 a → a + rank(x)（`a % x.ndim`，与 canndev `axis + dim_num` 同效）；
- 去重语义等效 `tuple(dict.fromkeys(axes))`（保序去重）；归约对轴序不敏感，spec 求值实现用 `np.unique`（排序去重），两者归约结果等价，且使 `[-1, 1]` 同轴异写在归一后亦去重（canndev find-成员判断语义）；
- 契约域 axes ∈ [-rank(x), rank(x))（machine_constraint），域外行为未定义。

**分支公式**（7 分支；spec `math_semantics.formula` 为唯一真值源）：

求和类分支（P1 / P2 / P3 / P_OTHER，含负 p）主公式：

$$y = \sum_{i \in \_ax} \lvert x_i \rvert^{p}$$

| 分支 | 触发条件（p 的取值） | 数学表达 |
| --- | --- | --- |
| P_INF | p == 2147483647（INT_MAX，+inf 映射） | $y = \max_{i \in \_ax} \lvert x_i \rvert$ |
| P_NINF | p == -2147483648（INT_MIN，-inf 映射） | $y = \min_{i \in \_ax} \lvert x_i \rvert$ |
| P0 | p == 0 | $y = \sum_{i \in \_ax} \mathbb{1}[\lvert x_i \rvert \neq 0]$（非零元素计数；0^0 按计数语义记 0，非 numpy 默认 1） |
| P1 | p == 1 | $y = \sum_{i \in \_ax} \lvert x_i \rvert$ |
| P2 | p == 2 | $y = \sum_{i \in \_ax} x_i^{2}$ |
| P3 | p == 3 | $y = \sum_{i \in \_ax} \lvert x_i \rvert^{3}$ |
| P_OTHER | 其他整数（≥4 及负 p） | $y = \sum_{i \in \_ax} \lvert x_i \rvert^{p}$ |

**spec formula 原文**（numpy_expr，机器锚定点）：

```python
_ax = None if len(axes) == 0 else tuple(np.unique(np.asarray(axes) % x.ndim))
_abs_x = np.abs(x)
y = (
    np.max(_abs_x, axis=_ax, keepdims=keepdim) if p == 2147483647
    else np.min(_abs_x, axis=_ax, keepdims=keepdim) if p == -2147483648
    else np.sum((_abs_x != 0).astype(x.dtype), axis=_ax, keepdims=keepdim) if p == 0
    else np.sum(_abs_x ** p, axis=_ax, keepdims=keepdim)
)
```

**语义边界**（数学层陈述，工程承接见 §3.4 / §3.5 / §5.2）：

- **不开 p 次根、不夹 epsilon**：输出即归约量本身；开根（Sqrt / Power(1/p)）与 epsilon 夹紧（Maxs）均为 LpNormUpdate 职责。
- **空输入 × p=±inf → 报错**：全量归约或任一归约维长度为 0，且 p 为 INT_MAX / INT_MIN 时，max/min 无单位元，报 `attribute_value_out_of_range`。
- **空输入 × 求和类分支 → 0**：P0/P1/P2/P3/P_OTHER 对空输入（全空或归约维长 0）输出 0（sum 单位元；非零计数空集为 0）；非归约维为 0（batch 维空、归约维非空）时输出空 Tensor。
- **负 p × 含 0 元素 → inf**：Σ|x|^p = inf（0 的负幂），不报错。
- **NaN 传播**：输入含 NaN 时，sum / max / min 归约均传播 NaN（整张量）。
- **输出表示域**：结果超出输出 dtype 表示域时按 IEEE 规则取 ±inf（如 fp16 输入 60000、p=2：内部升 FP32 平方累加无中间溢出，Σ=1.44e10 超出 fp16 表示域，cast 回 fp16 输出 +inf）。
- **keepdim**：仅影响输出 shape（归约维保留为 1 或删除），不影响数值。

**基线对照**（spec `reference_oracle`，framework: torch）：

- 有限 p 时，归约段 = `torch.linalg.vector_norm(x, ord=p, dim=axes, keepdim=keepdim) ** p`（先范数、再 p 次幂；axes=[] 语义映射为 dim=None 全轴）；
- p = 0 / ±inf 分支的语义以本 spec formula 为准（`vector_norm` 在这些 ord 下不等于归约段）；
- 重复 axes 的期望值取归一 + 去重后的归约结果（实测 torch 2.7.1 对重复 dim 报 RuntimeError，与 canndev 行为分歧，不能用 matches_oracle）。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | 不适用 | 不适用 | spec.yaml 无 `paradigm_groups`（单一范式 Reduction，无 fusion/combination 条目，DESIGN_PREP §2.1 已确认）；模板划分按单一范式承接于 §3.2，无需分区子表 |
| `reduction` | §3.4（Host 侧 Tiling） | 已承接 | `axis_source: attribute`——归约轴来自属性而非 const 输入；Host tiling 用带 `ReduceTilingKey&` 的 `GetInputParam` 重载读取 axes（DESIGN_PREP §3.1-#10），tiling 期完成负轴归一 + 去重；合轴（A/R 标记）与 AR/ARA pattern 判定由 atvoss 框架 `DoReduceTiling` 内建，算子侧不需手工合轴 |
| `dtype_policy.supported_combinations` | §3.2（模板划分总览 / 实例化矩阵）、§6（交付件 per-dtype binary） | 已承接 | 3 种组合 x≡y（float16 / float32 / bfloat16），`promotion: same_as_first_input`；FP16/BF16 内部升 FP32 累加（`accumulator_dtype: float32`）后 cast 回原 dtype；dtype 不进 TilingKey，由 per-dtype binary（每 dtype 一条，kernel 按 binary 注入 `DTYPE_X/DTYPE_Y` 宏编译）在 binary 匹配阶段完成分派（DESIGN_PREP §2.2 / §3.5(c)） |
| `outputs[].shape_rule` / `broadcast` | §3.4（InferShape / shape 读取与 axes 归一去重）、§3.5（0 维与空 Tensor 处理） | 已承接 | shape 按 `np.reduce_shape` 语义推导（axes 空→全轴、负轴归一、keepdim 保留/删除、重复 axes 不影响 shape），规则已列于 §1.2；0 维输入 storage shape 按 {1} 处理（`EnsureNotScalar` 先例，DESIGN_PREP §3.4-#39）；`broadcast.kind: none`——无广播语义，§3.2 模板划分不含 broadcast 维度 |
| `math_semantics.formula` / `reference_oracle` | §1.3（本节）、§3.5（Kernel 7 分支计算）、§3.6（API 映射）、§6（golden 交付件） | 已承接 | 7 分支 TemplateNum（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER）与 formula 分支一一对应（DESIGN_PREP §7.1 DAG 表）；oracle 为 torch（`vector_norm ** p` 组合，有限 p）；ST golden 按 7 分支语义独立实现（`tests/assets/golden.py`） |
| `boundary_conditions` / `extreme_inputs` | §3.4（tiling 期空输入 ±inf 报错）、§3.5（Kernel 边界处理）、§5.2（精度风险）、§7（ST 用例规划） | 已承接 | 空 Tensor / 归约维长 0 × p=±inf → tiling 期 `OP_LOGE` + `GRAPH_FAILED`（DESIGN_PREP §3.5(e) 定案，框架不报错须自加检查）；求和类空输入 → 填 0；非归约维 0 → 输出空 Tensor；负 p 含 0 元素 → inf；fp16 溢出 → +inf；NaN 传播；重复 axes 归一 + 去重；reduce 轴长度 1 的契约已知精度差如实保留 |
| `numerical_tolerance.per_dtype` | §5.2（精度风险）、§8（Design Contract: Precision Strategy） | 已承接 | 混合容差 \|actual−golden\| ≤ atol + rtol×\|golden\|，同时 matched_ratio ≥ 0.99 且 max_abs_error ≤ 1e-3；fp16 (1e-3, 1e-3)、bf16 (5e-3, 5e-3)、fp32 (1e-4, 1e-4)；来源为家族先例 lp_norm_v2 arch35 ST 口径，均严于 ops-precision-standard 浮点计算类基线 |
| `determinism` | §3.4（batchInvariant 触发）、§5.2（精度风险） | 已承接 | `required: true`、`accumulation_order: stable_in_axis`、`bitwise_reproducible: true`；并行 reduce 的切分与树形/顺序归约顺序由 atvoss `ReduceSch` 框架固定，同一 tiling 下输出可复现，不在运行期随机化；`batchInvariant` 在确定性 level==3 时置 1（V2 tiling 先例，DESIGN_PREP §2.2） |

上表 8 项 spec 字段全部在设计中有明确承接位置，无「需回到 spec-generation 修订」项。
