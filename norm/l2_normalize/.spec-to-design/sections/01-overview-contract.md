## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始方案设计 | 2026-09-02 | CANNBot（ascendc-ops-designer） |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `l2_normalize`（REG_OP 符号：`L2Normalize`） |
| 算子类别 | ReductionComposite |
| 范式 | Reduction、Broadcast、Elementwise、NumericalStable、DynamicShape、FusedComposite |
| 条件范式路由 | spec 无 `op.paradigm_routing` 字段，条件路由由 `op.paradigm_groups`（`kind: combination` ×2，`switch: axis`）承载：`axis = []`（含默认 `{}`）→ 激活范式 `Elementwise`（分区 `PARTITION_ELEMENTWISE`）；`axis` 非空（`when: non_empty`）→ 激活范式 `Reduction + Broadcast`（分区 `PARTITION_REDUCTION`）。两分区对应独立的 Kernel 模板，经 TilingKey 分区维度在同一 kernel 入口分发（见 §3.2 / §3.5） |
| 支持数据类型 | 输入 `x`：float16 / float32（`inputs[].dtype_set`）；输出 `y` 与 `x` 同 dtype（`dtype_policy.supported_combinations`：float16→float16、float32→float32；`promotion: same_as_first_input`）；中间累加 dtype：float32（`accumulator_dtype`） |
| 目标芯片 | Ascend950PR、Ascend950DT（`op.platform_constraints.supported_chips`） |
| 目标架构 | DAV_3510 / arch35（`__NPU_ARCH__=3510`；仓库架构目录 `arch35`，目标配置名 `ascend950`；非目标产品：Atlas A2/A3） |
| 编程框架 | AscendC（DAV_3510 RegBase / SIMD-Regbase 路线，技术路径决策见 §3.1） |

### 1.2 算子功能

`l2_normalize` 对输入 `x` 沿 `axis` 指定的一个或多个维度计算平方和，以 `eps` 作为平方和的逐元素下限（在 `sqrt` 内部生效），取平方根作为分母，再对输入做归一化：`y = x / sqrt(max(sum(x^2, axis, keepdims), eps))`；空 `axis` 列表不执行归约，sum 项退化为逐元素 `x^2`。

核心功能与契约要点：

- **计算链**（spec `math_semantics.composition`）：`cast_for_compute → square → reduce_square_sum → floor_by_eps(max) → sqrt → broadcast_denominator → divide → cast_to_output`，共 8 个 primitive 构成一条 `fusable_groups` 融合链；中间量（`x_compute`、`x_squared`、`square_sum_keepdims`、`floored_square_sum`、`denominator_keepdims`、`denominator`、`y_compute`）满足 `no_leak`，不泄漏到输出。
- **空 axis 特例**：`axis = []`（默认 `{}`）表示不归约的逐元素路径，输入输出 shape 完全一致、无需对外广播；禁止隐式替换为全轴归约或默认轴 1。
- **eps 语义**：`eps` 是平方和的逐元素下限、位于 `sqrt` 内部（canndev/TensorFlow 式公式；不是 PyTorch `F.normalize` 的 `max(sqrt(·), eps)` 外置式）；默认 `1e-4f`，Host 不得施加 `eps > 0` 或有限值校验。
- **精度路径**：FP16 输入先上转 FP32，平方、归约、下限、开方、除法全部以 FP32 执行，输出前转回 FP16；FP32 输入保持 FP32 计算与输出（`dtype_policy.accumulator_dtype: float32`）。
- **输入输出关系**：`y.shape = x.shape`、`y.dtype = x.dtype`、layout ND、无别名（`aliasing: none`）；非空 `axis` 路径中 keepdims 分母在除法前沿归约轴广播回 `x.shape`（算子内部广播；`broadcast.kind: none` 指输入 Tensor 间无广播，本算子单输入）。
- **shape 支持**：ND、rank 1–8；支持已知 rank 的动态维（shape/shape range/dtype 一进一出传播）；0D 标量与 rank>8 不在支持集。
- **调用方式**：仅 GE IR / registry invoke；不新增 aclnn 接口（三仓与 canndev 均无 `aclnnL2Normalize` 基线）。REG_OP 与 canndev 权威基线 `nn_batch_norm_ops.h` 逐 token 一致：

```cpp
REG_OP(L2Normalize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(axis, ListInt, {})
    .ATTR(eps, Float, 1e-4f)
    .OP_END_FACTORY_REG(L2Normalize)
```

- **公开错误契约**：`null_input`、`shape_mismatch`、`dtype_not_supported`、`attribute_value_out_of_range`（`public_operator_contract` scope）；`internal_error` 仅属非规范 baseline probe 记录（`non_normative_baseline_probe_only`）。
- **lifecycle 说明**：`op.lifecycle: stable` 仅表示沿用既有公共 GE IR/REG_OP 契约（canndev 与工作区 CANN 9.2.0 的 `nn_batch_norm_ops.h` SHA-256 一致），不代表 Ascend950 新实现的稳定成熟度；后者由后续实现与验收单独判定。
- **结果适用域**：`locked_golden_domain` 为有限输入值、有限 `eps`、FP32 中间量有限、`max(square_sum, eps) > 0`、rank 1..8 且所有维长 > 0；域外输入（空 Tensor、NaN/±Inf、零分母等）的设备行为属 `pending_device_probe`，实测并经需求复审前不生成结果断言。

### 1.3 数学公式

**符号说明**：

| 符号 | 含义 |
| --- | --- |
| $x$ | 输入 Tensor，ND layout，rank $r \in [1, 8]$，dtype 为 float16 或 float32 |
| $y$ | 输出 Tensor，$y.shape = x.shape$，$y.dtype = x.dtype$ |
| $A$ | `axis` 属性规范化后的归约轴集合（`ListInt`，默认 $\varnothing$）；负轴 $a$ 按 $a + r$ 转正，合法范围 $[-r, r)$，越界拒绝 |
| $\mathrm{eps}$ | `eps` 属性（float32 标量，默认 `1e-4f`），平方和的逐元素下限 |

**计算公式**（spec `math_semantics.formula`，canndev 计算路径的结构分解）：

归约项（`keepdims=true`，多轴按集合处理、与轴排列顺序无关）：

- 当 $A \ne \varnothing$：$s = \sum_{a \in A} x^2$
- 当 $A = \varnothing$：$s = x^2$（空 `axis` 不归约，归约算子退化为恒等变换）

分母与输出：

$$d = \sqrt{\max(s,\ \mathrm{eps})}$$

$$y = \frac{x}{d}$$

其中 `max` 为逐元素最大值，`eps` 下限位于 `sqrt` 内部；非空 `axis` 时 $d$ 为 keepdims 形状，在除法前沿归约轴广播回 $x.shape$。

**FP16 中间精度**：FP16 输入先上转 FP32，`square / sum / max / sqrt / div` 全部以 FP32 执行，输出前转回 FP16；FP32 输入直接计算。spec numpy_expr 原文：

```python
x_compute = x.astype(np.float32) if x.dtype == np.float16 else x
axes = tuple(axis)
square = x_compute * x_compute
square_sum = np.sum(square, axis=axes, keepdims=True) if len(axes) > 0 else square
denominator = np.sqrt(np.maximum(square_sum, eps))
y_compute = x_compute / denominator
y = y_compute.astype(x.dtype)
```

**适用域与参考 oracle**：

- 上述语句中 `np` 仅作表达语法，不能据此推断 Ascend950 对 NaN/Inf、零分母或空 Tensor 的分类、传播和返回状态。
- `locked_golden_domain`：输入值与 `eps` 均为有限值；FP32 中间量 `square`、`square_sum` 均为有限值；`np.maximum(square_sum, eps) > 0`；rank 1..8 且所有维长大于 0。
- 域外行为：`pending_device_probe`（空 Tensor、`x` 含 NaN/±Inf、`eps` 为 NaN/±Inf/非正导致零分母等 8 个探查项），`normative_result: unset`，`automatic_golden_generation: forbidden`；仅在 Ascend950PR/Ascend950DT 实测并经需求复审后才能增加设备结果断言。
- `reference_oracle`：TensorFlow FP64 组合（`tensorflow.cast(x, float64)` → `tensorflow.math.l2_normalize(axis=${attr.axis}, epsilon=${attr.eps})`），适用于 float16/float32 且仅限 `locked_golden_domain`；域外禁止用作 golden（TensorFlow/NumPy 在域外输入上的结果不得充当设备 Golden）。
- 不变量：`output_shape_matches_input`（`y.shape = x.shape`）与 `no_intermediate_leak`（中间量不出算子）。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | §3.2 模板划分总览（「范式分区」列 + TilingKey 分区维度）、§3.4 Host 侧 Tiling 方案（`axis` → 分区 ID → TilingKey）、§3.5 Kernel 侧计算方案（单 kernel 入口按分区分发） | 已承接 | 2 条 `kind: combination` 计算流：`axis=[]` → Elementwise 分区（`PARTITION_ELEMENTWISE`）；`axis` 非空 → Reduction+Broadcast 分区（`PARTITION_REDUCTION`）。一个 kernel 入口，经 TilingKey 分区维度分发；Broadcast 为算子内部广播（keepdims 分母 → `x.shape`），不引入独立广播模板 |
| `reduction`（本 spec 无独立字段） | §3.2（合轴 A/R 标记与 AR/ARA/多段模板路由）、§3.4（负轴转正、`[-r, r)` 越界拒绝、等价去重） | 已承接 | 归约轴语义由 `attributes.axis`（`machine_constraint: list_of_int_in_range_relative_to_rank`，`[-rank(x), rank(x))`）+ `math_semantics` + `op.paradigm_groups` 等价承载，信息完整，无需回到 spec-generation 修订 |
| `dtype_policy.supported_combinations` | §3.2（dtype 覆盖列）、§3.5（编译期 dtype 实例化）、§3.9 / §3.10（dtype 对 element size 与 UB 预算的影响） | 已承接 | float16/float32 输入输出同 dtype（`same_as_first_input`），累加 dtype=float32；dtype 不进 TilingKey DECL，经 `binary.json` 双 binary 变体 + 框架按输入 dtype 选择变体、以编译期 `DTYPE_X` 实例化区分（机制见 §3.2/§3.5，同族 grad `l2_normalize_grad.cpp:17` 注释一致） |
| `outputs[].shape_rule` / `broadcast` | §2.3 运行视图（一进一出数据流）、§3.4（InferShape：shape/shape range/dtype 传播）、§3.5 + §3.6（分母内部广播的实现） | 已承接 | `y.shape = x.shape`、`y.dtype = x.dtype`、ND、`aliasing: none`；`broadcast.kind: none`（单输入，无 Tensor 间广播）；`internal_broadcast`（`required_when: len(axis) > 0`，`source: denominator_keepdims`）由分母广播实现承接 |
| `math_semantics.formula` / `reference_oracle` | §1.3（本章公式）、§3.5（计算步骤分解）、§3.6（API 映射：Mul → ReduceSum → Maxs → Sqrt → Div）、§5.2 与 §7/PLAN.md（oracle 用于 ST Golden） | 已承接 | 公式为唯一数学真值：先 `max(sq, eps)` 后 `sqrt`（顺序锁定，不得改为外置式）；oracle 为 TensorFlow FP64，仅限 `locked_golden_domain`，域外禁止生成 golden |
| `boundary_conditions` / `extreme_inputs` | §3.4（axis 越界 / rank / dtype 校验、`eps` 无值域拦截）、§3.5（边界 case 处理与 EMPTY 兜底分支）、§5.2（精度风险）、§7 与 PLAN.md（ST 用例覆盖） | 已承接 | 11 条 boundary + 4 条 extreme 全量承接；`empty_tensor` case 属 `pending_device_probe`，EMPTY 分支仅为 Host tiling 不越界的保护分支，不对外承诺语义 |
| `numerical_tolerance.per_dtype` | §5.2 精度风险、§8 Design Contract（Precision Strategy） | 已承接 | 混合容差 `abs(actual-golden) <= atol + rtol * abs(golden)` + 双门槛：float16（rtol=atol=0.001953125，max_abs_error_limit=0.1）、float32（rtol=0.0009765625，atol=0.0000152587890625，max_abs_error_limit=0.01），`required_matched_ratio=0.99`，metric=max_relative |
| `determinism` | §5.2、§8 Design Contract | 已承接 | `required: true`；相同 input/attribute/shape/tiling/环境下归约累加次序稳定（`accumulation_order: stable_in_axis`）、`bitwise_reproducible: true`；不同合法 tiling 之间不要求 bitwise 一致，但均须通过精度门槛 |

补充说明：

1. spec 无 `op.paradigm_routing` 字段：条件范式路由由 `op.paradigm_groups`（2 条 combination）完整承载（见 1.1），模板划分与 TilingKey 分发不受影响，无需回到 spec-generation 修订。
2. spec 无独立 `reduction` 块：归约轴来源与约束由 `attributes.axis` + `math_semantics` + `op.paradigm_groups` 等价承载（见上表第 2 行），无需回到 spec-generation 修订。
3. `math_semantics.pending_device_probes`（8 个探查项，含空 Tensor 与 NaN/Inf/零分母分类）：DESIGN.md 不固化域外结果断言，仅在 §3.5 提供保护性分支与纯浮点指令路径、在 §5 登记探查风险与处置；设备实测结论经需求复审后回写 REQUIREMENTS 与 spec。
