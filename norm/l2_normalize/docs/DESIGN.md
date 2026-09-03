# l2_normalize 设计文档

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

## 2. 架构设计

本章四视图描述直接承接 `docs/DESIGN_PREP.md` 的路线结论，不重新决策：目标产品 Ascend 950PR / Ascend 950DT（SocVersion `ASCEND950`，NpuArch `DAV_3510`，Device 编译宏 `__NPU_ARCH__=3510`，仓架构目录 `arch35`，目标配置名 `ascend950`）；最终技术路线为 **RegBase（SIMD-Regbase）四层模型**：Host/tiling 层 → kernel outer shell（TPipe/TQue/TBuf）→ UB 层（`CopyIn → Compute → CopyOut`）→ VF 层（`__VEC_SCOPE__` 内 `RegTensor`/`MaskReg` 寄存器计算）。通用 SIMD/MemBase（LocalTensor 高阶 API 为主体）仅作备选说明，不覆盖最终路线；技术路径决策详见 §3.1。

### 2.1 逻辑视图

**接口契约（与 spec.yaml 一致）**：输入仅 1 个 Tensor `x`（dtype_set {float16, float32}，rank 1-8，layout ND，shape 符号 `...x`）；输出仅 1 个 Tensor `y`（`y.shape = x.shape`，`y.dtype = x.dtype`，ND，`aliasing: none`）。属性：`axis`（ListInt，默认 `[]`）、`eps`（Float，默认 `1e-4f`）。dtype 策略 `same_as_first_input`，累加器 dtype 为 float32。

**(1) op_graph —— GE IR 公共契约层**

- 核心文件：`op_graph/l2_normalize_proto.h`
- 职责：提供 `REG_OP(L2Normalize)` 原语，与 canndev 权威基线 `nn_batch_norm_ops.h`（SHA-256 `df00078e...c4b2c4`）逐 token 一致：

```cpp
REG_OP(L2Normalize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(axis, ListInt, {})
    .ATTR(eps, Float, 1e-4f)
    .OP_END_FACTORY_REG(L2Normalize)
```

- REG_OP 属跨产品公共 IR 契约；具体 Kernel 注册仅面向 `ascend950` 配置。
- **与公共头既有声明的共存**：仓内公共头 `ops-nn/common/inc/op_graph/op_nn_proto_extend.h:1936-1941` 已存在逐 token 相同的 `REG_OP(L2Normalize)` 声明（REQUIREMENTS §1.2/E12 已 flag）。两处共存对齐同族 `l2_normalize_grad` 生产先例——公共头 `op_nn_proto_extend.h` 与 grad 自有 `op_graph/l2_normalize_grad_proto.h` 双处声明，为可编译上板的既有形态；本工程不修改公共头，自有 `l2_normalize_proto.h` 可选采用 grad 的 guard 写法（`OPS_PROTO_DEF_L2NORMALIZE`，对齐 `l2_normalize_grad_proto.h:45-55` 的 `OPS_PROTO_DEF_L2NORMALIZEGRAD` 防重入 guard），两处声明内容保持逐 token 一致。

**(2) op_host —— Host 控制层（注册 / 推导 / tiling）**

- `l2_normalize_def.cpp`：OpDef 定义与算子注册，`AICore().AddConfig("ascend950", ...)`，声明已知 rank 动态 shape 支持。
- `l2_normalize_infershape.cpp`：一进一出推导，`y.shape = x.shape`、`y.dtype = x.dtype`、ND（含 shape range 传播），对齐 canndev `OneInOneOutDynamicInfer`。
- `arch35/l2_normalize_tiling.{h,cpp}`：TilingFunc + TilingParse。处理要点（承接 spec 契约）：
  - 以 `platform_ascendc::PlatformAscendC` 动态获取 AIV 核数（`GetCoreNumAiv()`）与 UB 容量（`GetCoreMemSize(CoreMemType::UB, ...)`），核数/UB 一律运行时获取，禁止硬编码 DAV_3510 典型值；
  - 负轴按 `rank(x)` 转正；越界（∉ `[-rank, rank)`）报 `attribute_value_out_of_range`（GRAPH_FAILED）；
  - 重复轴做等价去重（与 canndev classifier 的 `list(set(axis))` 行为一致，保证等价结果），但不作为对外承诺能力；
  - `eps` 不做任何值域校验（Host 不得新增 `eps > 0` 或有限值拦截）；
  - rank ∉ [1,8] 拒绝（`shape_mismatch`）；dtype 限 FLOAT16/FLOAT32（`dtype_not_supported`）；
  - 合轴（DimensionCollapse）：A/R 标记 → 消除 size=1 冗余维 → 合并相邻同类型轴，得到 A/R 交替序列，据此完成分块并编码模板选择维度（分发机制详见 §3.2）。
- `config/ascend950/l2_normalize_binary.json`：float16/float32 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）。
- Host 侧校验失败按 spec 公开错误码语义返回（`null_input` / `shape_mismatch` / `dtype_not_supported` / `attribute_value_out_of_range`）。

**(3) op_kernel —— 设备计算层（RegBase）**

- `l2_normalize.cpp`：**唯一 kernel 入口**，以模板参数在编译期（`if constexpr`）分发到对应计算模板；分发声明与入口取 TilingData 的方式详见 §3.2 / §3.5。TilingKey 分发一律使用新模板参数机制 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`，全文禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。
- `arch35/l2_normalize_tiling_key.h`：`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 模板维度声明。
- `arch35/l2_normalize_tiling_data.h`：TilingData 结构定义。
- `arch35/l2_normalize_regbase_common.h`：公共常量 + `LoadAndCast` / `StoreY`（FP16↔FP32 寄存器 Cast 封装）。
- `arch35/` 下各计算模板：`l2_normalize_regbase_elewise.h`（逐元素）、`..._ar_full_load.h`（AR 全载）、`..._ar_split_d.h`（AR 分载）、`..._ara_strided.h`（ARA 跨步）、`..._multi_seg.h`（多段 R 嵌套展开）、`l2_normalize_empty.h`（空 Tensor 兜底，仅保护不越界、不对外承诺语义）。模板与 TilingKey 的对应关系由 §3.2 单一承接，本节不重复。

**(4) op_api —— ACLNN 适配层（不交付）**

- **ACLNN 接口生成路径**：`ACLNNTYPE=aclnn_exclude` —— 构建系统不生成 aclnn 接口；L2（GE IR，`op_graph/`）与 L0（`op_host/` + `op_kernel/`）均手写交付，**`op_api/` 目录不创建**。
- 依据：三仓与 canndev 均无 `aclnnL2Normalize*` 基线接口，且用户红线明确三仓不存在的新算子不新增 aclnn 适配（REQUIREMENTS §5）；`docs/aclnnL2Normalize.md` 仅作交付件审计、记录"不适用"结论，不代表接口存在、计划新增或可被调用。
- 因此本算子无 ACLNN 接口参数定义（REQUIREMENTS §5.2 明确禁止为满足模板杜撰两段式 aclnn 原型）。

**RegBase 四层模型与逻辑部件的映射**

| RegBase 层 | 本算子落点 | 关键内容 |
|---|---|---|
| ① Host/tiling 层 | `op_host/` | 平台信息动态获取、axis 规范化、合轴、tiling 参数与模板维度编码（`ASCENDC_TPL_SEL_PARAM`） |
| ② Kernel outer shell | `op_kernel/l2_normalize.cpp` | 唯一入口 + 编译期模板参数分发；TPipe/TQue/TBuf 管道与双缓冲编排 |
| ③ UB 层 | `arch35/` 各模板的 `CopyIn → Compute → CopyOut` | `DataCopyPad` GM↔UB（MTE2/MTE3）；`ReduceSum<Pattern::Reduce::AR/RA>` 批量归约（kernel-side 高阶 API）；`Duplicate` 归约 buffer 预清零 |
| ④ VF 层 | `arch35/` 各模板 `__VEC_SCOPE__` 内 | `RegTensor`/`MaskReg` 寄存器计算：`Cast`（FP16↔FP32）、`Mul`、`Maxs`、`Sqrt`、`Div`、`DataCopy<LoadDist::DIST_BRC_B32>` 标量广播、repeat 形态 `src1RepStride=0` 广播 |

> RegBase 并非"只有 VF"：outer shell 的 GM↔UB 搬运（`DataCopyPad`）与批量行归约（`ReduceSum<Pattern::Reduce::AR>`，kernel-side 高阶 API）同属 RegBase 工程的合法组成（DESIGN_PREP §1 选择依据）。

### 2.2 开发视图

算子仓目录结构（工程形态基线，对齐同族 `ops-nn/norm/l2_normalize_grad` 的 arch35 registry-invoke 形态）：

```text
ops-nn/norm/l2_normalize/
├── CMakeLists.txt                       # SUPPORT_COMPUTE_UNIT=ascend950，SUPPORT_TILING_DIR=arch35，ACLNNTYPE=aclnn_exclude
├── README.md                            # 支持面声明（空 Tensor、重复轴在探测/确认前不得写成承诺能力）
├── docs/                                # REQUIREMENTS.md / spec.yaml / DESIGN.md / PLAN.md / aclnnL2Normalize.md（aclnn 不适用审计文档）
├── op_graph/
│   └── l2_normalize_proto.h             # GE IR：REG_OP 与 canndev 权威基线逐 token 一致（x / y / axis{} / eps 1e-4f）
├── op_host/
│   ├── l2_normalize_def.cpp             # OpDef + AICore().AddConfig("ascend950", ...)，动态 shape 支持
│   ├── l2_normalize_infershape.cpp      # 一进一出：shape / shape range / dtype 传播
│   ├── arch35/
│   │   └── l2_normalize_tiling.{h,cpp}  # TilingFunc + TilingParse；PlatformAscendC 动态取核数/UB
│   └── config/ascend950/
│       └── l2_normalize_binary.json     # float16 / float32 双 binary 变体
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")
│   ├── l2_normalize.cpp                 # kernel 入口（模板参数编译期分发）
│   └── arch35/
│       ├── l2_normalize_tiling_key.h             # ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL
│       ├── l2_normalize_tiling_data.h            # TilingData 结构
│       ├── l2_normalize_regbase_common.h         # 公共常量 + LoadAndCast/StoreY（FP16↔FP32 寄存器 Cast）
│       ├── l2_normalize_regbase_elewise.h        # 逐元素计算模板（axis=[]）
│       ├── l2_normalize_regbase_ar_full_load.h   # AR 全载模板
│       ├── l2_normalize_regbase_ar_split_d.h     # AR 分载模板
│       ├── l2_normalize_regbase_ara_strided.h    # ARA 跨步模板
│       ├── l2_normalize_regbase_multi_seg.h      # 多段 R 嵌套展开模板
│       └── l2_normalize_empty.h                  # 空 Tensor 兜底
└── tests/
    ├── st/arch35/ttk_kernel_l2_normalize_st.csv
    └── ut/op_host/                      # tiling UT + infershape UT
```

**架构目录说明（按实际目标架构）**：

- 目标架构为 DAV_3510（Ascend 950PR / Ascend 950DT），仓架构目录为 **`arch35`**，是本算子唯一的架构目录；目标配置名 `ascend950`。
- Kernel 计算模板与 tiling 实现按 `op_kernel/arch35/`、`op_host/arch35/` 隔离；算子配置位于 `op_host/config/ascend950/`；`op_graph` 原语与 `op_host` 公共文件（def / infershape）不分架构目录。
- 不新增、不修改 A2/A3（arch22 等）任何代码路径、Kernel 选择与配置；REG_OP 为跨产品公共 IR 契约，Kernel 注册仅面向 `ascend950`。

**op_api 目录说明**：本工程**不创建 `op_api/` 目录**——`ACLNNTYPE=aclnn_exclude` 且无 aclnn 基线接口（见 §2.1(4)），故无手写/自动生成的 op_api 文件划分；aclnn 相关仅保留 `docs/aclnnL2Normalize.md` 审计结论。

### 2.3 运行视图

本节只描述运行期数据流；TilingKey / 模板划分由 §3.2 / §3.4 单一承接，此处不重复。

**端到端数据流**：

```text
GE 构图（REG_OP L2Normalize）
        │ registry invoke（框架按输入 dtype 选择 L2Normalize_float16 / L2Normalize_float32 binary 变体）
        ▼
[Host]  InferShape：y.shape = x.shape（含 shape range 传播）、y.dtype = x.dtype、ND
        TilingFunc：PlatformAscendC 动态取 AIV 核数与 UB 容量
                    → axis 规范化（负轴转正 / 去重 / 越界校验）+ 合轴（A/R 交替序列）
                    → 分块参数 + 模板选择维度编码 → SetTilingKey / SetBlockDim(usedCoreNum)
        │ tiling 数据 / TilingKey / BlockDim
        ▼
[AIV Kernel]（GetBlockIdx() 与 usedCoreNum 比较，裁剪越界核）
        GM x ──DataCopyPad（MTE2）──▶ UB inQueueX（双缓冲）
                    │ DeQue → VF/UB 计算（FP16 输入先 Cast 升 FP32，中间计算全程 FP32）
                    │   ① Mul：sq = x²
                    │   ② ReduceSum：s = Σ sq（axis 为空列表时退化为恒等，s = x²）
                    │   ③ Maxs：m = max(s, eps)   ← eps 为平方和下限，位于 sqrt 内部
                    │   ④ Sqrt：d = sqrt(m)
                    │   ⑤ 分母广播：d（keepdims）→ x.shape（算子内部广播，零物化广播 buffer）
                    │   ⑥ Div：y = x / d
                    │   ⑦ Cast 回 FP16（仅 float16 输出）
                    ▼ EnQue
        GM y ◀─DataCopyPad（MTE3）── UB outQueueY（双缓冲）
```

**运行步骤**：

1. **binary 选择与 Host 推导**：框架依输入 dtype 选择 binary 变体；InferShape 完成一进一出传播（含已知 rank 动态 shape 与 shape range）。
2. **Tiling**：TilingFunc 动态获取平台信息（AIV 核数、UB 容量），完成 axis 规范化与合轴，计算分块参数并编码模板选择维度，`SetBlockDim(usedCoreNum)` 下发。
3. **Kernel 启动与核裁剪**：各 AIV 以 `GetBlockIdx()` 与 `usedCoreNum` 比较，越界核直接返回，不写任何数据。
4. **CopyIn**：`DataCopyPad` 将 GM 中 `x` 的当前 tile 搬入 UB `inQueueX`（MTE2；`blockLen` 用有效字节数，非 32B 对齐行安全搬运）。
5. **Compute**：按上图 ①~⑦ 在 UB / VF 寄存器内完成计算。注意公式顺序为 **先 `max(s, eps)` 后 `sqrt`**（`sqrt(max(Σx², eps))`），与同族 grad 的 `max(sqrt(·), eps)` 相反，以 spec `math_semantics` 为唯一真值，禁止照抄 grad 顺序。
6. **CopyOut**：`DataCopyPad` 将 UB `outQueueY` 中的 `y` tile 写回 GM（MTE3）。
7. **循环推进**：tile 间以双缓冲流水推进，直至本核分得数据处理完毕。

**计算流随 axis 语义分化**（语义层面，非模板划分）：`axis` 为空列表时，步骤②退化为恒等（`s = x²`）、步骤⑤无跨元素广播，整条链为纯逐元素一元复合；`axis` 非空时为归约 + keepdims 分母内部广播（spec `broadcast.internal_broadcast`，`required_when: len(axis) > 0`）+ 逐元素除法。两种形态共用同一 kernel 入口与同一 GM→UB→VF→UB→GM 管道。

**片上资源使用**：

- **UB**：`inQueueX` / `outQueueY`（TQue，双缓冲）+ 归约中间 buffer（平方物化 buffer、归约结果 buffer、归约 API 的 tmpBuffer 等，随归约形态不同，逐项核算见 §3.10）。FP16 输入的 FP32 中间值在 VF 寄存器内完成 `Cast`，**不物化 FP32 中间 UB buffer**（UB 只按 dtype 原生大小申请）。UB 容量运行时获取（DAV_3510 典型 248KB 仅为参考值，禁止硬编码）。
- **L1**：不使用（纯 Vector / RegBase 算子，无 Cube / MatMul 数据流，无 L1 buffer 需求）。
- **workspace**：不使用（归约均在单核内完成，无跨核两阶段合并需求）；若 §3 实现阶段发现必须引入 workspace，将按 REQUIREMENTS §8.2 补充必要性、大小公式与上限分析。

**流水与确定性**：

- CopyIn / Compute / CopyOut 以 `InitBuffer(que, 2, size)` 双缓冲交错执行；归约 buffer 以 `Duplicate` 预清零，保证非对齐尾块不污染归约结果。
- 相同输入、属性、shape、tiling 与运行环境下输出可复现；归约并行拆分保持稳定累加次序（不同合法实现 / tiling 之间不承诺额外 bitwise 一致，但均须通过精度标准，见 REQUIREMENTS §4.8 / §8.3）。

### 2.4 用户视图

**唯一支持的调用方式：GE 图模式（GE IR / registry invoke）**。用户通过 GE 以 `REG_OP(L2Normalize)` 原语构图后，经 registry invoke 调用 `ascend950` 实现（接口契约见 §2.1(1) 代码块）。

**调用语义**：

- 功能：`y = x / sqrt(max(Σ_axis x², eps))`；`axis` 为空列表时不归约（`s = x²`），为逐元素归一化，不是 reduce-all、也不是默认轴 1。
- 输入 `x`：ND、rank 1-8、float16 / float32；不支持 0D 标量与 rank > 8。
- 属性 `axis`：ListInt，默认 `{}`；负轴按 rank 转正，合法范围 `[-rank, rank)`；多轴按集合归约，keepdims 语义由算子内部广播实现，输出 shape 不变。
- 属性 `eps`：Float，默认 `1e-4f`；平方和的逐元素下限、位于 sqrt 内部；无值域校验（`eps ≤ 0` / NaN / ±Inf 按纯浮点 `max → sqrt → div` 路径处理，结果细节待实测锁定）。
- 输出 `y`：shape、dtype、ND format 与 `x` 完全相同；无广播扩形、无 dtype 提升、无别名。
- shape 能力：GE 静态 shape 与已知 rank 动态 shape（含 shape range 传播）支持；GE 动态 rank 不承诺。

**不支持 / 不承诺的调用入口（不得对外宣传）**：

| 入口 | 状态 | 依据 |
|---|---|---|
| ACLNN（`aclnnL2Normalize*`） | 不支持 | 三仓与 canndev 无基线接口；用户红线：三仓不存在的新算子不新增 aclnn 适配 |
| torch_npu 单算子 | 不支持 | 不在需求范围 |
| torch.compile 入图 | 不支持 | 不在需求范围 |
| GE 动态 rank | 不承诺 | 权威契约无该能力标记 |
| 空 Tensor（任一维为 0） | 探测前不承诺 | spec 标记 `pending_device_probe`；上板探测修订契约前 README 不得宣称支持 |
| 重复 axis | 实际兼容但不作公开承诺 | 与 canndev classifier 去重行为保持等价结果，不写入公开支持面 |

**公开错误码**（`public_operator_contract` 范围）：`null_input`、`shape_mismatch`、`dtype_not_supported`、`attribute_value_out_of_range`；`internal_error` 仅属非规范基线探针（`non_normative_baseline_probe_only`），不在公开 operator 契约内。

**部署范围**：实现与 binary 仅面向 `ascend950` 配置（Ascend 950PR / Ascend 950DT）；A2/A3 等非目标产品不新增、不改变任何代码路径与运行行为。

## 3. 实现方案

### 3.1 技术路径决策

**选型结论（直接承接 DESIGN_PREP 路线决策，本章不重新决策）：RegBase（SIMD-Regbase）路线。**

| 项目 | 结论 |
|---|---|
| 目标产品 | Ascend 950PR、Ascend 950DT（非目标：A2/A3，不新增/不改变其代码路径） |
| SocVersion / NpuArch | ASCEND950 / DAV_3510（Device 编译宏 `__NPU_ARCH__=3510`，构建宏 `__DAV_C310__` 等价，不可按数值推断） |
| 仓库落点 | `ops-nn/norm/l2_normalize`，架构目录 `arch35`，目标配置名 `ascend950` |
| 触发条件 | 目标架构为 `DAV_3510` **且** 算子类型为 vector 类（Reduction 复合向量算子，无 Cube/MatMul 成分）→ 命中 RegBase 路线默认分支 |
| **最终路线** | **RegBase 四层模型**：Host/tiling 层 → kernel outer shell（`TPipe`/`TQue`/`TBuf`）→ UB 层 `CopyIn → Compute → CopyOut` → VF 层（`__VEC_SCOPE__` 内 `RegTensor`/`MaskReg` 寄存器计算） |

**选择依据**（详见 DESIGN_PREP §1）：

1. **路线决策规则命中**：DAV_3510 + vector 类算子，按架构优先规则默认走 RegBase，并经 `ascendc-regbase-best-practice` 白名单交叉验证。
2. **同族工程实证**：三仓唯一同族 `l2_normalize_grad` 的 arch35 实现即为 RegBase 工程，证明该路线在本仓 arch35 环境编译、上板可行。
3. **计算链全部 VF-safe**：核心链 `Mul → ReduceSum → Maxs → Sqrt → Div（+分母广播）` 每个环节均有 `basic_api/reg_compute/` 下的 VF-safe 签名，或 RegBase 工程合法的 kernel-side 高阶归约 API（见 §3.7 验证记录）。
4. **精度路径契合**：spec `numerical_stability.fp16_upcast_to_fp32` 要求 FP16 输入全链 FP32 中间计算。RegBase 在 VF 寄存器内完成 `Cast`（b16→b32 / b32→b16），FP32 中间值无需物化 UB buffer，比 MemBase 更省 UB，且与 canndev 数值意图一致。
5. **未选择路线的定位**：通用 SIMD/MemBase（LocalTensor 高阶 API 为主体）仅作备选，不覆盖最终路线。注意 RegBase 并非"只有 VF"：outer shell 的 GM↔UB 搬运（`DataCopyPad`）与批量归约（`ReduceSum<Pattern::Reduce::AR/RA>`、Level 2 `ReduceSum`，kernel-side 高阶 API）仍属 RegBase 工程的合法组成。

**路线对本章的约束**：同族 grad 的 kernel 入口使用旧式 `TILING_KEY_IS` 分发，只允许借鉴其计算写法，分发机制必须换成 `ASCENDC_TPL` 新模板参数机制（见 §3.2）；全文禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。

**公式顺序红线（全章有效）**：本算子分母为 **`sqrt(max(square_sum, eps))`——先 `Maxs` 后 `Sqrt`，eps 位于 sqrt 内部**（spec `numerical_stability.square_sum_floor_before_sqrt`）。同族 `l2_normalize_grad` 为 `max(sqrt(square_sum), eps)`（先 `Sqrt` 后 `Maxs`），顺序**相反**，严禁照抄 grad 的计算顺序。

### 3.2 模板划分总览

spec.yaml `op.paradigm_groups` 存在 2 条 `kind: combination` 条目（switch 属性 = `axis`），构成 2 条不同计算流，须在同一 kernel 入口经 TilingKey 分发。按 DESIGN_PREP §2 模板选型基线：

- **分区 A**：`axis == []`（含默认 `{}`）→ 激活范式 Elementwise → ElewiseNorm 模板（展平 dim0 一维线性处理）。
- **分区 B**：`axis` 非空（`when: non_empty`）→ 激活范式 Reduction + Broadcast（keepdims 分母 → x.shape 的算子内部广播，spec `broadcast.internal_broadcast`）→ 归约族模板。

**模板划分表**（TilingKey 语义名与参考编码沿用 DESIGN_PREP §2.2；实际 TilingKey 值由 `ASCENDC_TPL` 机制按 DECL 值索引编码生成，binary.json 落地时以实际编码值为准）：

| TilingKey（语义名/参考编码） | 模板 ID | 范式分区 | 激活范式 | 触发条件（Host tiling 判定） | dtype 覆盖 | shape 覆盖 | 存在原因 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ELEWISE` / 1000 | ElewiseNorm | A：`axis == []` | Elementwise | 转正去重后 `axis` 为空列表（spec：空 axis 不归约，`s = x²`） | float16 / float32 | ND，rank 1-8，展平 1D | 空 axis 是 spec 公式分支（`len(axes) > 0 ? sum : square`），须独立模板，禁止隐式替换为全轴归约或默认轴 1 |
| `AR_FULLLOAD` / 7000 | ArFullLoad | B：`axis` 非空 | Reduction + Broadcast（内部） | 合轴后单段 R 且 R 为尾轴（`a0Size == 1`），`rSize ≤ 全载阈值`（运行时按 UB 推导，§3.4 Step 4） | float16 / float32 | ND，rank 1-8，归约轴为尾轴 | 整行驻留 UB，一次 CopyIn 完成归约 + 归一化，无重复搬入（reduction/patterns.md AR-FullLoad 分支） |
| `AR_SPLIT_D` / 7010 | ArSplitD | B：`axis` 非空 | Reduction + Broadcast（内部） | 合轴后单段 R 且 R 为尾轴，`rSize > 全载阈值` | float16 / float32 | 同上，R 超长 | 整行放不下 UB，须列方向分 chunk 两遍扫描、跨 chunk 合并 partial sum（reduction/patterns.md AR-ColSplit 分支） |
| `ARA_STRIDED` / 7020 | AraStrided | B：`axis` 非空 | Reduction + Broadcast（内部） | 合轴后单段 R 且 R 非尾轴（`a0Size > 1`）。**含全载/分载两形态**（判定见 §3.4 判定表优先级 5/6，对称于 AR 侧优先级 3/4）：`R ≤ R_max` → 全载形态（rChunk = R，对应范式 ara-fullload 分支）；`R > R_max` → 分载形态（rChunk = R_max 行分批 + 跨批 Add 合并，对应范式 ara-rowsplit 分支） | float16 / float32 | ND，rank 1-8，归约轴非尾轴 | R 维 stride 分布，须 `[rChunk, colAlign]` 块搬入 + `Pattern::Reduce::RA` 列向归约（reduction/patterns.md ARA）。两形态数据流/Buffer 模型同构（分载仅增加行分批循环与跨批累加），经 `rChunk` 参数化合一为单模板，不额外拆分 TilingKey |
| `MULTI_SEG` / 7030 | MultiSeg | B：`axis` 非空 | Reduction + Broadcast（内部） | 合轴后 R 段数 ≥ 2（ARAR/ARARA…，非连续归约轴） | float16 / float32 | ND，rank 1-8，多轴/非连续归约轴 | 多段 A/R 交替须嵌套展开，每段独立走 AR/ARA 局部策略，段间 partial 累加（reduction/multi-axis-transform.md） |
| `EMPTY` / 8000 | Empty | B（兜底路由） | —（保护分支） | `totalNum == 0`（任一维为 0），Host 判定优先级最高，统一路由到分区 B | float16 / float32 | 任一维为 0 | spec 空 Tensor 为 `pending_device_probe`，本分支仅保证 Host tiling 不越界、kernel 不访问数据直接返回，**不对外承诺语义** |

**TilingKey 总量：6 个（分区 A 1 个 + 分区 B 5 个）**。ARA 全载/分载**不拆分** TilingKey（两形态同构合一，判定依据显式留痕于 §3.4 判定表与 `rChunk` 字段），TilingKey 维持 6 个。dtype（float16/float32）**不进 TilingKey DECL**（DECL 仅 `partition`/`mode` 两个 uint 维度）：经 `binary.json` 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）+ 框架按输入 dtype 选择变体，kernel 侧以编译期 `DTYPE_X` 实例化区分（同族 grad `l2_normalize_grad.cpp:17` 注释同机制，与 §3.5 表述一致）。TilingKey 数量 6 落入 4~6 区间 → iteration_count = 2（必须穿刺），迭代划分见 §7 与 PLAN.md（与 DESIGN_PREP §2.2 一致）。

**统一 TilingKey 声明与枚举（横向组合强制约束）**——单 kernel 入口、单 `ASCENDC_TPL_ARGS_DECL`，首字段为分区选择维度 `partition`（kernel 入口最先读它决定走哪条流），其后为子模板字段 `mode`（按各分区 patterns.md 完整枚举：分区 A 唯一子模板 ELEWISE；分区 B 为 4 个归约子模板 + EMPTY 兜底）。dtype 不进 TilingKey：

```cpp
// op_kernel/arch35/l2_normalize_tiling_key.h
#include "ascendc/host_api/tiling/template_argument.h"

namespace L2NormalizeTpl {
// 分区选择维度（首字段）：paradigm_groups switch=axis 的两分区
constexpr uint32_t PARTITION_ELEMENTWISE = 0;  // 分区 A：axis == []（含默认 {}）
constexpr uint32_t PARTITION_REDUCTION   = 1;  // 分区 B：axis 非空；EMPTY 兜底统一路由至此分区
// 子模板维度：分区 A 子模板 + 分区 B 子模板（含 EMPTY 兜底）
constexpr uint32_t MODE_EMPTY       = 0;  // 空 Tensor 兜底（totalNum == 0）
constexpr uint32_t MODE_ELEWISE     = 1;  // 分区 A：y = x / sqrt(max(x*x, eps))，逐元素
constexpr uint32_t MODE_AR_FULLLOAD = 2;  // 分区 B：AR 全载（R 尾轴，整行驻留 UB）
constexpr uint32_t MODE_AR_SPLIT_D  = 3;  // 分区 B：AR 分载（R 尾轴，列方向分 chunk 两遍扫描）
constexpr uint32_t MODE_ARA_STRIDED = 4;  // 分区 B：ARA（R 非尾轴，RA 列向归约；rChunk 参数化全载/分载）
constexpr uint32_t MODE_MULTI_SEG   = 5;  // 分区 B：多段 R 嵌套展开（R 段数 >= 2）
}  // namespace L2NormalizeTpl

ASCENDC_TPL_ARGS_DECL(
    L2Normalize,
    ASCENDC_TPL_UINT_DECL(partition, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                          L2NormalizeTpl::PARTITION_ELEMENTWISE,
                          L2NormalizeTpl::PARTITION_REDUCTION),   // ⭐ 分区选择（首参）：入口最先读它分发到对应流
    ASCENDC_TPL_UINT_DECL(mode, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                          L2NormalizeTpl::MODE_EMPTY, L2NormalizeTpl::MODE_ELEWISE,
                          L2NormalizeTpl::MODE_AR_FULLLOAD, L2NormalizeTpl::MODE_AR_SPLIT_D,
                          L2NormalizeTpl::MODE_ARA_STRIDED, L2NormalizeTpl::MODE_MULTI_SEG));

ASCENDC_TPL_SEL(
    // ── 分区 A：axis == [] ──
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::PARTITION_ELEMENTWISE),
        ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::MODE_ELEWISE)),          // ELEWISE
    // ── 分区 B：axis 非空 ──
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::PARTITION_REDUCTION),
        ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::MODE_EMPTY)),            // EMPTY 兜底
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::PARTITION_REDUCTION),
        ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::MODE_AR_FULLLOAD)),      // AR_FULLLOAD
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::PARTITION_REDUCTION),
        ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::MODE_AR_SPLIT_D)),       // AR_SPLIT_D
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::PARTITION_REDUCTION),
        ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::MODE_ARA_STRIDED)),      // ARA_STRIDED（含全载/分载）
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::PARTITION_REDUCTION),
        ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2NormalizeTpl::MODE_MULTI_SEG)));       // MULTI_SEG
```

说明：

- 共 6 条 `ASCENDC_TPL_ARGS_SEL`（分区 A 1 条 + 分区 B 5 条），与上表 6 个 TilingKey 一一对应；每条首字段用 `partition` 取值标注所属分区。
- **禁止**为每条流各写独立 DECL，**禁止**声明多个 kernel 入口（入口见 §3.5）。
- 实际 TilingKey 编码由 `GET_TPL_TILING_KEY` 按 DECL 值的列表索引计算（`template_argument.h` `FastEncodeTilingKeyDirect`，总位宽 ≤ 64 bit），Host 侧只需传语义值（见 §3.4）。

### 3.3 TilingData 结构体

两条计算流的 TilingData struct 不同，**不注册单一 struct**（kernel 入口用 `REGISTER_NONE_TILING` + `GET_TILING_DATA_WITH_STRUCT` 按流取数，见 §3.5）。两 struct 均为纯 C++ struct，Host 原始字节写入、kernel 原始字节读出（memcpy 语义配对）。

**分区 A：`L2NormalizeElewiseTilingData`**（axis=[]，展平 1D 逐元素；字段依据 elewise/tiling.md 最小可执行模板）：

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `eps` | float | spec 属性原样下发（Host 不做任何值域校验） |
| `totalNum` | int64_t | 展平元素总数 `dim0 = ∏shape` |
| `usedCoreNum` | int32_t | 实际使用核数（`SetBlockDim`；kernel `GetBlockIdx()` 与之比较做核裁剪） |
| `blockFormer` | int64_t | 每核基础元素数（对齐 512 元素，`ELEM_ALIGN_FACTOR`） |
| `blockNum` | int64_t | 虚拟 block 数 |
| `blockTail` | int64_t | 尾 block 元素数（可能小于 `blockFormer`） |
| `ubFormer` | int64_t | UB tile 基础元素数：`ubFormer = (maxElemNum / alignFactor) × alignFactor`，即 **maxElemNum 按 256B 向下对齐的取值**。其中 `alignFactor = 256B / es` 是对齐粒度（fp32=64 / fp16=128 元素）——它是 ubFormer 取值的对齐单位，**不是 ubFormer 本身的取值**，ubFormer 典型值远大于该粒度（elewise/tiling.md §二公式） |
| `ubLoopOfFormerBlock` / `ubTailOfFormerBlock` | int64_t | 首 block 的 UB 循环次数 / 尾部大小 |
| `ubLoopOfTailBlock` / `ubTailOfTailBlock` | int64_t | 尾 block 的 UB 循环次数 / 尾部大小 |

**分区 B：`L2NormalizeReductionTilingData`**（axis 非空，覆盖 AR_FULLLOAD / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG / EMPTY）：

| 字段分组 | 字段 | 类型 | 用途 | 适用模式 |
| --- | --- | --- | --- | --- |
| 公共 | `eps` | float | spec 属性原样下发（无值域校验） | 全部 |
| 公共 | `usedCoreNum` | int32_t | 实际核数（核裁剪） | 全部 |
| 公共 | `shape[9]` | uint64_t | 合轴后 A/R 交替维度序列（消除 size=1 冗余 **A** 维、合并相邻同类型轴后 ≤ 8 维；size=1 的 **R 维保留**——消歧见 §3.4 Step 3；rank ≥ 5 的多段 pattern 经 PadDimOne 统一到 **8 维（ARARARAR）或 9 维（ARARARARA）口径**——A 结尾的奇数段序列 pad 到 9 维、R 开头序列前置 A[1] 后最多 9 维，故容量取 9 槽，见 §3.5(5)） | 归约 4 模式 |
| 公共 | `strides[9]` | uint64_t | 合轴后各维元素步进（容量与 `shape[9]` 同口径） | 归约 4 模式 |
| 公共 | `segCount` | uint32_t | R 段数（1 = 单段；≥ 2 → MULTI_SEG） | 归约 4 模式 |
| 公共 | `a1Size` | uint64_t | 单段口径最外层 A 乘积 | 单段 3 模式 |
| 公共 | `rSize` | uint64_t | 单段 R 大小 | 单段 3 模式 |
| 公共 | `a0Size` | uint64_t | R 右侧 A 乘积（AR 路径 = 1；ARA 路径 > 1） | 单段 3 模式 |
| 公共 | `tilesTotal` | uint64_t | 多核总工作单元（AR：行数；ARA：`a1Size × a0Outer`） | 归约 4 模式 |
| 公共 | `blockFactor` / `tailCoreTiles` | uint64_t | 每核工作单元数 / 尾核单元数 | 归约 4 模式 |
| AR 专用 | `colsAlign2VL` | uint64_t | AR 行 stride：`rSize` 向上对齐到 2VL（fp32 128 元素，`Pattern::Reduce::AR` 约束） | AR_FULLLOAD / AR_SPLIT_D |
| AR 专用 | `ubFactorN` | uint64_t | 每批驻留/处理的行数（FULLLOAD 由 UB 推导；SPLIT_D = 1，逐行两遍扫描） | AR_FULLLOAD / AR_SPLIT_D |
| AR 专用 | `numChunks` / `chunkCols` / `lastChunkSize` | uint64_t | 每行列方向 chunk 数 / chunk 大小 / 尾 chunk 有效元素（FULLLOAD 固定 `numChunks=1, chunkCols=rSize`） | AR_SPLIT_D（FULLLOAD 取单位值） |
| ARA 专用 | `tileA0Len` | int64_t | A0 方向 tile 列数（三约束取最小：UB 容量 / A0 维度 / 多核均衡） | ARA_STRIDED / MULTI_SEG（最内段） |
| ARA 专用 | `alignedCols` | uint64_t | `tileA0Len` 32B 对齐后列数 | ARA_STRIDED / MULTI_SEG（最内段） |
| ARA 专用 | `a0Outer` | uint64_t | A0 切块数 `⌈a0Size / tileA0Len⌉` | ARA_STRIDED |
| ARA 专用 | `rChunkMax` | uint64_t | Host 按两步公式推导的单批 R 行数上限：**先按 UB 推导 `R_ub`（行批全部命名 buffer 不等式，§3.4 Step 4），再 `min(R_ub, 255)`（repeatTimes ≤ 255），`max(…, 1)` 兜底**（ara-fullload.md §3.1） | ARA_STRIDED / MULTI_SEG（段内复用） |
| ARA 专用 | `rChunk` | uint64_t | ARA_STRIDED 实际单批搬入行数 = `min(rSize, rChunkMax)`：**`rChunk == rSize` ⟺ 全载形态（对应范式 ara-fullload）；`rChunk < rSize` ⟺ 分载形态（对应范式 ara-rowsplit，行分批 + 跨批 Add 合并）**——全载/分载判定结果的显式留痕字段 | ARA_STRIDED |

EMPTY 模式仅填 `eps` 与 `usedCoreNum = 1`，其余字段不使用。所有 tile/对齐参数均由 Host 运行时按 `ubSize` 动态推导（§3.4），struct 中不出现硬编码的核数或 UB 容量。

### 3.4 Host 侧 Tiling 方案

Host tiling 位于 `op_host/arch35/l2_normalize_tiling.{h,cpp}`，注册沿用 `IMPL_OP_OPTILING(...).Tiling(...).TilingParse<...>(...)` 形态（同族 grad `l2_normalize_grad_tiling.cpp:279-281` 同构）。流程：

**Step 1 — 输入与属性读取、校验**（错误码对应 spec `error_codes` 公开契约范围）：

1. `x` 输入存在性校验（`null_input` → `GRAPH_FAILED`）。
2. rank 校验：`rank(x) ∈ [1, 8]`，否则 `shape_mismatch` 拒绝（spec `shape_constraints.global_constraints`）。
3. dtype 校验：`x ∈ {DT_FLOAT16, DT_FLOAT}`，否则 `dtype_not_supported` 拒绝（spec `dtype_policy.supported_combinations`，输出同 dtype，一进一出）。
4. 属性 `axis`（`ListInt`，默认 `{}`）：
   - 负轴按 rank 转正（`a < 0 → a + rank`）；
   - 越界（∉ `[-rank, rank)`）报 `attribute_value_out_of_range`（`GRAPH_FAILED`）；
   - 等价去重（`list(set(axis))` 语义，与 canndev classifier 一致，保证等价结果；**不作为对外承诺能力**，spec notes 明确重复轴不增加测试契约）。
5. 属性 `eps`（`Float`，默认 `1e-4f`）：**原样读取下发，不做 `eps > 0`、有限值或任何值域校验**（spec attributes.eps.semantics 红线：Host 不得额外施加校验）。

**Step 2 — 平台信息（动态获取，禁止硬编码）**：

- `platform_ascendc::PlatformAscendC(context->GetPlatformInfo())`；
- `GetCoreNumAiv()` 取 AIV 核数（返回 0 视为失败）；`GetCoreMemSize(CoreMemType::UB, ubSize)` 取 UB 容量（248KB 仅为 DAV_3510 典型值——SDK 常量佐证 `TOTAL_UB_SIZE = 248*1024`（`kernel_utils_constants.h:165-175`，`__NPU_ARCH__==3510`），非可硬编码常量）。

**Step 3 — 分区与 TilingKey 判定**（读取 paradigm_groups 的 switch 属性 `axis`，映射分区 ID；判定优先级从上到下）：

| 优先级 | 判定条件 | (partition, mode) | 后续 tiling 动作 |
| --- | --- | --- | --- |
| 1 | `totalNum == 0`（任一维为 0） | `(PARTITION_REDUCTION, MODE_EMPTY)` | `SetBlockDim(1)`，TilingData 仅填 `eps`，直接写入返回；不访问数据 |
| 2 | 转正去重后 `axis` 为空列表 | `(PARTITION_ELEMENTWISE, MODE_ELEWISE)` | 展平 1D tiling（见下） |
| 3 | 合轴后 `segCount == 1` 且 `a0Size == 1`（R 为尾轴）且 `rSize ≤ 全载阈值` | `(PARTITION_REDUCTION, MODE_AR_FULLLOAD)` | AR 全载 tiling |
| 4 | 合轴后 `segCount == 1` 且 `a0Size == 1` 且 `rSize > 全载阈值` | `(PARTITION_REDUCTION, MODE_AR_SPLIT_D)` | AR 分载 tiling |
| 5 | 合轴后 `segCount == 1` 且 `a0Size > 1` 且 `R ≤ R_max`（**ARA 全载阈值**，两步公式见 Step 4） | `(PARTITION_REDUCTION, MODE_ARA_STRIDED)`，**全载形态**：`rChunk = rSize` | ARA tiling（单批全载，无跨批合并；对应范式 ara-fullload 分支） |
| 6 | 合轴后 `segCount == 1` 且 `a0Size > 1` 且 `R > R_max` | `(PARTITION_REDUCTION, MODE_ARA_STRIDED)`，**分载形态**：`rChunk = rChunkMax` | ARA tiling（行分批 + 跨批 Add 合并；对应范式 ara-rowsplit 分支） |
| 7 | 合轴后 `segCount ≥ 2` | `(PARTITION_REDUCTION, MODE_MULTI_SEG)` | 多段 tiling（保守参数） |

优先级 5/6 与 AR 侧优先级 3/4 对称，构成范式 S2 判定流程（"UB 能容纳所有 R×tileA0Len 数据 → FullLoad，否则 RowSplit"）的显式留痕；两形态合一到 `MODE_ARA_STRIDED` 单模板的理由见 §3.2 模板划分表 ARA_STRIDED 行。

合轴（DimensionCollapse，reduction/broadcast patterns 公共前置）：每维标记 A（保留）/ R（归约）→ 消除 size=1 且内存连续的冗余维 → 合并相邻同类型轴（乘积）→ 得到 A/R 交替序列，写入 `shape[]`/`strides[]`/`segCount`。

**size=1 冗余维消除消歧（spec boundary case 2「reduce 轴长度为 1」承接）**：消除仅针对 **A 维**；**size=1 的 R 维保留**。依据：① 归约轴长度 1 时 `sum(x²)=x²`（单元素归约 ≡ 恒等），由 AR 以 `rSize=1`、ARA 以 `rChunk=1`（`rChunkMax` 含 `max(…,1)` 兜底，见 Step 4）自然覆盖，数学结果与逐元素公式等价；② 上方判定表优先级 3~7 均以 `segCount ≥ 1` 为前提，且优先级 2 的 ELEWISE 严格对应「转正去重后 axis 为空列表」的 paradigm_groups switch 语义（§3.2，禁止隐式替换）——若连 R 维一并消除，非空 axis 且归约轴全部 size=1 的输入会得到 `segCount=0`，在判定表无匹配死角，故不消除。例：`x.shape=[2,1,3]`、`axis=[1]` → R 维保留 → `A(2),R(1),A(3)`、`segCount=1`、`a0Size=3` → 优先级 5 路由 ARA_STRIDED（`rSize=1`、`rChunk=1`，全载形态）；R 为尾轴时（如 `x.shape=[2,3,1]`、`axis=[2]`）同理走 AR（`rSize=1` 恒 ≤ 全载阈值）。

**Step 4 — 各模板 tiling 参数推导**：

- **ELEWISE**（elewise/tiling.md 公式）：
  - 核数：`coreNum = min(⌈totalNum × minDtypeBits / MIN_TILING_BITS(4KB)⌉, availableCoreNum)`（每核至少 4KB 数据）；
  - `blockFormer = ⌈⌈totalNum / coreNum⌉ / 512⌉ × 512`（多核 512 元素对齐）；`blockNum = ⌈totalNum / blockFormer⌉`；`blockTail = totalNum − (blockNum−1) × blockFormer`；
  - `ubFormer`：`bufferNum = 4`（in×2 + out×2 双缓冲），`maxElemNum = (ubSize − extraSize) × 8 / (bufferNum × dtypeBits)`，按 256B 向下对齐（对齐粒度 fp32=64 / fp16=128 元素，ubFormer 取值本身远大于粒度，口径见 §3.3）；据此得首/尾 block 的 `ubLoop*` / `ubTail*` 字段。
- **AR_FULLLOAD**：
  - `colsAlign2VL = ⌈rSize / (2VL)⌉ × (2VL)`（fp32 128 元素，`Pattern::Reduce::AR` 行 stride 对齐约束）；
  - 全载阈值：满足 `ubFactorN ≥ 1` 的最大 `rSize`，按 §3.10 含**全部命名 buffer**（in/out 队列 + sqBuf + tmpSumBuf + **AR tmpBuf**）的不等式 `(2·es + 2·es + 4)·U·B + AlignUp(U, VL)·4 + max(ComputeReduceBufSize(U·B), 4096) ≤ ubSize − UB_RESERVED` 运行时求解；`UB_RESERVED` 取 8KB 量级，参照同族 grad，作为 TQue/TBuf 对齐与调度余量，在 tiling 公式中显式给出；
  - `ubFactorN = ⌊可用元素预算 / colsAlign2VL⌋`（≥ 1）；多核按行均分（`rowsPerCore` / `usedCoreNum` / 尾核行数）。
- **AR_SPLIT_D**：`ubFactorN = 1`（逐行两遍扫描）；`chunkCols` 按 UB 推导（含 sqBuf chunk 物化 + Level 2 tmpBuf 的全部命名 buffer 不等式，见 §3.10），`numChunks = ⌈rSize / chunkCols⌉`，`lastChunkSize = rSize − (numChunks−1) × chunkCols`；多核按行均分。
- **ARA_STRIDED**：
  - `rChunkMax` **两步公式**（ara-fullload.md §3.1，先 UB 推导再取 repeat 上限）：
    1. **UB 侧推导**：`R_ub = ⌊(ubSize − UB_RESERVED − alignedCols×4 − 4096) / ((2·es + 2·es + 4) × alignedCols)⌋`（行批全部命名 buffer：in/out 队列 + sqBuf + denBuf + tmpBuf；tmpBuf 先以 4KB 下限代入）；
    2. **tmpBuf 复核**：`tmpBuf₁ = max(ComputeReduceBufSize(R_ub × alignedCols), 4096)`；若 `(2·es+2·es+4)·R_ub·alignedCols + alignedCols×4 + tmpBuf₁ > ubSize − UB_RESERVED`，则 `R_ub −= 1` 重验（R_ub 减小 → tmpBuf 非增，必收敛；本算子可行域内 tmpBuf 恒为 4KB 下限，复核通常一次通过）；
    3. **repeat 上限**：`rChunkMax = max(1, min(R, 255, R_ub))`；`rChunk = min(rSize, rChunkMax)`（全载/分载判定结果的落点）。
  - `tileA0Len` 三约束取最小（UB 容量 / A0 维度 / 多核负载均衡，ara-fullload.md §3.2）；其中 UB 约束按 **rChunk 行批预算**核算——不能用"完整 R 的 factorMax clamp 到 1"替代该约束（R 超限时 factorMax 被夹到 1，`[255, 64]` 级 tile 在 fp32 下仍放不下 UB，见 §3.10 数值演算）；`alignedCols = ⌈tileA0Len × 4B / 32B⌉ × 32B / 4B`；`a0Outer = ⌈a0Size / tileA0Len⌉`；`tilesTotal = a1Size × a0Outer` 多核均分。
- **MULTI_SEG**：复用 ARA 口径给最内段 `tileA0Len`/`alignedCols`，`rChunkMax` 按上述两步公式取值（各段 R ≤ rChunkMax 时段内单批）；段内其余参数由 kernel 依 `shape[]`/`strides[]` 现场推导（正确性优先，允许多遍扫描）。

**正交维度评估**（reduction/patterns.md「正交维度」表逐项对标留痕；分支确定后按算子特征与数据规模选择）：

| 维度 | 选项 | 范式适用条件 | 本算子评估 | 结论 |
| --- | --- | --- | --- | --- |
| 算法选择 | Welford Online | 分载 + 流式计算两个相关统计量（第二个依赖第一个增量更新，如 var/std） | 本算子仅一个统计量（平方和），无联动统计量 | 不采用 |
| 多核策略 | Group Reduce（R 跨核） | R 太大单核处理不完 + A 太小不足以并行 | 命中场景：`a1Size`（行分组数）远小于核数且 R 极大——极端为**全轴归约退化**（axis 覆盖全部轴 → 合轴后 A1=1、a0Size=1、R=totalNum，按行均分退化为 `usedCoreNum=1` 单核逐 chunk 扫描，恰命中范式 S5"R 太大单核处理不完 + A 太小不足以并行"） | **v1 不采用**（依据见下），列为性能风险与 v2 升级路径 |
| 精度策略 | 二分累加（Half-Interval） | 大向量 sum 精度敏感 | FP32 中间累加（spec `dtype_policy.accumulator_dtype: float32`）；Pattern/Level 2 归约 API 内部已是分层树形归约（counter-mode 两级 `ReduceCount`），chunk/批间顺序累加仅为少量 FP32 加法；精度门槛为标准混合容差（REQUIREMENTS §4.8） | v1 不显式引入；ST 精度报告超差时按 algorithms.md 升级 |
| 索引跟踪 | With-Index | 归约 + 返回极值位置 | 本算子无索引输出（y 与 x 同形，非 argmax 族） | 不采用 |

Group Reduce v1 不采用的依据：① REQUIREMENTS §7 无性能硬指标，正确性与契约完整优先；② 引入 Group Reduce 需 workspace（`coreNum × CeilAlign(outAAlign × 2 × sizeof(int32_t), 256)`）+ `SyncAll` 两阶段合并，破坏本设计 workspace=0 的交付简洁性（Step 6）；③ 退化场景在 v1 以单核 AR_SPLIT_D 形态保证功能正确（带宽受限、结果无损）；④ 升级路径明确：上板性能基线建立后若该场景成为热点，按 algorithms.md「Group Reduce」增补跨核分支（须同步修订 workspace 论证与 §7 迭代规划）。

**Step 5 — TilingKey 编码与 TilingData 写入**：

- `ASCENDC_TPL_SEL_PARAM(context, partition, mode)` → `context->SetTilingKey(...)`（传语义值，编码由 `GET_TPL_TILING_KEY` 完成；uint 维度值必须在 DECL 列表内）。
- 按流构造对应 struct（分区 A → `L2NormalizeElewiseTilingData`；分区 B → `L2NormalizeReductionTilingData`），经 `context->GetRawTilingData()->GetData()` 原始字节写入并 `SetDataSize(sizeof(struct))`，与 kernel 侧 `GET_TILING_DATA_WITH_STRUCT` 的 memcpy 语义配对（仓内配对参照 `cross_entropy_loss_tiling.cpp:392-394` `SaveToBuffer` + `SetDataSize` 形态）。
- `context->SetBlockDim(usedCoreNum)`。

**Step 6 — workspace**：`workspaceSize = 0`。理由：本设计全部归约在单核 UB + 寄存器内完成（行/列归约不跨核，无 Group Reduce 两阶段合并、无原子写——Group Reduce 取舍见上方正交维度评估），无中间结果需落 GM（REQUIREMENTS §8.2 要求 workspace 必要性论证——本设计不需要）。

**废弃宏禁令**：Host 侧不得使用 `BEGIN_TILING_DATA_DEF` / `TILING_KEY_IS`；TilingKey 一律走 `ASCENDC_TPL_SEL_PARAM` 模板参数机制。

### 3.5 Kernel 侧计算方案

**单 kernel 入口（未注册 struct 模式）**：两条计算流 TilingData struct 不同，无法注册单个 struct，入口首行 `REGISTER_NONE_TILING;`（禁止 `REGISTER_TILING_DEFAULT` / `REGISTER_TILING_FOR_TILINGKEY`，且不可与之混用），在每个 `if constexpr (partition == ...)` 分支内按该流 struct 类型分别 `GET_TILING_DATA_WITH_STRUCT`（禁止 `GET_TILING_DATA`）。入口模板参数顺序与 `ASCENDC_TPL_ARGS_DECL` 字段一致，首参 `partition`；dtype 经编译期 `DTYPE_X` 按 binary 变体实例化（fp16 → half，fp32 → float）：

```cpp
// op_kernel/l2_normalize.cpp
template <uint32_t partition, uint32_t mode>   // 首参 partition = 分区选择维度，字段顺序与 ASCENDC_TPL_ARGS_DECL 一致
__global__ __aicore__ void l2_normalize(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_NONE_TILING;   // 两条计算流 TilingData struct 不同，不注册单一 struct
    if constexpr (partition == L2NormalizeTpl::PARTITION_ELEMENTWISE) {          // ── 分区 A：axis == [] ──
        GET_TILING_DATA_WITH_STRUCT(L2NormalizeElewiseTilingData, tilingData, tiling);
        L2Normalize::ElewiseNorm<DTYPE_X> op;                                    // 唯一子模板 MODE_ELEWISE
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (partition == L2NormalizeTpl::PARTITION_REDUCTION) {     // ── 分区 B：axis 非空 ──
        GET_TILING_DATA_WITH_STRUCT(L2NormalizeReductionTilingData, tilingData, tiling);
        if constexpr (mode == L2NormalizeTpl::MODE_EMPTY) {
            return;                               // 空 Tensor 兜底：不访问 GM，直接返回
        } else if constexpr (mode == L2NormalizeTpl::MODE_AR_FULLLOAD) {
            L2Normalize::ArFullLoad<DTYPE_X> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else if constexpr (mode == L2NormalizeTpl::MODE_AR_SPLIT_D) {
            L2Normalize::ArSplitD<DTYPE_X> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else if constexpr (mode == L2NormalizeTpl::MODE_ARA_STRIDED) {
            L2Normalize::AraStrided<DTYPE_X> op;  // rChunk 参数化全载/分载两形态（§3.4 优先级 5/6）
            op.Init(x, y, &tilingData);
            op.Process();
        } else {  // MODE_MULTI_SEG
            L2Normalize::MultiSeg<DTYPE_X> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
}
```

各模板类共用结构：`Init()` 完成 `TPipe` 管道与 `TQue`/`TBuf` 注册（`InitBuffer(que, 2, size)` 双缓冲）；`Process()` 先做核裁剪（`GetBlockIdx() >= tilingData.usedCoreNum → return`），再按 tiling 字段驱动主循环。

> ⚠️ **公式顺序红线（再次强调）**：以下所有模板的分母计算均为 **`Maxs(square_sum, eps)` → `Sqrt`**（eps 在 sqrt 内部）。同族 `l2_normalize_grad` 是 `Sqrt` → `Maxs`，顺序相反，**严禁照抄 grad 顺序**。空 `axis` 时 `square_sum = x²`（逐元素），公式其余部分不变。

**（1）ElewiseNorm（ELEWISE，分区 A）**——展平 1D，逐元素复合链：

1. 核裁剪；按 `blockIdx` 定位本核 block（GM 偏移 = `blockFormer × GetBlockIdx()`），区分首/尾 block 取 `ubLoop*`/`ubTail*`（elewise/tiling.md §三：`isLastBlock = (blockIdx == blockNum − 1)`）。
2. 主循环逐 tile（完整块走全 mask，尾块先 `UpdateMask<T>(tailNum)` 生成 `MaskReg` 控制有效通道）：
   - `CopyIn`：`DataCopyPad(xLocal, xGm[offset], {1, tileBytes, 0, 0, 0}, padParams)`，`blockLen` 用有效字节数；
   - `__VEC_SCOPE__` 内 VF 计算（fp16 时全程寄存器内 FP32 中间计算，**不物化 FP32 中间 buffer**）：
     a. `LoadAndCast`：`DataCopy<T, dist>(xReg, __ubuf__ addr)` 载入；fp16 再 `Cast<float, half, widening trait>` 升 FP32（ZEROING）；fp32 直载；
     b. `sqReg = Mul(xReg, xReg, mask)`（平方）；
     c. `flooredReg = Maxs(sqReg, eps, mask)`（**eps 下限，sqrt 内部**；标量 helper，勿写成 Duplicate+Max）；
     d. `denReg = Sqrt(flooredReg, mask)`（**先 Maxs 后 Sqrt**）；
     e. `yReg = Div(xReg, denReg, mask)`；
     f. fp16：`Cast<half, float, RoundMode::CAST_RINT>` 收缩 + `DataCopy<T, StoreDist::DIST_PACK_B32>` 打包写回；fp32：直接 `DataCopy` store 到 `outQueueY`；
   - `CopyOut`：`DataCopyPad(yGm[offset], yLocal, {1, tileBytes, 0, 0, 0})`。
3. 边界：`totalNum` 非 512/256B 对齐由尾 block + `MaskReg` 尾块处理覆盖；rank 1-8 任意 shape 展平后同构。

**（2）ArFullLoad（AR_FULLLOAD，分区 B）**——`[A1, R]`，R 尾轴，整行驻留：

1. 核裁剪；按行均分定位本核行区间。
2. 每批 `ubFactorN` 行（DB=2 流水）：
   - `CopyIn`：`DataCopyPad`，`blockCount = ubFactorN`、`blockLen = rSize × es`（有效长度）、`dstStride` 按 `colsAlign2VL − rSize` 补位；行内 padding 区经 padParams 补零（`rightPadding=true` 避免 VEC_ERROR，同族用法）或 `Duplicate` 预清零，保证非对齐尾 lane 不污染归约；
   - VF：逐行 `LoadAndCast`（fp16 升 FP32）→ `Mul` 物化 `sq` 到 `sqBuf`（fp32，行 stride = `colsAlign2VL`）；
   - `Duplicate(tmpSumLocal, 0, ...)` 预清零归约结果 buffer；
   - 批量行归约：`ReduceSum<float, Pattern::Reduce::AR, true>(tmpSumLocal, sqLocal, tmpLocal, srcShape = {ubFactorN, colsAlign2VL}, srcInnerPad)`——**显式 sharedTmpBuffer 重载**（reduce.h:232-244），`tmpLocal` 取自 §3.9 `tmpBuf`（须为 UB LocalTensor，`reduce_sum_3510_impl.h:106-108` CheckTensorPos 强制）；`isReuseSource=true`（sq 归约后失效，inQueueX 中的 x 原行仍存活供除法复用，同族 grad 用法；保守可取 false）；`srcInnerPad` 按同族已验证用法传 false、行尾补零由 `srcShape[1]=colsAlign2VL` 表达，具体参数组合随 UT 覆盖（DESIGN_PREP §6 风险行承接）→ 每行 1 个 FP32 平方和；
   - 每行分母（**红线顺序**）：`Maxs(sumRow, eps)` → `Sqrt` → 结果写回 `tmpSumBuf` 对应行槽位（寄存器内完成）；
   - 归一化：重读本批 x 行（inQueue 实例仍有效，无需重复搬入）→ `DataCopy<float, LoadDist::DIST_BRC_B32>(denReg, tmpSumAddr + rowIdx)` 把该行分母标量广播到全 lane → `Div(xRowReg, denReg)` → fp16 收缩 Cast → store 到 `outQueueY`；
   - `CopyOut` 写 GM y。
3. 边界：`rSize` 非 2VL 对齐 → `colsAlign2VL` 补零 + 有效 `blockLen`；尾核行数少 → 尾批 `ubFactorN'` 行，mask/计数取有效行。

**AR 归约 API 选型论证（对标范式 S1 明文处方，偏离留痕）**：reduction/patterns.md S1 规定 AR 两模式"都使用 **Level 2 Reduce API**（数据连续，无需 Pattern）"，ar-fullload.md §4.1 亦推荐 Level 2 逐行（更简单、**无对齐要求**，签名 `ReduceSum<T>(dst, src, sharedTmpBuffer, count)`，已验证见 §3.7）。本设计主选 `Pattern::Reduce::AR` 批量形态（一次调用归约 `ubFactorN` 行），动机：① 避免逐行调用的循环与同步开销（行数多时调度成本显著）；② 同族 grad 已验证该形态在本仓 arch35 编译上板（`l2_normalize_grad_regbase_dx_full_load.h:143`）；③ 属 RegBase 工程 kernel-side 高阶 API 合法组成（DESIGN_PREP §1）。**代价（偏离标注）**：行 stride 须 2VL 对齐（`colsAlign2VL` + 行尾补零复杂度）。回退链：Level 2 逐行 `ReduceSum`（范式处方，无对齐要求）→ `WholeReduceSum`。UT 覆盖非 2VL 对齐 D 验证补零正确性。

**（3）ArSplitD（AR_SPLIT_D，分区 B）**——R 超全载阈值，逐行两遍扫描。**chunk 内一维求和 API = Level 2 `ReduceSum`（ar-colsplit.md §4.2 处方）**：

1. Pass1（求分母，逐行 × 列 chunk）：对每行按 `numChunks` 分块：
   - `CopyIn` chunk：`DataCopyPad`，`blockLen = chunkSize × es`（有效长度；尾 chunk 用 `lastChunkSize`）；
   - VF：`LoadAndCast`（fp16 升 FP32）→ `Mul`（寄存器内平方）→ store `sq` chunk 到 `sqBuf`（fp32，`chunkColsAlign` 对齐，Level 2 归约的 src）；
   - chunk 求和：Level 2 `ReduceSum<float>(chunkResultLocal, sqChunkLocal, tmpLocal, chunkSize)`（`count` 用有效长度 chunkSize——rLength vs rLengthAlign 对照表；`tmpLocal` 取自 §3.9 `tmpBuf`）→ `SetFlag/WaitFlag<HardEvent::V_S>(EVENT_ID0)` 事件同步 → `chunkResultLocal.GetValue(0)`（同族 grad `dx_split_d.h:117-120` 先例）；
   - 标量累加 `rowAcc += value`（每行 1 个 FP32 标量累加器，初始化 0——ReduceSum 分载合并规则）；
   - 该行全 chunk 完成后：`rowAcc` 写入 `tmpSumBuf[row]` → VF `Maxs(rowAcc, eps)` → `Sqrt`（**红线顺序**）→ 写回 `tmpSumBuf[row]` 槽位。
2. Pass2（归一化写回）：重读各 chunk → `DIST_BRC_B32` 广播该行分母 → `Div` → Cast → 写 `outQueueY` → GM。
3. 边界：尾 chunk 非对齐（`DataCopyPad` + 有效长度 count）；Pass1/Pass2 复用同一 inQueue（DB=2 交错）。

**DB=2 偏离论证（对标 ar-colsplit.md §2.1 Single Buffer 处方）**：范式分载分支按单缓冲串行分 chunk（`InitBuffer(que, 1, chunkCols×4)`）；本设计 `inQueueX`/`outQueueY` 保持 DB=2，动机：Pass1/Pass2 两遍扫描 + MTE2/MTE3 搬运与 VF 计算交错，双缓冲隐藏 chunk 间搬运延迟，提升流水吞吐。UB 预算已按 DB=2 全额核算（§3.9/§3.10，`chunkCols` 相应受预算约束），属有意增强，无正确性影响。

**（4）AraStrided（ARA_STRIDED，分区 B）**——`[A1, R, A0]`，R 非尾轴：

1. 核裁剪；多核按 `tilesTotal = a1Size × a0Outer` tile 均分。
2. 每 tile 按 `rChunk` 行批处理（`rChunk = min(rSize, rChunkMax)`：**全载形态** rChunk = rSize 单批完成；**分载形态** rChunk = rChunkMax 行分批，批间以 `Add` 逐元素合并到分母平方累加向量——等价范式 ara-rowsplit 跨 chunk 合并规则，`Duplicate` 清零初始化）：
   - `CopyIn`：`DataCopyPad`，`blockCount = rChunk`、`blockLen = tileA0Len × es`、`srcStride = (a0Size − tileA0Len) × es`（跨越 A0）、`dstStride = 0` → UB `[rChunk, alignedCols]`（列 32B 对齐）；
   - VF：`LoadAndCast` + `Mul` 物化 `sq [rChunk, alignedCols]`（fp32）到 `sqBuf`；`Duplicate` 清零；
   - `ReduceSum<float, Pattern::Reduce::RA>(denLocal, sqLocal, tmpLocal(RA 预留), srcShape = {rChunk, alignedCols}, ...)` 列向归约 → `[1, alignedCols]` 平方和向量（`srcShape[1]` 必须用 `alignedCols`；分载形态跨批累加到此向量）；
   - 分母向量（**红线顺序**）：`Maxs(denSqVec, eps)` → `Sqrt`；
   - 广播 + 除法：分母向量常驻 VF 寄存器、逐行复用（等价 MemBase repeat 形态 `src1RepStride=0` 的行广播语义，**零物化广播 buffer**）→ 逐行 `Div(xRowReg, denVecReg)` → Cast → store；
   - `CopyOut` 写 GM y tile。
3. 边界：`tileA0Len` 非 32B 对齐 → buffer/rowOffset 用 `alignedCols`、搬运/归约 count 用有效长度（rLength vs rLengthAlign 对照表）；`rChunkMax` 由 §3.4 两步公式保证物理不超 UB（数值演算见 §3.10）。

**（5）MultiSeg（MULTI_SEG，分区 B）**——R 段数 ≥ 2（ARAR/ARARA…）：

1. 按 multi-axis-transform 展开：A 轴嵌套循环，每段 R 依"右侧是否还有 A 维"独立走 AR 局部策略（右侧无 A）或 ARA 局部策略（右侧有 A）；单段 R 超过 `rChunkMax` 时段内分 chunk。**≥5 维统一口径（multi-axis-transform.md「高维 Pattern 的统一处理」）**：变换后 ≥5 维经 PadDimOne 统一到 **8 维（ARARARAR）或 9 维（ARARARARA）**——A 结尾的奇数段序列（5 维 ARARA / 7 维 ARARARA）pad 到 9 维；**R 开头序列前置 A[1]**（bn_training_reduce 先例：RNC… → 前置 A[1] → ARAR）；spec rank ≤ 8 经合轴/前置后最多 9 维，与 `shape[9]`/`strides[9]` 容量闭合（`Pattern::Reduce` 枚举支持到 9 维：`PATTERN_ARARARARA = 9`，reduce_common_util_impl.h:37-51）。
2. 段间 partial 累加（**两形态统一口径**）：累加器恒按"最内 A0 列向量（`alignedCols` × fp32）"分配与核算——ARA 段（右侧有 A）的 partial 向量逐元素 `Add` 合并；AR 段（右侧无 A）的行标量 partial 写入/累加到该列向量的对应槽位（列向量形态的单槽退化）；跨段 `+=` 合并（ReduceSum 分载合并规则，`Duplicate` 清零初始化）。
3. 全部段完成后对累加器统一 `Maxs(eps)` → `Sqrt`（**红线顺序**）→ 广播分母 → 按同构 A 嵌套结构重扫 x 做 `Div` → 写 y（正确性优先，允许多遍扫描）。

**（6）Empty（EMPTY，兜底）**：kernel 直接 return，不访问任何 GM/UB 数据。该分支仅保证空 shape 不越界；空 Tensor 行为属 spec `pending_device_probe`（boundary case `empty_tensor`），不对外承诺结果语义，上板探测后再修订契约。

**边界 case 与 spec 一致性小结**：

| case | 处理 | spec 依据 |
| --- | --- | --- |
| 空 `axis`（含默认 `{}`） | ELEWISE 逐元素 `s = x²`，禁止替换为全轴归约/默认轴 1 | math_semantics（`len(axes) > 0 ? sum : square`）、attributes.axis |
| reduce 轴长度 1（`x.shape=[2,1,3]`、`axis=[1]`） | 合轴时 size=1 的 R 维**保留**（冗余维消除仅针对 A 维，消歧见 §3.4 Step 3）→ `A(2),R(1),A(3)`、`segCount=1`、`a0Size=3` → 判定表优先级 5 路由 **ARA_STRIDED**（`rSize=1`、`rChunk=1` 全载形态；R 为尾轴时同理走 AR，`rSize=1`）。单元素归约 `sum(x²)=x²`，数学上与逐元素公式等价，按 `matches_oracle` 与 FP64 oracle 比对 | boundary_conditions case 2（tags: reduce_axis_size_1） |
| 空 Tensor（任一维 0） | EMPTY 兜底不越界、不承诺 | shape_constraints.notes、pending_device_probes.empty_tensor |
| rank 1-8 / 已知 rank 动态维 | Host 按 runtime shape 现算 tiling（TilingData 携带运行时维） | shape_constraints（不承诺动态 rank） |
| 负轴 / 重复轴 | Host 转正 / 等价去重（不对外承诺重复轴能力） | attributes.axis、notes |
| `eps` 任意值（≤0/NaN/±Inf） | 纯浮点指令路径，不加拦截；分类传播待设备 probe | attributes.eps、pending_device_probes（eps_* / input_* 8 cases） |
| x 含 NaN/±Inf | 同上，`Mul/Maxs/Sqrt/Div` 原样浮点语义 | pending_device_probes、math_semantics.applicability |
| FP16 精度 | 全链寄存器内 FP32 中间计算，输出前 CAST_RINT 收缩 | numerical_stability.fp16_upcast_to_fp32 |
| 输出一致性 | `y.shape = x.shape`、`y.dtype = x.dtype`、aliasing none（独立写 y，不原地） | outputs.y、invariants |

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| GM→UB 搬入（MTE2） | `DataCopyPad` | `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` | DAV_3510（3510 专属带 `PaddingMode` 模板重载） | fp16 / fp32 | `blockLen` 用有效字节数；`rightPadding=true` 补零避免 VEC_ERROR | — |
| UB→GM 写回（MTE3） | `DataCopyPad` | 同上（dst 为 GlobalTensor） | DAV_3510 | fp16 / fp32 | 同上 | — |
| UB→Reg 载入 | `AscendC::Reg::DataCopy<T, dist>` | `DataCopy<T, dist>(dstReg, __ubuf__ T* srcAddr)` | DAV_3510 | fp16 / fp32 | 指针须在 `__ubuf__` 地址空间 | — |
| Reg→UB 写回 | `AscendC::Reg::DataCopy<T, dist>` | `DataCopy<T, dist>(__ubuf__ T* dstAddr, srcReg, mask)` | DAV_3510 | fp16 / fp32 | tail 用 `MaskReg` 控制有效通道 | — |
| FP16→FP32 升精度 | `AscendC::Reg::Cast` | `Cast<dstT, srcT, trait>(dstReg, srcReg, mask)` + widening trait（ZEROING） | DAV_3510 | half→float | 寄存器内转换，不物化 FP32 中间 buffer；trait 参照同族 grad `regbase_common.h:62-75` | MemBase Cast（需物化，弃用） |
| FP32→FP16 收缩 | `AscendC::Reg::Cast` + store | `Cast<half, float, RoundMode::CAST_RINT>` + `DataCopy<T, StoreDist::DIST_PACK_B32>(addr, regB16, mask)` | DAV_3510 | float→half | 与打包写回配对 | — |
| 平方 `x²` | `AscendC::Reg::Mul` | `Mul(dstReg, src0, src1, mask)` | DAV_3510 | fp32（中间计算口径） | 二元寄存器运算 | — |
| **eps 下限** | `AscendC::Reg::Maxs` | `Maxs(dstReg, srcReg, scalar, mask)` | DAV_3510 | fp32 | **作用于 square_sum、位于 sqrt 内部（红线）**；标量 helper | 禁止写成 Duplicate+Max |
| **开方** | `AscendC::Reg::Sqrt` | `Sqrt(dstReg, srcReg, mask)` | DAV_3510 | fp32 | **必须后于 Maxs**（本算子先 Maxs 后 Sqrt，与 grad 相反） | — |
| 归一化除法 | `AscendC::Reg::Div` | `Div(dst, x, denominator, mask)` | DAV_3510 | fp32 | 最终步，输出前收缩 | — |
| 批量行归约（AR_FULLLOAD） | `ReduceSum`（kernel-side 高阶，**显式 tmpBuffer 重载**） | `ReduceSum<float, Pattern::Reduce::AR, isReuseSource>(dst, src, sharedTmpBuffer, srcShape[], srcInnerPad)` | DAV_3510（`reduce.h:232-244`；3510 实现 `reduce_sum_3510_impl.h`，内部走 `Reg::ReduceSum`） | **float**（3510 Pattern 形态无 half，FP16 必须先升 FP32） | 行 stride 需 2VL 对齐（fp32 128 元素）；`srcShape` 用对齐后列数；**sharedTmpBuffer 须为 UB LocalTensor 并计入预算**（§3.9 tmpBuf） | Level 2 `ReduceSum<float>(dst, src, sharedTmpBuffer, count)` 逐行（**范式 S1 处方**，无对齐要求；选型论证见 §3.5(2)）；`WholeReduceSum`（回退） |
| chunk 内一维求和（AR_SPLIT_D Pass1） | Level 2 `ReduceSum` | `ReduceSum<T, isSetMask>(dst, src, sharedTmpBuffer, count)` | DAV_3510（3510 counter-mode 分支，`kernel_operator_vec_reduce_intf_impl.h:1408-1443`） | float（sq 恒 fp32；3510 另支持 half） | `count` 用有效长度 chunkSize；sharedTmpBuffer 须为 UB LocalTensor（§3.9 tmpBuf）；写后标量回读须 V_S 事件同步 | `WholeReduceSum`；单行 `Pattern::Reduce::AR`（需 2VL 对齐，劣后） |
| 归约标量回读（chunk 部分和累加） | `LocalTensor::GetValue` + `SetFlag/WaitFlag<HardEvent::V_S>` | `GetValue(0)`（V_S 同步后） | DAV_3510 | — | VF 写 → 标量读须事件同步（同族 grad `dx_split_d.h:117-120` 先例） | `SetValue`（标量→VF，配 S_V 同步） |
| 列向归约（ARA） | `ReduceSum`（kernel-side 高阶） | `ReduceSum<float, Pattern::Reduce::RA, isReuseSource>(dst, src, sharedTmpBuffer, srcShape[], srcInnerPad)` | DAV_3510 | float | `srcShape[1]` 必须用 `alignedCols`（32B 对齐）；sharedTmpBuffer 须为 UB LocalTensor（§3.9 tmpBuf，RA 预留） | Level 2 API（仅连续数据，不适用） |
| 分母标量广播（AR 每行） | `AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>` | `DataCopy<float, LoadDist::DIST_BRC_B32>(reg, addr + rowIdx)` | DAV_3510 | fp32 | 广播 load（非同步原语），标量→全 lane | — |
| 分母向量广播（ARA/多段） | VF 寄存器复用 | 分母向量常驻寄存器逐行复用（等价 repeat `src1RepStride=0` 语义） | DAV_3510 | fp32 | 零物化广播 buffer | 动态 UB `Broadcast<T>(dstLocal, srcLocal, dstShape, srcShape, &tiling)` rank 1~9（范式 DAV_3510 UB 内部广播默认分支；本设计对标走查后不采用，见 §3.8 广播范式走查） |
| 尾块掩码 | `UpdateMask<T>` / `CreateMask<T, MaskPattern::ALL>()` / `MaskReg` | `UpdateMask<T>(count)` | DAV_3510（条件编译含 `__NPU_ARCH__==3510`） | fp16 / fp32 | mask 是有效通道控制，不是同步 | — |
| 归约 buffer 清零 | `Duplicate` | `Duplicate(localTensor, value, count)` | DAV_3510 | fp32 | 保证非 VL 对齐 D 的尾 lane 不污染归约结果 | — |
| 管道与缓冲 | `TPipe` / `TQue<QuePosition::VECIN/VECOUT, 2>` / `TBuf<TPosition::VECCALC>` | `InitBuffer(que, 2, size)` | DAV_3510 | — | 双缓冲（AR_SPLIT_D 的 DB=2 偏离论证见 §3.5(3)） | — |
| 核索引/裁剪 | `GetBlockIdx()` | — | DAV_3510 | — | 与 tiling `usedCoreNum` 比较 | — |
| 平台信息（Host） | `PlatformAscendC` / `GetCoreNumAiv` / `GetCoreMemSize` | `GetCoreMemSize(CoreMemType::UB, ubSize)` | DAV_3510 | — | 核数/UB 动态获取，禁硬编码 | — |
| TilingKey 编码（Host） | `ASCENDC_TPL_SEL_PARAM` | `ASCENDC_TPL_SEL_PARAM(context, partition, mode)` | DAV_3510 | — | uint 维度值必须在 DECL 列表内 | — |
| tiling 注册（Host） | `IMPL_OP_OPTILING(...).Tiling(...).TilingParse<...>(...)` | — | DAV_3510 | — | 同族 grad 同构 | — |
| kernel 入口取 TilingData | `REGISTER_NONE_TILING` + `GET_TILING_DATA_WITH_STRUCT` | `GET_TILING_DATA_WITH_STRUCT(<流 struct 名>, tilingData, tiling)`（每个 `if constexpr (partition == ...)` 分支内） | DAV_3510（SDK 定义 + 仓内 arch35 生产 kernel 用例，见 §3.7） | — | 未注册 struct 模式：禁止 `GET_TILING_DATA`，禁止与 `REGISTER_TILING_DEFAULT` 混用 | — |

### 3.7 API 验证记录

以下条目全部来自 DESIGN_PREP §3 API 验证记录表（SDK header 真值源 + RegBase 白名单双源交叉验证；design-fix 阶段已将 `REGISTER_NONE_TILING` / `GET_TILING_DATA_WITH_STRUCT` 及 Level 2 `ReduceSum` / `GetValue` / 事件同步回填 DESIGN_PREP 并转已验证）。

**VF 层（`AscendC::Reg::*`，`__VEC_SCOPE__` 内调用）**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `Mul` / `Sub` / `Div` / `Max` | `basic_api/interface/reg_compute/kernel_reg_compute_vec_binary_intf.h:40/37/43/46`（相对 `x86_64-linux/ascendc/include/`） | header 命中 | ✅ 已验证 | 二元寄存器运算；同族 grad 已用 |
| `Maxs` | `basic_api/interface/reg_compute/kernel_reg_compute_vec_binary_scalar_intf.h:40` | header 命中 | ✅ 已验证 | 标量 helper；本算子用于 `max(sq, eps)`（sqrt 内部） |
| `Sqrt` | `basic_api/interface/reg_compute/kernel_reg_compute_vec_unary_intf.h:48` | header 命中 | ✅ 已验证 | unary；**本算子先 Maxs 后 Sqrt（与 grad 顺序相反）** |
| `Cast` + `CastTrait`/`RoundMode::CAST_RINT` | `basic_api/interface/reg_compute/kernel_reg_compute_vec_vconv_intf.h:35`；trait 同文件/`kernel_reg_compute_common_intf.h` | header 命中 | ✅ 已验证 | b16→b32 widening（ZEROING）/ b32→b16 narrowing（CAST_RINT）trait 参照同族 `l2_normalize_grad_regbase_common.h:62-75` |
| `DataCopy<T, dist>`（UB↔Reg） | `basic_api/impl/reg_compute/kernel_reg_compute_datacopy_intf_impl.h:44/112`（vld/vst 家族） | header 命中 | ✅ 已验证 | 指针须在 `__ubuf__` 地址空间；store 用 mask 控制尾通道 |
| `DataCopy<float, LoadDist::DIST_BRC_B32>` | `LoadDist` 枚举 `basic_api/interface/reg_compute/kernel_reg_compute_utils.h:156-160`；用法同族 `l2_normalize_grad_regbase_dx_full_load.h:157` | header + 仓内用例命中 | ✅ 已验证 | 标量→全 lane 广播 load（AR 每行分母） |
| `DataCopy<T, StoreDist::DIST_PACK_B32>` | `StoreDist` 同上 utils；用法同族 `regbase_common.h:106` | header + 仓内用例命中 | ✅ 已验证 | FP16 打包写回，与 b32→b16 Cast 配对 |
| `UpdateMask<T>` / `CreateMask<T, MaskPattern::ALL>()` / `MaskReg` | `basic_api/interface/reg_compute/kernel_reg_compute_maskreg_intf.h:37-40`（条件编译含 `__NPU_ARCH__==3510`） | header 命中 | ✅ 已验证 | mask 为有效通道控制，非同步 |
| `__VEC_SCOPE__` | 同族 grad 全量使用（`regbase_dx_full_load.h:123/152`）；RegBase 指南：`asc_vf_call`/`__simd_vf__` 等价入口 | 仓内用例命中 | ✅ 已验证 | VF 作用域 |

**UB 层 / kernel shell（kernel-side API）**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `ReduceSum<T, Pattern::Reduce::AR/RA, isReuseSource>`（显式 tmpBuffer 重载） | `include/adv_api/reduce/reduce.h:232-244`；`Pattern::Reduce::*` 枚举 `impl/adv_api/detail/reduce/reduce_common_util_impl.h:37-51`（支持到 9 维）；3510 实现 `reduce_sum_3510_impl.h` | header 命中 | ✅ 已验证 | 平台分支 `__NPU_ARCH__==2201/3510/5102`；3510 dtype 仅 int32/uint32/float/int64/uint64（FP32 中间计算天然匹配，FP16 必须先升 FP32）；AR 行 stride 2VL 对齐（fp32 128 元素）；**AR/RA 均需 sharedTmpBuffer 且须为 UB LocalTensor**（`reduce_sum_3510_impl.h:106-108`），计入 UB 预算 §3.9 |
| `ReduceSum<T, isReuseSource>(dst, src, sharedTmpBuffer, count)`（Level 2） | 声明 `ascendc/include/basic_api/interface/kernel_operator_vec_reduce_intf.h:182-184`；3510 分支 `basic_api/impl/kernel_operator_vec_reduce_intf_impl.h:1408-1443`（counter mode） | header 命中 | ✅ 已验证 | AR_SPLIT_D chunk 求和（ar-colsplit.md §4.2 处方）；无行对齐要求；count 用有效长度；tmpBuffer 计入预算 |
| `WholeReduceSum` | `impl/basic_api/dav_3510/kernel_operator_vec_reduce_impl.h:483/502`（`WholeReduceSumImpl`） | header 命中 | ✅ 已验证（备选） | 白名单在册；回退选项 |
| `LocalTensor::GetValue / SetValue` | `basic_api/interface/kernel_tensor.h`；同族 `l2_normalize_grad_regbase_dx_split_d.h:119-126` | header + 仓内用例命中 | ✅ 已验证 | VF 写后标量读须 V_S 事件同步 |
| `SetFlag<HardEvent::V_S/S_V>` / `WaitFlag<HardEvent::V_S/S_V>` | 同族 `l2_normalize_grad_regbase_dx_split_d.h:117-126` | 仓内用例命中 | ✅ 已验证 | 与 GetValue/SetValue 配对（EVENT_ID0） |
| `DataCopyPad` | `ascendc/include/basic_api/interface/kernel_operator_data_copy_intf.h`（3510 专属带 `PaddingMode` 模板重载） | header 命中 | ✅ 已验证 | `blockLen` 有效字节数；`rightPadding=true` 补零（同族 `regbase_dx_full_load.h:194`） |
| `Duplicate` | RegBase 白名单 L65；同族 `regbase_dx_full_load.h:108-109` | 白名单 + 仓内用例命中 | ✅ 已验证 | 归约 buffer 清零 |
| `TPipe` / `TQue` / `TBuf` / `GlobalTensor` / `LocalTensor` | `ascendc/include/basic_api/interface/kernel_tpipe.h` / `kernel_tensor.h`；同族全量使用 | header 命中 | ✅ 已验证 | 双缓冲 `InitBuffer(que, 2, size)` |
| `GetBlockIdx()` | 同族 `regbase_dx_full_load.h:42`；`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 同族入口已用 | 仓内用例命中 | ✅ 已验证 | 与 tiling `usedCoreNum` 比较做核裁剪 |

**Host 层（tiling）**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `platform_ascendc::PlatformAscendC` | `x86_64-linux/asc/include/utils/tiling/platform/platform_ascendc.h`；同族 tiling.cpp:63 | header 命中 | ✅ 已验证 | 平台信息句柄 |
| `GetCoreNumAiv()` / `GetCoreMemSize(CoreMemType::UB)` | 同上 `:115` / `:145` | header 命中 | ✅ 已验证 | 核数/UB 动态获取（248KB 仅为典型值，SDK 常量 `TOTAL_UB_SIZE=248*1024` 佐证）；返回 0 视为失败 |
| `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM` / `GET_TPL_TILING_KEY` | `x86_64-linux/asc/include/utils/tiling/template_argument.h:262/327`；仓内用例 `celu_tiling_key.h`、`bnll_tiling_arch35.cpp:99`、`cross_entropy_loss_tiling_key.h` | header + 仓内用例命中 | ✅ 已验证 | include 路径 `ascendc/host_api/tiling/template_argument.h`；uint 维度值必须在 DECL 列表内；编码按值索引（≤64 bit） |
| `IMPL_OP_OPTILING(...).Tiling(...).TilingParse<...>(...)` | 同族 `l2_normalize_grad_tiling.cpp:279-281` | 仓内用例命中 | ✅ 已验证 | tiling 注册 |
| `REGISTER_NONE_TILING` | `asc/impl/basic_api/utils/kernel_utils_macros.h:365/369`（`__CHECK_FEATURE_AT_PRECOMPILE` 分支 / 空 fallback） | header 命中 | ✅ 已验证（design-fix 回填 DESIGN_PREP） | 未注册 struct 模式；与 `REGISTER_TILING_DEFAULT`/`REGISTER_TILING_FOR_TILINGKEY` 互斥 |
| `GET_TILING_DATA_WITH_STRUCT` | 仓内 arch35 生产 kernel 广泛使用（`sparse_apply_rms_prop.cpp`、`inplace_apply_momentum.cpp` 等），随构建侧 `kernel_tiling/kernel_tiling.h` 提供；UT 侧自定义 memcpy 语义 | 仓内用例命中 | ✅ 已验证（design-fix 回填 DESIGN_PREP） | 分支内按流 struct 取数；禁止 `GET_TILING_DATA` |

### 3.8 数据流设计

整体数据流（RegBase 四层，两分区共用骨架，差异在计算流）：

```mermaid
flowchart LR
    A[GM x] -->|DataCopyPad MTE2<br/>双缓冲 CopyIn| B[UB inQueueX<br/>原生 dtype]
    B -->|Reg::DataCopy load| C[VF 寄存器<br/>__VEC_SCOPE__]
    C -->|Cast b16→b32| D[FP32 中间计算<br/>Mul→ReduceSum→Maxs→Sqrt→Div]
    D -->|Cast b32→b16 / 直存| E[UB outQueueY]
    E -->|DataCopyPad MTE3<br/>CopyOut| F[GM y]
```

**（1）ELEWISE**：GM x →（展平 1D tile，DB=2）→ UB inQueueX → VF：LoadAndCast → `Mul(x,x)` → `Maxs(eps)` → `Sqrt` → `Div(x, den)` → Cast 收缩 → UB outQueueY → GM y。逐元素独立，无跨元素依赖；FP32 中间值全程驻留寄存器，**不物化**。

**（2）AR_FULLLOAD**：GM x `[ubFactorN, rSize]` →（DataCopyPad blockCount=ubFactorN，行补零到 `colsAlign2VL`）→ UB inQueueX → VF 物化 `sq [ubFactorN, colsAlign2VL]`（fp32，sqBuf）→ `ReduceSum<AR>`（tmpBuf 显式预留，§3.9）→ tmpSumBuf（每行 1 个 FP32）→ 每行 `Maxs → Sqrt`（分母，写回 tmpSumBuf 槽位）→ 重读 inQueueX 行 + `DIST_BRC_B32` 广播分母 → `Div` → Cast → outQueueY → GM y。一次搬入完成归约 + 归一化，无重复 GM 读。

**（3）AR_SPLIT_D**：Pass1：GM x 逐行 × 列 chunk → UB inQueueX → VF `Mul`（寄存器平方）→ store `sq` chunk 到 sqBuf（fp32）→ Level 2 `ReduceSum`（tmpBuf 预留）→ V_S 同步 → `GetValue(0)` → 标量 `+=` rowAcc → 该行全 chunk 完成后 `Maxs → Sqrt` → tmpSumBuf[row]；Pass2：GM x 各 chunk 重读 → `DIST_BRC_B32` 广播该行分母 → `Div` → Cast → outQueueY → GM y。两遍读 x，一遍写 y。

**（4）ARA_STRIDED**：GM x `[A1, R, A0]` tile 按 `rChunk` 行批（srcStride 跨 A0）→ UB inQueueX `[rChunk, alignedCols]` → VF 物化 `sq [rChunk, alignedCols]`（fp32，sqBuf）→ `ReduceSum<RA>`（tmpBuffer 预留）→ 分母平方向量 `[1, alignedCols]`（分载形态跨批 Add 累加）→ `Maxs → Sqrt` → 分母向量常驻寄存器逐行复用（零物化广播）→ `Div` → Cast → outQueueY → GM y tile。

**（5）MULTI_SEG**：GM x 按 A 轴嵌套结构分块（≥5 维 PadDimOne 统一到 8/9 维口径）→ 每段 R 走 AR/ARA 局部数据流（同（3）chunk 形态 /（4）rChunk 形态）→ 段间 partial `+=` 最内 A0 列向量累加器（AR 段为单槽退化）→ 全段完成后 `Maxs → Sqrt` → 广播分母重扫 x → `Div` → GM y。正确性优先，允许多遍扫描。

**（6）EMPTY**：无数据流，直接返回。

**广播范式判定流程走查（broadcast/patterns.md 场景判定流程逐项对标，偏离留痕）**：

1. **Step 0 合轴（DimensionCollapse）**：本算子广播对象是计算中间量 `denominator_keepdims`（归约输出，keepdims 形态）→ 目标 `x.shape`（spec `broadcast.internal_broadcast`）。补维/广播轴 flag/stride=0 口径针对**输入 Tensor 间**广播，本算子单输入、无输入侧广播需求 → broadcast/patterns.md「输入广播方式决策链」（NLast/dcache/32B 对齐 → UB BRC vs NDDMA）与通用规则 UB 切分公式（针对广播 buffer 分配）**N/A**。
2. **Step 1 分支判定**：合轴后 > 1 维、目标架构 DAV_3510、广播发生在 **UB 内部**（中间计算结果需广播）→ 范式默认分支指向 **UB Broadcast 动态接口（rank 1~9，无对齐限制，Tiling 内部管理 tmpBuffer）**（dynamic-ub-broadcast.md）。
3. **对标结论（有意偏离，依据留痕）**：动态接口能力上覆盖本算子——广播 shape 为"归约轴 = 1、其余维同 x"，rank ≤ 8 + 1 ≤ 9，无对齐限制冲突；但其代价是必须在 UB **物化"已广播分母 tensor"**（如 `[rChunk, alignedCols]` 全量分母）+ `BroadcastTiling` tmpBuffer + 一次额外 Broadcast 读写出入 UB。而本算子 `Div` 的另一输入 x 本就在 UB/VF 流水内，分母可用 `DIST_BRC_B32` 标量广播（AR：每行 1 标量 → 全 lane）或分母向量常驻寄存器逐行复用（ARA/多段：等价 `src1RepStride=0`）直接参与 `Div`——**零物化、零额外搬运、零 tmpBuffer**。故选择 VF 寄存器广播替代动态 UB `Broadcast` API（RegBase 路线 DAV_3510 VF 能力驱动），物化代价与搬运次数对比即偏离依据；动态接口保留为备选（§3.6 替代方案列）。

### 3.9 内存管理

**通用约定**：`es` = 输出/输入 dtype 元素大小（fp32 = 4B，fp16 = 2B）；`sq`/累加器/分母等中间量**恒为 fp32（4B）**（spec `dtype_policy.accumulator_dtype: float32`、numerical_stability）；32B 块对齐 = fp32 8 元素 / fp16 16 元素；AR 行 stride 2VL 对齐 = fp32 128 元素；VL = `VECTOR_REG_WIDTH / 4`（dav-c310-vec 典型 64，编译期取值）。

| 模板 | Buffer | 位置 | 大小公式（字节） | 说明 |
| --- | --- | --- | --- | --- |
| ELEWISE | `inQueueX` | UB（TQue VECIN） | `2 × ubFormer × es`（DB=2） | 原生 dtype；fp16 不物化 FP32 中间（寄存器内 Cast） |
| ELEWISE | `outQueueY` | UB（TQue VECOUT） | `2 × ubFormer × es`（DB=2） | 原生 dtype |
| AR_FULLLOAD | `inQueueX` | UB | `2 × ubFactorN × colsAlign2VL × es`（DB=2） | 行 stride = `colsAlign2VL`，行尾补零 |
| AR_FULLLOAD | `outQueueY` | UB | `2 × ubFactorN × colsAlign2VL × es`（DB=2） | 与输入同形 |
| AR_FULLLOAD | `sqBuf` | UB（TBuf VECCALC） | `ubFactorN × colsAlign2VL × 4` | x² 物化（`Pattern::Reduce::AR` 的 src，fp32） |
| AR_FULLLOAD | `tmpSumBuf` | UB（TBuf） | `AlignUp(ubFactorN, VL) × 4` | 归约结果/分母（每行 1 个 fp32；行数按 VL 向上对齐，覆盖 AR 逐行 `StoreUnAlign` 写出的最低 `ubFactorN×4` 需求——DESIGN_PREP §4.3 / 同族 grad `dx_full_load.h:72` 先例口径） |
| AR_FULLLOAD | `tmpBuf`（AR tmpBuffer） | UB（TBuf） | `max(ComputeReduceBufSize(ubFactorN × colsAlign2VL), 4096)` | `ReduceSum<Pattern::Reduce::AR>` 显式 sharedTmpBuffer（reduce.h:232-244；CheckTensorPos 强制 UB LocalTensor，reduce_sum_3510_impl.h:106-108）；ar-fullload.md §2.1/§2.2 范式口径（总 UB 含 tmpBufSize）；本算子可行域内恒为 4KB 下限 |
| AR_SPLIT_D | `inQueueX` / `outQueueY` | UB | 各 `2 × chunkColsAlign × es`（DB=2） | 分块 tile；Pass1/Pass2 复用；DB=2 偏离论证见 §3.5(3) |
| AR_SPLIT_D | `sqBuf` | UB（TBuf） | `chunkColsAlign × 4` | x² chunk 物化（Level 2 `ReduceSum` 的 src，fp32） |
| AR_SPLIT_D | `chunkResultBuf` | UB（TBuf） | `32`（32B 对齐） | Level 2 归约结果（1 个 fp32） |
| AR_SPLIT_D | `tmpSumBuf` | UB（TBuf） | `4`（逐行**最低需求**，1 个 fp32；实际 TBuf 分配按 32B 对齐，与最低需求的差额由 `UB_RESERVED` 余量覆盖）或 `ubFactorN × 4` | 行分母（Maxs→Sqrt 后，DIST_BRC_B32 读取源）。行累加器 `rowAcc` 为**标量寄存器**（§3.5(3) GetValue 回读路径），不占 UB——本表不设 `rowAccBuf` 行，§3.10 公式的 4B 项即本 buffer |
| AR_SPLIT_D | `tmpBuf` | UB（TBuf） | `max(ComputeReduceBufSize(chunkColsAlign), 4096)` | Level 2 `ReduceSum` sharedTmpBuffer（须为 UB LocalTensor） |
| ARA_STRIDED | `inQueueX` / `outQueueY` | UB | 各 `2 × rChunk × alignedCols × es`（DB=2） | `[rChunk, alignedCols]` tile，列 32B 对齐；rChunk ≤ min(255, R_ub)（§3.4 两步公式） |
| ARA_STRIDED | `sqBuf` | UB（TBuf） | `rChunk × alignedCols × 4` | `Pattern::Reduce::RA` 的 src 物化（fp32）——RA 源须为 LocalTensor，此为 DESIGN_PREP ARA 摘要行的显式补齐 |
| ARA_STRIDED | `denBuf` | UB（TBuf） | `alignedCols × 4` | 分母向量（分载形态兼作跨批累加器） |
| ARA_STRIDED | `tmpBuf`（RA 预留） | UB（TBuf） | `max(ComputeReduceBufSize(rChunk × alignedCols), 4096)`，其中 `repeats = ⌈rChunk × alignedCols / 64⌉`，按 8 元素块对齐 | `Pattern::Reduce::RA` tmpBuffer（ara-fullload.md §2.2 公式） |
| MULTI_SEG | — | UB | 复用 AR/ARA 局部 buffer + 段间 partial 累加器 | 累加器**两形态统一口径**：恒按最内 A0 列向量（`alignedCols × 4`）分配核算——ARA 段逐元素 Add 合并，AR 段行标量为该列向量的单槽退化形态，列向量口径覆盖两者；按最保守分支（ARA 形态）核算 |
| EMPTY | — | — | 0 | 不分配计算 buffer |

其中 `ComputeReduceBufSize(rLengthAlign, typeSize=4)`：`repeats = ⌈rLengthAlign / 64⌉`；`tmpBufSize = ⌈repeats / 8⌉ × 8 × 4`；`max(tmpBufSize, 4096)`（tiling-fields.md / ar-fullload.md §2.2 公式）。

**dtype 对 element size 的影响**：fp16 输入/输出队列减半（es=2），但 `sqBuf`/`tmpSumBuf`/`denBuf`/累加器恒按 fp32（4B）核算——fp16 场景 UB 预算不因中间计算升精度而翻倍（升精度在寄存器内完成），这是 RegBase 路线相对 MemBase 的 UB 优势。

**double buffer 决策**：`inQueueX`/`outQueueY` 一律 `InitBuffer(que, 2, size)` 双缓冲，CopyIn/Compute/CopyOut 交错；归约 TBuf（sqBuf/tmpSumBuf/denBuf/tmpBuf）单缓冲（计算内部复用，无搬运交错需求），处理前 `Duplicate` 清零保证尾 lane 正确性。AR_SPLIT_D 维持 DB=2 属对范式 Single Buffer 处方的有意增强（论证见 §3.5(3)），预算已全额计入。

**L1 / workspace / scalar/register**：

- L1：不使用（纯 Vector 计算流，无 Cube）。
- workspace：`0`（§3.4 Step 6 论证：无跨核归约、无两阶段合并、无原子写；Group Reduce 取舍见 §3.4 正交维度评估）。
- scalar/register：VF 层 `RegTensor`（fp32 中间）、`MaskReg`（尾块）、分母寄存器（AR：广播标量；ARA：常驻分母向量）；`eps` 经 TilingData 标量下发，`Maxs` 标量操作数直接使用；AR_SPLIT_D 的 `rowAcc` 为标量寄存器累加器（GetValue 回读路径，V_S/S_V 事件同步），**不占用 UB**——上表与 §3.10 公式中的 4B 项均仅指 `tmpSumBuf`（逐行 1 个 fp32 最低需求，记账口径见 §3.10）。

### 3.10 UB 容量验证

UB 容量运行时由 Host `GetCoreMemSize(CoreMemType::UB, ubSize)` 获取（**禁止硬编码 248KB**，其仅为 DAV_3510 典型值——SDK 常量 `TOTAL_UB_SIZE = TMP_UB_OFFSET = 248*1024`，`kernel_utils_constants.h:165-175`，`__NPU_ARCH__==3510`）；`UB_RESERVED = 8KB` 量级（同族参照，TQue/TBuf 对齐与调度余量，在 tiling 公式显式给出）。各模板 UB 占用逐项核算（公式见 §3.9，**含归约 API tmpBuffer 漏项修复**）：

| 模板 | Buffer 总和公式 | 约束 |
| --- | --- | --- |
| ELEWISE | `4 × ubFormer × es`（in×2 + out×2） | `ubFormer ≤ (ubSize − extraSize) / (4 × es)`，256B 对齐 |
| AR_FULLLOAD | `(2·es + 2·es + 4) × ubFactorN × colsAlign2VL + AlignUp(ubFactorN, VL)×4 + max(ComputeReduceBufSize(U·B), 4096)` | fp32：`20 × U·B + tmp`；fp16：`12 × U·B + tmp`（sq 恒 fp32）；**tmpBuf 为 `ReduceSum<AR>` 显式 tmpBuffer，必须计入**（reduce.h:232-244 重载） |
| AR_SPLIT_D | `(2·es + 2·es + 4) × chunkColsAlign + 4096 + 32 + 4`（固定项口径：4096 = Level 2 tmpBuf 下限；32 = `chunkResultBuf` 按 32B 对齐后大小；4 = `tmpSumBuf` 逐行 1 个 fp32 **最低需求**，32B 对齐差额由 UB_RESERVED 余量覆盖；`rowAcc` 标量寄存器不占 UB） | chunkCols 由 UB 推导（含 sqBuf + Level 2 tmpBuf），恒可满足 |
| ARA_STRIDED | `(2·es + 2·es + 4) × rChunk × alignedCols + alignedCols×4 + max(ComputeReduceBufSize(rChunk×C), 4096)` | fp32：`20 × R'·C + C·4 + tmp`；**`rChunk ≤ min(255, R_ub)`——两步公式（§3.4 Step 4）：先 UB 推导 R_ub，再 repeat ≤ 255 上限** |
| MULTI_SEG | 按 ARA 形态最保守核算 + `alignedCols × 4` partial 累加器 | 正确性优先 |
| EMPTY | `0` | — |

| 平台 | 可用 UB | Buffer 总和公式（最大模板口径） | 验证结论 |
| --- | --- | --- | --- |
| Ascend950PR（DAV_3510） | 运行时 `GetCoreMemSize(UB)`，典型 248KB | `20 × U·B + AlignUp(U, VL)×4 + max(ComputeReduceBufSize(U·B), 4096) + UB_RESERVED(8KB) ≤ ubSize`（fp32；fp16 为 `12 × U·B`，sq 恒 fp32），Host 全载阈值按含全部命名 buffer（含 tmpBuf）的不等式推导，取满足 `ubFactorN ≥ 1` 的最大值 | ✅ 通过（动态推导，无硬编码） |
| Ascend950DT（DAV_3510） | 同上 | 同上 | ✅ 通过 |

数值演算（fp32、ubSize=248KB、UB_RESERVED=8KB 典型口径，仅作示意，实际以运行时推导为准；可用预算 = 253952 − 8192 = 245760 字节）：

- **AR_FULLLOAD**（不等式 `20·U·B + AlignUp(U, 64)·4 + 4096 ≤ 245760`，tmpSum 项按 `AlignUp(ubFactorN, VL)×4` 计，可行域 U ≤ VL=64 时为 256B）：
  - `R = 1024`（`colsAlign2VL = 1024`）：`U·B ≤ 12070`（= ⌊(245760 − 4096 − 256)/20⌋，tmpSum 按 `AlignUp(U, 64)×4 = 256B` 计）→ **`U_max = 11` 行/批**（11×1024 = 11264，占用 `20×11264 + 256 + 4096 = 229632B ≈ 224KB ≤ 245760B`，余量约 16KB；U=12 时 20×12288 + 256 + 4096 = 250112B 越界）→ AR_FULLLOAD 可用；
  - `R = 4096`：`U_max = 2`（占用 `20×8192 + 256 + 4096 = 168192B`；U=3 时 250112B 越界）→ AR_FULLLOAD 仍可用，行批次变小；
  - `R = 16384`：`12070 / 16384 < 1`，无满足 `U ≥ 1` 的解 → Host 判定转 **AR_SPLIT_D**（`chunkCols` 按 UB 推导：fp32 `20·C ≤ 241628` → C ≤ 12081，恒可满足）；
  - fp16 同 R=4096：约束 `12·U·B + AlignUp(U, 64)·4 + 4096 ≤ 245760` → `U·B ≤ 20117`（= ⌊241408/12⌋，tmpSum 按 256B 计）→ `U_max = 4`（4×4096 = 16384，fp16 输入/输出队列减半，同 UB 容纳更多行）。
- **ARA_STRIDED rChunkMax（两步公式，消除 255 物理超限风险）**：以最小 tile `C = alignedCols = 64` 为例：
  - fp32：`R_ub = ⌊(245760 − 64×4 − 4096) / (20×64)⌋ = ⌊241408/1280⌋ = 188` → `rChunkMax = min(R, 255, 188)`，**上限 188 而非 255**。校验：`20×188×64 + 256 + 4096 = 244992 ≤ 245760` ✓（tmpBuf 复核：`ComputeReduceBufSize(188×64=12032) = ⌈188/8⌉×32 = 768B < 4096` 取 4096，一次通过）。**对照旧公式风险**：若仅按 `min(R, 255)` 取 255，则 `20×255×64 + 256 + 4096 = 330752B ≈ 323KB > 248KB`，物理超限——UB 侧推导（第一步）已消除该风险；`tileA0Len` 三约束（用完整 R）不能替代此约束（R 超限时 factorMax 被 clamp 到 1，`[255, 64]` tile 仍放不下）；
  - fp16：`R_ub = ⌊241408/(12×64)⌋ = 314` → `min(R, 255, 314)`，**repeat ≤ 255 约束生效**（此 dtype 下 UB 不构成瓶颈）。校验：`12×255×64 + 256 + 4096 = 200192 ≤ 245760` ✓（tmpBuf 复核：`ComputeReduceBufSize(255×64=16320) = ⌈255/8⌉×32 = 1024B < 4096` 取 4096）；
  - fp32 `R'·C` 上限约 1.2 万元素量级（`R_ub × C`，C=64 时 188×64 = 12032），与两步公式一致；超限段内 R 分 chunk（`rChunk = rChunkMax`，分载形态）。
- **AR_SPLIT_D**：`(4·es+4)·chunkColsAlign + 4096 + 32 + 4 ≤ 245760` → fp32 `chunkCols ≤ 12081`、fp16 `chunkCols ≤ 20135`，恒可满足（chunkCols 由 UB 推导；固定项口径与 §3.9 表逐项对应：4096 = tmpBuf 下限、32 = chunkResultBuf 对齐后大小、4 = tmpSumBuf 最低需求，`rowAcc` 标量寄存器不占 UB，无第二个 4B 项）。

核数说明：全文无核数字面量——Host `GetCoreNumAiv()` → `SetBlockDim(usedCoreNum)`，kernel `GetBlockIdx()` 与 `usedCoreNum` 比较裁剪（950PR PCIE 典型 28 AIV，仅为参考值，不写入代码）。若需更精确 UB 预算（如 TQue 元数据开销），以运行时平台数据为准在 tiling UT 中校准。

## 4. 性能优化

### 4.1 并行策略

**总原则**：核数一律运行时动态获取，禁止写死——Host 侧 `platform_ascendc::PlatformAscendC` 的 `GetCoreNumAiv()` 计算实际使用核数并 `SetBlockDim(usedCoreNum)`；Kernel 侧 `GetBlockIdx()` 与 tiling 中的 `usedCoreNum` 比较做核裁剪（超出部分直接返回）。全设计不出现任何 DAV_3510 核数字面量（950PR PCIE 典型 28 仅作容量级参考）。

按 TilingKey 模板分别给出核间切分策略（模板划分见 §3.2）：

| 模板（TilingKey） | 核间切分 | 论证 |
|---|---|---|
| ELEWISE（axis=[]） | 展平 dim0 一维线性：先按"每核至少 4KB"（`MIN_TILING_BITS = 32768` bits）约束核数并取可用核数下限；`blockFormer = CeilAlign(ceil(dim0 / coreNum), 512)`（ELEM_ALIGN_FACTOR=512），`blockNum = ceil(dim0 / blockFormer)`，跨核 GM 偏移 = `blockFormer × GetBlockIdx()` | 逐元素计算无跨元素依赖，均匀切分即负载均衡；512 元素对齐保证每核 GM 访问段对齐；4KB 最小粒度避免小 shape 开多核的反优化；首/尾 block 数据量不同（尾 block 可能不足 `blockFormer`），循环次数与尾部大小分别计算 |
| AR_FULLLOAD / AR_SPLIT_D | 按行（A1 维）切分：`rowsPerCore = ceil(A1 / blockDim)`，`usedCoreNum = ceil(A1 / rowsPerCore)`，尾核行数单独记录 | 行间无依赖（每行独立归约出分母再归一化），天然并行；行内 R 由单核完整累加，直接保障 `determinism.accumulation_order = stable_in_axis`（相同 tiling 下累加次序稳定） |
| ARA_STRIDED | 按 `A1 × a0Outer` 的 tile 总数均分：`tilesPerCore = ceil(totalTiles / blockDim)`；`tileA0Len` 由三约束取最小（UB 容量限制、A0 维度限制、多核负载均衡限制） | tile 是最小独立工作单元（每 tile 独立完成 RA 归约 → 分母广播 → Div），tile 均分即负载均衡；三约束取最小保证 tileA0Len 不超 UB 且核间工作量近似相等 |
| MULTI_SEG | 按外层保留维（分组）切分多核，各分组独立完成嵌套 R 段展开 | 分组间相互独立；段间 partial 累加到分组累加器在核内完成，不引入跨核合并（与 §4.2 "无 workspace" 一致） |
| EMPTY | 不切分、不分配计算 buffer | `totalNum == 0` 时仅保证 Host tiling 与 Kernel 不越界返回，无计算量（行为属 `pending_device_probe`，不对外承诺语义） |

### 4.2 流水线设计

- **双缓冲流水**：输入/输出队列 `InitBuffer(que, 2, tileBytes)` 开启 double buffer，CopyIn（MTE2 搬入）→ Compute（VF 寄存器计算）→ CopyOut（MTE3 写回）三段使用不同硬件单元，buffer 数为 2 使第 N 块计算与第 N+1 块搬入重叠，隐藏搬运延迟；tile 粒度由 tiling 的 `ubFactor` 控制。
- **同步策略**：依赖 TPipe/TQue 队列机制的隐式同步（tensor 申领/释放配对），MTE 与 VEC 按队列水位自动交错；本算子各模板均核内独立完成计算，**无 workspace、无跨核同步原语**（不使用 SyncAll/Atomic），从结构上消除核间同步开销。
- **归约 buffer 预清零**：AR_SPLIT_D 行累加器等归约相关 buffer 用 `Duplicate` 清零，保证非 VL 对齐 D 的尾 lane 不污染归约结果（正确性前提）。
- **广播零物化**：分母广播不申请广播 buffer——AR 每行场景用 `DataCopy<float, LoadDist::DIST_BRC_B32>` 标量→全 lane 寄存器广播；ARA/多段场景用 repeat 形态 `src1RepStride=0` 一次调用完成所有行。相比先物化广播分母再逐元素除，省一次 UB 写+读。
- **FP16→FP32 寄存器内 Cast**：升精度在 VF 寄存器完成（LoadAndCast 模式），UB 只保存 FP16 原生数据、不物化 FP32 中间 buffer；对比在 UB 物化 FP32 中间值的方案，UB 占用近似减半，tile 可以加大、搬运次数减少。
- **AR_SPLIT_D 两遍扫描的流水补偿**：Pass1 分块累加平方和、Pass2 重读 x 按完整分母 Div 写 y；行间与遍间用双缓冲重叠，缓解两遍读 GM 的带宽压力（残余风险见 §5.3）。

### 4.3 性能目标与基线

需求未给出明确性能基线（REQUIREMENTS §7：用户未提供延迟、带宽、利用率或对标加速比等硬指标），后续以功能正确和基础带宽利用率为验收起点。

- **优先级**：先满足完整功能、语义和精度契约，再谈优化；不得以牺牲公开支持面或改变 `eps` 语义换取性能。
- **基线建立**：功能验收后在 Ascend950PR_9579 实机采集真实性能数据，再建立量化基线。
- **采集覆盖矩阵**：单轴/多轴 × 连续归约轴/非连续归约轴 × 短轴/长轴 × FP16/FP32。

## 5. 风险评估

### 5.1 API 风险

DESIGN_PREP §3 API 验证记录结论：全部候选 API（VF 层 `AscendC::Reg::*`、kernel shell 层、Host 层）均通过 CANN 9.2.0 SDK header + RegBase API 白名单双源验证，**无待验证 API**。残余风险来自已验证 API 的使用约束：

| 风险项 | 约束来源 | 风险描述 | 等级 |
|---|---|---|---|
| `ReduceSum<Pattern::Reduce::AR>` 行 stride 需 2VL（fp32 128 元素）对齐 | DESIGN_PREP §3.2 / §4.1 | `colsAlign2VL` 推导或 `srcInnerPad` 取值错误导致行间数据错位、归约结果错误；具体参数组合需随实现 UT 覆盖 | 中 |
| `ReduceSum` 文档 dtype 为 float | DESIGN_PREP §3.2 | FP16 输入直接归约不被支持；本设计 FP16 先升 FP32（寄存器 Cast）天然规避，若实现跳过升精度则编译/精度双重失败 | 中 |
| repeat 形态 `repeatTimes`（uint8）≤ 255 | DESIGN_PREP §4.1 | ARA 分母广播 `src1RepStride=0` 的 repeat 次数随行数增长，超大 tile 未拆分会溢出 | 中 |
| `DataCopyPad` `blockLen` 用有效字节数、`rightPadding=true` 补零 | DESIGN_PREP §3.2 | `blockLen` 误填对齐后长度会搬运越界/引入脏数据；非对齐尾块不补零可能触发 VEC_ERROR | 中 |
| 废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF` | DESIGN_PREP §2.2 | 同族 grad kernel 入口为旧式 `TILING_KEY_IS` 分发，照抄会引入废弃机制且与 `ASCENDC_TPL` 新机制不可混用 | 高（已规避，见 §5.4） |

### 5.2 精度风险

承接 spec `numerical_tolerance`、`numerical_stability`、`extreme_inputs`、`determinism`：

| 风险项 | spec 来源 | 风险描述与应对 |
|---|---|---|
| FP16 平方上溢 | `extreme_inputs` fp16_overflow_boundary（x=60000.0） | FP16 上限 65504，x² 直接溢出；必须先升 FP32 再平方（`fp16_upcast_to_fp32`）。升精度在 VF 寄存器完成；若在 UB 物化 FP16 平方则必然溢出 |
| 公式顺序（eps 位置） | `numerical_stability.square_sum_floor_before_sqrt` | 契约为 `sqrt(max(sum, eps))`（eps 位于 sqrt 内部）；同族 grad 为 `max(sqrt(sum), eps)`——**顺序相反**，照抄 grad 即语义错误。以 spec `math_semantics.formula` 为唯一真值 |
| 归约累加精度 | `numerical_tolerance`（FP32 atol 2^-16 ≈ 1.5e-5 较紧） | 大 R 的 FP32 顺序累加存在舍入误差；Golden 采用 FP64 oracle（tensorflow cast float64 → `tf.math.l2_normalize`），不复刻被测 Kernel 的低精度误差；AR_SPLIT_D 跨 chunk 合并次序固定 |
| 确定性 | `determinism.stable_in_axis` / `bitwise_reproducible: true` | 相同 input/attribute/shape/tiling/环境下累加次序必须稳定：行内 R 单核完整累加、chunk 合并次序固定；不同合法 tiling 之间不要求 bitwise 一致，但都必须通过容差门槛 |
| 亚正常值/极值交替 | `extreme_inputs` subnormal_only、min_max_alternate | subnormal 与最大/最小值交替场景对 FP32 中间计算路径敏感；按 `matches_oracle` 与 FP64 oracle 比对，在锁定 Golden 域内（有限值输入）必须过容差 |
| 双门槛验收 | `numerical_tolerance.per_dtype` | 混合容差（`|actual-golden| ≤ atol + rtol×|golden|`）+ `required_matched_ratio ≥ 0.99` + `max_abs_error_limit`（FP16 0.1 / FP32 0.01）三重门槛；FP16：rtol=atol=2^-9；FP32：rtol=2^-10、atol=2^-16 |
| NaN/Inf/零分母行为 | `pending_device_probes`（8 个 cases：input_nan、input_pos_inf、input_neg_inf、eps_nan、eps_pos_inf、eps_neg_inf、eps_nonpositive_zero_denominator） | 设备分类与传播 **pending_device_probe**：实现走纯浮点指令路径（Maxs/Sqrt/Div 不加拦截），结果待 Ascend950 实测锁定；锁定 Golden 域外禁止自动生成 Golden 断言 |
| 空 Tensor | `pending_device_probes` empty_tensor | `[0,4]` 等空 shape 行为待设备 probe；EMPTY 分支仅作 Host tiling 不越界的保护分支，不对外承诺语义，README 不得宣称支持 |

### 5.3 性能风险

| 风险项 | 影响场景 | 说明 |
|---|---|---|
| AR_SPLIT_D 两遍扫描 | R 超全载阈值的尾轴归约 | Pass1+Pass2 读 x 两遍，GM 带宽近似翻倍；UB 富余时应优先全载（全载阈值尽量取大） |
| MULTI_SEG 多遍扫描 | 非连续归约轴（合轴后 R 段数 ≥ 2） | 嵌套展开每段 R 独立搬入计算，遍数多；该分支正确性优先，性能次优属已知取舍 |
| sqBuf 物化 + 2VL 对齐 padding | AR_FULLLOAD | x² 以 FP32 物化且行 stride 按 2VL（fp32 128 元素）对齐，列数非 2VL 倍数时 padding 浪费 UB 有效容量 |
| 尾块/非对齐行 | 任意非 32B 对齐 shape | DataCopyPad + MaskReg 掩码路径的指令效率低于全对齐主路径；短 R 多行场景行归约固定开销占比大 |
| 无性能基线 | 全局 | 需求无硬指标、无对标对象，优化缺乏量化锚点；先保契约后建基线（§4.3） |
| 双 dtype binary | 编译/部署侧 | float16/float32 双 binary 变体使编译产物数量翻倍（运行时无影响，属工程耗时） |
| 上板环境 | 性能采集 | 当前实机健康状态 Alarm（REQUIREMENTS §2.2），真实上板采集基线前必须先处理 |

### 5.4 应对措施

1. **2VL 对齐专项 UT**：tiling 公式显式给出 `colsAlign2VL` 推导；UT 覆盖非 2VL 对齐 D（列数非 128 倍数）与非 32B 对齐行，防止 §5.1 首条风险落地为缺陷。
2. **设备 probe 计划**：空 Tensor 与 7 类 NaN/Inf/零分母 case 在 Ascend950PR/DT 实测；结论按 spec `completion_gate`（"设备实测结论写回 REQUIREMENTS 并复审 spec"）闭环；域外在此之前禁止自动生成 Golden 断言。
3. **公式顺序红线**：开发与代码检视阶段强制核对 `Maxs → Sqrt` 顺序（先 max 后 sqrt），与同族 grad 的 `Sqrt → Maxs` 明确区分；以 spec `math_semantics.formula` 为唯一真值。
4. **机制防呆**：TilingKey 全部经 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM` 模板参数机制（编译期 `if constexpr` 分发）实现，代码检视清单加入"禁用 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`"检查项。
5. **性能基线采集**：上板前先处理设备 Alarm；功能验收后按 §4.3 覆盖矩阵实测采集，建立基线后再评估优化项（全载阈值调优、chunk 大小优化等）。
6. **FP16 升精度不可绕过**：FP16 路径强制寄存器 Cast 升 FP32（`numerical_stability` 锁定）；UT 保留 60000.0 上溢边界用例兜底。

## 6. 交付件清单

按 ops-nn registry-invoke 工程形态（目录结构对齐同族 `l2_normalize_grad`，详见 DESIGN_PREP §2.3）：

| 交付件 | 内容 | 状态/说明 |
|---|---|---|
| `op_graph/` | `l2_normalize_proto.h`：REG_OP 与 canndev 权威基线逐 token 一致（x/y、`axis` ListInt 默认 `{}`、`eps` Float 默认 `1e-4f`） | 必交付 |
| `op_host/` | `l2_normalize_def.cpp`（OpDef + AICore `AddConfig("ascend950")` + 动态 shape flag）、`l2_normalize_infershape.cpp`（一进一出 shape/shape range/dtype 传播）、`arch35/l2_normalize_tiling.{h,cpp}`（TilingFunc/TilingParse，`PlatformAscendC` 动态取核数/UB）、`config/ascend950/l2_normalize_binary.json`（float16/float32 双 binary） | 必交付 |
| `op_kernel/` | `l2_normalize.cpp`（模板参数分发入口）、`arch35/` 下 `l2_normalize_tiling_key.h`、`l2_normalize_regbase_common.h`（LoadAndCast/StoreY）、`l2_normalize_regbase_elewise.h`、`l2_normalize_regbase_ar_full_load.h`、`l2_normalize_regbase_ar_split_d.h`、`l2_normalize_regbase_ara_strided.h`、`l2_normalize_regbase_multi_seg.h`、`l2_normalize_empty.h`、`l2_normalize_tiling_data.h` | 必交付 |
| `op_api/` | 不适用 | 本需求不新增 aclnn（无 `aclnnL2Normalize*` 实现或伪接口）；`docs/aclnnL2Normalize.md` 仅记录"不适用"审计结论，不代表接口存在、计划新增或可被调用 |
| `tests/ut/` | op_host tiling UT（合轴、TilingKey 选择、全载阈值、对齐推导、axis 越界拒绝）+ infershape UT（shape/range/dtype 传播） | 必交付 |
| `tests/st/` | `st/arch35/ttk_kernel_l2_normalize_st.csv`：覆盖 spec `boundary_conditions` 全部 case、`extreme_inputs` 全部 case、FP16/FP32 双 dtype | 必交付 |
| `CMakeLists.txt` | `SUPPORT_COMPUTE_UNIT=ascend950`、`SUPPORT_TILING_DIR=arch35`、`ACLNNTYPE=aclnn_exclude` | 必交付 |
| `README.md` | 支持面如实描述；不得宣称空 Tensor、重复轴为公开能力 | 必交付 |
| `docs/TEST.md` | 测试方案与用例说明 | 必交付 |
| `docs/PLAN.md` | 迭代执行计划（与 §7 一致，iteration_count=2） | 必交付 |

## 7. 迭代规划

TilingKey 数量 = 6（EMPTY / ELEWISE / AR_FULLLOAD / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG，见 DESIGN_PREP §2.2），落入 4~6 区间 → **iteration_count = 2，必须穿刺**。本表与 `docs/PLAN.md`（iteration_count=2）保持同一划分；UT 排期以 PLAN.md frontmatter 实际编排为准——迭代一 a2 仅核心路径 tiling UT，**infershape UT 排迭代二 a2**（"全 TilingKey 分支 UT + infershape UT（无回归）"）。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建与关键 TilingKey 穿刺 | 主线 `AR_FULLLOAD` + 单 dtype（float16，全链含 VF 寄存器 Cast 链 b16→b32→b16）：工程骨架（REG_OP / OpDef / Infershape / CMake）+ 合轴 → 平方 → AR 行归约 → `Maxs(eps)` → `Sqrt` → 分母广播（`DIST_BRC_B32`）→ `Div` → 写回完整链路；并行穿刺 `ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG` 4 个 TilingKey（均 float16，在 4 个模板上下文中验证 Cast 公共组件，与 PLAN.md 迭代一穿刺列表同一划分） | 核心路径用例：tiling 合轴/全载阈值/2VL 对齐推导 | L0 基础用例（FP16、单轴尾轴归约；FP64 golden 混合容差，验收 = float16 L0 核心用例通过） |
| 迭代二 | 整合 + 全功能 | 整合穿刺：迭代一 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`）结果整合进主线 + 补齐 `EMPTY` 兜底，经统一模板参数入口分发贯通全部 6 个 TilingKey + dtype 扩展为 float16/float32 双 binary（`L2Normalize_float16` / `L2Normalize_float32`；FP32 路径无 Cast 直算，FP16 路径保留寄存器 Cast 升 FP32）+ 边界（axis=[] 逐元素、负轴转正、多轴、eps=0/负、axis 越界与 rank 越界拒绝）+ 内部广播路径（keepdims 分母 → x.shape） | 全覆盖用例：全 TilingKey 分支 + infershape 一进一出传播（无回归）+ 非对齐 D/行 + FP16 上溢边界 + 确定性（同 tiling 复跑 bitwise 一致） | L0+L1 全覆盖：spec boundary 全部 case + extreme 全部 case + FP16/FP32 × 单轴/多轴/非连续轴场景矩阵 |

**穿刺说明**（iteration_count=2 强制要求）：迭代一以 float16 单 dtype 完成 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`，见 PLAN.md 迭代一穿刺列表），迭代二完成整合穿刺——在单一 kernel 入口下以统一 `ASCENDC_TPL` 模板参数贯通全部 6 个 TilingKey 的分发与执行，验证 Host tiling 编码与 kernel 编译期分支一一对应；dtype 不进 TilingKey DECL，经 `binary.json` 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）+ 框架按输入 dtype 选择变体、以编译期 `DTYPE_X` 实例化区分。

**迭代一选型依据**：`AR_FULLLOAD` 是分区 B 最典型路径（单段 R 尾轴全载），一遍跑通"归约 → 广播 → 逐元素"完整复合链；dtype 取 float16：迭代一即验证 VF 寄存器 Cast 链 b16→b32→b16（`LoadAndCast` 升精度 + `CAST_RINT` 收缩）这一最难路径，且 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`）在 4 个模板上下文中验证同一 Cast 公共组件（`l2_normalize_regbase_common.h` 的 `LoadAndCast`/`StoreY`）；迭代二扩展 float32 为纯子集（无 Cast 直算、UB 预算系数更宽），属低风险增量。与 `docs/PLAN.md` 迭代一口径一致（单 dtype float16、验收 float16 L0 核心用例，迭代二扩展双 binary）。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1 |
| Compute Chain | §3.5, §3.6 |
| API Constraints | §3.6, §3.7 |
| Precision Strategy | §4.2, §5.2 |
| Memory Strategy | §3.9, §3.10 |

各类别强制约束条目（均可追溯至 spec.yaml 切片或 DESIGN_PREP.md，不引入新事实）：

- **Programming Model（§3.1）**：RegBase（SIMD-Regbase）四层模型——Host tiling → kernel outer shell（TPipe/TQue/TBuf）→ UB 层 CopyIn/Compute/CopyOut → VF 层（`__VEC_SCOPE__` 内 `RegTensor`/`MaskReg` 寄存器计算）；目标 DAV_3510 / arch35 / ascend950，只新增 arch35 代码，不修改 A2/A3 任何代码路径与配置。
- **Compute Chain（§3.5, §3.6）**：`y = x / sqrt(max(sum(x², axis, keepdims), eps))`；`axis=[]` 时 `s = x²` 不归约（禁止隐式替换为全轴归约或默认轴 1）；**先 `Maxs` 后 `Sqrt`**（eps 位于 sqrt 内部，与同族 grad 顺序相反，禁止照抄）；负轴按 rank 转正，越界报 `attribute_value_out_of_range`；`eps` 不做任何值域校验（默认精确 `1e-4f`）；rank ∉ [1,8] 拒绝；输出 shape/dtype 与输入完全一致。
- **API Constraints（§3.6, §3.7）**：只允许使用 DESIGN_PREP §3 验证记录中"已验证"的 API（SDK header + RegBase 白名单双源）；`ReduceSum<Pattern::Reduce::AR/RA>` 的 `srcShape` 用对齐后列数、AR 行 stride 按 2VL（fp32 128 元素）对齐；repeat 形态 `repeatTimes` ≤ 255，超大 tile 先拆分；TilingKey 分发仅用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`），全文禁用 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。
- **Precision Strategy（§4.2, §5.2）**：FP16 输入强制升 FP32 中间计算（VF 寄存器 Cast，不物化 FP32 中间 buffer），输出前 Cast 回 FP16（RoundMode `CAST_RINT`）；Golden 采用 FP64 oracle（tensorflow cast float64 → `tf.math.l2_normalize`），禁止用 PyTorch `F.normalize` 充当 Golden；验收按混合容差 + `required_matched_ratio ≥ 0.99` + `max_abs_error_limit` 双门槛（FP16：rtol=atol=2^-9、limit 0.1；FP32：rtol=2^-10、atol=2^-16、limit 0.01）；NaN/Inf/零分母/空 Tensor 行为在设备 probe 结论回写前不生成 Golden 断言。
- **Memory Strategy（§3.9, §3.10）**：UB 容量与核数运行时获取（`GetCoreMemSize(CoreMemType::UB, ...)` / `GetCoreNumAiv()`），禁止硬编码 248KB 或核数；输入/输出队列双缓冲（`InitBuffer(que, 2, size)`）；分母广播零物化（`DIST_BRC_B32` / repeat `src1RepStride=0`）；各模板核内独立完成、无 workspace；UB 预算按模板逐项核算且 ≤ 运行时可用 UB。
