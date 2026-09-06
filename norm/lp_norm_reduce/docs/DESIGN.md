# lp_norm_reduce 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始方案设计 | 2026-09-04 | raoliang_sac |
| v1.1 | 按 issues/issue_20260904_empty_inf_semantics_1.md 决议（Option 2）收窄空输入 × p=±inf 检查条件为「任一归约维长度==0 或（axes 为空且 totalNum==0）」，非归约维空且归约维非空（如 [0,4]×[-1]）正常输出空 Tensor（对齐 canndev 契约原文/torch） | 2026-09-04 | raoliang_sac |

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

- axes 为空（{} 或未设置）→ `_ax = None`，全轴归约。
- 否则先负轴归一再去重：`_ax = unique(normalize(axes))`，负轴 a → a + rank(x)（`a % x.ndim`，与 canndev `axis + dim_num` 同效）。
- 去重语义等效 `tuple(dict.fromkeys(axes))`（保序去重）；归约对轴序不敏感，spec 求值实现用 `np.unique`（排序去重），两者归约结果等价，且使 `[-1, 1]` 同轴异写在归一后亦去重（canndev find- 成员判断语义）。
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
- **空输入 × p=±inf → 报错（报错域按 issue_20260904 决议收窄）**：任一归约维长度为 0，或全量归约（axes 为空）且输入总元素数为 0，且 p 为 INT_MAX / INT_MIN 时，max/min 无单位元，报 `attribute_value_out_of_range`（对齐 canndev 契约原文枚举的两种报错场景与 torch 实测行为）。非归约维空且归约维非空（如 shape=[0,4]×axes=[-1]）× p=±inf 不报错，正常输出空 Tensor（框架 Empty pattern 天然行为，与 torch 一致）。
- **空输入 × 求和类分支 → 0**：P0/P1/P2/P3/P_OTHER 对空输入（全空或归约维长 0）输出 0（sum 单位元；非零计数空集为 0）；非归约维为 0（batch 维空、归约维非空）时输出空 Tensor。
- **负 p × 含 0 元素 → inf**：Σ|x|^p = inf（0 的负幂），不报错。
- **NaN 传播**：输入含 NaN 时，sum / max / min 归约均传播 NaN（整张量）。
- **输出表示域**：结果超出输出 dtype 表示域时按 IEEE 规则取 ±inf（如 fp16 输入 60000、p=2：内部升 FP32 平方累加无中间溢出，Σ=1.44e10 超出 fp16 表示域，cast 回 fp16 输出 +inf）。
- **keepdim**：仅影响输出 shape（归约维保留为 1 或删除），不影响数值。

**基线对照**（spec `reference_oracle`，framework: torch）：

- 有限 p 时，归约段 = `torch.linalg.vector_norm(x, ord=p, dim=axes, keepdim=keepdim) ** p`（先范数、再 p 次幂；axes=[] 语义映射为 dim=None 全轴）。
- p = 0 / ±inf 分支的语义以本 spec formula 为准（`vector_norm` 在这些 ord 下不等于归约段）。
- 重复 axes 的期望值取归一 + 去重后的归约结果（实测 torch 2.7.1 对重复 dim 报 RuntimeError，与 canndev 行为分歧，不能用 matches_oracle）。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | 不适用 | 不适用 | spec.yaml 无 `paradigm_groups`（单一范式 Reduction，无 fusion/combination 条目，DESIGN_PREP §2.1 已确认）；模板划分按单一范式承接于 §3.2，无需分区子表 |
| `reduction` | §3.4（Host 侧 Tiling） | 已承接 | `axis_source: attribute`——归约轴来自属性而非 const 输入；Host tiling 用带 `ReduceTilingKey&` 的 `GetInputParam` 重载读取 axes（DESIGN_PREP §3.1-#10），tiling 期完成负轴归一 + 去重；合轴（A/R 标记）与 AR/ARA pattern 判定由 atvoss 框架 `DoReduceTiling` 内建，算子侧不需手工合轴 |
| `dtype_policy.supported_combinations` | §3.2（模板划分总览 / 实例化矩阵）、§6（交付件 per-dtype binary） | 已承接 | 3 种组合 x≡y（float16 / float32 / bfloat16），`promotion: same_as_first_input`；FP16/BF16 内部升 FP32 累加（`accumulator_dtype: float32`）后 cast 回原 dtype；dtype 不进 TilingKey，由 per-dtype binary（每 dtype 一条，kernel 按 binary 注入 `DTYPE_X/DTYPE_Y` 宏编译）在 binary 匹配阶段完成分派（DESIGN_PREP §2.2 / §3.5(c)） |
| `outputs[].shape_rule` / `broadcast` | §3.4（InferShape / shape 读取与 axes 归一去重）、§3.5（0 维与空 Tensor 处理） | 已承接 | shape 按 `np.reduce_shape` 语义推导（axes 空→全轴、负轴归一、keepdim 保留/删除、重复 axes 不影响 shape），规则已列于 §1.2；0 维输入 storage shape 按 {1} 处理（`EnsureNotScalar` 先例，DESIGN_PREP §3.4-#39）；`broadcast.kind: none`——无广播语义，§3.2 模板划分不含 broadcast 维度 |
| `math_semantics.formula` / `reference_oracle` | §1.3（本节）、§3.5（Kernel 7 分支计算）、§3.6（API 映射）、§6（golden 交付件） | 已承接 | 7 分支 TemplateNum（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER）与 formula 分支一一对应（DESIGN_PREP §7.1 DAG 表）；oracle 为 torch（`vector_norm ** p` 组合，有限 p）；ST golden 按 7 分支语义独立实现（`tests/assets/golden.py`） |
| `boundary_conditions` / `extreme_inputs` | §3.4（tiling 期空输入 ±inf 报错）、§3.5（Kernel 边界处理）、§5.2（精度风险）、§7（ST 用例规划） | 已承接 | 空输入 × p=±inf 报错域（任一归约维长度==0 或 axes 为空且 totalNum==0，issue_20260904 决议收窄对齐 canndev 契约原文/torch）→ tiling 期 `OP_LOGE` + `GRAPH_FAILED`（DESIGN_PREP §3.5(e) 定案，框架不报错须自加检查）；非归约维空且归约维非空（如 [0,4]×[-1]，含 ±inf）→ 正常输出空 Tensor；求和类空输入 → 填 0；负 p 含 0 元素 → inf；fp16 溢出 → +inf；NaN 传播；重复 axes 归一 + 去重；reduce 轴长度 1 的契约已知精度差如实保留 |
| `numerical_tolerance.per_dtype` | §5.2（精度风险）、§8（Design Contract: Precision Strategy） | 已承接 | 混合容差 \|actual−golden\| ≤ atol + rtol×\|golden\|，同时 matched_ratio ≥ 0.99 且 max_abs_error ≤ 1e-3；fp16 (1e-3, 1e-3)、bf16 (5e-3, 5e-3)、fp32 (1e-4, 1e-4)；来源为家族先例 lp_norm_v2 arch35 ST 口径，均严于 ops-precision-standard 浮点计算类基线 |
| `determinism` | §3.4（batchInvariant 触发）、§5.2（精度风险） | 已承接 | `required: true`、`accumulation_order: stable_in_axis`、`bitwise_reproducible: true`；并行 reduce 的切分与树形/顺序归约顺序由 atvoss `ReduceSch` 框架固定，同一 tiling 下输出可复现，不在运行期随机化；`batchInvariant` 在确定性 level==3 时置 1（V2 tiling 先例，DESIGN_PREP §2.2） |

上表 8 项 spec 字段全部在设计中有明确承接位置，无「需回到 spec-generation 修订」项。

## 2. 架构设计

### 2.1 逻辑视图

本算子技术路线承接 DESIGN_PREP 路线决策：**复用 atvoss `ReduceSch` 归约模板框架**（同仓 `norm/lp_norm_v2` 已在 950（arch35/DAV_3510）落地验证的同款框架，用户已批准）。该框架的 kernel 侧实现本身经 MicroAPI/Reg 指令层生成，即“框架上层模板 + 底层 RegBase 代码生成”，与 DAV_3510 vector 类算子的默认能力路线一致，无需另起手写 RegBase 单算子 kernel（该路线仅作备选说明，不采用）。

各层职责与核心文件如下（输入 `x`、输出 `y` 的数量与名称与 spec.yaml 一致：单输入单输出）：

| 层次 | 职责 | 核心文件 |
| --- | --- | --- |
| `op_host` | OpDef 注册与 Host 侧推导、tiling | `op_host/lp_norm_reduce_def.cpp`、`op_host/lp_norm_reduce_infershape.cpp`、`op_host/arch35/lp_norm_reduce_tiling_arch35.{h,cpp}` |
| `op_kernel` | Device 侧 kernel 与 7 分支 DAG | `op_kernel/lp_norm_reduce_apt.cpp`、`op_kernel/arch35/{lp_norm_reduce_dag.h, lp_norm_reduce_tiling_key.h, lp_norm_reduce_tiling_struct.h}` |
| `op_graph` | 算子 IR（REG_OP）与图模式类型推导 | `op_graph/lp_norm_reduce_proto.h`、`op_graph/lp_norm_reduce_graph_infer.cpp` |
| `op_api` | **不交付**（见下方 ACLNNTYPE 说明） | 无 |

**op_host 职责细分**：

- `lp_norm_reduce_def.cpp`：OpDef 注册。属性默认值对齐 REG_OP 契约：`p` Int(2)、`axes` ListInt({})、`keepdim` Bool(false)、`epsilon` Float(1e-12f)；仅 `AddConfig("ascend950“)`（平台隔离红线，无 A2/A3 配置）；`ExtendCfgInfo(”opFile.value", "lp_norm_reduce_apt")` 与 kernel 源文件 `op_kernel/lp_norm_reduce_apt.cpp` 一一对应（构建系统按该名定位 kernel 源文件并按 binary dtype 注入 `DTYPE_X/DTYPE_Y` 宏）。输出 dtype 恒同输入（无 V2 的 x/y dtype 交叉配置）。
- `lp_norm_reduce_infershape.cpp`：InferShape 与 canndev `LpNormReduceInfer` 一致——axes 为空 → 全轴 reduce（keepdim=false 输出 0 维标量，true 所有维保留为 1）；负轴按 axis + rank(x) 归一；keepdim=true 归约维保留为 1，false 删除；重复 axes 不影响输出 shape（InferShape 层不排序不去重）。0 维输入 + axes 空 → 输出 0 维标量（storage shape 按 {1} 处理由 tiling 层承接）。
- `arch35/lp_norm_reduce_tiling_arch35.{h,cpp}`：Host tiling。读 Int 属性 `p`（`GetInt`，底层 int64，INT_MAX/INT_MIN 无溢出）做整数分派；axes 归一（负轴 +rank）+ 保序去重；**空输入 ±inf 检查**（任一归约维长度==0 或（axes 为空且 totalNum==0）且 p 为 INT_MAX/INT_MIN → `OP_LOGE` + `GRAPH_FAILED`，tiling 期更早失败；非归约维空且归约维非空不报错、输出空 Tensor，见 §3.4 步骤 3）；调 atvoss `GetInputParam` + `Tiling4ReduceOp<Dag>` 完成切分；`GEN_REDUCE_TILING_KEY` 生成 TilingKey。**不做** V2 的 `ChechReduceAxisIsOne→P1` 捷径（该优化依赖“结果开 1/p 根”，V1 输出 Σ|x|^p ≠ |x|，照抄会算错）。

**op_kernel 职责细分**：

- `lp_norm_reduce_apt.cpp`：kernel 入口。`REGISTER_TILING_DEFAULT(optiling::LpNormReduceTilingData)` + `GET_TILING_DATA_WITH_STRUCT`；按 tiling data 构造 `ReduceSch` 模板实例并驱动 CopyIn → 计算 → 归约 → CopyOut 的框架流水。
- `arch35/lp_norm_reduce_dag.h`：7 个 p 分支（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER）的计算 DAG，均为 V2 对应分支删除开根（Sqrt/Power-recp）与 epsilon 夹紧（Maxs）尾节点后的前缀子集。
- `arch35/lp_norm_reduce_tiling_key.h`：TilingKey 模板参数声明（TemplateNum 0..6）。
- `arch35/lp_norm_reduce_tiling_struct.h`：tiling data 结构 `{ ReduceOpTilingData reduceTiling; float p; }`（相对 V2 删去 recp 与 epsilon 字段）。

**op_graph 职责细分**：

- `lp_norm_reduce_proto.h`：算子目录内的 REG_OP 定义，与 ops-nn 仓 `common/inc/op_graph/op_nn_proto_extend.h` L2332-2339 已存在的 `REG_OP(LpNormReduce)`（与 canndev `math_ops.h` 逐字一致）保持一致，供 examples 构图直接 include；**不新增不修改**仓级 proto。
- `lp_norm_reduce_graph_infer.cpp`：`IMPL_OP(LpNormReduce).InferDataType(...)` 注册（`lp_norm_update` 先例同款形态）——输出 dtype = 输入 dtype（承接 spec `dtype_rule: y.dtype = x.dtype`）。

**ACLNN 接口生成路径**：ACLNNTYPE 配置为 **`aclnn_exclude`**（CMake 先例照 `norm/lp_norm_update`：`SUPPORT_COMPUTE_UNIT "ascend950"`、`SUPPORT_TILING_DIR "arch35"`、`OPTYPE lp_norm_reduce ACLNNTYPE aclnn_exclude`）。本算子无 aclnn 公开接口（canndev 侧仅有 level0 内部组合接口，REQUIREMENTS §3 判定不适配 aclnn），因此 **op_api/ 目录不交付任何手写或自动生成文件**，也不交付 L2/L0 接口；调用形态仅 GEIR 图模式。spec.yaml 无 `interface_binding` 字段，本节无 ACLNN 接口参数需要承接（不适用）。

### 2.2 开发视图

目录布局与 ops-nn 仓一致（`op_host/op_kernel/op_graph/tests/examples` + `arch35` 子目录），工程结构模板参照同仓 `norm/lp_norm_update`（GEIR-only 形态）+ `norm/lp_norm_v2`（atvoss ReduceSch 框架形态）：

```text
ops-nn/norm/lp_norm_reduce/
├── CMakeLists.txt                  # 照 lp_norm_update：SUPPORT_COMPUTE_UNIT=ascend950、
│                                   #   SUPPORT_TILING_DIR=arch35、ACLNNTYPE aclnn_exclude（无 aclnn）；
│                                   #   V2 的 DISABLE_IN_OPP TRUE 不采用（照 update）
├── README.md                       # 含负 p / axes 含 shape=1 维精度差 caveat（V2 同款口径）
├── examples/
│   ├── test_geir_lp_norm_reduce.cpp        # GEIR 图模式样例（照 test_geir_lp_norm_update.cpp 形态，
│   │                                       #   非 test_aclnn_*）
│   └── arch35/
│       └── test_geir_lp_norm_reduce.cpp
├── op_graph/
│   ├── CMakeLists.txt              # add_graph_plugin_sources()（两兄弟同款）
│   ├── lp_norm_reduce_proto.h      # 与 op_nn_proto_extend.h L2332 REG_OP 逐字一致（已存在，复用不新增）
│   └── lp_norm_reduce_graph_infer.cpp   # InferDataType：输出 dtype 恒同输入
├── op_host/
│   ├── lp_norm_reduce_def.cpp      # Int(2)/ListInt({})/Bool(false)/Float(1e-12f)；仅 AddConfig("ascend950")；
│   │                               #   ExtendCfgInfo("opFile.value","lp_norm_reduce_apt")；输出 dtype 恒同输入
│   ├── lp_norm_reduce_infershape.cpp   # 照 canndev LpNormReduceInfer（axes 空→全轴/负轴归一/keepdim）
│   └── arch35/
│       ├── lp_norm_reduce_tiling_arch35.h
│       └── lp_norm_reduce_tiling_arch35.cpp
├── op_kernel/
│   ├── lp_norm_reduce_apt.cpp      # REDUCE_TPL_PARAM + TemplateNum 7 分支 kernel
│   └── arch35/
│       ├── lp_norm_reduce_dag.h            # 7 分支 DAG（V2 对应分支删尾节点）
│       ├── lp_norm_reduce_tiling_key.h     # 照 V2（BIT_WIDTH=4，TemplateNum 0..6）
│       └── lp_norm_reduce_tiling_struct.h  # { ReduceOpTilingData reduceTiling; float p; }
└── tests/
    ├── CMakeLists.txt
    ├── assets/
    │   └── golden.py               # 7 分支语义 golden（numpy，含负 p/±inf/计数）
    ├── ttk/
    │   └── ttk_kernel_lp_norm_reduce.csv
    ├── st/                         # ST 交付件，对齐 lp_norm_update ST 形态
    └── ut/
        ├── op_host/
        │   ├── test_lp_norm_reduce_infershape.cpp
        │   └── arch35/
        │       └── test_lp_norm_reduce_tiling_arch35.cpp   # 照 V2 UT（含 ±inf 空输入报错域断言 + (0,4)×[-1]×±inf 期望空输出断言）
```

**arch35 目录说明**：目标架构为 DAV_3510（arch35），tiling 与 kernel 架构相关代码（dag/tiling_key/tiling_struct/tiling 实现）只放 `arch35/` 子目录，无 base（A2/A3）kernel——平台隔离红线。dtype 分派不靠目录或 TilingKey 承载，而由 per-dtype binary（bfloat16/float16/float32 三条，x dtype ≡ y dtype）在 binary 匹配阶段完成；binary json 默认照 `lp_norm_update` 先例由构建系统生成（是否随仓提交 `op_host/config/ascend950/lp_norm_reduce_binary.json` 按仓门禁在实现期决定，DESIGN_PREP 风险 #7）。

**op_api 说明**：本算子 ACLNNTYPE 为 `aclnn_exclude` 且无 aclnn 公开接口，目录树中**不含 `op_api/`**（与同形态先例 `norm/lp_norm_update` 一致）——这不是交付缺省，而是调用形态裁剪的必然结果（REQUIREMENTS §3）。

### 2.3 运行视图

本节只描述运行期数据流；TilingKey/模板划分统一由 §3.2/§3.4 承接，此处不重复。

**总体数据流**：

```text
              ┌────────────────────── Host（图编译 / tiling 期） ──────────────────────┐
              │ 读 x shape/dtype + 属性 p/axes/keepdim                                │
              │ → axes 归一（负轴 +rank）+ 保序去重                                    │
              │ → 空输入 ±inf 检查（任一归约维长==0 或（axes 空且 totalNum==0）        │
              │   且 p=INT_MAX/INT_MIN → OP_LOGE + GRAPH_FAILED，不启动 kernel）       │
              │ → 框架 GetInputParam + Tiling4ReduceOp：多核切分 + UB 切分 + pattern 判定│
              │ → 写 tiling data { ReduceOpTilingData + float p }，SetTilingKey        │
              └──────────────────────────────┬─────────────────────────────────────────┘
                                             ▼
              ┌────────────────────── Device（每 AI Core） ───────────────────────────┐
 GM x ──CopyIn──▶ UB 输入缓冲（ping-pong 双缓冲）                                      │
                     │ ① Cast 升精度：FP16/BF16 → FP32（P_INF/P_NINF 的 FP16 不升精度）│
                     ▼                                                               │
                 UB 计算缓冲 ② 逐元素变换（按 p 分支，见下表）                          │
                     │ ③ 归约 ReduceSum / ReduceMax / ReduceMin（框架内建多轴归约，    │
                     ▼    尾部对齐 padding 填单位元：Sum=0、Max/Min=极值）             │
                 UB 结果缓冲 ④ Cast 回原 dtype（RINT 舍入）                             │
 GM y ◀──CopyOut──┘                                                                  │
              └───────────────────────────────────────────────────────────────────────┘
```

**逐元素变换（②）按 p 分支的计算链**（±inf 经 INT_MAX/INT_MIN 映射传入，整数比较分派）：

| p 取值 | 计算链（Cast 之后） | 归约算子 |
| --- | --- | --- |
| INT_MAX（+inf 映射） | Abs → ReduceMax | ReduceMaxOp |
| INT_MIN（-inf 映射） | Abs → ReduceMin | ReduceMinOp |
| 0 | Compare(EQ 0) → Duplicate(0) → Select(0,1)（非零元素计数） | ReduceSumOp |
| 1 | Abs | ReduceSumOp |
| 2 | Mul(x,x) | ReduceSumOp |
| 3 | Abs → Mul → Mul | ReduceSumOp |
| 其他整数（含负 p） | Abs → Power(p) | ReduceSumOp |

**运行期内存使用情况**：

| 存储层次 | 使用情况 |
| --- | --- |
| GM | 输入 x（ND，任意阶，0 维按 storage shape {1} 处理）；输出 y 写回；workspace |
| UB | 容量 253952 B（248 KB，950PR/950DT 一致），tiling 期 `GetCoreMemSize(CoreMemType::UB)` 动态获取（禁止写死）。框架 ReduceSch 统一规划：`preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE(16 KB)`，其中 basicBlock/resultBlock 由 tiling 按 UB 容量反推（basicBlock 上限 64 KB），MTE2 输入缓冲含乒乓 ×2；P3/P_OTHER 分支额外按 `GetPowerTmpBufferFactorSize` 预留 Power tmpBuffer。各分支 UB 用量 ≤ 同族 V2 同分支同 dtype（DAG 为其前缀子集），由家族 binary 先例保证满足 |
| L1 | 不使用（reduce 框架计算全部在 UB 内完成） |
| workspace | 框架固定 16 MB（仅 group 归约模式使用），无新增资源需求 |

**多核与边界行为**：

- 多核切分由框架按 `ReduceOpTilingData` 执行，核数 tiling 期经 `GetCoreNumAiv()` 动态获取（禁止写死）；多轴归约在框架内展开为嵌套循环处理，非连续维度由框架搬运机制处理。
- 流水线：框架内建 ping-pong 双缓冲与事件同步，CopyIn 与计算重叠，算子侧无需手工编排。
- 空 Tensor 路径：sum 类分支（P0/P1/P2/P3/P_OTHER）空输入走框架 Empty pattern，按填充值 0 直接写输出（sum 单位元）；±inf 报错域空输入（任一归约维长度==0 或 axes 为空且 totalNum==0）已在 tiling 期拦截（见上图 Host 段）；非归约维空且归约维非空（如 [0,4]×[-1]，含 ±inf 分支）不报错，框架 Empty pattern 天然行为输出空 Tensor（outSize==0 不写，与 torch 一致）。
- 确定性：并行切分与累加顺序由框架按 tiling 固定，同一 tiling 下相同输入产生相同输出（REQUIREMENTS §8.3）；P0/P_INF/P_NINF 为计数/选择语义，天然无累加顺序问题。

### 2.4 用户视图

本算子无 aclnn 接口，**仅支持 GEIR 图模式调用**，调用形态与 V1 兄弟算子 LpNormUpdate 对齐。不提供下表未承诺的任何调用入口：

| 调用方式 | 是否支持 | 说明 |
| --- | --- | --- |
| ACLNN 调用 | ✗ | 无公开 aclnn 入口（canndev 侧仅 level0 内部组合接口），不适配 |
| torch_npu 单算子 | ✗ | 未承诺 |
| torch.compile 入图 | ✗ | 未承诺 |
| GE 图模式 - 静态 shape | ✓ | GEIR 构图，样例 `examples/test_geir_lp_norm_reduce.cpp` |
| GE 图模式 - 动态 shape | ✓ | GEIR 构图；动态图 InferShape/InferDataType 由样例看护 |

**GEIR 图模式调用说明**：

- 通过算子 IR 构图：include `op_graph/lp_norm_reduce_proto.h`，使用 `REG_OP(LpNormReduce)` 定义（与仓级 `op_nn_proto_extend.h` 及 canndev 契约逐字一致）创建算子节点。
- 节点配置：输入 `x`（TensorType {DT_FLOAT16, DT_FLOAT, DT_BF16}，ND），输出 `y`（dtype/format 沿用输入）；属性 `p`(Int, 默认 2，±inf 经 INT_MAX=2147483647 / INT_MIN=-2147483648 映射传入)、`axes`(ListInt, 默认 {}，空表示全轴归约，负轴按 axis + rank(x) 归一)、`keepdim`(Bool, 默认 false)、`epsilon`(Float, 默认 1e-12f，reduce 段不参与计算，仅为对齐 REG_OP 契约保留)。
- 输出 shape 由 InferShape 按 axes/keepdim 推导（规则见 2.1 op_host 职责）；动态 shape 场景 InferShape/InferDataType 正确性由 GEIR 动态图样例端到端看护。
- 两段式计算链定位：本算子输出 Σ|x|^p（不开 p 次根、不夹 epsilon），开根与 epsilon 夹紧由同仓 `LpNormUpdate` 承担，用户在图中按 `LpNormReduce → LpNormUpdate` 组合使用。

## 3. 实现方案

### 3.1 技术路径决策

**选型结论**（直接承接 DESIGN_PREP 路线决策，不重新决策）：

| 项 | 结论 |
| --- | --- |
| 目标芯片 | Ascend950PR / Ascend950DT（REQUIREMENTS §2 运行环境） |
| 编译宏架构 | `DAV_3510`（arch35，`__NPU_ARCH__ == 3510`） |
| 算子类型 / 主计算形态 | Reduction（spec `op.paradigms: [Reduction]`）；vector 类多轴归约 |
| 触发条件 | DAV_3510 + vector 类 Reduction → arch35 向量模板路线 |
| **最终路线** | **复用 atvoss `ReduceSch` 归约模板框架（同仓 `norm/lp_norm_v2` 同款，用户已批准）** |
| 未选择路线 | 手写 RegBase 单算子 kernel（不采用，仅作备选说明，见下） |

**技术路径形态：框架模板 + 底层 RegBase 代码生成的混合路径。** atvoss 框架在 DAV_3510 上的 kernel 侧实现本就经 MicroAPI/Reg 指令层生成：`atvoss/reduce/reduce_operator.h` L435 起 `ReduceMaxOp/ReduceMinOp/ReduceSumOp` 的 Compute 实现全部使用 `AscendC::MicroAPI::*` 与 `Reg::*` intrinsics，`asc/impl/basic_api/dav_3510/*.h` 为 `__simd_vf__` 实现。即“上层框架模板 + 底层 RegBase 代码生成”，与“DAV_3510 vector 优先 RegBase 能力”的默认路线一致，无需另起手写分支。

**选型依据**（全部为 DESIGN_PREP 已验证事实）：

1. **同仓同族先例**：`norm/lp_norm_v2` 已用该框架在 950 落地（`op_kernel/lp_norm_v2_apt.cpp` 99 行完整 kernel + `op_kernel/arch35/{lp_norm_v2_dag.h, lp_norm_v2_tiling_key.h, lp_norm_v2_tiling_struct.h}` + `op_host/arch35/lp_norm_v2_tiling_arch35.{h,cpp}`），且 `op_host/config/ascend950/lp_norm_v2_binary.json` 含 bfloat16/float16/float32 已编译 binary 条目。
2. **计算链为前缀子集**：本算子 DAG = V2 各分支去掉开根（Sqrt/Power-recp）与 epsilon 夹紧（Maxs）尾节点的**前缀子集**，全部计算原语（CopyIn/Cast/Abs/Mul/Compare/Duplicate/Select/Power/ReduceSumOp/ReduceMaxOp/ReduceMinOp/CopyOut）均为 V2 DAG 已用原语（`lp_norm_v2_dag.h` L48-189 逐一比对），无新增原语。
3. **模板签名已核实**：`ReduceSch<isContiguous, batchInvariant, PatternID, LoopARCount, LoopInnerARCount, OpDag>`（`atvoss/reduce/reduce_sch.h` L40-42），构造/Init/Process/SetVar 接口齐备（详见 §3.7 验证记录）。
4. **调用形态对齐**：与 V1 兄弟算子 LpNormUpdate 一致，仅 GEIR 图模式、无 aclnn（REQUIREMENTS §3）。

**架构约束（红线）**：

- 仅 950：OpDef 仅 `AddConfig("ascend950")`，kernel/tiling 代码仅放 `arch35/` 子目录，无 base（A2A3）kernel——平台隔离红线，不影响 A2/A3 行为。
- 输出 dtype 恒等于输入（无 V2 的 x=FP16→y=FP32 组合）；dtype 支持面不窄于 canndev 公开契约（FP16/FP32/BF16 三种必须支持，BF16 为红线项）。

**路线红线（相对 V2 的实质差异）**：

1. **不做** `ChechReduceAxisIsOne→P1` 捷径（V2 tiling L227-239）：该优化依赖“结果开 1/p 根”（reduce 维全为 1 时 norm = |x|）；V1 输出 Σ|x|^p ≠ |x|，照抄会算错。
2. **不做** epsilon Maxs 夹紧、**不做** 1/p 根（tiling data 删 recp/epsilon 字段，见 §3.3）。
3. p 为 Int 属性：**整数比较分派**（`p==INT_MAX→P_INF`、`p==INT_MIN→P_NINF`、`0/1/2/3→P0/P1/P2/P3`、其他→P_OTHER），无需 V2 的 Isclose 浮点比较。
4. 负 p 统一进 P_OTHER（`Vec::Power` 路径，数学正确；用户已批准，证据链见 REQUIREMENTS §4.5）。

### 3.2 模板划分总览

单一 Reduction 范式（spec 无 `paradigm_routing`，无范式分区列）。算子自身可控分派维度 = **TemplateNum 7 档**（TilingKey 数量 = 7）；dtype 不进 TilingKey，由 per-dtype binary 承载；归约 pattern（AR/ARA/…）由框架 `DoReduceTiling` 按 shape 自动决定，算子侧只需传入 axes，不需手工合轴（机制级承接见本节末「范式场景路由的框架内建承接」，验证记录见 §3.7 表 5）。

**TilingKey 组成**（照抄 V2 `lp_norm_v2_tiling_key.h` L19-58）：

| 维度 | 位宽 | 取值 | 来源 |
| --- | --- | --- | --- |
| IsContiguous | 1 bit | 1 | `REDUCE_TPL_KEY_DECL_BATCH_INVARIANT()`（`reduce_tiling_key_decl_batch_invariant.h` L21-25） |
| BatchInvariant | 1 bit | 0/1（确定性 level==3 时为 1） | 同上 |
| PatternID | 8 bit | 框架 `DoReduceTiling` 决定（pattern 常量：AR_PATTERN=11、ARA_PATTERN=20、ARAR_PATTERN=31、ARARARAR_PATTERN=71、ARARARARA_PATTERN=80，`reduce_tiling_key_decl.h` L45-52） | SEL 宏 11 组组合（normal+group） |
| LoopARCount / LoopInnerARCount | 8+8 bit | 框架按 shape 决定 | 同上 |
| **TemplateNum** | **4 bit** | **0..6（P0/P1/P2/P3/P_NINF/P_INF/P_OTHER，编号照抄 V2 `lp_norm_v2_dag.h` L29-35）** | `ASCENDC_TPL_UINT_DECL(TemplateNum, 4, ASCENDC_TPL_UI_RANGE, 1, 0, 6)` |

**模板划分表**（TemplateNum ↔ spec `math_semantics.formula` 的 p 分支一一对应）：

| 模板 ID（TemplateNum） | 触发条件（p 取值，Int 属性） | 计算语义 | dtype 覆盖 | shape/layout 覆盖 | 存在原因 |
| --- | --- | --- | --- | --- | --- |
| TEMPLATE_P0（0） | p == 0 | 非零元素计数 y = Σ(\|x\|≠0 ? 1 : 0) | FP16/BF16/FP32（per-dtype binary） | ND，rank 0-8，任意维长（含 0 维标量、空维）；框架 pattern 全集 | 0 阶范数为计数语义，非求和，需独立分支（Compare+Select） |
| TEMPLATE_P1（1） | p == 1 | y = Σ\|x\| | 同上 | 同上 | Abs+ReduceSum 直达，无乘法链 |
| TEMPLATE_P2（2，默认） | p == 2 | y = Σx² | 同上 | 同上 | 默认路径；Mul 链比 Power 精度好、性能优 |
| TEMPLATE_P3（3） | p == 3 | y = Σ\|x\|³ | 同上 | 同上 | Mul 链同上（跟随 V2 保留独立分支） |
| TEMPLATE_P_NINF（4） | p == INT_MIN（-2147483648，-inf 映射） | y = min\|x\| | 同上 | 同上（报错域空输入——任一归约维长 0 或 axes 空且 totalNum==0——被 tiling 拦截报错；非归约维空输出空 Tensor，见 §3.4 步骤 3） | -inf 映射分支；ReduceMin 选择语义无累加误差 |
| TEMPLATE_P_INF（5） | p == INT_MAX（2147483647，+inf 映射） | y = max\|x\| | 同上 | 同上（报错域空输入——任一归约维长 0 或 axes 空且 totalNum==0——被 tiling 拦截报错；非归约维空输出空 Tensor，见 §3.4 步骤 3） | +inf 映射分支；ReduceMax 选择语义无累加误差 |
| TEMPLATE_P_OTHER（6） | 其他整数（≥4 及负 p） | y = Σ\|x\|^p | 同上 | 同上 | 通用幂路径（`Vec::Power`），覆盖 ≥4 与负 p（数学正确，含 0 元素时输出 inf 不报错） |

**dtype 分派机制**：reduce 框架 tiling key 不含 dtype 参数（`REDUCE_TPL_KEY_DECL_BATCH_INVARIANT` 仅 5 个框架参数 + 用户 TemplateNum）；dtype 由 **per-dtype binary** 承载（binary json 每 dtype 一条，构建系统按 binary 编译 kernel 文件并注入 `DTYPE_X/DTYPE_Y` 宏），运行时 binary 匹配阶段完成 dtype 分派。

**tiling 侧 DAG 实例化矩阵**（照抄 V2 L88-225 模式；本算子无 V2 的 `!dypeXEqualY` 分支——输出 dtype 恒等于输入）：

| 分支 | FP16 | BF16 | FP32 |
| --- | --- | --- | --- |
| P0/P1/P2/P3/P_OTHER | `Dag<half, float, half>` | `Dag<half, float, half>`（结构等价用法，见下） | `Dag<float, float, float>` |
| P_INF/P_NINF | `Dag<half, half, half>`（max/min 无累加误差不升精度，V2 L165-169 先例） | `Dag<half, float, half>`（V2 L170-173 先例） | `Dag<float, float, float>` |

> **BF16 用 `Dag<half, float, *>` 的结构等价论证**（DESIGN_PREP §3.5(a) 白盒闭环）：tiling 侧实例化只参与**结构计算**——`ReduceOpTiling::PreProcessInput<OpDag>` 从 DAG 提取 `GetMte2NumImpl/GetMte3NumImpl/GetTempBufNumImpl` 与 `MaxDtypeBytes/MinDtypeBytes`，全部只依赖 dtype 字节大小与 DAG 拓扑；`sizeof(half) == sizeof(bfloat16_t) == 2`，故两种实例化的派生量完全一致，tiling 侧不接触数据。kernel 侧实际 dtype 由 `DTYPE_X/DTYPE_Y` 宏注入（BF16 binary 下 DAG 为 `Dag<bfloat16_t, float, bfloat16_t>`），`AscendC::Cast` 对 bf16 升/降精度双向支持（dav_3510 `CastImpl` cast_none 含 `Tuple<float, bfloat16_t>`、cast_round_all 含 `Tuple<bfloat16_t, float>`），空 Tensor 填充路径对 bf16 输出另有 `CAST_RINT` 特判。

**范式场景路由的框架内建承接**（Reduction patterns.md 场景判定 → atvoss `ReduceOpTmpl` 等价机制；本算子走框架内建，不覆写该层）：

> 以下机制全部位于 `ReduceOpTiling` 类（`ATVOSS/reduce/reduce_tiling.h` L269 `class OPBASE_API ReduceOpTiling`）。该类仅头文件声明，**实现体编译于 `Ascend/cann-9.2.0/x86_64-linux/lib64/libnnopbase.so`**（OPBASE_API 导出，CANN 包内无源码），白盒核实以“声明 + 调用链 + 家族先例”为准：调用链 `Tiling4ReduceOp<OpDag>`（L467-500）→ `DoTiling`（L295-310：`ParamCheck → PreProcessInput → PreProcessOptionalParam → DoReduceTiling`），V2 同款调用先例 `lp_norm_v2_tiling_arch35.cpp` L93-97。

**（a）合轴（patterns.md「合轴」三步）→ 框架 tiling 期内建**：

| 合轴步骤（范式） | 框架等价方法（声明位置） | 说明 |
| --- | --- | --- |
| A/R 标记 | `IsAxisA<Pattern>(idx)`（reduce_tiling.h L348-349） | 按轴序奇偶判定 A/R（`FirstA` 时偶数轴为 A，reduce_sch_aux_util.h L250-258） |
| 消除冗余维度（size=1 且内存连续） | `EliminateOne(viewShape, viewStride, shapeSize)`（L357） | size=1 维消除；0 维输入 storage shape {1} 经 EnsureNotScalar + 合轴后并入此路径 |
| 合并相邻同类型轴 | `MergeAxis(viewShape, viewStride, shapeSize)`（L361） | 相邻 A/A 或 R/R 乘积合并 |
| 多轴三步变换总入口 | `TransformShape(shape, newStride, shapeSize)`（L365） | patterns.md S3 三步变换的框架入口 |

本算子 axes 语义（负轴归一 + 去重）在算子 tiling 层完成（§3.4 步骤 2），合轴全流程由 `DoReduceTiling`（L363）在框架内闭环，**算子侧不出现手工合轴代码**。

**（b）场景判定 Step 2（A0=1 → AR 模式 Level 2 Reduce API；A0>1 → ARA 模式 Pattern::Reduce::RA）→ 框架 PatternID + kernel Compute 特化双段承接**：

| 范式判定 | tiling 期（PatternID 决策） | kernel 期（Compute 特化） |
| --- | --- | --- |
| A0=1 → AR（Level 2 Reduce API） | `DoReduceTiling` 产出 `AR_PATTERN=11`（reduce_tiling_key_decl.h L45）编码进 TilingKey | `ReduceSumOp::Compute<__reducePattern::AR>` → `AscendC::ReduceSum<PromteT, AscendC::Pattern::Reduce::AR, true>(dst, src, srcShape, false)`（reduce_operator.h L1456-1463；Max/Min 同款 L439-446/L512-519） |
| A0>1 → ARA（Pattern::Reduce::RA） | `ARA_PATTERN=20`（L46） | `Compute<__reducePattern::RA>` → `AscendC::ReduceSum<..., Pattern::Reduce::RA, true>`（L1465-1478）；batchInvariant 且非 B64 时走 MicroAPI 寄存器折叠 `ReduceRAImpl`（L1470-1473） |

PatternID 编码规则（`GetSchLoopInfo`，reduce_sch_aux_util.h L276/L286）：**十位 = 外层 pattern（`patternID = PatternID/10`），个位 = 内层归约 pattern（`innerPatternID = PatternID%10`）**；kernel 侧 Compute 实际按 `InnerPattern` 实例化（reduce_sch_aux_base.h L259 `ComputeAux<InnerPattern>`）。A0 判定本身在 `DoReduceTiling`（预编译库）内完成，算子侧不参与。

**（c）S1/S2 全载/分载二级分支（HIGH 项承接）→ 框架 tiling 期 UB 预算决策 + kernel 期 chunk 循环，全程内建**：

| 范式二级分支（S1/S2 决策树） | 框架等价机制（白盒证据） |
| --- | --- |
| 全载判定条款“全载 = 加载数据 + 计算过程全部 Buffer ≤ UB_SIZE”（tiling-fields.md） | `TryGetReduceBlock<Pattern>(shape, preInputBufferNum, preRestBufferNum, postBufferNum)`（reduce_tiling.h L376-378 声明）按 DAG Buffer 需求在 UB 预算内试探 R 块大小；`CalcBasicBlock<Pattern>`（L373-374）+ `BASIC_BLOCK=64 KB` 上限（L36）反推 basicBlock |
| AR-FullLoad / ARA-FullLoad（整行/整块 R 驻留 UB，中间结果直接复用不重复搬入） | `ComputeAWithRFullLoad<Pattern>(shape)`（L404-405 声明）：R 可全载时的 tiling 计算路径；kernel 侧 ping-pong 按 **A 轴索引**开（reduce_sch_aux_base.h L196-199 原文注释“normal R 轴全载, 使用 A 轴索引开 pingpong”）——同一 R 行数据跨 A 迭代驻留复用 |
| AR-ColSplit / ARA-RowSplit（R 分 chunk 多次搬入 + 跨 chunk 合并） | `ComputeAWithRCannotFullLoad<Pattern>(shape)`（L407-408 声明）：R 超 UB 预算时的分载路径；kernel 侧 `LinearComputeR`（reduce_sch_aux_base.h L177-214）逐 chunk `PreReduce → ReduceCompute → UpdateCache`，ping-pong 按 **R chunk 索引**开（L200-207），跨 chunk 合并由 `UpdateCache → DoCaching` 在 16 KB cache_ 中完成（详见 §3.6「跨 chunk 合并」） |
| ubFactorR 与全载/分载的关系 | `ubFactorR`（ReduceOpTilingData，reduce_tiling_data.h L28）= tiling 期按 UB 预算反推出的 **R 轴 UB 块大小（元素数）**：R ≤ ubFactorR → 整行/整块驻留（全载）；R > ubFactorR → 分 chunk（分载）。kernel 侧 `ubFactorR_ = tiling_->ubFactorR`（reduce_sch_aux_base.h L96）作为 R 切块步长，尾块按余量单独处理（L157-167 整块 loopSize + 尾块 tail） |
| 尾 chunk 边界（lastChunkSize < chunkCols） | `IterateInnerA` 整块/尾块二段循环（L151-167）+ `PadValue` 尾部对齐填充（§3.6）+ 二分尾部配对 `bisectionTail_`（L185-191，见 §3.6「二分累加」） |

**本算子不覆写该层**：全载/分载二级分支由 `Tiling4ReduceOp → DoTiling → DoReduceTiling` 在 tiling 期按 shape/dtype/UB 自动决策，7 分支 × 3 dtype × 全 shape 域（rank 0-8 任意 axes）均由上述机制内建覆盖；算子侧仅传入 axes + DAG（§3.4 步骤 5/7），无任何二级分支相关的新增字段或覆写逻辑。

**（d）S3 多轴归约 → `PadDimOne` + LoopARCount/LoopInnerARCount 编码**：

- ≥5 维统一变换：`PadDimOne<Pattern>(shape)`（reduce_tiling.h L367-368 声明）将高维 shape 填 1 统一到 8 维（ARARARAR）/9 维（ARARARARA），对应 SEL 宏 `ARARARAR_PATTERN=71` / `ARARARARA_PATTERN=80`（reduce_tiling_key_decl.h L121-151）；`MAX_DIM=9`（reduce_util.h L53）覆盖本算子 rank 0-8 全域。
- `LoopARCount` / `LoopInnerARCount` 语义（`GetSchLoopInfo0-5`，reduce_sch_aux_util.h L274-373）：**十位数 = A 循环层数（`loopACount = LoopARCount/10`），个位数 = R 循环层数（`loopRCount = LoopARCount%10`）**；`LoopInnerARCount` 同规则编码核内循环（loopInnerACount/loopInnerRCount）。跨核与核内循环轴显式列出（如 GetSchLoopInfo0：`loopRAxis={DIM1,DIM3,DIM5,DIM7}`、`loopInnerAAxis={DIM0,DIM2,DIM4,DIM6,DIM8}`）。
- 每层 R 轴独立 AR/ARA 判定：kernel 侧 `IterateInnerA`（reduce_sch_aux_base.h L131-175）按 `loopInnerAAxis` 逐层嵌套展开，最内层 `LinearComputeR` 走 InnerPattern 的 AR/ARA 归约——即范式“每层 R 轴独立走 Step 2 判定”的嵌套循环等价物，pattern 选择在 tiling 期已随 PatternID 十位/个位编码完成。

**（e）非连续多轴搬运（multi-axis-transform.md）→ `useNddma` + kernel 双路径分派**：见 §3.6「数据搬入双路径」。

### 3.3 TilingData 结构体

`op_kernel/arch35/lp_norm_reduce_tiling_struct.h`：

```cpp
namespace optiling {
struct LpNormReduceTilingData {
    Ops::Base::ReduceOpTilingData reduceTiling;   // atvoss reduce 框架统一归约 tiling
    float p = 0.0f;                               // Power 指数（仅 P_OTHER 消费）
};
}
```

**相对 V2 删去 recp（1/p）与 epsilon 字段**：本算子不开 p 次根、不夹 epsilon（LpNormUpdate 职责），`{ ReduceOpTilingData reduceTiling; float p; }` 即可支撑全部 7 分支。

**字段说明**（`ReduceOpTilingData` 全字段，`reduce_tiling_data.h` L22-43 白盒核实）：

| 字段 | 类型 | 含义 | 支撑作用 |
| --- | --- | --- | --- |
| `reduceTiling.factorACntPerCore` | uint64 | 每核 A 轴工作单元数（L23） | 多核切分：`CeilDiv(factorATotalCnt, coreNum)` |
| `reduceTiling.factorATotalCnt` | uint64 | A 轴总工作单元数（L24） | A 轴多核均衡分派的分母；group Phase2 由 kernel 侧重算（reduce_sch.h L322-324） |
| `reduceTiling.ubFactorA` | uint64 | A 轴 UB 块大小（L25） | A 轴 UB 切分步长 |
| `reduceTiling.factorRCntPerCore` | uint64 | 每核 R 轴工作单元数（L26） | R 轴跨核切分（group 触发链见 §3.5） |
| `reduceTiling.factorRTotalCnt` | uint64 | R 轴总工作单元数（L27） | R 轴切分总量 |
| `reduceTiling.ubFactorR` | uint64 | R 轴 UB 块大小（L28） | **全载/分载判定的量化载体**：R ≤ ubFactorR 整行驻留（全载）、超限分 chunk（分载），见 §3.2（c） |
| `reduceTiling.groupR` | uint64 | group 归约 R 分段数（L29） | groupR>1 → 两阶段归约（Phase1 workspace + Phase2 合并） |
| `reduceTiling.outSize` | uint64 | 输出元素总数（L30） | 输出写回规模；outSize==0 不写 |
| `reduceTiling.basicBlock` | uint64 | 搬入 buffer 块大小（L31） | UB 预算反推（BASIC_BLOCK=64 KB 上限，reduce_tiling.h L36） |
| `reduceTiling.resultBlock` | uint64 | 归约后 buffer 块大小（L32） | postBuf/resBuf 尺寸基准（语义上界 POST_BUF_SIZE=8 KB，reduce_tiling.h L37） |
| `reduceTiling.coreNum` | uint32 | 参与核数（L33） | 动态获取（GetCoreNumAiv），禁止写死 |
| `reduceTiling.realCoreNum` | uint32 | 实际可用核数（L34） | batchInvariant group Phase2 切分用（reduce_sch.h L260-261） |
| `reduceTiling.useNddma` | int32 | 非连续搬运标志（L35） | `IsUseNddma<Pattern>`（reduce_tiling.h L422-423）计算；kernel 侧双路径分派见 §3.6 |
| `reduceTiling.meanVar` | float | mean 类归约系数（L36） | 本算子无 mean 语义，不消费 |
| `reduceTiling.shape/stride/dstStride` | 数组 | 输入/输出 shape 与 stride（L37-39） | 多轴地址推导（MAX_DIM=9 维） |
| `reduceTiling.sliceNum/sliceShape/sliceStride` | 数组 | 每轴切片个数/形状/步长（L40-42） | 非连续/分载场景的切片视图（SliceView 消费，reduce_util.h L158-172） |
| `p` | `float` | Power 指数 | P_OTHER 分支经 `SetVar<float, VAR_INDEX_1>` 下发 kernel；P0-P3/P_INF/P_NINF 不消费（分派已在 tiling 期完成） |

**边界处理承载**：空 Tensor（Empty pattern 填充）、非归约维为 0（outSize==0 不写）、0 维输入（storage shape {1}）均由 `reduceTiling` 框架字段 + tiling 期检查承接（§3.4/§3.5）。

### 3.4 Host 侧 Tiling 方案

**框架结构**（照 V2 `op_host/arch35/lp_norm_v2_tiling_arch35.{h,cpp}` L401-460 模式）：`Tiling` 类 + `ReduceOpCompileInfo`（vectorCoreNum/ubSize/cacheLineSize/ubBlockSize/vRegSize）+ `TilingPrepare`（平台参数解析）+ `IMPL_OP_OPTILING` 注册，输出 `LpNormReduceTilingData`。

**Host 侧流程**（shape/dtype 规则直接对应 spec.yaml）：

1. **读取输入 shape/dtype**：从 tilingContext 获取 x 的 storage shape 与 dtype；0 维输入经 `Ops::NN::OpTiling::EnsureNotScalar` 按 shape {1} 处理（spec “0 维输入 + axes 空 → 输出 0 维标量，tiling/kernel 层 0 维 storage shape 按 1 维处理”；V2 tiling L231/L314 先例）。
2. **读取属性**：
   - **p**：`attrs->GetInt(ATTR_INDEX_P)` 返回 `const int64_t*`（Int 属性底层 int64_t，默认 2）。INT_MIN(-2147483648) 与 INT_MAX(2147483647) 直接整数比较，无 int32 溢出风险（规范用法，不采用 lp_norm_update 先例的 `GetAttrPointer<int>` int32 punning）。
   - **axes**：ListInt；负轴按 axis + rank(x) 归一，`std::set` 去重（V2 L310-352 先例）。归约对轴序不敏感，去重后与 spec 的保序去重语义（等效 `tuple(dict.fromkeys(axes))`，[-1,1] 同轴异写归一后亦去重）结果等价。InferShape 层不排序不去重（重复 axes 不影响输出 shape）。
   - **keepdim**：由 InferShape 承接（`op_host/lp_norm_reduce_infershape.cpp`，照 V2：axes 空→全轴 / 负轴归一 / keepdim 保留或删除归约维）；tiling 侧以归一去重后的 axes 做归约切分。
   - **epsilon**：reduce 段不参与计算，tiling 不读取（属性保留仅为对齐 REG_OP 契约）。
3. **空输入 ±inf 检查（本算子新增，设计定案；报错域按 issues/issue_20260904_empty_inf_semantics_1.md 决议 Option 2 收窄）**：`(p == INT_MAX || p == INT_MIN) && (任一归约维长度 == 0 || (axes 为空 && 输入总元素数 == 0))` → `OP_LOGE` + `GRAPH_FAILED`。依据：框架 Empty pattern 行为是“按 `Process(arg0)` 填充输出”不报错（`reduce_tensor_empty.h` L45-65），而本算子契约要求空输入 × p=±inf 的报错域显式报错（spec `op.error_codes: attribute_value_out_of_range`，REQUIREMENTS §8.1.7），故必须在 tiling 期显式检查（更早失败）。报错域界定（三方一致）：canndev 契约原文仅枚举两种报错场景——"reduce the whole tensor“（axes 为空且 totalNum==0）与 ”reduce over an empty dimension"（任一归约维长度==0）；torch 2.7.1 实测 `linalg.vector_norm(empty(0,4), ord=inf, dim=-1)` 返回空 Tensor 不报错；报错域扩大即支持面窄于 canndev 公开契约，违反长尾算子开发红线。**语义说明**：非归约维空且归约维非空（如 shape=[0,4]×axes=[-1]，totalNum==0 但归约维长度 4≠0）× p=±inf **不报错**，正常输出空 Tensor——框架 Empty pattern 天然行为（outSize==0 不写，`reduce_tensor_empty.h` L89-91），与 torch 一致。
4. **p 整数分派 → TemplateNum**：`p==2147483647→P_INF`、`p==-2147483648→P_NINF`、`0/1/2/3→P0/P1/P2/P3`、其他整数（含负 p）→`P_OTHER`；同时 `tilingData_->p = static_cast<float>(p)`。
5. **组装 reduce 输入参数**：axes 为属性（非 const 输入）→ 用带 `ReduceTilingKey&` 的重载 `GetInputParam(tilingContext_, opInput, 0, key_.reduceTiling)`（`reduce_tiling.h` L223 重载；V2 L247 用法）。
6. **Power tmpBuffer 预留**：P3/P_OTHER 分支调 `GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)`（`power_tiling.h` L50-52；V2 tiling L185/L208 先例），框架据此从 UB 切分中预留 tmpBuffer。
7. **归约 tiling 计算**：按 dtype × 分支实例化（矩阵见 §3.2），`Tiling4ReduceOp<Dag::OpDag>(context, opInput, key.reduceTiling, compileInfo, &reduceTiling)`（V2 L93-95 用法）。框架内部完成：合轴（§3.2（a））→ AR/ARA pattern 判定（§3.2（b））→ 全载/分载二级决策（§3.2（c），`TryGetReduceBlock` UB 预算试探 + `ubFactorR` 量化）→ 多核切分与 group 判定（groupR>1 时 TilingKey 的 LoopARCount 个位即 R 循环层数 >0，SEL GROUP 形式 A1R2/A2R3/…，reduce_tiling_key_decl.h L91-95/L103-107；kernel 侧据此分派 ProcessGroup，见 §3.5）→ basicBlock/resultBlock 按 UB 反推。
8. **batchInvariant**：`GetDeterministicLevel() == 3` 时置 1（V2 L245 先例），编码进 TilingKey。
9. **TilingKey 生成与写回**：`GEN_REDUCE_TILING_KEY(tilingKey, key_.reduceTiling, key_.templateNum)`（`reduce_tiling.h` L504-507 → `GET_TPL_TILING_KEY`，UINT 参数按 DECL 值列表索引编码）→ `ASCENDC_TPL_SEL_PARAM(context, tilingKey)`（取 key + `context->SetTilingKey`）。**全文禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**，统一使用模板参数机制（`ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL`/`ASCENDC_TPL_UINT_DECL`，编译期 `if constexpr` 展开）。
10. **平台参数（禁止写死）**：`TilingPrepare` 经 `Ops::Base::GetUbBlockSize()/GetVRegSize()/GetCacheLineSize()` 获取对齐/寄存器参数（V2 tiling L435-451 用法）；UB 容量经 `GetCoreMemSize(CoreMemType::UB)` 动态获取（V2 tiling L427-433）；**核数经 `GetCoreNumAiv()` 动态获取**（V2 tiling L421 先例，不写死）。
11. **workspace**：框架固定 16 MB（`reduce_tiling.h` L35 `WORKSPACE_SIZE = 16 * 1024 * 1024`，atvoss 框架族统一值——broadcast 框架同款 16 MB，`broadcast_tiling_base.h` L47；算子 tiling 不显式设置，由框架统一申请），仅 group 归约模式（Phase1 各核 partial 落 workspace）使用。**容量数值化论证**（对照范式 S5 公式 `coreNum × CeilAlign(outAAlign × 2 × sizeof(int32_t), 256)`）：框架实际用量 = 参与核数 × 每核 partial，每核 partial 按 32 B 对齐布局（`CopyOutGroup` 写 workspace 的 `srcStride = CeilAlign(outLen, UB_BLOCK/MIN_DTYPE_BYTES)`，reduce_sch_aux_base.h L684-688；Phase2 按同布局读回，reduce_sch.h L305-325），即 `coreNum × CeilAlign(outSize × sizeof(T), 32 B)`。上界核对：最坏核数 72（950 全核）时 16 MB / 72 ≈ 233 KB/核 ≈ 58K 个 FP32 partial 值；而 group 触发域为“R 大 + A 小不足以按 A 并行”（outSize 小于核数量级，否则框架按 factorA 切分走 normal 模式），数值示例 72 核 × outSize=72 × CeilAlign(288 B, 32 B)=288 B ≈ 20.7 KB ≪ 16 MB（余量约 800 倍），且与范式公式同为“每核一份对齐 partial”量级——16 MB ≥ 范式公式上界在 group 触发域内成立。保留声明：group 精确触发阈值在 libnnopbase.so 预编译库中无法白盒，ST 以大 R 小 A 用例覆盖（详见 §3.5 边界说明）。

**不做**（红线）：`ChechReduceAxisIsOne→P1` 捷径（依赖“结果开 1/p 根”，V1 输出 Σ|x|^p ≠ |x|，照抄会算错，见 §3.1）。

### 3.5 Kernel 侧计算方案

**kernel 文件与签名**（`op_kernel/lp_norm_reduce_apt.cpp`，与 `op_host/lp_norm_reduce_def.cpp` 的 `ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")` 一一对应——构建系统按该名找 kernel 源文件、按 binary dtype 注入 DTYPE 宏编译）：

```cpp
template <REDUCE_TPL_PARAM, uint32_t TemplateNum>
__global__ __aicore__ void lp_norm_reduce(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
```

**tiling data 获取**：`REGISTER_TILING_DEFAULT(optiling::LpNormReduceTilingData)` + `GET_TILING_DATA_WITH_STRUCT(...)`（V2 L47-48 同款）。

**dtype 注入**：构建系统按 binary json 的 dtype 编译 kernel 并注入 `DTYPE_X/DTYPE_Y` 宏（x dtype ≡ y dtype，3 条 per-dtype binary：bfloat16/float16/float32）；tiling key 不编码 dtype，dtype 分派在 binary 匹配阶段完成（§3.2）。

**promote 规则**（照 V2 kernel `GetPromoteType`，`lp_norm_v2_apt.cpp` L25-42）：`half→half`、`bfloat16_t→float`、`float→float`。即 FP16 的 ±inf 分支不升精度（max/min 无累加误差），BF16 全分支升 FP32 计算（尾数 7bit 精度不足）。

**7 分支 DAG**（`op_kernel/arch35/lp_norm_reduce_dag.h`；DAG 常量与编号照抄 V2：TEMPLATE_P0=0 … TEMPLATE_P_OTHER=6；CAST_MODE_NONE=0 / CAST_MODE_RINT=1 / COMPARE_MODE_EQ=2 / SEL_MODE_TENSOR_SCALAR=1 / VAR_INDEX_1=1，与 CANN 枚举实测一致）：

| 分支 | 计算链（= V2 对应 DAG 删尾节点） | 相对 V2 删除的节点 |
| --- | --- | --- |
| P0 | CopyIn → Cast(fp32) → Compare(EQ 0) → Duplicate(0) → Select(0,1) → ReduceSumOp → Cast(out,RINT) → CopyOut | Maxs(Var0) |
| P1 | CopyIn → Cast(fp32) → Abs → ReduceSumOp → Cast(out,RINT) → CopyOut | Maxs(Var0) |
| P2 | CopyIn → Cast(fp32) → Mul(x,x) → ReduceSumOp → Cast(out,RINT) → CopyOut | Sqrt、Maxs(Var0) |
| P3 | CopyIn → Cast(fp32) → Abs → Mul → Mul → ReduceSumOp → Cast(out,RINT) → CopyOut | Power(Var recp)、Maxs(Var0) |
| P_INF | CopyIn → Cast(promote) → Abs → ReduceMaxOp → Cast(out) → CopyOut | Maxs(Var0) |
| P_NINF | CopyIn → Cast(promote) → Abs → ReduceMinOp → Cast(out) → CopyOut | Maxs(Var0) |
| P_OTHER | CopyIn → Cast(fp32) → Abs → Power(Var p) → ReduceSumOp → Cast(out,RINT) → CopyOut | Power(Var recp)、Maxs(Var0) |

> P_INF/P_NINF 的 `Cast(out)` 沿用 V2 原文 `Cast<OutT, PromoteT, 1>`（RINT）。同型 Cast（如 FP32 输入的 Cast<float,float>）为 NoOp，由 DAG 自动消除。

**kernel 主流程**（编译期 `if constexpr (TemplateNum == ...)` 选择 DAG 类型；模板参数由 `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL` 声明展开，TilingKey 分发不使用 `TILING_KEY_IS`）：

1. `GET_TILING_DATA_WITH_STRUCT` 获取 `LpNormReduceTilingData`。
2. 按 `TemplateNum` 编译期选定 `{Branch}Dag<DTYPE_X, PromoteT, DTYPE_Y>`，构造 `ReduceSch<isContiguous, batchInvariant, PatternID, LoopARCount, LoopInnerARCount, Dag::OpDag>`（构造入参 `&tilingData.reduceTiling`）。
3. `sch.Init(&pipe, ...)` 初始化框架 Buffer（内部 `InitBuffer(preBufSize_ + postBufSize_ + resBufSize_ + CACHE_BUF_SIZE)`，CACHE_BUF_SIZE=16 KB）。
4. **SetVar**：仅 P_OTHER 调 `sch.SetVar<float, VAR_INDEX_1>(tilingData.p)`（Power 指数，写入 `OpScalars_` 供 DAG `Placeholder::Var` 消费）；P0/P1/P2/P3/P_INF/P_NINF 无 SetVar（相对 V2 删除全部 `SetVar<float, 0>(epsilon)`——Maxs 节点不存在）。
5. **Empty 填充值**：`float val = (TemplateNum == TEMPLATE_P_NINF) ? INFINITY : 0.0f;`（sum 类分支空输入填 0 = sum 单位元、非零计数空集为 0；±inf 报错域空输入已被 tiling 拦截，非报错域空输入（非归约维空）outSize==0 框架不写输出，NINF 的 INFINITY 仅为死路径兜底，保持 V2 形态）。
6. `sch.Process(val)`：框架按 `IsEmpty()/IsTensorMove()/loopRCount` 分派 `ProcessEmpty/ProcessMove/ProcessNormal/ProcessGroup`（首参 arg0 为 Empty 路径填充值）。正常路径由框架按 `ReduceOpTilingData` 完成多核切分下的 CopyIn → 计算 → CopyOut 全流程。

**Group 归约两阶段展开**（patterns.md S5/S6 的框架等价，本算子不覆写）：

- **触发链（三段白盒）**：tiling 期 `DoReduceTiling` 判定 groupR>1（R 太大单核处理不完 + A 太小不足以并行，范式正交维度条款；判定体在 libnnopbase.so）→ TilingKey 的 LoopARCount 个位（R 循环层数）>0，kernel 侧 `SchLoopInfo.loopRCount = LoopARCount % 10`（reduce_sch_aux_util.h L280）→ `Process` 分派 `loopRCount == 0 ? ProcessNormal : ProcessGroup`（reduce_sch.h L297-301）。GROUP 类 SEL 宏附带 `ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0)` kernel 型（reduce_tiling_key_decl.h L92）。
- **Phase1（各核独立归约 → workspace）**：`ProcessGroup`（reduce_sch.h L243-285）构造 `SchTypeR op(this, input_, &workspace_, &workspace_, tiling_)`——输出重定向到 workspace——各核对自分到的 R 段独立执行归约（含分载 chunk 循环与 UpdateCache 合并，见 §3.6），partial 结果按 32 B 对齐布局落 workspace。
- **`SyncAll()` 核间同步**（reduce_sch.h L256）。
- **Phase2（显式 Merge：workspace → output）**：`GetGroupSchLoopInfo()` 固定为 RA 模式（`patternID=PATTERN_RA、loopAAxis={DIM1}、loopInnerRAxis={DIM0}`，reduce_sch_aux_util.h L375-389）；`SetGroupTiling`（reduce_sch.h L305-325）把 workspace 视角重切分为 `{groupR × outSize}` 的 RA 矩阵（`ubFactorA=ELEMENT_ONE_REPEAT=VRegSize/sizeof(DataType)`、`ubFactorR=groupR`、`stride[0]=CeilAlign(outSize, ELEMENT_ONE_REPEAT)`），groupOp 遍历合并各核 partial 写最终输出。**对应范式 S6 方式 B（SyncAll + 显式合并），非 Atomic**。
- **全轴归约场景映射**（spec axes 空 → 全轴归约、0 维输入）：合轴后所有维度并入 R、A0=1 → AR 模式（patterns.md 常见特例）；R 规模单核可完 → AR normal 单遍；R 极大单核不完 → groupR>1 两阶段，此时“按核均分 + 两阶段合并”由 `factorRCntPerCore/factorRTotalCnt` 按核切分 + Phase1/Phase2 结构承接，与范式 S6 一一对应。0 维输入 storage shape {1} 经合轴（EliminateOne）退化为单元素 R。
- **触发域边界说明**：group 精确触发阈值（shape/dtype 条件）在预编译库中无法白盒；ST 以大 R 小 A 用例（如 shape=[1, 2^24] FP16、axes=[1] 全轴）覆盖 group 路径正确性，workspace 容量论证见 §3.4 步骤 11。

**边界 case 处理**（与 spec 一致）：

| case | 行为 | 承接位置 |
| --- | --- | --- |
| 空输入 × p=±inf 报错域（任一归约维长度==0 或 axes 为空且 totalNum==0，INT_MAX/INT_MIN） | tiling 期 `OP_LOGE` + `GRAPH_FAILED`（报错，max/min 无单位元；报错域对齐 canndev 契约原文/torch，issue_20260904 决议） | §3.4 步骤 3 |
| 空 Tensor + sum 类分支（P0/P1/P2/P3/P_OTHER） | kernel Empty 路径按 val=0.0f 填充输出（sum 单位元；框架天然支持） | 本节步骤 5 |
| 非归约维长度为 0（归约维非空，如 [0,4]×[-1]，含 ±inf 分支） | 不报错，正常输出空 Tensor（框架 Empty pattern 天然行为，与 torch 一致）：outSize==0，框架直接返回不写（`reduce_tensor_empty.h` L89-91） | 框架内建 |
| 0 维输入 + axes 空 | storage shape 按 {1} 处理（EnsureNotScalar），全轴归约输出 0 维标量 | §3.4 步骤 1 |
| 负 p（契约外输入，按数学正确处理） | 统一 P_OTHER Power 路径；含 0 元素时 Σ\|x\|^p = inf，输出 inf 不报错（与数学定义一致，torch 同款仅 warning） | §3.2 分派 + P_OTHER DAG |
| 重复 axes / 负轴 | tiling 层归一 + std::set 去重（[-1,1] 同轴异写归一后亦去重）；InferShape 层不排序不去重 | §3.4 步骤 2 |
| axes 含 shape=1 维 | 可能有精度差（canndev 契约原文，契约内已知行为，如实保留） | 契约行为，无分支 |

### 3.6 API 映射

**Kernel 侧计算步骤 → Ascend C API 映射**（验证状态均来自 DESIGN_PREP API 验证记录，详见 §3.7）：

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| GM→UB 数据搬入 | `Vec::CopyIn<T>`（DAG 节点）→ 框架 `CopyInAux` 双路径 | 见下「数据搬入双路径」：MoveAlign 分支 = `DataCopyPad`（blockCount/blockLen/srcStride）；NDDMA 分支 = `DataCopy<T, N, MultiCopyConfig>`（多维 DMA） | DAV_3510 ✅ | FP16/BF16/FP32 | 框架按 `view.isBlockAligned` 自动分派（reduce_sch.h L516-536），承载任意 axes 非连续 stride | 手写 DataCopyPad（不采用，框架已封装双路径） |
| UB→GM 结果写回 | `Vec::CopyOut<T>`（DAG 节点）→ 框架 `CopyOutAux` | `DataCopyPad`（blockCount=axis[1].repeat、blockLen=axis[0].repeat×sizeof(T)、srcStride 32 B 对齐跳搬，reduce_sch.h L633-645） | DAV_3510 ✅ | FP16/BF16/FP32 | 混合精度跳搬经 `CeilAlign(outLen, UB_BLOCK/MIN_DTYPE_BYTES)` 承接（reduce_sch_aux_base.h L634-638） | — |
| 输入升精度 | `Vec::Cast<float, T, CAST_MODE_NONE>` | 转发 `AscendC::Cast(dst, src, RoundMode(roundMode), count)` | DAV_3510 ✅（bf16：`Tuple<float, bfloat16_t>` ∈ cast_none） | FP16/BF16 → FP32 | 同型 Cast 为 NoOp 由 DAG 自动消除 | — |
| 输出降精度 | `Vec::Cast<T, float, CAST_MODE_RINT>` | 同上 | DAV_3510 ✅（bf16：`Tuple<bfloat16_t, float>` ∈ cast_round_all） | FP32 → FP16/BF16 | RINT 舍入；空 Tensor 填充路径对 bf16 另有 CAST_RINT 特判 | — |
| 绝对值 | `Vec::Abs<T>` | `AscendC::Abs` 封装 | DAV_3510 ✅ | FP32（±inf 分支为 promote dtype） | — | — |
| 平方/立方链乘 | `Vec::Mul<T>` | 二元 `AscendC::Mul` | DAV_3510 ✅ | FP32 | P2/P3 用 Mul 链 | Power（不采用：Mul 链精度好、性能优） |
| P0 零比较 | `Vec::Compare<R, T, CMPMODE::EQ>` | tensor/scalar 构造，cmpMode 转发 `AscendC::CMPMODE`（EQ=2） | DAV_3510 ✅ | FP32 | — | — |
| P0 计数选择 | `Vec::Select<U, T, VSEL_TENSOR_SCALAR_MODE>` | tensor/scalar 模式（=1） | DAV_3510 ✅ | FP32 | — | — |
| P0 零向量填充 | `Vec::Duplicate<T>` | `AscendC::Duplicate` 封装 | DAV_3510 ✅ | FP32 | — | — |
| P_OTHER 幂运算 | `Vec::Power<T>` | `AscendC::Power<T, false, {PowerAlgo::DOUBLE_FLOAT_TECH}>`，tensor^scalar | DAV_3510 ✅ | FP32 | **高阶 API 需 tmpBuffer**（tiling 期 `GetPowerTmpBufferFactorSize` 预留，见 §3.4 步骤 6） | Mul 链（仅 p=2/3 适用） |
| 归约求和 | `ReduceSumOp`（atvoss） | `Compute<InnerPattern>`（AR→`AscendC::ReduceSum<Pattern::Reduce::AR>`、RA→`Pattern::Reduce::RA`/MicroAPI 折叠）+ UpdateCache/BisectionPreHandle/PadValue | DAV_3510 ✅ | FP32 | 语义展开见下「跨 chunk 合并」「二分累加」；PadValue 填充值=0（尾部对齐 padding，非空输入语义） | — |
| 归约最大 | `ReduceMaxOp`（atvoss） | 同上（Max 算子族） | DAV_3510 ✅ | promote dtype | 同上；填充值=极值单位元 | — |
| 归约最小 | `ReduceMinOp`（atvoss） | 同上（Min 算子族） | DAV_3510 ✅ | promote dtype | 同上 | — |
| epsilon 夹紧 | `Vec::Maxs<T>` | — | DAV_3510 ✅（**本算子不使用**） | — | 红线：epsilon 夹紧是 LpNormUpdate 职责，DAG 中无此节点 | 不适用 |

**数据搬入双路径（非连续多轴搬运的框架承接，multi-axis-transform.md「非连续多轴的数据搬运」条款）**：

DAG 层 `Vec::CopyIn` 节点经框架 `RunPreOp` 识别（reduce_sch_aux_base.h L350-351）→ 统一进入 `CopyInAux`（reduce_sch.h L516-536），按 `view.isBlockAligned` 自动二选一：

| 分支 | 触发条件 | 搬运机制 | 范式对应 |
| --- | --- | --- | --- |
| MoveAlign | `isBlockAligned == 1`（块对齐） | `CopyInWithMoveAlign` → `DataCopyPad`，`blockCount = axis[1].repeat`、`blockLen = axis[0].repeat × sizeof(T)`、`srcStride = (axis[1].srcStride − axis[0].repeat) × sizeof(T)`（`InitDataCopyPadParams`，reduce_sch.h L357-371）；Pattern::Dim ≤ 4 一次 DataCopyPad，>4 走 `MaxLoopDataCopyPad` 外层循环（L337-355） | DataCopyPad blockCount/blockLen/srcStride 跳跃路径 |
| NDDMA | `isBlockAligned == 0`（非块对齐，如 axes=[0,2] 使 R 轴散布内存） | `CopyInWithNddma`（DAV_3510）→ `DataCopy<T, CONST3/4/5, MultiCopyConfig>` 多维 DMA（L406-481）：≤4 维一次 MultiCopy（loopSrc/loopDstStride/loopSize 各维参数化），5 维内层 MultiCopy + 外层 3 重循环；stride 由 `SliceView.axis[i].srcStride/dstStride` 参数化（reduce_util.h L158-172） | NDDMA 多维 DMA 自动处理 stride 跳跃路径 |

tiling 侧 `useNddma` 字段由 `IsUseNddma<Pattern>(shape)`（reduce_tiling.h L422-423 声明）计算下发。本算子 ND layout + rank 0-8 任意 axes 的非连续场景全部由该双路径内建承接，算子侧无手工搬运代码。

**rLength / rLengthAlign 使用对照（范式「通用规则」四行对照表的框架承接）**：

| 参数位置 | 范式要求 | 框架承接（真实代码） |
| --- | --- | --- |
| DataCopyPad blockLen | 用 rLength（有效数据） | `copyInParams.blockLen = view.axis[0].repeat × sizeof(T)`（reduce_sch.h L361）——当前 chunk 有效元素数，尾块非对齐 |
| Reduce API count | 用 rLength（有效数据） | `shape.innerR = burstLen`（reduce_sch_aux_base.h L242，有效长度 = padding 起点之前）；Pattern 形式 API 的 srcShape rows 维同理 |
| UB 内 rowOffset | 用 rLengthAlign（对齐后） | `DoCaching` 的 `stride = CeilAlign(dimA, vLElems)`（reduce_operator.h L397）；`CopyFromReduce` 的 `dimAAlign = CeilAlign(shape.value[1], VL_ELEMS)`（reduce_sch_aux_base.h L432） |
| Buffer 大小分配 | 用 rLengthAlign（对齐后） | `CeilAlign(outLen, UB_BLOCK/MIN_DTYPE_BYTES)` 32 B 对齐（reduce_sch_aux_base.h L635/L685）；Pattern API srcShape 的 alignedCols 32 B 对齐由 `CeilAlign(burstLen, blkSize)` 拆分 + `PadValue` 尾部填充共同承接（L240-247） |

**跨 chunk 合并（UpdateCache 语义展开，分载模式核心结构）**：

分载（R > ubFactorR，§3.2（c））时每个 R chunk 归约完成后，结果与已累积部分合并，全部由框架内建：

- **调用链**：`LinearComputeR` 每 chunk 迭代尾（reduce_sch_aux_base.h L189/L211）→ `UpdateCache(rIndex, shape)`（L286-294，经 `SetEvent<HardEvent::MTE3_V>` 同步）→ `UpdateCacheAux`（reduce_sch.h L606-612）→ `DoCaching`（reduce_operator.h L391-431）。
- **DoCaching 语义**：resBuf 当前 chunk 归约结果（src）与 cache_（16 KB，reduce_sch.h L209 池尾段）中 `GetCacheID(index) × stride` 偏移处的已累积部分逐元素合并后写回 cache 对应层——Sum → `MicroAPI::Add`、Max → `MicroAPI::Max`、Min → `MicroAPI::Min`（L418-426，REDUCE_OP_SUM/MAX/MIN 分派）。**UpdateCache 即范式「跨 chunk 合并」（Max 取最大 / Sum 累加）的框架实现**。
- **合并初值**：`GetCacheID(idx) = popcount(idx ^ (idx+1)) − 1`（reduce_sch_aux_util.h L154-157）为二叉树层级索引；首 chunk（idx=0，cacheID=0）`innerLoopTimes=0` 不读 cache 直接写入层 0（L400/L416 循环边界）——**无未初始化读，首 chunk 结果即合并初值**。范式「Max=-∞ / Min=+∞ / Sum=0」的合并初值单位元仅出现在 `PadValue` 尾部对齐填充域（`GetPaddingValue`：ReduceSumOp→0 L1506-1511、ReduceMaxOp→-INFINITY L483-503、ReduceMinOp→+INFINITY L556-578，值定义 reduce_util.h L140-145），与跨 chunk 合并是两个不同机制，互不混淆。
- **尾 chunk 边界**：`IterateInnerA` 整块 loopSize + 尾块 tail 二段循环（L151-167）；AR 尾块经 `PadValue` 对齐填充（单位元不污染归约结果）；二分尾部 `bisectionTail_` 配对处理见下。全载（R ≤ ubFactorR）时无 chunk 循环，中间结果直接复用（§3.2（c））。
- **最终结果取出**：`GetCacheAux(reduceOut_, (cacheCount_−1) × dimAAlign)`（L433/L699）——从 cache 二叉树顶层取折叠结果。

**二分累加（精度策略，alg-dichotomy.md「二叉树折叠，相近量级先加」的框架内建）**：

- **启用状态：框架无条件内建**——`GetSchLoopInfo0~5` 全部硬编码 `.reduceDichotomy = CONST1`（reduce_sch_aux_util.h L277/L294/L311/L328/L345/L362），group Phase2 同款（L378）。范式“根据算子特征和数据规模选择”的策略决策已由框架固化为默认路径，算子侧无需也无法单独启停——本算子 5 个 sum 类分支（P0/P1/P2/P3/P_OTHER，rank 0-8 R 可极大）自动获得该策略，与 spec `numerical_stability.promote_to_fp32_accumulation`（FP32 累加域）叠加。
- **机制三段**（`LinearComputeR`，reduce_sch_aux_base.h L177-214）：
  1. `SetIterRRange`（L99-110）：`bisectionPos_ = FindNearestPower2(rCount)`、`cacheCount_ = CalLog2(bisectionPos_)+1`、`bisectionTail_ = rCount − bisectionPos_`——把非 2 幂 chunk 数拆为 2 幂主体 + 尾部。
  2. 尾部配对（L185-191）：`bisectionTail_` 个 chunk 成对搬入 ping/pong 双 buffer → `ReduceComputeMerge` → `BisectionPreHandle`（ReduceSumOp 实现 `AscendC::Add(dst, src0, src1, calCount)`，reduce_operator.h L1487-1491；Max/Min 对应 `AscendC::Max/Min`，L464-468/L537-541）——**相近量级（相邻 chunk）先加**。
  3. 主体二叉树（L194-212）：逐 chunk 归约 → `UpdateCache` 写入 cache 第 `GetCacheID` 层，层间两两合并（等价二叉树折叠），顶层即最终结果。
- **RA 特化的寄存器级折叠**：`ReduceRAOverVLVFImpl/ReduceRAImpl`（reduce_operator.h L1513 起，16 寄存器 L0-L3 层级两两 `Add`，L1542-1544/L1554）——RA pattern 下 UB 内批数据也按二叉树折叠，无 Level 1 repeat 路径。
- **repeatTimes ≤ 255 传导条款（范式 Tiling 设计原则第 4 条）**：该条款针对手写 Level 1 归约循环（repeatTimes 与 R 相关时 R_max=min(R_max,255)）。框架路径下归约调用为 Level 2 / Pattern 形式（`AscendC::ReduceSum<T, Pattern::Reduce::AR/RA, true>(dst, src, srcShape, false)`，reduce_operator.h L1462/L1476），R 维以 `srcShape={rows, alignedCols}` 参数化（alignedCols 32 B 对齐，ascendc-api-best-practices `api-reduce-pattern.md`），API 内部处理 repeat 切分；R 维在 UB 布局上另按 32 B 块拆分 `innerR/outerR` 两级（`CalculataRDetails`，reduce_sch_aux_base.h L236-249）。因此 **ubFactorR 的上限由 UB 预算反推决定，不受 repeatTimes≤255 钳制；本算子无手写归约循环，该条款不适用（框架内建，本算子不涉及）**。

**Host 侧 tiling 步骤 → API 映射**：

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| p 属性读取 | `gert::RuntimeAttrs::GetInt` | `GetInt(index) → const int64_t*` | ✅ | Int 属性 | Int 属性底层 int64_t，INT_MIN 无溢出 | `GetAttrPointer<int>`（int32 punning，不规范不采用） |
| 0 维输入处理 | `Ops::NN::OpTiling::EnsureNotScalar` | 0 维 storage shape 按 {1} | ✅ | — | spec 0 维标量边界承接 | — |
| reduce 输入参数组装 | `GetInputParam`（L223 重载） | `GetInputParam(context, opInput, ioIndex, key_)`（带 `ReduceTilingKey&`） | ✅ | — | axes 为属性（非 const 输入）时专用重载 | 其余 3 个重载（const 输入形态，不适用） |
| Power tmpBuffer 预留 | `GetPowerTmpBufferFactorSize` | `(baseIsTensor, expIsTensor, typeIsInt, typeSize, maxLiveNodeCount&, extraBuffer&)` | ✅ | — | P3/P_OTHER 调用，填 reservedNode/reservedSize | — |
| 归约 tiling 计算 | `Tiling4ReduceOp<OpDag>` | `Tiling4ReduceOp<Dag::OpDag>(context, opInput, key.reduceTiling, compileInfo, &reduceTiling)` | ✅ | — | 按 dtype×分支实例化（§3.2 矩阵） | — |
| TilingKey 生成 | `GEN_REDUCE_TILING_KEY` | `GEN_REDUCE_TILING_KEY(tilingKey, key_.reduceTiling, key_.templateNum)` | ✅ | — | → `GET_TPL_TILING_KEY`，UINT 按 DECL 值列表索引编码 | **禁用** `TILING_KEY_IS`（废弃宏） |
| TilingKey 写回 | `ASCENDC_TPL_SEL_PARAM` | `ASCENDC_TPL_SEL_PARAM(context, key)` | ✅ | — | 取 key + `context->SetTilingKey` | **禁用** `BEGIN_TILING_DATA_DEF`（废弃宏） |
| 平台参数获取 | `Ops::Base::GetUbBlockSize/GetVRegSize/GetCacheLineSize` | TilingParse 阶段调用 | ✅ | — | 核数经 `GetCoreNumAiv()`、UB 经 `GetCoreMemSize(UB)` 动态获取，禁止写死 | — |
| tiling data 注册/获取 | `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT` | kernel 侧 | ✅（后者按先例采信） | — | `GET_TILING_DATA_WITH_STRUCT` 定义为 CCE 编译环境内置 | — |
| 标量变量下发 | `ReduceSch::SetVar<U, index>` | `SetVar(value)`，写入 `OpScalars_` | ✅ | — | 仅 P_OTHER：`SetVar<float, VAR_INDEX_1>(tilingData.p)` | — |
| kernel 主流程分派 | `ReduceSch::Process` | `Process(args...)`，首参 arg0 为 Empty 填充值 | ✅ | — | Empty/Move/Normal/Group 四路分派 | — |
| 空 Tensor 填充 | `ReduceTensorEmpty`（框架内建） | Empty pattern 输出按 `Process(arg0)` 填充 | ✅ | — | bf16 输出 CAST_RINT 特判；outSize<=0 不写 | — |
| DAG 组装 | `Bind` / `DAGSch` / `MemOptCfg` / `Elems` / `MAKE_CONST` / `Placeholder` | 见 §3.7 验证记录（3） | ✅ | — | `MemOptCfg<MemLevel::LEVEL_2>`（V2 同款） | — |

### 3.7 API 验证记录

> 表（1）-（4）共 39 项来自 DESIGN_PREP「API 验证记录」（含真实路径+行号）；表（5）为范式审查修订补录（框架内建机制，声明级/源码级白盒，见该表头说明）。路径缩写：`ATVOSS = Ascend/cann-9.2.0/x86_64-linux/pkg_inc/op_common/atvoss`，`ASC = Ascend/cann-9.2.0/x86_64-linux/asc`，`REPO = ops-nn/norm`。验证方式为 CANN 包头文件白盒核实（本地路径 + 实测行号）。

**（1）atvoss 框架 API（kernel + host）**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `ReduceSch` 模板类 | `ATVOSS/reduce/reduce_sch.h` L40-42 | 本地白盒核实 | ✅已验证 | `template <bool isContiguous, bool batchInvariant, uint32_t PatternID, uint32_t LoopARCount, uint32_t LoopInnerARCount, class OpDag>` |
| `ReduceSch` 构造 | 同上 L178 | 本地白盒核实 | ✅已验证 | `explicit ReduceSch(const ReduceOpTilingData* tiling)` |
| `ReduceSch::Init` | 同上 L180-181 | 本地白盒核实 | ✅已验证 | `Init(TPipe*, Args...)`；内部 `InitBuffer(preBufSize_+postBufSize_+resBufSize_+CACHE_BUF_SIZE)`（L205），`CACHE_BUF_SIZE=16 KB`（L53） |
| `ReduceSch::Process` | 同上 L287-303 | 本地白盒核实 | ✅已验证 | 按 `IsEmpty()/IsTensorMove()/loopRCount` 分派 Empty/Move/Normal/Group（L293-301）；首参 arg0 为 Empty 填充值 |
| `ReduceSch::SetVar` | 同上 L568-574 | 本地白盒核实 | ✅已验证 | `SetVar<U, index>(value)` 写入 `OpScalars_`，DAG `Placeholder::Var` 消费 |
| `REDUCE_TPL_PARAM/VALUE` | `ATVOSS/reduce/reduce_tiling_key_decl.h` L63-65 | 本地白盒核实 | ✅已验证 | IsContiguous/BatchInvariant/PatternID/LoopARCount/LoopInnerARCount 5 参数 |
| `REDUCE_TPL_KEY_DECL_BATCH_INVARIANT` + SEL 族 | `ATVOSS/reduce/reduce_tiling_key_decl_batch_invariant.h` L21-111 | 本地白盒核实 | ✅已验证 | BatchInvariant {0,1} 双值；11 组 SEL（normal+group） |
| `ReduceOpTilingData` | `ATVOSS/reduce/reduce_tiling_data.h` L22-43 | 本地白盒核实 | ✅已验证 | factorA/RCntPerCore、factorA/RTotalCnt、ubFactorA/R、groupR、outSize、basicBlock、resultBlock、coreNum、realCoreNum、useNddma、meanVar、shape/stride/dstStride/sliceNum/sliceShape/sliceStride 各 MAX_DIM 维（全字段见 §3.3 表） |
| `ReduceOpCompileInfo` / `ReduceOpInputParam` / `ReduceTilingKey` | `ATVOSS/reduce/reduce_tiling.h` L55-61 / L76-85 / L87-93 | 本地白盒核实 | ✅已验证 | compileInfo={vectorCoreNum,ubSize,cacheLineSize,ubBlockSize,vRegSize}；opInput 含 reservedSize/reservedNode/axes/shape/dimStrides |
| `GetInputParam`（4 个重载） | 同上 L209/L223/L243/L265 | 本地白盒核实 | ✅已验证 | axes 为属性时用 L223 带 `ReduceTilingKey&` 重载（V2 L247 用法） |
| `Tiling4ReduceOp`（4 个重载） | 同上 L467-500 | 本地白盒核实 | ✅已验证 | V2 L93-95 用法：`Tiling4ReduceOp<Dag::OpDag>(context, opInput, key.reduceTiling, compileInfo, &reduceTiling)` |
| `ReduceTensorEmpty` | `ATVOSS/reduce/reduce_tensor_empty.h` L24-123 | 本地白盒核实 | ✅已验证 | Empty 输出按 `Process(arg0)` 填充；bf16 输出 `CAST_RINT` 特判（L55-56）；outSize<=0 不写（L89-91） |
| `GEN_REDUCE_TILING_KEY` | `ATVOSS/reduce/reduce_tiling.h` L504-507 | 本地白盒核实 | ✅已验证 | → `GET_TPL_TILING_KEY(isContiguous, batchInvariant, patternID, loopARCount, loopInnerARCount, __VA_ARGS__)` |

**（2）atvoss Vec 算子（`ATVOSS/util/vec.h`）**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `Vec::CopyIn<T>` / `Vec::CopyOut<T>` | vec.h L725-734 / L770-778 | 本地白盒核实 | ✅已验证 | DataCopyPad 封装，blockLen = count×sizeof(T) |
| `Vec::Cast<R, T, roundMode>` | vec.h L198-211 | 本地白盒核实 | ✅已验证 | 转发 `AscendC::Cast`；同型 Cast NoOp 由 DAG 自动消除（dag.h L44-48 + vec.h L800-808） |
| `Vec::Abs<T>` | vec.h L189-196 | 本地白盒核实 | ✅已验证 | `AscendC::Abs` |
| `Vec::Mul<T>` | vec.h L454-461 | 本地白盒核实 | ✅已验证 | 二元 `AscendC::Mul` |
| `Vec::Power<T>` | vec.h L632-657 | 本地白盒核实 | ✅已验证 | `AscendC::Power<T, false, {PowerAlgo::DOUBLE_FLOAT_TECH}>`；tensor^tensor / tensor^scalar / scalar^tensor；**高阶 API 需 tmpBuffer**（见 #33 预留机制） |
| `Vec::Compare<R, T, cmpMode>` | vec.h L562-577 | 本地白盒核实 | ✅已验证 | tensor/tensor 与 tensor/scalar 两构造；EQ=2（`kernel_utils_mode.h` L111-118） |
| `Vec::Select<U, T, selMode>` | vec.h L660-684 | 本地白盒核实 | ✅已验证 | tensor/scalar 模式 `VSEL_TENSOR_SCALAR_MODE=1`（kernel_utils_mode.h L120-124） |
| `Vec::Duplicate<T>` | vec.h L149-156 | 本地白盒核实 | ✅已验证 | `AscendC::Duplicate` |
| `Vec::Maxs<T>` | vec.h L401-415 | 本地白盒核实 | ✅已验证（不用） | **本算子不使用**（epsilon 夹紧是 LpNormUpdate 职责）；仅列作对照 |
| `ReduceSumOp/ReduceMaxOp/ReduceMinOp` | `ATVOSS/reduce/reduce_operator.h` L1452 / L435 / L508 | 本地白盒核实 | ✅已验证 | 各含 `Compute<Pattern>`（AR/RA 特化）、`UpdateCache`、`BisectionPreHandle`、`PadValue`；Sum 填充值=0、Max/Min 填充值=极值单位元（尾部对齐 padding，非空输入语义） |

**（3）DAG 组装（`ATVOSS/util/dag.h` / `elems.h` / `placeholder.h`）**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `Bind<Func, Ts...>` | dag.h L64-133 | 本地白盒核实 | ✅已验证 | 函数 - 入参绑定；自动过滤 NoOp Cast、推导 In/Out/Var/Const |
| `DAGSch<OutList, ComputeOrder, MemOptCfg>` | dag.h L160-453 | 本地白盒核实 | ✅已验证 | 派生 FunList/ReduceOpPos/BufLevel/MaxDtypeBytes/MinDtypeBytes（L253-254，仅依赖 dtype 字节大小） |
| `MemOptCfg<MemLvl, ReuseIn>` | dag.h L54-58 | 本地白盒核实 | ✅已验证 | V2 用 `MemOptCfg<MemLevel::LEVEL_2>` |
| `Elems<Ts...>` | elems.h L26-94 | 本地白盒核实 | ✅已验证 | 类型列表（Outputs = `Elems<OpCopyOut>`） |
| `MAKE_CONST(t, v)` / `Placeholder::In0/Out0/Var` | placeholder.h L31-34 / L74 / L178 / L267-269 | 本地白盒核实 | ✅已验证 | 常量/输入输出占位/标量变量占位 |

**（4）CANN asc 侧 API**：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL / ASCENDC_TPL_UINT_DECL / ASCENDC_TPL_UINT_SEL / ASCENDC_TPL_BOOL_*` | `ASC/include/tiling/template_argument.h` L259-275 | 本地白盒核实 | ✅已验证 | TPL 声明/选择宏；`ASCENDC_TPL_SEL` 仅 ASCENDC_DEBUG 下生成参数表（L275） |
| `GET_TPL_TILING_KEY` / `ASCENDC_TPL_SEL_PARAM` | 同上 L287/L324 / L327-331 | 本地白盒核实 | ✅已验证 | UINT 参数按 DECL 值列表索引编码（L297-310）；`ASCENDC_TPL_SEL_PARAM(context, key)` = 取 key + `context->SetTilingKey` |
| `RoundMode` 枚举 | `ASC/impl/basic_api/utils/kernel_utils_mode.h` L94-107 | 本地白盒核实 | ✅已验证 | `CAST_NONE=0, CAST_RINT=1, ...`（与 V2 dag 常量 CAST_MODE_NONE=0/CAST_MODE_RINT=1 一致） |
| `AscendC::Cast`（L2）对 bf16 的支持 | `ASC/impl/basic_api/dav_3510/kernel_operator_vec_vconv_impl.h` L1361-1473 | 本地白盒核实 | ✅已验证 | 升精度 `Tuple<float, bfloat16_t>` ∈ cast_none（L1378）；降精度 `Tuple<bfloat16_t, float>` ∈ cast_round_all（L1372，CAST_RINT 可用） |
| `GetPowerTmpBufferFactorSize` | `ASC/include/adv_api/math/power_tiling.h` L50-52 | 本地白盒核实 | ✅已验证 | `(baseIsTensor, expIsTensor, typeIsInt, typeSize, maxLiveNodeCount&, extraBuffer&)`；V2 先例：`(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)`（tiling L185/L208） |
| tiling 侧引入上一行的入口 | `ASC/include/tiling/tiling_api.h` L65 | 本地白盒核实 | ✅已验证 | `#include "math/power_tiling.h"`（V2 tiling L17 `#include "tiling/tiling_api.h"` 即得） |
| `REGISTER_TILING_DEFAULT` | `ASC/impl/basic_api/utils/kernel_utils_macros.h` L385 | 本地白盒核实 | ✅已验证 | `REGISTER_TILING_DEFAULT(tiling_struct)` → `ENABLE_FEATURE_FOR_TILING(default, tiling_struct)` |
| `GET_TILING_DATA_WITH_STRUCT` | 定义未随 toolkit 头文件发布（CCE 编译环境内置） | 通配符搜索无头文件定义 | ✅已验证（按先例采信） | 同包同编译环境先例：`ATVOSS/broadcast/broadcast_sch.h` L44 与 `REPO/lp_norm_v2/op_kernel/lp_norm_v2_apt.cpp` L48 均直接使用，kernel 编译环境可用性由家族先例保证 |
| `gert::RuntimeAttrs::GetInt / GetAttrPointer<T>` | `Ascend/cann-9.2.0/x86_64-linux/include/exe_graph/runtime/runtime_attrs.h` L28-39 | 本地白盒核实 | ✅已验证 | Int 属性底层 int64_t：`GetInt(index)` 返回 `const int64_t*`，INT_MIN 无 int32 溢出风险 |
| `Ops::Base::GetUbBlockSize/GetVRegSize/GetCacheLineSize` | `.../x86_64-linux/include/op_common/op_host/util/platform_util.h` L75/L84/L108 | 本地白盒核实 | ✅已验证 | TilingParse 阶段获取平台参数（V2 tiling L435-451 用法） |
| `Ops::NN::OpTiling::EnsureNotScalar` | `ops-nn/common/inc/op_host/tiling_util.h` L50-56 | 本地白盒核实 | ✅已验证 | 0 维输入 storage shape 按 {1} 处理（V2 tiling L231/L314 用法） |

**（5）atvoss reduce 框架内建机制（`ReduceOpTiling` 类 + kernel 调度，本轮范式审查补录）**：

> `ReduceOpTiling` 类（reduce_tiling.h L269）为 `OPBASE_API` 导出，**实现体编译于 `Ascend/cann-9.2.0/x86_64-linux/lib64/libnnopbase.so`（CANN 包内无源码）**——以下条目验证方式为“头文件声明白盒 + 调用链核实（`Tiling4ReduceOp` L467-500 → `DoTiling` L295-310）+ V2 同款调用先例（lp_norm_v2_tiling_arch35.cpp L93-97）”，实现体内部逻辑不可白盒处已逐条注明。kernel 侧调度文件（reduce_sch*.h / reduce_operator.h）为头文件模板，**源码级白盒**。

| API / 机制 | 声明或实现位置 | 验证方式 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `ReduceOpTiling::DoReduceTiling` | reduce_tiling.h L363（声明）；实现在 libnnopbase.so | 声明白盒 + 调用链 + V2 先例 | ✅已验证（声明级） | 合轴 + AR/ARA pattern + 全载/分载 + group 判定的总入口（`DoTiling` L307 调用） |
| `EliminateOne` / `MergeAxis` / `TransformShape` | reduce_tiling.h L357 / L361 / L365（声明） | 同上 | ✅已验证（声明级） | 合轴三步：消除 size=1 冗余维 / 合并相邻同类型轴 / 多轴三步变换（§3.2（a）） |
| `PadDimOne<Pattern>` / `PadDimForNonContiguous` | reduce_tiling.h L367-368 / L359（声明） | 同上 | ✅已验证（声明级） | ≥5 维填 1 统一到 8/9 维（§3.2（d））/ 非连续 pad |
| `ComputeAWithRFullLoad` / `ComputeAWithRCannotFullLoad` | reduce_tiling.h L404-405 / L407-408（声明） | 同上 | ✅已验证（声明级） | 全载 / 分载 tiling 计算路径（§3.2（c），HIGH 项承接） |
| `CalcBasicBlock` / `TryGetReduceBlock` | reduce_tiling.h L373-374 / L376-378（声明） | 同上 | ✅已验证（声明级） | UB 预算反推 basicBlock（BASIC_BLOCK=64 KB 上限 L36）＝范式“全载 vs 分载判定”条款 |
| `IsUseNddma<Pattern>` | reduce_tiling.h L422-423（声明） | 同上 | ✅已验证（声明级） | useNddma 字段来源（§3.6 双路径） |
| pattern 常量族 | reduce_tiling_key_decl.h L45-52 | 本地白盒核实（宏定义源码） | ✅已验证 | AR_PATTERN=11、ARA_PATTERN=20、ARAR_PATTERN=31、ARARA_PATTERN=40、ARARAR_PATTERN=51、ARARARA_PATTERN=60、ARARARAR_PATTERN=71、ARARARARA_PATTERN=80；A?R? 常量 L20-44 |
| AR/ARA 的 NORMAL/GROUP SEL | reduce_tiling_key_decl.h L85-107（ARARARAR/ARARARARA：L121-151） | 本地白盒核实 | ✅已验证 | GROUP 形式 LoopARCount 个位 >0（A1R2/A2R3…）+ `ASCENDC_TPL_MIX_AIV_1_0` kernel 型——group 触发的 TilingKey 侧特征 |
| `ReduceSchLoopInfo` + `GetSchLoopInfo0-5` / `GetGroupSchLoopInfo` | reduce_util.h L236-249 + reduce_sch_aux_util.h L274-407 | 本地白盒核实（源码级） | ✅已验证 | LoopARCount 十/个位编码 A/R 循环层数；`reduceDichotomy=CONST1` 全部硬编码；group Phase2 = RA 模式 |
| `LinearComputeR`（分载 chunk 循环 + 二分调度） | reduce_sch_aux_base.h L177-214 | 本地白盒核实（源码级） | ✅已验证 | PreReduce → ReduceCompute(→Merge) → UpdateCache 逐 chunk；bisectionTail 配对 + 二叉树主体 |
| `DoCaching`（跨 chunk 合并核心） | reduce_operator.h L391-431 | 本地白盒核实（源码级） | ✅已验证 | SUM→Add / MAX→Max / MIN→Min（L418-426）；GetCacheID 二叉树层级（reduce_sch_aux_util.h L154-157）；首 chunk 直写无未初始化读 |
| `BisectionPreHandle`（成对折叠） | reduce_operator.h L1487-1491（Sum）/ L464-468（Max）/ L537-541（Min） | 本地白盒核实（源码级） | ✅已验证 | Sum：`AscendC::Add(dst, src0, src1, calCount)`；调用点 reduce_sch_aux_base.h L279 |
| `ProcessGroup` 两阶段 + `SetGroupTiling` | reduce_sch.h L243-285 / L305-325 | 本地白盒核实（源码级） | ✅已验证 | Phase1→workspace、SyncAll、Phase2（RA 模式合并）＝范式 S5/S6 方式 B（§3.5） |
| `CopyInAux` 双路径分派 | reduce_sch.h L516-536（MoveAlign L373-389 / NDDMA L406-481） | 本地白盒核实（源码级） | ✅已验证 | `view.isBlockAligned` 分派 DataCopyPad / `DataCopy<T,N,MultiCopyConfig>`（§3.6） |
| Buffer 模型常量 | reduce_tiling.h L35-38 | 本地白盒核实（宏定义源码） | ✅已验证 | WORKSPACE_SIZE=16 MB（atvoss 族统一，broadcast_tiling_base.h L47 同值）/ BASIC_BLOCK=64 KB / POST_BUF_SIZE=8 KB / CACHE_BUF_SIZE=16 KB |
| `ReduceOpTilingData` 全字段 | reduce_tiling_data.h L22-43 | 本地白盒核实（源码级） | ✅已验证 | 含 factorA/RTotalCnt、realCoreNum、meanVar、slice* 字段（§3.3 表） |

### 3.8 数据流设计

**通用数据流**（7 分支共享骨架，差异仅中间计算段；内存层次 GM ↔ UB，由框架统一编排）：

```mermaid
flowchart LR
    GMx["GM x"] -->|"Vec::CopyIn（DataCopyPad）"| UB1[“UB 输入缓冲\n（ping-pong）”]
    UB1 -->|“Vec::Cast → FP32/promote 域”| UB2[“UB 中间缓冲”]
    UB2 -->|"Abs / Mul / Compare+Select / Power"| UB3[“UB：|x|^p 中间结果”]
    UB3 -->|"ReduceSumOp / ReduceMaxOp / ReduceMinOp"| UB4[“UB 归约结果（resultBlock）”]
    UB4 -->|“Vec::Cast（RINT，回原 dtype）”| UB5[“UB 输出缓冲”]
    UB5 -->|"Vec::CopyOut"| GMy["GM y"]
```

**各模板数据流**（搬入 → 计算 → 临时缓冲 → 搬出）：

| 模板 | 数据搬入 | 计算（UB 内） | 临时缓冲 | 数据搬出 |
| --- | --- | --- | --- | --- |
| P0 | CopyIn(x) | Cast(fp32) → Compare(EQ 0) → Duplicate(0) → Select(0,1) | Compare mask 中间量（框架按 DAG 拓扑分配） | Cast(out,RINT) → CopyOut(y) |
| P1 | CopyIn(x) | Cast(fp32) → Abs | — | 同上 |
| P2 | CopyIn(x) | Cast(fp32) → Mul(x,x) | — | 同上 |
| P3 | CopyIn(x) | Cast(fp32) → Abs → Mul → Mul | — | 同上 |
| P_INF | CopyIn(x) | Cast(promote) → Abs | — | Cast(out,RINT) → CopyOut(y) |
| P_NINF | CopyIn(x) | Cast(promote) → Abs | — | 同上 |
| P_OTHER | CopyIn(x) | Cast(fp32) → Abs → Power(Var p) | **Power tmpBuffer**（tiling 期 `GetPowerTmpBufferFactorSize` 预留，框架从 UB 切分） | Cast(out,RINT) → CopyOut(y) |

**Empty pattern 数据流**（空 Tensor）：无 GM 数据搬入；框架 `ReduceTensorEmpty` 按输出布局以 `Process(arg0)` 的填充值（sum 类分支 0.0f；±inf 报错域空输入已被 tiling 期拦截，不进入 kernel）直接填充 GM 输出；outSize==0 时直接返回不写——非归约维空且归约维非空（如 [0,4]×[-1]，含 ±inf 分支）即走此路径，正常输出空 Tensor（框架 Empty pattern 天然行为，与 torch 一致）。**TensorMove pattern**（IsTensorMove，如 shape=1 退化场景）：框架直通搬移路径。

**流水说明**：框架内建 ping-pong 双缓冲（`reduce_sch.h` L121-126 `PRE_MTE2_NUM_TOTAL`×2 乒乓结构；`dag.h` L398 `BUF_PING_PONG`）与事件同步，CopyIn / 计算 / CopyOut 交叠执行，算子侧无需手工编排。

**分载 chunk 循环数据流**（R > ubFactorR 时，框架内建，§3.2（c））：`LinearComputeR`（reduce_sch_aux_base.h L177-214）逐 chunk 执行「GM → UB（CopyIn+PreOp，ping/pong 交替）→ UB 内归约（Compute<InnerPattern>，结果落 resBuf）→ **cache_ 跨 chunk 合并（UpdateCache→DoCaching）**」；全部 chunk 完成后从 cache 二叉树顶层取最终结果（`GetCacheAux`，L433/L699）进入 post 段（Cast → CopyOut）。全载（R ≤ ubFactorR）时无 chunk 循环，整行驻留 UB 中间结果直接复用。group 模式（§3.5）下该循环在各核 R 段上独立执行，Phase1 结果落 workspace，Phase2 以 RA 模式对 workspace 做最终合并。

### 3.9 内存管理

**UB（kernel 侧，框架 Buffer 模型，`reduce_sch.h` L195-209）**：

```
UB 总占用 = preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE(16 KB)
preBufSize  = basicBlock × PRE_MTE2_NUM_TOTAL（含乒乓×2）
           + basicBlock × Ratio × (PRE_MTE3_NUM_TOTAL + PRE_TEMP_CALC_NUM)（含乒乓×2）
postBufSize = resultBlock × (POST_MTE2_NUM + POST_TEMP_CALC_NUM + POST_MTE3_NUM)
resBufSize  = resultBlock
```

- `basicBlock` / `resultBlock` 由 tiling 按 UB 容量反推（`BASIC_BLOCK=64 KB` 上限，`reduce_tiling.h` L36；resultBlock 语义上界基准 `POST_BUF_SIZE=8 KB`，L37——均由 libnnopbase.so 内部消费）；节点计数（PRE/POST_MTE2/MTE3/TEMP_CALC）由 DAG 拓扑编译期推导（`dag.h` L299-357：LEVEL_2 下 Mte2Num=InputSizeWoScalar、Mte3Num=GetLvl12Mte3Count、TempBufNum=GetTempCalcNodeSize），数值化核算见 §3.10。
- **dtype 对 element size 的影响**：FP16/BF16 = 2 B、FP32 = 4 B。`DAGSch` 派生的 `MaxDtypeBytes/MinDtypeBytes` 仅依赖 dtype 字节大小（dag.h L253-254）——这是 BF16 tiling 侧复用 `Dag<half, float, *>` 结构等价实例化的机制基础（§3.2）；升 FP32 计算时中间缓冲按 4 B 计。
- **P3/P_OTHER 额外预留**：`Vec::Power` 为高阶 API，tiling 期按 V2 先例调 `GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)`，框架据此从 UB 切分中预留 tmpBuffer；P0-P2/P_INF/P_NINF 无额外预留（与 V2 一致）。
- **cache_（二分归约缓存）**：`CACHE_BUF_SIZE=16 KB`（reduce_sch.h L53 / reduce_tiling.h L38，注释 "cache for binary reduce"），位于 UB 池尾段（L209）——承载跨 chunk 合并的中间累积与二叉树折叠层级（§3.6「跨 chunk 合并」）。
- **归约 tmpBufSize 公式对照**（范式 `ComputeReduceBufSize`：perRepeat=256 B/typeSize、perBlock=32 B/typeSize、最小 4 KB）：框架归约调用为 Pattern 形式**无显式 sharedTmpBuffer**（形式 2“框架自动申请临时空间”，reduce_operator.h L1462/L1476 等 4 参调用；ascendc-api-best-practices `api-reduce-pattern.md`「形式 2」），归约输出由 `resBuf_`（resBufSize=resultBlock）承载、二分中间量由 cache_（16 KB）承载。**同源硬件常数**：`ELEMENT_ONE_REPEAT = GetVRegSize()/sizeof(DataType)`（reduce_sch.h L51，即范式 perRepeat=256 B/typeSize）、`UB_BLOCK = GetUbBlockSize()`（L52，32 B，即 perBlock）——框架 Buffer 尺寸基准与范式 tmpBufSize 公式采用同一组硬件常数；数值上 CACHE_BUF_SIZE=16 KB ≥ 范式最小 4 KB。差异说明：范式公式按 Level 2 API 单次调用计 tmp；框架按整个 DAG Buffer 模型统一规划（resBuf + cache 语义超集），RA 寄存器折叠路径（§3.6）无需 tmpBuffer。

**workspace**：框架固定 16 MB（`reduce_tiling.h` L35 `WORKSPACE_SIZE = 16 * 1024 * 1024`，atvoss 框架族统一值），仅 group 归约模式（R 跨核两阶段合并）使用：Phase1 各核 partial 按 32 B 对齐布局落 workspace（每核 `CeilAlign(outSize × sizeof(T), 32 B)`），Phase2 以 RA 模式读回合并（§3.5）。**容量数值化论证**（16 MB ≥ 范式 S5 公式上界，触发域内核对上界 72 核 × 233 KB/核 ≈ 58K FP32 partial 值，group 触发域 outSize 远小于该值，余量约 800 倍）详见 §3.4 步骤 11；本算子无新增 workspace 需求（REQUIREMENTS §8.2）。

**L1**：数据流仅 GM ↔ UB（§3.8），归约计算在 Vector 核完成，无独立 L1 规划。

**scalar / register 元数据**：`tilingData.p` 经 `ReduceSch::SetVar<float, VAR_INDEX_1>` 写入 `OpScalars_`（DAG `Placeholder::Var` 消费）；promote dtype 决定寄存器计算域（FP32 或 promote）；`AscendC::Cast` 在 3510 标记 `__ASC_USE_RESERVED_UBUF__`（`kernel_operator_vec_vconv_intf.h` L60/67/81），使用编译器保留 UB 机制，家族 binary 默认配置可用，无需算子侧处理。

**double buffer 决策**：框架内建 ping-pong 双缓冲（PRE_MTE2_NUM_TOTAL×2）与事件同步（§3.8），算子侧不手工编排、不额外叠加双缓冲。

### 3.10 UB 容量验证

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |
| Ascend950PR / Ascend950DT（DAV_3510） | 253952 B（248 KB；`platform_config/Ascend950PR_950z.ini` / `Ascend950DT_950x.ini` 实测 ub_size，950PR/950DT 一致；tiling 期 `GetCoreMemSize(CoreMemType::UB)` 动态获取，禁止写死） | UB 总占用 = [2 + Ratio × N_temp] × basicBlock + 3 × resultBlock + 16384(cache)（分项公式见 §3.9；ubblock 32 B 对齐、vector_reg_width 256 B 由框架 `GetUbBlockSize()/GetVRegSize()` 获取） | ✅ 满足（数值化不等式核算 + 构造性不变式 + 家族先例三重保证，逐项论证见下） |

**逐项核算（数值化）**：

1. **UB 不等式**（公式见 §3.9，reduce_sch.h L195-198；`PRE_MTE2_NUM_TOTAL = pre MTE2 × 2` 乒乓，本算子全分支 `ReduceOpPos ≥ 3` 不适用 L61-62 的 ×4 特例）：

   ```
   UB 总占用 = [2 + Ratio × N_temp] × basicBlock + 3 × resultBlock + 16384(cache) ≤ 253952 B
   ```

   其中 `N_temp` = pre 阶段 Vec 计算节点数（`GetTempCalcNodeImpl`，dag.h L337-350 LEVEL_2 分支 `GetTempCalcNodeSize`，按 DAG 链推导）；`postBufSize = resultBlock × (0+1+1)`（post MTE2=0、post temp=1（Cast out）、post MTE3=1（CopyOut），全分支一致）；`Ratio = MaxDtypeBytes/sizeof(InDType)`（reduce_sch.h L93-100，LEVEL_2）。

2. **节点计数与系数表**（设计期按 DAG 链 + dag.h L299-357 计数规则推导；pre MTE2=1（CopyIn）、pre MTE3=0 全分支一致）：

   | 分支 | N_temp（pre Vec 节点） | preBuf 系数 FP16 | preBuf 系数 BF16 | preBuf 系数 FP32 |
   | --- | --- | --- | --- | --- |
   | P0 | 4（Cast/Compare/Duplicate/Select） | **10**（Ratio=2） | **10** | 6（Ratio=1） |
   | P1 | 2（Cast/Abs） | 6 | 6 | 4 |
   | P2 | 2（Cast/Mul） | 6 | 6 | 4 |
   | P3 | 4（Cast/Abs/Mul/Mul） | **10** | **10** | 6 |
   | P_INF / P_NINF | 2（Cast/Abs） | 4（Ratio=1，Dag\<half,half,half\>） | 6 | 4 |
   | P_OTHER | 3（Cast/Abs/Power） | 8 | 8 | 5 |

3. **最坏分支数值化核算**（P0/P3 @ FP16/BF16，系数 10）：

   ```
   10 × basicBlock + 3 × resultBlock + 16384 ≤ 253952
   → basicBlock ≤ (253952 − 16384 − 3 × resultBlock) / 10
   ```

   以 resultBlock 语义上界 8 KB（POST_BUF_SIZE，reduce_tiling.h L37）代入：**basicBlock ≤ 21299 B ≈ 20.8 KB**——即最坏分支下 tiling 反推出的 basicBlock 必然低于 BASIC_BLOCK=64 KB 上限，由 `CalcBasicBlock/TryGetReduceBlock`（reduce_tiling.h L373-378，libnnopbase.so）自动缩小。**“全部 Buffer ≤ UB_SIZE”是 tiling 输出的构造性不变式**（等价范式 tiling-fields.md「全载 vs 分载判定」条款，即 §3.2（c）的 UB 预算试探机制），R 超预算时经 ubFactorR 分 chunk 消化而非超限。数值示例（常规分支 P1 @ FP32，系数 4）：4×32 KB + 3×8 KB + 16 KB = 168 KB ≤ 248 KB ✓——常规分支 basicBlock 可保持较大值以提升搬运效率。

4. **先例对照**：本算子各分支 pre 阶段 DAG 与 V2 同分支完全一致（删尾节点均在 post：Sqrt/Power-recp/Maxs）；post 阶段本算子 temp=1（Cast）< V2 temp=2（Cast+Maxs）→ postBufSize 系数 2 < V2 的 3。故**同分支同 dtype 下 UB 用量 ≤ V2**，V2 的 bfloat16/float16/float32 binary 已在 950 平台验证可编译运行（`lp_norm_v2_binary.json` 三条 dtype 条目）——最坏分支（P0/P3，与 V2 同构）的 UB 可行性由家族先例直接背书。

5. **运行期校准**：`ReduceSch::Init` 打印实际节点计数与尺寸（`RUN_LOG("Pre MTE2: %d, Calc:%d, MTE3:%d, ... preBufSize:%d, postBufSize:%d, resBufSize:%d")`，reduce_sch.h L200-203）——实现期以该日志校准上表设计期推导值（计数规则一致，预期偏差为 0）。

6. **P3/P_OTHER Power tmpBuffer**：tiling 期 `GetPowerTmpBufferFactorSize` 填充 `reservedNode/reservedSize`，框架从 UB 切分中预留，计入总预算（`TryGetReduceBlock` 的 `preRestBufferNum` 入参即含此项，reduce_tiling.h L377），不额外超限；P0-P2/P_INF/P_NINF 无额外预留（与 V2 一致）；`Cast` 的 3510 保留 UB 由编译器机制管理（`__ASC_USE_RESERVED_UBUF__`，§3.9）。

7. **核数与多核切分（禁止写死）**：tiling 期经 `GetCoreNumAiv()` 动态获取核数（按 SKU 动态：950z=8 / 9599=72 / 950x=16），写入 `ReduceOpTilingData.coreNum`（`realCoreNum` 供 batchInvariant group Phase2 切分，reduce_sch.h L260-261）；kernel 侧多核切分由框架按 `ReduceOpTilingData` 执行，算子侧不出现硬编码核数。

## 4. 性能优化

### 4.1 并行策略

本算子复用 atvoss `ReduceSch` 归约模板框架（lp_norm_v2 同款，见 §3.1），多核切分与负载均衡由框架内建，算子侧只提供 axes/shape/dtype 输入参数，**不手工编写切分逻辑**。

| 并行维度 | 策略 | 依据 |
|---|---|---|
| 核间切分 | tiling 侧 `Tiling4ReduceOp<Dag>` 按 axes/shape 生成 `ReduceOpTilingData`（factorA/RCntPerCore、ubFactorA/R、basicBlock、resultBlock 等），kernel 侧框架按 tiling data 执行多核切分 | DESIGN_PREP §3.1-#8/#11 |
| 核数获取 | tiling 期 `TilingPrepare` 经 `PlatformAscendC::GetCoreNumAiv()` **动态获取**（950z=8 / 9599=72 / 950x=16，按 SKU 变化），**禁止写死核数** | DESIGN_PREP §2.4 / §4.1 |
| Pattern 判定 | Reduction 方法论（A/R 标记合轴 → 消除冗余维 → 合并相邻同类型轴 → AR/ARA/多轴 ARAR 判定 → 全载/分载）由框架 `DoReduceTiling` 内建实现，PatternID（Empty/A/AR/ARA/ARAR/ARARARAR/ARARARARA）编码进 TilingKey | DESIGN_PREP §2.1 |
| 负载均衡 | AR 模式（尾轴归约）按行 A1 均分到核；ARA 模式（非尾轴归约）按 `[R, tileA0Len]` tile 切分，tile 大小三约束取最小（UB 容量 / A0 维度 / 多核均衡）；多轴场景逐层 R 轴独立判定后展开为嵌套循环 | reduction/patterns.md 场景判定流程（框架内建） |
| tile 粒度 | basicBlock/resultBlock 由 tiling 按 UB 容量反推（`BASIC_BLOCK=64 KB` 上限）；ubFactorA/ubFactorR 决定 UB 内 A/R 轴切片大小 | DESIGN_PREP §4.2 |
| 确定性档位 | `batchInvariant = (GetDeterministicLevel() == 3)`（V2 先例）：确定性 level==3 时 BatchInvariant 置 1，切分策略切换为 batch 不变式，满足 spec `determinism.bitwise_reproducible` | DESIGN_PREP §7.3 |
| 分支与切分正交 | 7 档 TemplateNum（p 分支）与 Pattern 维度正交编码，p 分支不影响切分；dtype 不进 TilingKey，由 per-dtype binary（3 条 x≡y）在 binary 匹配阶段分派 | DESIGN_PREP §2.2 / §3.5(c) |

### 4.2 流水线设计

| 流水线要素 | 设计 | 依据 |
|---|---|---|
| double buffer | **框架内建 ping-pong 双缓冲**（`reduce_sch.h` PRE_MTE2_NUM_TOTAL ×2 乒乓结构，`dag.h` `BUF_PING_PONG`），算子侧无需手工编排 InitBuffer/队列配对 | DESIGN_PREP §2.4 |
| CopyIn/Compute/CopyOut 流水 | 框架统一编排：GM → UB（`Vec::CopyIn`，DataCopyPad 封装；非连续多轴由框架按 `useNddma` 决定 NDDMA 多维搬运）→ 计算（Cast → Abs/Mul/Compare+Select/Power → Reduce{Sum/Max/Min}）→ Cast(out) → GM（`Vec::CopyOut`） | DESIGN_PREP §2.4 / §3.2 |
| 同步策略 | 框架内建事件同步；group 归约模式两阶段合并间使用核间同步（各核 partial → workspace → 合并） | DESIGN_PREP §2.4；reduction/patterns.md S5 |
| 全载/分载 | 由 tiling 按行数据量与 UB 容量判定：全载（整行/整块驻留 UB，中间结果直接复用，CopyIn 一次）与分载（分 chunk 搬入、跨 chunk 合并：Sum 累加 / Max·Min 取极值）均由框架 ReduceOp 内建 | reduction/patterns.md S1/S2；DESIGN_PREP §3.2-#23 |
| 尾块处理 | `ReduceSumOp/ReduceMaxOp/ReduceMinOp` 内建尾部对齐 padding（Sum 填充值=0、Max/Min 填充值=极值单位元，非空输入语义不受影响） | DESIGN_PREP §3.2-#23 |
| 空 Tensor 短路 | Empty pattern 走 `ReduceTensorEmpty` 填充路径，无数据搬运与计算开销；`outSize<=0`（非归约维为 0）直接返回不写 | DESIGN_PREP §3.1-#12 |
| workspace | 框架固定 16 MB（`reduce_tiling.h` WORKSPACE_SIZE），仅 group 归约模式（R 太大单核处理不完、A 太小不足以多核并行，groupR>1 触发 `ProcessGroup`）使用，无新增资源需求 | DESIGN_PREP §2.4 / §4.3 |

### 4.3 性能目标与基线

- REQUIREMENTS §7 **未设定硬性性能指标**（性能达标验收为可选项）。需求未给出明确性能基线，后续以功能正确和基础带宽利用率为验收起点。
- **定性基线**（REQUIREMENTS §7）：参照同仓 `norm/lp_norm_v2`（atvoss ReduceSch 框架，arch35）的实现水平；本算子 DAG 为 V2 各分支去掉开根与 epsilon 夹紧尾节点的**前缀子集**，节点数 ≤ V2 同分支，同 shape/dtype 下 reduce 部分性能**不应劣于 V2**。
- 具体量化目标（如 AI Core 利用率、带宽利用率）由 3.2 验收阶段确定，并与 V2 同 shape/dtype 取数对标。

## 5. 风险评估

### 5.1 API 风险

DESIGN_PREP §3 API 验证记录 39 项**全部为“✅已验证”**（含真实路径+行号），无“待验证”项；下表为残留的执行期风险（与 DESIGN_PREP §6 风险表对应）：

| # | 风险项 | 等级 | 现状与处置 | 依据 |
|---|---|---|---|---|
| 1 | `Vec::Cast` 对 bf16 升/降精度语义（V2 tiling 对 BF16 复用 `Dag<half,float,half>` 实例化） | 中→**低** | 设计准备期已白盒闭环：升精度 `Tuple<float, bfloat16_t>` ∈ cast_none、降精度 `Tuple<bfloat16_t, float>` ∈ cast_round_all（CAST_RINT）均支持；tiling 侧实例化仅依赖 dtype 字节大小（sizeof(half)==sizeof(bfloat16_t)==2），结构等价。残留：ST 用 bf16×{P0, P_OTHER, P_INF} 实测回归 | DESIGN_PREP §3.5(a) / §6-#1 |
| 2 | INT_MIN 读 Int 属性的符号与宽度（int32 溢出风险） | 低，**已闭环** | 规范用法 `attrs->GetInt()` 返回 `const int64_t*`（Int 属性底层 int64_t），与 `2147483647LL / -2147483648LL` 直接比较，全域安全；不用 lp_norm_update 的 `GetAttrPointer<int>` int32 punning | DESIGN_PREP §3.5(d) / §6-#2 |
| 3 | `GET_TILING_DATA_WITH_STRUCT` 宏定义未随 toolkit 头文件发布（CCE 编译环境内置） | 低 | 按同包同编译环境家族先例采信（atvoss broadcast_sch.h 与 lp_norm_v2 kernel 均直接使用）；若编译期未定义属环境问题而非设计问题 | DESIGN_PREP §3.4-#36 / §6-#5 |
| 4 | `Vec::Power` 为高阶 API，需要 tmpBuffer | 低，**已闭环** | tiling 期按 V2 先例调 `GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)` 填充 reservedNode/reservedSize，框架据此从 UB 切分预留 | DESIGN_PREP §3.2-#18 / §3.4-#33 / §4.3 |
| 5 | `Cast` 在 3510 标记 `__ASC_USE_RESERVED_UBUF__`（编译器保留 UB 机制） | 低 | 家族 binary 默认配置可用，照抄 V2 无需额外处理；仅当 `--cce-disable-asc-reserved-ubuf` 编译开关时受影响 | DESIGN_PREP §3.5(a) 附带发现 |
| 6 | binary json（`op_host/config/ascend950/`，3 条 x≡y dtype 条目）是否随仓提交 | 低（开放） | lp_norm_update 不带 `op_host/config/`，V2 带；实现期按仓门禁决定（默认照 lp_norm_update 由构建生成，需要预编译 binary 再补 3 条） | DESIGN_PREP §6-#7 |

### 5.2 精度风险

承接 spec `numerical_tolerance`、`numerical_stability`、`extreme_inputs`、`determinism` 四要素：

**（1）容差口径**（spec `numerical_tolerance.per_dtype`，判定 `|actual-golden| ≤ atol + rtol×|golden|` 且 matched_ratio ≥ 0.99、max_abs_error ≤ 1e-3；来源：家族先例 lp_norm_v2 arch35 ST 实测口径，严于 ops-precision-standard 浮点计算类基线）：

| 输出 dtype | rtol | atol | metric |
|---|---|---|---|
| float16 | 1.0e-3 | 1.0e-3 | max_relative |
| bfloat16 | 5.0e-3 | 5.0e-3 | max_relative |
| float32 | 1.0e-4 | 1.0e-4 | max_relative |

**（2）数值稳定性**：FP16/BF16 输入内部升 FP32 计算累加（Abs/Mul/Power/Reduce 均在 FP32 域），最终 cast 回原 dtype（RINT）；误差主导项为最终一次输出 cast 舍入（FP16 尾数 10bit、BF16 尾数 7bit 量级），上表口径充分覆盖（spec `numerical_stability.techniques.promote_to_fp32_accumulation`）。

**（3）分支特殊风险**：

| 分支/场景 | 风险 | 应对锚点 |
|---|---|---|
| P0（非零计数） | 输出为精确非负整数，要求逐位一致（bitwise） | spec extreme_inputs `p=0` equals 4.0；ST 按精确值断言 |
| P_INF/P_NINF（±inf） | max/min 选择语义无累加误差，误差仅来自升精度与输出 cast 舍入 | spec boundary `p=INT_MAX/INT_MIN` equals 2.5 |
| P_OTHER（含负 p） | `Vec::Power` 路径固有精度损失（arch35 V2 同款）；p 转 float 后 \|p\|>2^24 有表示误差 | README 保留“负 p 时可能有精度差”caveat；ST 覆盖 p=-1/-2，超差 case 单独评估；验收按容差口径 |
| 负 p + 输入含 0 元素 | Σ\|x\|^p = inf（0 的负幂），输出 inf 不报错 | spec extreme_inputs equals "+inf" |
| fp16 上溢边界 | 输入 60000 内部 FP32 平方累加无中间溢出，Σ=1.44e10 超出 fp16 表示域，cast 回 fp16 输出 +inf | spec extreme_inputs fp16 equals "+inf" |
| NaN 传播 | sum/max/min 均传播 NaN | spec extreme_inputs `produces_nan`（整张量） |
| axes 含 shape=1 维 | canndev 契约原文注明的已知精度差，属契约内行为 | spec boundary `reduce_axis_size_1` matches_oracle；验收口径不变 |
| 重复 axes（[-1,1]/[1,1]） | 归一+保序去重语义；实测 torch 2.7.1 对重复 dim 抛 RuntimeError，与 canndev 行为分歧 | spec extreme_inputs equals 12.0：golden **不能用 matches_oracle**，期望值取去重后归约结果，由 golden.py 独立实现锚定 |

**（4）确定性**（spec `determinism`：required=true、accumulation_order=stable_in_axis、bitwise_reproducible=true）：并行 reduce 的切分与累加顺序由框架 tiling 固定（同族 V2 已验证），不在运行期随机化；P0/P_INF/P_NINF 分支天然确定；求和类分支同一 tiling 下结果可复现；确定性 level==3 时 batchInvariant 置 1 切换 batch 不变式切分。

### 5.3 性能风险

| 风险源 | 影响与评估 |
|---|---|
| 多 dtype × 多分支 | 3 dtype（x≡y）× 7 TemplateNum 分支：dtype 不进 TilingKey，由 3 条 per-dtype binary 在匹配阶段分派，运行时无分支开销；代价是 binary 数量与编译维护成本（照 V2 的 5 条 → 本算子 3 条，更少） |
| UB 容量 | 各分支 DAG 均为 V2 对应分支前缀子集（节点数 ≤ V2），UB 用量 ≤ V2 同分支同 dtype；V2 的三 dtype binary 已在 950 验证可编译运行，UB 预算由家族先例保证（DESIGN_PREP §4.3） |
| workspace | 固定 16 MB 仅 group 归约模式（R 大 A 小）使用；两阶段合并（各核 partial → workspace → 合并）带来额外 GM 往返，由框架 groupR 阈值控制触发 |
| 尾块 | 非对齐尾块由框架 DataCopyPad padding + ReduceOp 尾部对齐处理，小 shape 场景存在 padding 开销（框架统一行为，非本算子特有） |
| broadcast | 无影响——spec `broadcast.kind: none`，本算子无广播语义 |
| 空 Tensor / Empty pattern | 短路填充路径，无计算开销；`outSize<=0` 不写，无性能风险 |

### 5.4 应对措施

| # | 风险 | 可执行动作 | 验证载体 |
|---|---|---|---|
| 1 | bf16 Cast 语义（5.1-#1） | ST 用 bf16×{P0, P_OTHER, P_INF} 三分支实测回归；失败则改为显式 `Dag<bfloat16_t, float, bfloat16_t>` 实例化 | TTK CSV（tests/ttk）bf16 用例 |
| 2 | INT_MAX/INT_MIN 边界（5.1-#2） | UT 覆盖 p=2147483647 / p=-2147483648 读取与分派断言 | arch35 tiling UT |
| 3 | 空输入 ±inf 报错（spec boundary 空 Tensor/空归约维 case；报错域按 issue_20260904 决议收窄对齐 canndev 契约原文/torch） | tiling 期显式检查（p=±inf 且（任一归约维长度==0 或（axes 为空且 totalNum==0））→ `OP_LOGE` + `GRAPH_FAILED`）；UT 断言报错路径 + (0,4)×[-1]×±inf 期望空输出不报错断言；ST 覆盖 spec 全部 raises_error case（空 Tensor×p=±inf、归约维长度 0×p=+inf） | arch35 tiling UT + TTK CSV |
| 4 | 负 p / 大 \|p\| 精度（5.2-（3）） | README caveat（V2 同款口径）；ST 覆盖 p=-1/-2；超差 case 单独评估（容差口径 spec numerical_tolerance） | README + TTK CSV |
| 5 | `GET_TILING_DATA_WITH_STRUCT`（5.1-#3） | 照家族先例使用；编译期未定义按环境问题上报处理，不改设计 | 编译验证（迭代一） |
| 6 | binary json 策略（5.1-#6） | 实现期按仓门禁决定：默认照 lp_norm_update 由构建生成，需要预编译 binary 时补 3 条 x≡y dtype 条目 | 仓门禁 / 构建产物 |
| 7 | 重复 axes golden 分歧（5.2-（3）） | golden.py 按 7 分支语义独立实现（含负轴归一 + 保序去重），期望值用 equals 锚定（如 [-1,1]→12.0），不用 matches_oracle | tests/assets/golden.py + TTK CSV |
| 8 | 性能基线缺失（4.3） | 3.2 验收阶段与 lp_norm_v2 同 shape/dtype 取数对标，以“不劣于 V2 reduce 部分”为验收起点 | 性能取数（后续阶段） |

## 6. 交付件清单

按 ops-nn 仓测试基建组织（UT：tests/ut/op_host + arch35 tiling UT；TTK：tests/ttk CSV + golden.py；GEIR example：examples/test_geir_*.cpp）。**本算子无 aclnn 接口**（REQUIREMENTS §3/§5），不交付 `op_api/`、无 aclnn 级测试；目录结构与文件清单依据 DESIGN_PREP §7.5：

- `CMakeLists.txt`：`SUPPORT_COMPUTE_UNIT=ascend950`、`TILING_DIR=arch35`、`ACLNNTYPE aclnn_exclude`（照 lp_norm_update；不采用 V2 的 DISABLE_IN_OPP TRUE）
- `op_graph/`：`lp_norm_reduce_proto.h`（与 `op_nn_proto_extend.h` L2332 REG_OP 逐字一致，**复用不新增不修改**）+ `lp_norm_reduce_graph_infer.cpp` + `CMakeLists.txt`（`add_graph_plugin_sources()`，两兄弟算子同款）
- `op_host/`：`lp_norm_reduce_def.cpp`（属性 Int(2)/ListInt({})/Bool(false)/Float(1e-12f)；仅 `AddConfig("ascend950")`；`ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")`）+ `lp_norm_reduce_infershape.cpp`（InferShape：axes 空→全轴/负轴归一/keepdim + InferDataType）+ `arch35/lp_norm_reduce_tiling_arch35.{h,cpp}`（含空输入 ±inf 报错检查）
- `op_kernel/`：`lp_norm_reduce_apt.cpp`（REDUCE_TPL_PARAM + TemplateNum 7 分支 kernel）+ `arch35/lp_norm_reduce_dag.h`（7 分支 DAG）+ `arch35/lp_norm_reduce_tiling_key.h`（TemplateNum 4bit，0..6）+ `arch35/lp_norm_reduce_tiling_struct.h`（`{ReduceOpTilingData reduceTiling; float p;}`）
- `op_api/`：**不适用**——本算子无 aclnn 公开接口（REQUIREMENTS §3），不交付
- `tests/ut/`：`op_host/test_lp_norm_reduce_infershape.cpp`（InferShape/InferDataType UT）+ `op_host/arch35/test_lp_norm_reduce_tiling_arch35.cpp`（tiling UT 全矩阵，照 V2 UT，含 ±inf 空输入报错域断言、(0,4)×[-1]×±inf 期望空输出不报错断言与 INT_MAX/INT_MIN 边界）
- `tests/st/`：ST 用例（对齐 lp_norm_update ST 形态）；TTK kernel 级用例 `tests/ttk/ttk_kernel_lp_norm_reduce.csv`（覆盖 7 分支 × 3 dtype × spec boundary_conditions / extreme_inputs 锚定 case）+ golden `tests/assets/golden.py`（7 分支语义 golden，numpy 实现，含负 p / ±inf / 非零计数 / 负轴归一去重）
- `examples/`：`test_geir_lp_norm_reduce.cpp` + `arch35/test_geir_lp_norm_reduce.cpp`（GEIR 图模式样例，照 test_geir_lp_norm_update.cpp 形态；静态图 + 动态图，动态图看护 InferShape/InferDataType）
- `README.md`：算子说明 + 负 p / axes 含 shape=1 维精度差 caveat（V2 同款口径）
- `docs/TEST.md`：测试执行说明与结果记录（UT / TTK / GEIR 样例三层）
- `docs/PLAN.md`：迭代执行计划（本设计流程 §7 的独立承接文档，与下表保持一致）

## 7. 迭代规划

TilingKey 数量 = 7 档 TemplateNum（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER，DESIGN_PREP §2.2）≥ 7 → **iteration_count = 3**（必须穿刺）。摘要表如下（与独立 `PLAN.md` 保持同一划分，承接 DESIGN_PREP §8 迭代基线）：

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建 | 工程骨架（CMakeLists/def/infershape/proto/graph_infer）+ P2 主路径（单 TemplateNum 档位，fp16/fp32 per-dtype binary） | 核心路径用例：infershape UT（axes 空/负轴/keepdim） | L0 基础用例（TTK 冒烟：P2 × fp32/fp16，axes=空/内层） |
| 迭代二 | 策略完善 | 全 7 TemplateNum 分支 + bf16 dtype + 空 Tensor/负 p/重复 axes 边界处理（含 tiling 期空输入 ±inf 报错域检查） | Tiling 分支覆盖：arch35 tiling UT 全矩阵（7 分支分派、INT_MAX/INT_MIN、±inf 空输入报错域断言与 (0,4)×[-1] 期望空输出断言） | 多 shape/边界用例（穿刺：P0/P_INF/P_NINF/P_OTHER × bf16，p=INT_MAX/INT_MIN/-1） |
| 迭代三 | 规格完整 | GEIR 静/动态图样例 + 全 dtype × 全分支 × 全边界 + README/交付收尾 | 全覆盖用例 | ST 全量（spec boundary_conditions 17 case + extreme_inputs 5 case 全覆盖）+ GEIR 动态图 InferShape/InferDataType 看护 |

> 本算子无广播（spec `broadcast.kind: none`），迭代三的规格完整项为“全 dtype + 全边界”，无广播项。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1 |
| Compute Chain | §3.5, §3.6 |
| API Constraints | §3.6, §3.7 |
| Precision Strategy | §4.2, §5.2 |
| Memory Strategy | §3.9, §3.10 |

各类别强制约束（逐条可追溯 spec 切片或 DESIGN_PREP）：

**Programming Model（§3.1）**

1. 技术路线为 atvoss `ReduceSch` 归约模板框架（lp_norm_v2 同款，用户已批准），不得另起手写 kernel 分支（DESIGN_PREP §1）。
2. 平台隔离红线：OpDef 仅 `AddConfig("ascend950")`；kernel/tiling 代码仅放 `arch35/` 子目录，无 base（A2A3）kernel，不影响 A2/A3 行为（REQUIREMENTS §8.2）。
3. TilingKey 分发一律用模板参数 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL`（kernel 侧编译期展开）+ `ASCENDC_TPL_SEL_PARAM`（host 侧取 key 并 SetTilingKey）；**禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**（Agent 公共约束；DESIGN_PREP §2.2）。
4. kernel 文件名与 `ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")` 一一对应（DESIGN_PREP §3.5(b)）。
5. 调用形态仅 GEIR 图模式；无 aclnn（`ACLNNTYPE aclnn_exclude`），不提供 torch_npu 单算子 / torch.compile 入图支持（REQUIREMENTS §3/§8.4）。

**Compute Chain（§3.5, §3.6）**

1. 7 分支 TemplateNum（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER，编号 0..6 照抄 V2），各分支 DAG = V2 对应分支删尾节点（Sqrt / Power-recp / Maxs）（DESIGN_PREP §7.1）。
2. 功能红线：不开 p 次根、不夹 epsilon——输出即 Σ|x|^p（spec `op.description`；REQUIREMENTS §8.1.1）。
3. 设计红线：**禁用** V2 的 `ChechReduceAxisIsOne→P1` 捷径（该优化依赖“结果开 1/p 根”，V1 输出 Σ|x|^p ≠ |x|，照抄会算错）（REQUIREMENTS §8.1.2；DESIGN_PREP §1）。
4. p 分派为整数比较：`p==2147483647→P_INF`、`p==-2147483648→P_NINF`、`0/1/2/3→P0/P1/P2/P3`、其他（含负 p）→`P_OTHER`；负 p 统一走 `Vec::Power`，数学正确（用户已批准）（DESIGN_PREP §7.3；REQUIREMENTS §4.5）。
5. tiling data 仅 `{ ReduceOpTilingData reduceTiling; float p; }`，相对 V2 删去 recp/epsilon 字段（DESIGN_PREP §7.4）。
6. axes 语义：空→全轴归约；负轴按 axis+rank 归一；计算语义按归一+保序去重消费（spec `attributes.axes`；tiling 层照 V2 std::set 去重先例）。

**API Constraints（§3.6, §3.7）**

1. p 属性读取用 `attrs->GetInt()`（返回 int64_t），禁止 int32 punning（DESIGN_PREP §3.5(d)）。
2. 空输入 ±inf 报错在 tiling 期显式检查（报错域按 issue_20260904 决议收窄，对齐 canndev 契约原文/torch）：`(p==INT_MAX || p==INT_MIN) && (任一归约维长度==0 || (axes 为空 && totalNum==0))` → `OP_LOGE` + `GRAPH_FAILED`；非归约维空且归约维非空（如 [0,4]×[-1]）× p=±inf 不报错，正常输出空 Tensor（框架 Empty pattern 天然行为，outSize==0 不写，与 torch 一致）；sum 类分支空输入由 kernel `Process(0.0f)` 填 0（DESIGN_PREP §3.5(e)；spec boundary 4 个空 Tensor case）。
3. P3/P_OTHER 分支 tiling 期必须调 `GetPowerTmpBufferFactorSize` 预留 Power tmpBuffer（DESIGN_PREP §3.4-#33 / §4.3）。
4. 实现只允许使用 DESIGN_PREP §3 验证记录内的 API（39 项全部已验证）；如需记录外 API，必须先回到设计阶段补充验证，禁止现场凭记忆采信。
5. `Vec::Maxs` 不使用（epsilon 夹紧是 LpNormUpdate 职责）（DESIGN_PREP §3.2-#22）。

**Precision Strategy（§4.2, §5.2）**

1. FP16/BF16 输入升 FP32 计算累加，最终 cast 回原 dtype（RINT）；±inf 分支 promote 规则照 V2 `GetPromoteType`（half→half、bfloat16_t→float、float→float）（spec `dtype_policy.accumulator_dtype`；DESIGN_PREP §2.3）。
2. 输出 dtype 恒等于输入（契约红线，无 V2 的 x=FP16→y=FP32 组合）（spec `outputs[].dtype_rule`；REQUIREMENTS §8.1.3）。
3. dtype 支持面不得窄于 canndev 公开契约：FP16/FP32/BF16 三种必须支持（BF16 为红线项），同时不做契约外功能（REQUIREMENTS §8.1.4）。
4. P0 分支输出为精确非负整数，逐位一致（bitwise）（REQUIREMENTS §4.6）。
5. 验收容差按 spec `numerical_tolerance.per_dtype`：FP16 (1e-3, 1e-3)、BF16 (5e-3, 5e-3)、FP32 (1e-4, 1e-4)，matched_ratio ≥ 0.99、max_abs_error ≤ 1e-3；P_OTHER（含负 p）超差 case 单独评估，README 保留 caveat（spec `numerical_tolerance`；REQUIREMENTS §4.6）。
6. 确定性：切分与累加顺序由框架 tiling 固定，同一 tiling 下 bitwise 可复现；确定性 level==3 时 batchInvariant 置 1（spec `determinism`；REQUIREMENTS §8.3）。

**Memory Strategy（§3.9, §3.10）**

1. UB 容量 tiling 期经 `GetCoreMemSize(CoreMemType::UB)` 动态获取（950PR/950DT 实测 253952 B/248 KB），禁止写死（DESIGN_PREP §4.1）。
2. 核数经 `GetCoreNumAiv()` 动态获取，禁止写死（DESIGN_PREP §2.4）。
3. kernel 侧 Buffer 模型按框架：UB 总占用 = preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE(16 KB)，basicBlock/resultBlock 由 tiling 按 UB 容量反推（BASIC_BLOCK=64 KB 上限）（DESIGN_PREP §4.2）。
4. workspace 固定 16 MB（框架常量），仅 group 归约模式使用，不新增超出框架的资源需求（DESIGN_PREP §4.3；REQUIREMENTS §8.2）。
5. UB 预算由家族先例保证（各分支 DAG ≤ V2 同分支同 dtype），无需独立推导上界；P3/P_OTHER 的 Power tmpBuffer 额外预留必须落实（DESIGN_PREP §4.3）。
