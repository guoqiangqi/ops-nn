## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 基于 spec.yaml（11-stage PASS）生成初始方案设计：A5（Ascend 950PR/950DT，DAV_3510）独立重新开发，对外能力对齐 A2/3 基线 | 2026-11-20 | CANNBot |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `fused_linear_cross_entropy_loss_grad`（aclnn 接口：`aclnnFusedLinearCrossEntropyLossGrad`） |
| 算子类别 | FusedComposite |
| 范式 | Contraction、Broadcast、ScatterUpdate、MaskPredicate、NumericalStable、FusedComposite |
| 条件范式路由 | 无（spec 未定义 `op.paradigm_routing`；`op.paradigm_groups` 仅含一条 `kind: fusion` 条目，无 combination 分区） |
| 支持数据类型 | `input_`/`weight`/两输出同属 {float16, bfloat16}（输出 dtype 跟随 `input_`）；`grad`/`logitsMaxOptional`/`sumExpLogitsOptional`/`softmaxOptional` 固定 float32；`targetMask` 固定 uint8（位图）；`maskedTarget` ∈ {int64, int32}；`labelSmoothing` 为 float32 host 标量。有效 dtype 组合共 4 组 = {FP16, BF16} × {INT32, INT64}（`dtype_policy.supported_combinations`）；GEMM/规约累加 dtype 为 float32（`dtype_policy.accumulator_dtype`） |
| 目标芯片 | Ascend 950PR / Ascend 950DT（A5；目标设备实测 `Ascend950PR_958b`） |
| 目标架构 | DAV_3510（arch35；`__NPU_ARCH__=3510`，构建系统 `SOC_TO_ARCH[ascend950]=3510`） |
| 编程框架 | AscendC |

> 芯片号与架构结论取自设计准备结论（DESIGN_PREP §1.1）；技术路线（`AscendC::Matmul` 高阶 API KFC 路径 + MemBase 兼容 Vector API）由 §3.1 承接 DESIGN_PREP §1.5 路线结论，本节不展开。

### 1.2 算子功能

本算子为词汇表并行（vocabulary parallel）训练场景下 LM Head 层交叉熵损失计算的**反向梯度算子**：前向线性层 `logits = input·weight^T` 的 weight 按词汇表 TP 分片，各卡仅持本卡分片；本算子一次调用同时产出两个叶子节点的梯度——`inputGradOut`（grad_input，`[BT,H]`）与 `weightGradOut`（grad_weight，`[V,H]`）。

**输入/输出**：

- 必填输入：`grad`（上游损失对该节点输出的梯度，每 token 一个标量，`[BT]`）、`input_`（前向左矩阵，`[BT,H]`）、`weight`（本卡分片权重，`[V,H]`，`V ≥ 128`）、`targetMask`（词 ID 掩码位图，uint8，每 1 bit 代表 1 个样本）、`maskedTarget`（目标词映射到本卡分片的局部索引，`[BT]`）；
- 可选输入：`logitsMaxOptional`（全局 logits 行最大值）、`sumExpLogitsOptional`（全局 exp 行和）、`softmaxOptional`（上游已归一化的 softmax，`[BT,V]`）——三者均为上游前向链路中间量；
- 属性：`labelSmoothing`（标签平滑系数，目前仅支持取值 0）；
- 输出：`inputGradOut` `[BT,H]`、`weightGradOut` `[V,H]`，dtype 均与 `input_` 相同。

**两种模式**（切换条件为 `softmaxOptional` 是否为空指针）：

- **高性能模式**（`softmaxOptional` 非空）：直接消费上游已归一化的 softmax 中间量（按值原样消费，不做再归一化/再稳定化），省一次前向 GEMM 重算；此时 `logitsMaxOptional`/`sumExpLogitsOptional` 被忽略、无需提供。
- **省显存模式**（`softmaxOptional` 为空）：不保留 `[BT,V]` softmax 中间量，算子内部重算前向 logits（`input_·weight^T`）并依据给定的全局 `logitsMaxOptional`/`sumExpLogitsOptional` 重建 softmax，以计算换显存；此模式下 `logitsMaxOptional` 与 `sumExpLogitsOptional` 必须同时提供。
- 两模式在相同数学输入下输出等价（统一语义见 §1.3）。

**掩码与索引语义**：`targetMask` 按 LSB-first 打包（bit=1 ⟺ 词 ID 越出本卡分片范围；BT 非 8 的倍数时尾部 padding bit 置 1，算子仅读前 BT 个 bit）；越界样本由掩码屏蔽——该行不做 one-hot 减法；`maskedTarget[i]` 为目标词在本卡分片的局部索引（范围内 = target − vocabStartIndex ∈ [0,V)，越界为 0）。

**通信边界**：算子内部无跨卡通信（`requires_hccl: false`）；全局 max/sum 由上游 all-reduce 产出后作为输入传入。

**平台定位**：本设计面向 A5 平台**独立重新开发**（对外接口、dtype、shape 约束、两种模式、错误码与 A2/3 基线完全一致，代码物理隔离）；A2/3 为既有基线平台，不在本次交付范围。关键外部行为约束：空 tensor（BT=0）支持（`grad`/`input_` 支持空，此时 `inputGradOut` 为 `[0,H]`、`weightGradOut` 为 `[V,H]` 全 0）、`V ≥ 128`、`labelSmoothing = 0`，违反后两者报参数校验错误（161002）。

### 1.3 数学公式

以 spec.yaml `math_semantics.formula` 为唯一真值源。两模式先得到同一中间量 `P ∈ R^{BT×V}`（每行为合法概率分布），再统一更新与投影（spec 以省显存模式为 canonical 覆盖全链，高性能模式 P 直通）。

**符号约定**：

| 符号 | 含义 |
| --- | --- |
| `BT` | 样本 token 数（= `grad` 长度 = `input_` 第 1 维） |
| `V` | 本卡词汇表分片大小（= `weight` 第 1 维，`V ≥ 128`） |
| `H` | 隐藏层大小（= `input_` 第 2 维 = `weight` 第 2 维） |
| `maskBit[i]` | `targetMask` 按 LSB-first 解包后的第 i 个 bit（仅取前 BT 个）：bit=1 ⟺ 词 ID 越出本卡分片范围 |
| `maskedTarget[i]` | 目标词局部索引：范围内为 target − vocabStartIndex（∈ [0,V)），越界为 0 |
| `grad[i]` | 上游损失梯度（每 token 一个标量） |

**第一步：概率中间量 P**

高性能模式（`softmaxOptional` 非空）——按值原样消费，不做再归一化/再稳定化：

$$P[i,j] = \text{softmaxOptional}[i,j]$$

省显存模式（`softmaxOptional` 为空）——必须使用给定的全局 max/sum（上游 all-reduce 结果），不得本地重算行 max/sum：

$$P[i,j] = \frac{\exp\big((\text{input\_} \cdot \text{weight}^{\mathrm{T}})[i,j] - \text{logitsMaxOptional}[i]\big)}{\text{sumExpLogitsOptional}[i]}$$

**第二步：梯度更新量 U**（one-hot 散射减 + 行广播乘）

$$U[i,j] = P[i,j] \cdot \text{grad}[i] - \mathbb{1}\{j = \text{maskedTarget}[i]\} \cdot \big(1 - \text{maskBit}[i]\big)$$

即：bit=0（在本卡分片范围内）时在 `j = maskedTarget[i]` 位置减 1（标准交叉熵梯度的 one-hot 减法）；bit=1（越出本卡分片）时 `softmax_update = 1 − maskBit = 0`，本卡不减 1。

**第三步：双反向 GEMM**

$$\text{inputGradOut}[i,h] = \sum_{j=0}^{V-1} U[i,j] \cdot \text{weight}[j,h] \qquad \in \mathbb{R}^{BT \times H}$$

$$\text{weightGradOut}[j,h] = \sum_{i=0}^{BT-1} U[i,j] \cdot \text{input\_}[i,h] \qquad \in \mathbb{R}^{V \times H}$$

**输出 shape / dtype**（`outputs[].shape_rule` / `dtype_rule`）：

- `inputGradOut.shape = (input_.shape[0], weight.shape[1]) = [BT,H]`，`dtype = input_.dtype`；
- `weightGradOut.shape = (weight.shape[0], input_.shape[1]) = [V,H]`，`dtype = input_.dtype`。

**数值语义**：

- 中间量 P 为每行合法概率分布；省显存模式 exp 前已减全局行最大值（max-shift 后 ≤ 0，exp 结果 ∈ (0,1]），数值稳定，中间计算不产生溢出（NumericalStable 范式）；
- 两个 GEMM 的 K 维累加（dgrad K=V、wgrad K=BT）以 float32 累加（`dtype_policy.accumulator_dtype`），输出前一次舍入为 `input_` dtype（FP16/BF16）；
- 输入间不做 shape 对齐广播（`broadcast.kind: none`），上式中行向量（`grad`、max、sum、`1−maskBit`）沿 V 列方向的扩展为 formula 内部行为（纵向融合 Broadcast 范式），不构成输入间广播契约。

**属性含义**：`labelSmoothing`（float32 host 标量）——标签平滑系数，`machine_constraint` 要求取值 ∈ [0.0, 0.0]，即目前仅支持 0；非 0 报参数校验错误（161002，attribute_value_out_of_range）。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups`（`kind: fusion`：Contraction / Broadcast / ScatterUpdate / MaskPredicate） | §2.3 运行视图、§3.5 Kernel 侧计算方案、§3.8 数据流设计 | 已承接 | 单一 fusion 组、无 combination 分区：全部基础范式在两种模式下按序纵向融合（省显存模式全链 7 个 primitive：fwdGemm/shiftSub/expOp/normDiv/updateScale/dgradGemm/wgradGemm；高性能模式 3 个：updateScale/dgradGemm/wgradGemm，`math_semantics.composition` 为阶段分解唯一真值），两模式仅 P 的来源不同；TilingKey 不编码范式分区（仅编码 mode/dtype 维度，见 §3.2） |
| `reduction` | — | 不适用 | spec 未定义该字段（符合 FusedComposite 语义）：本算子无独立归约轴语义；K 维累加（dgrad K=V、wgrad K=BT）与 grad_weight 对 BT 维求和的规约行为内含于 GEMM（Contraction 范式），其累加顺序约束由 `determinism` 承接、在 §3.4/§3.5 落实（K 维不跨核切分、单 tile 固定序 FP32 L0C 累加），无需回到 spec-generation 修订 |
| `dtype_policy.supported_combinations` / `accumulator_dtype` | §1.1（本节）、§3.2 模板划分总览、§3.4 Host 侧 Tiling | 已承接 | 4 组有效组合 = `input_`/`weight`/两输出同属 {FP16, BF16} × `maskedTarget` ∈ {INT32, INT64}，两种模式对全部 4 组均适用；`promotion: numpy_promote`；GEMM/规约累加 ≥ FP32（`accumulator_dtype: float32`）。TilingKey 基线含 input dtype、maskedTarget dtype 两个模板维度（DESIGN_PREP §2.3） |
| `outputs[].shape_rule` / `broadcast` | §1.2/§1.3（本节）、§3.2、§3.4 | 已承接 | `inputGradOut.shape=[BT,H]`、`weightGradOut.shape=[V,H]`（`shape_rule_kind: numpy_expr`），dtype 均跟随 `input_`（`dtype_rule`）；`broadcast.kind: none` + `input_alignment: fixed_contract`：各输入 shape 由接口契约固定、输入间不做 shape 对齐广播；算子内部列方向扩展为 formula 内部行为，不构成输入间广播契约（Broadcast 范式属纵向融合） |
| `math_semantics.formula` / `reference_oracle` / `invariants` | §1.3（本节，唯一真值源转写）、§3.5、§3.6 | 已承接 | formula 以省显存模式为 canonical，高性能模式 P 直通（semantic_cases: highPerformance / memorySaving）；`reference_oracle.absent: true`——无框架单 API 等价实现（融合位图解码、行 scatter 更新与两个反向 GEMM 无法由框架原子 API 组合为 DAG oracle），ST golden 按统一语义以 CPU 高精度实现（FP64/FP32 累加，REQUIREMENTS §4.5 比对口径），两模式分别取 P 的来源（测试设计承接）；`invariants`：batch_split_associativity（BT 维分批结合律——inputGradOut 行间独立、weightGradOut 对 BT 求和可分批按固定顺序合并，是 §3.4/§3.5 切分设计的数学基础）、no_leak（中间量 logitsR/logitsShifted/expLogits/pRebuilt/u 不外漏，输出契约） |
| `boundary_conditions`（15 条） | §2.1（op_api 参数校验层继承）、§3.4、§3.5 | 已承接 | 报错类 10 条（V<128 / H 维不匹配 / softmaxOptional 第 2 维≠V / maskedTarget 长度不一致 / 位图字节数×8<BT → shape_mismatch，labelSmoothing≠0 → attribute_value_out_of_range，dtype 不在 {FP16,BF16} → dtype_not_supported，省显存模式 logitsMaxOptional 或 sumExpLogitsOptional 空指针、必填输入空指针 → null_input；对应 ACLNN 161001/161002）由共享 op_api 参数校验层承接（A2/3 既有逻辑零改动自动覆盖 A5）；功能类 5 条（空 tensor BT=0：inputGradOut 空 [0,H]、weightGradOut 全 0；BT=1；V=128 下界；BT 非 8 倍数尾部 padding bit；大 BT=8192 固定序累加精度）由 §3.5 kernel 边界处理与 §5.2 精度用例承接 |
| `extreme_inputs`（7 条） | §5.2 精度风险、§7 迭代规划（ST 用例） | 已承接 | NaN 传播 3 条（`grad`/`logitsMaxOptional`/`input_` 单元素注入 → 该 token 行梯度 NaN，向两输出传播）；fp16 上溢边界（input_=6e4 使 logits=2.4e5 超 FP16 上限 65504，max-shift 后 exp(0)=1 无溢出，验证 max-shift 必要性）；targetMask 全 0（全部样本在本卡分片内 → 标准 one-hot 减 1）/ 全 1（全部越界 → U = P·grad，无 one-hot 减法）；`grad` 全零 + targetMask 全 1 → 两输出全零（对掩码极性接反、更新项缺失类缺陷敏感）——逐条落 ST 用例 |
| `numerical_tolerance.per_dtype` | §5.2 精度风险、§8 Design Contract（Precision Strategy） | 已承接 | FP16：rtol = atol = 1.953125e-3（2^-9）、metric = max_relative、required_matched_ratio = 0.99、max_abs_error_limit = 0.1；BF16：rtol = atol = 1.5625e-2（2^-6）、ratio = 0.99、max_abs_error_limit = 1.0；来源 ops-precision-standard 浮点计算类混合容差。grad_weight 为对 BT 维求和的规约型输出，绝对误差随 BT 近似线性累积——ST 必须覆盖大 BT（万级 token）用例验证 max_abs_error 不越过上限 |
| `determinism` | §3.4、§3.5、§5.2、§8 Design Contract | 已承接 | `required: true`：相同输入必产生相同输出；`accumulation_order: tree`：固定切分 + 固定序累加（或确定性两阶段 split-K，固定顺序合并）；`bitwise_reproducible: false`：跨 tiling 配置的浮点累加不保证 bitwise 一致，同配置下固定顺序成立。实现约束（DESIGN_PREP §2.2，§3.5 展开）：两 GEMM 仅按 M/N 切多核、K 维不跨核切分、禁用 enAtomic 原子归约、输出前仅一次 FP32→FP16/BF16 舍入 |
| `attributes`（labelSmoothing） | §1.3（本节）、§2.1/§3.4（参数校验继承） | 已承接 | float32 host 标量；`machine_constraint: float_in_range [0.0, 0.0]`——目前仅支持取值 0（不支持标签平滑路径），非 0 由 op_api 参数校验报 161002（attribute_value_out_of_range），A5 侧继承既有校验、无新逻辑 |
| `platform_constraints` | §1.1（本节）、§2.3 运行视图 | 已承接 | `supported_chips: [Ascend950PR, Ascend950DT]`（A5/DAV_3510，REQUIREMENTS §2）；`requires_hccl: false`——算子内部无跨卡通信，全局 max/sum 由上游 all-reduce 产出后作为输入传入（§1.2 通信边界） |
