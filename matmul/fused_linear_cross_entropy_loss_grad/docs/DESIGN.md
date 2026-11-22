# fused_linear_cross_entropy_loss_grad 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 基于 spec.yaml（11-stage PASS）生成初始方案设计：A5（Ascend 950PR/950DT，DAV_3510）独立重新开发，对外能力对齐 A2/3 基线 | 2026-11-20 | CANNBot |
| v1.1 | 迭代二回写：8 TilingKey 全 dtype 矩阵（fp16/bf16 × int64/int32 × 两模式）、省显存 wave 级编排（KFC 约束下替代 §3.5 原 CrossCore flag 握手形态）、fwd transB 列切分闭合 | 2026-11-21 | CANNBot |
| v1.2 | 迭代三性能实证回写：§3.4 tile 定稿 cb=1024（host `VEC_V_TILE_MAX` 256→1024，穿刺全工作量口径实证）；§3.4/§3.5 多核任务映射定稿为轮转分块（P-1 定稿 + 穿刺 GEMM 统一任务池连续分块劣化 +55.2% 定量）；§3.5 同步设计修订（wave 级编排替代 flag 握手）；§3.9/§3.10/§4.2 双缓冲流水假设修订（穿刺 DB 数据有效、SB 对照组缺拷贝无效——主线维持串行消费 + TQue 双槽形态，未采纳预取流水）；§3.5/§3.6 Vector 段路线定稿 MemBase（RegBase 同构无红利 +14~31%，融合形态 B2 备选不采纳） | 2026-11-21 | CANNBot |
| v1.3 | one-hot 乘序语义修复回写（iter-fix-onemul-order，Design Contract 同步）：U 公式由 `P·grad − onehot·(1−maskBit)`（先乘后减）修正为 `(P − onehot·(1−maskBit))·grad`（先 one-hot 散射减、后整行乘 grad），对齐库上权威语义（origin/master executor golden / high_perf.h / mem_friendly.h / aclnn 文档公式 / 标准 CE 反传 `g·(P−Y)`）。§3.1 公式区、§3.5 步骤 4/5（减乘换序）、§2 高性能/省显存数据流表、§3.5 段2 头、§3.5 步骤 3 UB 计算链同步修订；Kernel 实现同步（flceg_stage_vector.h 两链调序），golden 全链同步（ST C++/PyTorch/白盒/UT/examples）。grad=1 时两序等价（历史测试未暴露根因）；grad≠1 时 one-hot 元素差 (g−1) | 2026-11-22 | CANNBot |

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

$$P[i,j] = \frac{\exp\big((\text{input\_} \cdot \text{weight}^{T})[i,j] - \text{logitsMaxOptional}[i]\big)}{\text{sumExpLogitsOptional}[i]}$$

**第二步：梯度更新量 U**（one-hot 散射减先行 + 行广播乘后行；乘序修订见修订记录 v1.3）

$$U[i,j] = \big(P[i,j] - \mathbb{1}\{j = \text{maskedTarget}[i]\} \cdot \big(1 - \text{maskBit}[i]\big)\big) \cdot \text{grad}[i]$$

即：bit=0（在本卡分片范围内）时先在 `j = maskedTarget[i]` 位置减 1（标准交叉熵梯度的 one-hot 减法），减后整行（含被减元素）再乘 `grad[i]`；bit=1（越出本卡分片）时 `softmax_update = 1 − maskBit = 0`，本卡不减 1（该行纯 `P·grad`）。乘序对齐库上权威语义（origin/master executor golden 先 `softmax[arange,mt] -= (1−mask)` 后 `softmax.mul_(grad.unsqueeze(-1))`，与 kernel high_perf.h/mem_friendly.h、aclnn 文档公式、标准 CE 反传 `dL/dlogits = g·(P−Y)` 同序）；`grad[i]=1` 时与旧式 `P·grad − onehot` 数值等价。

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

## 2. 架构设计

> **架构总基线**（承接 DESIGN_PREP §1.5 路线结论，技术路径论证详见 §3.1）：单一 kernel 入口，内部三段编排（省显存模式 fwdGemm prologue → Vector 链 → 双反向 GEMM）；GEMM 段由标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 KFC 路径）承载全部 3 个 GEMM，Vector 段由经典 MemBase 兼容 API（Exp/Div/Mul/Sub/DataCopy 族）承载非 GEMM 链路；host 侧 `matmul_tiling::MatmulApiTiling` + 自研 vector tiling 组合。Blaze/tensor_api 经容器与构建系统实测不可达，不采纳（仅作背景说明）；直调 MMAD 为后备性能升级路线，均不覆盖最终路线。

### 2.1 逻辑视图

**分层职责与核心文件**：

| 层 | 职责 | 核心文件 | A5 侧处置 |
| --- | --- | --- | --- |
| op_api（aclnn 通用层） | aclnn 两段式接口（GetWorkspaceSize/Run）、输入参数校验、错误码（161001 null_input / 161002 参数非法）、workspace 尺寸申请与 executor 构造 | `op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.h/.cpp`、`op_host/op_api/fused_linear_cross_entropy_loss_grad.h/.cpp`（共 4 文件） | **零改动复用**：op_api 层与 soc 无关，ascend950 能力自动继承，接口一致性由此保证 |
| op_host（host 侧） | ① def 算子注册（IO/属性声明 + per-soc `AddConfig`）；② tiling 计算：A5 侧 `MatmulApiTiling` 逐 GEMM 计算（fwd/dgrad/wgrad 共 3 份）+ 自研 vector/编排 tiling + workspace 动态计算；③ 已注册 tiling 入口的运行期 soc 分发 | `op_host/fused_linear_cross_entropy_loss_grad_def.cpp`、`op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp/.h`（A2/3 既有）；**新增** `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.h/.cpp`（A5 tiling 全部实现） | def 仅新增 ascend950 注册块（最小注册修改）；tiling.cpp 仅加 3 行运行期分发桩（决策点 D-1 推荐方案，待 CP 评审确认）；A5 tiling 逻辑全部物理隔离于 `arch35/` 新目录 |
| op_kernel（device 侧） | 单一 kernel 入口 `__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(...)`，内部三段编排（fwdGemm prologue → Vector 链 → dgradGemm/wgradGemm），段间全核同步 | A2/3 kernel 根目录文件（5 个，不动）；**新增** `op_kernel/arch35/`：kernel 入口 + TilingKey/模板参数声明 + plain struct tiling 数据 + 三段实现头文件（拆分粒度见 §3.5） | **全新设计、物理隔离**：与 A2/3 文件零共享、零 `#ifdef`；不参考/复制仓内既有实现 |
| op_graph | 不交付：基线 aclnn 文档未提供独立 IR 定义，无独立 IR 需求（REQUIREMENTS §6）；GE 图模式随 registry 注册默认支持 | — | — |

**ACLNN 接口参数**（数量与名称与 spec.yaml 一致；C 原型以基线文档 `docs/aclnnFusedLinearCrossEntropyLossGrad.md` 为唯一权威）：

- 必填输入（5）：`grad`（`[BT]`，FP32）、`input`（spec 键名 `input_`，`[BT,H]`，FP16/BF16）、`weight`（`[V,H]`，FP16/BF16）、`targetMask`（`[MASK_BYTES]`，UINT8 位图）、`maskedTarget`（`[BT]`，INT64/INT32）
- host 标量属性（1）：`labelSmoothing`（FP32，仅支持取值 0，非 0 报 161002）
- 可选输入（3）：`logitsMaxOptional`（`[BT]`，FP32）、`sumExpLogitsOptional`（`[BT]`，FP32）、`softmaxOptional`（`[BT,V]`，FP32）
- 输出（2）：`inputGradOut`（`[BT,H]`，dtype 与 input 相同）、`weightGradOut`（`[V,H]`，dtype 与 input 相同）

**模式判定与分层分发**：

1. **op_api 层**：校验三可选输入组合——`softmaxOptional` 非空 → 高性能模式（logitsMax/sumExp 被忽略）；`softmaxOptional` 为空 → 省显存模式，此时 `logitsMaxOptional` 与 `sumExpLogitsOptional` 必须同时有效，否则报 161001；`V < 128`、`labelSmoothing ≠ 0` 报 161002。dtype/shape 校验按 spec.yaml 约束执行。
2. **op_host tiling 层**：已注册 tiling 入口按运行期平台架构分发（`GetPlatformInfo` 判定 DAV_3510 → 进入 A5 tiling）；A5 tiling 按 `softmaxOptional` 空与否走高性能/省显存两条 tiling 计算路径（模板参数选择与 tiling 数据结构详见 §3.2/§3.3/§3.4）。
3. **op_kernel 层**：单入口内部三段编排，高性能模式裁剪 fwdGemm prologue 段；两模式共享 Vector 链与双反向 GEMM。

**ACLNN 接口生成路径**：

- **ACLNNTYPE = `aclnn_exclude`**：手写 L2（op_api 两段式）+ L0（op_kernel）交付。本算子基线即为该形态，`op_host/op_api/` 下 4 个文件均为基线已手写交付物，A5 零改动复用；不采用 `aclnn` 自动生成模式（该模式下 L2 由构建系统自动生成、L0 由框架运行时处理，无需交付 op_api）。

### 2.2 开发视图

目标架构为 **arch35（DAV_3510，Ascend 950PR/950DT）**；A2/3（DAV_2201，简称 arch22）kernel 为 `op_kernel/` 根目录默认源，A5 通过构建系统 soc 分发机制（`add_kernel_sources` / `TILING_DIR`）路由至 `arch35/` 目录，实现物理隔离。目录结构与 A5 改动三类边界标注如下：

```text
operators/fused_linear_cross_entropy_loss_grad/
├── CMakeLists.txt                                             # 【不动】算子级构建入口
├── README.md                                                  # 【不动】
├── docs/                                                      # aclnn 基线文档 / REQUIREMENTS / spec.yaml / DESIGN_PREP
├── examples/
│   └── test_aclnn_fused_linear_cross_entropy_loss_grad.cpp    # 【不动】A2/3 aclnn 调用样例
├── op_host/
│   ├── CMakeLists.txt                                         # 【最小修改】新增 TILING_DIR 配对：910b/910_93→""；ascend950→arch35
│   ├── fused_linear_cross_entropy_loss_grad_def.cpp           # 【最小修改】仅新增 OpAICoreConfig aic950 块 + AddConfig("ascend950")，
│   │                                                          #   含 950 先例所需 ExtendCfgInfo（opFile.value / softsync.flag 二选一，POC P-2 定稿）；
│   │                                                          #   不触碰既有 910b/910_93 注册与任何 IO/Attr 声明
│   ├── fused_linear_cross_entropy_loss_grad_tiling.cpp       # 【最小修改】仅在已注册 tiling 入口开头加 3 行运行期 soc 分发
│   │                                                          #   （非 #ifdef；决策点 D-1 推荐方案，待 CP 评审确认）
│   ├── fused_linear_cross_entropy_loss_grad_tiling.h         # 【不动】A2/3 tiling 结构
│   ├── op_api/                                                # 【不动】aclnn 两段式 + 参数校验 + 错误码（通用层，4 文件）
│   ├── config/
│   │   ├── ascend910b/fused_linear_cross_entropy_loss_grad_binary.json      # 【不动】A2/3 既有
│   │   ├── ascend910_93/fused_linear_cross_entropy_loss_grad_binary.json   # 【不动】A2/3 既有
│   │   └── ascend950/fused_linear_cross_entropy_loss_grad_binary.json      # 【新增】950 构建产物入库
│   └── arch35/                                                # 【新增】A5 host tiling（全新实现）
│       ├── fused_linear_cross_entropy_loss_grad_tiling_arch35.h
│       └── fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp
├── op_kernel/
│   ├── CMakeLists.txt                                         # 【新增文件】两块 add_kernel_sources：
│   │                                                          #   ① 910b/910_93 → 根目录默认源（缺省参数与现状严格一致）；
│   │                                                          #   ② ascend950 → arch35 源（选项对齐仓内 950 GEMM 先例）
│   ├── fused_linear_cross_entropy_loss_grad.cpp               # 【不动】A2/3 kernel（根目录默认源）
│   ├── fused_linear_cross_entropy_loss_grad_config.h          # 【不动】
│   ├── fused_linear_cross_entropy_loss_grad_high_perf.h       # 【不动】
│   ├── fused_linear_cross_entropy_loss_grad_mem_friendly.h    # 【不动】
│   ├── fused_linear_cross_entropy_loss_grad_tiling_data_def.h # 【不动】
│   └── arch35/                                                # 【新增】A5 kernel（全新设计，物理隔离）
│       ├── fused_linear_cross_entropy_loss_grad.cpp           #   kernel 入口 + 模板实例化
│       ├── flceg_tiling_key.h                                 #   TilingKey / 模板参数声明
│       ├── flceg_tiling_data.h                                #   plain struct tiling 数据结构（含 3 份 GEMM tiling 组合引用）
│       └── flceg_stage_*.h                                    #   三段实现（fwd_gemm / vector / dgrad_wgrad，拆分粒度 §3.5 定稿）
├── op_graph/                                                   # 不交付（无独立 IR 需求，GE 随注册默认支持）
└── tests/
    ├── CMakeLists.txt                                         # 【不动】
    └── ut/                                                    # op_host / op_kernel 既有 A2/3 UT【不动】；
                                                               #   A5 arch35 tiling/kernel UT【新增，测试阶段规划】
```

**三类改动边界**（代码隔离硬性要求的落地，REQUIREMENTS §9）：

| 边界类别 | 范围 | 说明 |
| --- | --- | --- |
| 新增独立（A5 全新） | `op_kernel/arch35/` 全部、`op_host/arch35/` 全部、`op_host/config/ascend950/`、A5 UT | 独立文件 + 独立 `config/ascend950` 目录；禁止参考/复制仓内既有 op_kernel/op_host 实现 |
| 最小注册修改（共享文件，非实现逻辑） | `op_host/*_def.cpp`（AddConfig 950 块）、`op_host/*_tiling.cpp`（3 行运行期分发桩）、`op_host/CMakeLists.txt`、`op_kernel/CMakeLists.txt`（新建） | 框架 tiling 注册为全局单点（无 per-soc 注册 API），运行期分发桩是 A5 tiling 可被调用的唯一确定性机制，A2/3 路径零逻辑改动；950 构建会同时编译根目录与 arch35 的 tiling 源（构建机制），运行期分发保证实际执行 A5 实现 |
| 完全不动 | `op_host/op_api/*`、`op_host/*_tiling.h`、`op_kernel/` 根目录 A2/3 文件、`op_host/config/ascend910b|ascend910_93/*`、`examples/*`、A2/3 UT | 对外能力一致性由共享 op_api 通用层保证；隔离验收以 910b/910_93 双 soc 回归构建 + kernel 二进制/binary.json diff 为空为准 |

### 2.3 运行视图

**Host 侧调用流程**：

1. 调用 `aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize`：op_api 层完成参数校验（模式组合 / `V ≥ 128` / `labelSmoothing = 0` / dtype / shape）后调用注册的 tiling 入口；
2. tiling 入口按运行期平台架构（DAV_3510）分发至 A5 tiling：`MatmulApiTiling` 逐 GEMM 计算（fwd/dgrad/wgrad 共 3 份）+ 自研 vector/编排 tiling + workspace 动态计算，下发 tiling 数据与核数（运行期动态获取，禁止硬编码）；
3. 按 workspaceSize 申请 workspace，调用 `aclnnFusedLinearCrossEntropyLossGrad`，框架将 kernel 下发至 NPU stream 执行。

**Kernel 数据流——高性能模式**（`softmaxOptional` 非空）：

| 步骤 | 数据流 | 说明 |
| --- | --- | --- |
| 1. Vector 段 | GM `softmax[BT,V]`（FP32）→ UB（按 `[rb, cb]` 分块、TQue 双槽串行消费）；GM `grad[BT]`、`targetMask`（位图，仅读前 BT 个 bit）、`maskedTarget[BT]` → UB 行向量/标量辅助 buffer | UB 内完成：one-hot 行散射减先行（`targetMask` bit=0 范围内样本：在 `maskedTarget[i]` 位置减 1；bit=1 越界样本：不减）→ 行广播乘 grad 后行（乘序修订 v1.3：`U = (P − onehot·(1−maskBit))·grad`，减项随行乘 grad） |
| 2. U 物化 | UB U tile（FP16/BF16，TQue 双槽串行消费）→ GM workspace `U[BT,V]` | U dtype = input dtype；全量物化一次，供双反向 GEMM 共用，避免 `[BT,V]` 二次物化 |
| 3. dgradGemm（Cube） | GM `U[BT,V]` × GM `weight[V,H]`（K=V）→ L0C FP32 累加 → FP32→FP16/BF16 单次舍入 → GM `inputGradOut[BT,H]` | GEMM 由 `AscendC::Matmul` 承载（KFC 路径，用法组合 POC 待验证） |
| 4. wgradGemm（Cube） | GM `U^T[V,BT]`（`SetTensorA(U, isTransposeA=true)` 直接表达转置，零额外转置搬运）× GM `input[BT,H]`（K=BT 大 K 规约）→ L0C FP32 固定序累加 → 单次舍入 → GM `weightGradOut[V,H]` | K 维不跨核切分、禁用原子归约，满足确定性要求 |

**Kernel 数据流——省显存模式**（`softmaxOptional` 为空，在上述步骤 1 之前增加 prologue）：

| 步骤 | 数据流 | 说明 |
| --- | --- | --- |
| 0a. fwdGemm prologue（Cube） | GM `input[BT,H]` × GM `weight^T[H,V]` → logits tile `[BT_tile, V]`（FP32）→ GM workspace tile 双缓冲 | 按 BT-tile 分块产出，**不物化全量 logits**；与 Vector 段 tile 级流水衔接 |
| 0b. Vector 段前半 | workspace logits tile → UB → 减 `logitsMaxOptional[i]`（行广播）→ `Exp` → 除 `sumExpLogitsOptional[i]`（行广播） | softmax 重建为逐元素 + 行广播（max/sum 由上游 all-reduce 给定，禁止本地重算）；此后接 one-hot 散射减 → 行广播乘 grad → U 物化 → 双反向 GEMM（同高性能模式步骤 1~4；乘序修订 v1.3） |

**段间编排**：三段之间全核同步（softsync/SyncAll 类机制，具体形式由 §3 结合 POC P-3 定稿）；fwdGemm→Vector 按 BT-tile 流水。

**片上内存与 workspace 使用**：

| 存储层 | 容量（运行期动态获取，禁止硬编码） | 用途 |
| --- | --- | --- |
| UB | 248KB/核 | softmax/logits tile FP32（TQue 双槽串行消费）、U tile FP16/BF16（同）、行向量辅助（grad/logitsMax/sumExp/targetMask/maskedTarget + one-hot 标量修正 + 行系数 scratch），迭代三定稿 cb=1024 峰值 ≈ 196.4KB（逐项核算见 §3.9/§3.10） |
| L0C | 256KB/核 | 3 个 GEMM 的 C 面 FP32 累加（单 tile 内 K 循环固定序） |
| L1 | matmul tiling 自管（depthA1/depthB1） | GEMM A/B 分量缓存 |
| GM workspace | host GetWorkspaceSize 动态计算 | U 全量 `2·BT·V` 字节 + 省显存模式 logits tile 双缓冲 + 少量辅助；典型形态 BT=8192、V=16384 时 U ≈ 256MB |

**GM 输出写回**：`inputGradOut[BT,H]`（dgradGemm 直出）、`weightGradOut[V,H]`（wgradGemm 直出）。

**边界处理（数据流层面）**：BT=0 空 tensor——GEMM/Vector 计算跳过，`weightGradOut[V,H]` 直写全 0（对 0 行求和的数学结果），`inputGradOut` 为 `[0,H]` 空输出；BT 非 8 的倍数——位图仅读前 BT 个 bit，尾部 padding bit 不参与计算。

### 2.4 用户视图

**调用方式矩阵**（承接 REQUIREMENTS §3，不得引入未承诺入口）：

| 调用方式 | 是否支持 | 说明 |
| --- | --- | --- |
| ACLNN 调用（两段式） | ✅ | 基线唯一文档化调用方式，A5 与 A2/3 完全一致 |
| GE 图模式-静态 shape | 默认支持 | 随算子 registry 注册默认支持（默认口径，非本次开发验收项） |
| GE 图模式-动态 shape | 默认支持 | 同上 |
| torch_npu 单算子 | ❌ | 基线未提供，无需求 |
| torch.compile 入图 | ❌ | 基线未提供，无需求 |

**ACLNN 两段式调用**：

- 接口名遵循 aclnn 两段式通用形态：`aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize`（返回 workspaceSize 与 executor）+ `aclnnFusedLinearCrossEntropyLossGrad`（workspace + executor + stream 异步执行）；**C 原型与参数顺序以 `docs/aclnnFusedLinearCrossEntropyLossGrad.md` 为唯一权威**，本设计不重复抄录。
- 参数组成见 §2.1：5 必填输入 + `labelSmoothing`（host 标量，传 0）+ 3 可选输入 + 2 输出。
- 模式组合规则：高性能模式传有效 `softmaxOptional`（`logitsMaxOptional`/`sumExpLogitsOptional` 可为空指针）；省显存模式 `softmaxOptional` 传空指针，必须同时传有效 `logitsMaxOptional`、`sumExpLogitsOptional`，组合不满足报 161001。
- 调用伪代码（仅示意两段式流程）：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
// ① 获取 workspace 大小与 executor（参数顺序以基线 aclnn 文档原型为唯一权威）
aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
    grad, input, weight, targetMask, maskedTarget,
    labelSmoothing /* 传 0.0f */,
    logitsMaxOptional, sumExpLogitsOptional, softmaxOptional,
    inputGradOut, weightGradOut,
    &workspaceSize, &executor);
// ② 按 workspaceSize 申请 workspace 后，异步执行
aclnnFusedLinearCrossEntropyLossGrad(workspace, workspaceSize, executor, stream);
```

- 调用样例：`examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp`（A2/3 既有交付，A5 侧不修改；op_api 层零改动保证其对 A5 实现同样适用）。

**GE 图模式**：随 def 的 registry 注册默认支持静态/动态 shape；本次开发不交付独立 `op_graph/` 与 IR 定义（REQUIREMENTS §6）。

## 3. 实现方案

### 3.1 技术路径决策

技术路径选型直接承接 DESIGN_PREP.md §1.5 的路线结论（目标架构、触发条件、最终路线、选择依据），本节不重新决策。

| 项 | 结论 | 依据 |
|---|---|---|
| 目标架构 | Ascend 950PR / Ascend 950DT（目标设备实测 `Ascend950PR_958b`），编译宏架构 **DAV_3510**（`__NPU_ARCH__=3510`，构建短名 `ascend950`） | DESIGN_PREP §1.1；REQUIREMENTS §2 |
| 触发条件 | 目标架构为 DAV_3510 × 算子类型为 MatMul 类融合算子（Contraction 主导，非 vector 类）× 目标环境与构建体系均无 Blaze 源 | DESIGN_PREP §1.2/§1.3 |
| **最终路线（GEMM 段）** | **标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 路由 KFC 路径：`matmul_intf.h` L17-21 实测 `__NPU_ARCH__==3510 → impl/adv_api/detail/kfc/kernel_kfc.h`）承载全部 3 个 GEMM** | DESIGN_PREP §1.3 路线 C（证据 A-3/A-4/A-5） |
| **最终路线（Vector 段，迭代三定稿）** | **经典 MemBase 兼容 API（`AscendC::Exp`/`Div`/`Mul`/`Sub`/`DataCopy` 族）承载非 GEMM 链路**（softmax 重建、逐行 one-hot 散射减、广播乘、U 舍入物化）。**迭代三实证定稿**（probe_regbase_vector NPU A/B）：RegBase 同构重写（`__VEC_SCOPE__` VF 链 + PipeV2S/S2V 事件对）同 tile 劣化 +14~31%（固定进出/事件开销），RegBase 融合形态（B2）与 MemBase 持平（+2.0%，one-hot 位至多 1 ULP 容差内）——3510 MemBase 兼容层已被编译器充分 VF 化，显式 MicroAPI 重写无红利；**MemBase 定稿，B2 列为备选**（启用条件：需 UB 空间换 tile 扩档或将 exp/div 重建链做多算子 VF 融合） | DESIGN_PREP §1.4（npu-arch：DAV_3510 兼容 MemBase 风格；V-7/V-8/V-9 已验证存在）；probe_regbase_vector §3.1（A/B1/B2 全 case bitwise/容差通过 + 3 轮性能均值） |
| 编排形态 | 单一 kernel 入口（`__global__ __aicore__`），内部三段编排（省显存 prologue → Vector 段 → 双反向 GEMM），段间/stripe 间同步原语由 P-3 POC 定稿 | DESIGN_PREP §2.2 |
| Host 侧 | `matmul_tiling::MatmulApiTiling` ×3 + 自研 vector/stripe tiling 组合，plain struct 输出 | DESIGN_PREP §2.4（V-4/V-5 已验证） |
| 后备路线 | 直调 MMAD（`kernel_operator_mm_intf.h`，容器实测存在）：POC 失败或性能不达标时按迭代升级 | DESIGN_PREP §1.3 路线 B（V-11） |

**候选路线评估摘要**（完整证据链见 DESIGN_PREP §1.3 附录 A）：

| 路线 | 结论 | 关键依据 |
|---|---|---|
| A. Blaze/tensor_api | **不采纳（不可达）** | 容器 CANN 9.0.1 全树 `find *blaze*/*tensor_api*` 无结果；ops-nn-a5 构建体系 grep 零引用；Blaze 合同要求 `<project-root>/ops-tensor/` 源码根，工程与容器均不存在 |
| B. 直调 MMAD（CMCT 手写） | 后备 | 容器 `asc/include/basic_api/kernel_operator_mm_intf.h` 存在；仓内 950 纯 GEMM 旗舰算子走此路线；3 个 GEMM 全手写 + 确定性/尾块自管，工作量为路线 C 数倍 |
| C. 标准 `AscendC::Matmul` KFC + `MatmulApiTiling` | **最终路线** | 3510 明确路由 KFC；`SetTensorA(gm, isTransposeA)` 实测支持转置表达（wgrad 的 `U^T·input` 免物化转置）；K 维单 tile 固定序 FP32 L0C 累加天然满足 spec determinism |

**与 paradigm 路由表的关系说明**：`ascendc-tiling-design` 的 matmul 路由表对 DAV_3510 默认指向 Blaze/tensor_api 路径；但该路由的前提是目标环境存在 Blaze 源码/资产（Blaze skill 的 tiling-selection 合同亦要求以 Blaze 源码或 tiling 资产为起点，无源即 Blocking）。本算子目标环境（容器 CANN 9.0.1）与仓构建体系均无 Blaze 源，DESIGN_PREP 已按证据认识论否决；依据本节承接原则，未选择路线仅作备选说明，不覆盖最终路线。

**架构约束（路线落地的硬性前提）**：

- 确定性（spec `determinism` required）：两个反向 GEMM **只按 M/N 切多核、K 维不跨核切分**，单核内 K 循环固定序 FP32 L0C 累加；**禁用 `IterateAll/GetTensorC` 的 enAtomic 原子写回**（`enAtomic=0`）。M/N 切分下每个输出分片由唯一核计算，无跨核合并，确定性结构成立。
- 精度（spec `numerical_stability`）：省显存模式 exp 前减**给定的**全局行最大 `logitsMaxOptional`（all-reduce 结果，AP-004 禁止本地重算 max）；归一化除**给定的**全局行和 `sumExpLogitsOptional`（禁止本地重算 sum）；重建链全 FP32；GEMM 以 `accumulator_dtype=float32` 累加。
- 待验证前提（POC 闭合，DESIGN_PREP §1.6）：P-1（Matmul KFC 用法组合与 asc_opc 编译）、P-2（def 950 `ExtendCfgInfo` softsync 语义）、P-3（段间同步编排）。POC 失败即启动后备路线 B。

### 3.2 模板划分总览

依据 `dtype_policy`（4 组有效组合 = input_/weight/两输出 ∈ {FP16, BF16} × maskedTarget ∈ {INT64, INT32}）、双模式（`softmaxOptional` 判空分派）、`broadcast: none`（输入间无 shape 对齐广播，固定接口契约；算子内部的列方向扩展为 formula 内部行为，属纵向融合 Broadcast 范式的算子内部行广播——其合轴（DimensionCollapse）推导、场景判定与广播方式决策链留痕见 §3.5「行广播范式推导」，不构成输入间广播契约、不进入 TilingKey 维度）与边界条件规划模板划分。

spec `op.paradigm_groups` 仅含一条 `kind: fusion`（无 combination 分区），无 `op.paradigm_routing`，故不设范式路由分区列；模式分支即 FusedComposite 的语义分支（`semantic_cases: highPerformance / memorySaving`，对应省显存 prologue 的编译期裁剪）。

**TilingKey 划分（基线 8 = mode(2) × input dtype(2) × maskedTarget dtype(2)）**，KEY = mode×4 + inDtype×2 + idxDtype：

| TilingKey | 语义分支 | 触发条件（host tiling 判定） | dtype 覆盖 | shape 覆盖 | 存在原因 |
| --- | --- | --- | --- | --- | --- |
| 0 | 高性能 | softmaxOptional 非空 | fp16 + int64 | 全部（BT≥0、V≥128、H≥0，运行期 tiling 参数处理尾块） | 见下述"维度依据" |
| 1 | 高性能 | softmaxOptional 非空 | fp16 + int32 | 同上 | 同上 |
| 2 | 高性能 | softmaxOptional 非空 | bf16 + int64 | 同上 | 同上 |
| 3 | 高性能 | softmaxOptional 非空 | bf16 + int32 | 同上 | 同上 |
| 4 | 省显存 | softmaxOptional 为空（logitsMax/sumExp 必填） | fp16 + int64 | 同上 | 同上 |
| 5 | 省显存 | softmaxOptional 为空 | fp16 + int32 | 同上 | 同上 |
| 6 | 省显存 | softmaxOptional 为空 | bf16 + int64 | 同上 | 同上 |
| 7 | 省显存 | softmaxOptional 为空 | bf16 + int32 | 同上 | 同上 |

各维度说明：所有模板中 grad/logitsMax/sumExp/softmax 恒为 FP32、targetMask 恒为 UINT8（或 BOOL，见下）、labelSmoothing 恒为 host 标量（仅 0），不构成模板维度。

**维度依据**：

| 维度 | 取值 | 模板化 | 原因 |
| --- | --- | --- | --- |
| mode | highPerf / memSave | 是（2） | 省显存模式多 fwdGemm + softmax 重建 prologue；`if constexpr` 编译期裁剪，两模式模板二进制隔离（R-5 分支正确性） |
| input dtype | fp16 / bf16 | 是（2） | `Matmul<A_TYPE,B_TYPE,C_TYPE>` 与 U 物化 dtype 编译期确定（V-1）；输出跟随输入（spec `dtype_rule`） |
| maskedTarget dtype | int64 / int32 | 是（2） | `LocalTensor<TIdx>` 类型编译期确定；两 dtype 算术语义无差异（仅位宽读取与标量提取） |
| targetMask dtype | uint8 / bool | 否 | 同为 1 字节位图（LSB-first bit 解包），运行期统一处理；A2/3 binary.json 为 bool+uint8 双签名并存（8 bin），A5 def 950 块声明同集（D-3），kernel 不分模板 |
| 尾块/非对齐（V%vecVTile、BT%vecBtTile、stripe 尾、GEMM M/N 尾、维非 16 对齐） | — | 否 | 运行期 tiling 参数 + Matmul 内部 ND 对齐（`SetOrgShape`）+ `DataCopyPad` 字节粒度处理 |
| BT=0 / H=0 / V<128 / labelSmoothing≠0 / 可选输入组合非法 | — | 否 | BT=0、H=0 为 kernel 运行期短路路径；V<128 与 labelSmoothing≠0、可选输入组合非法由共享 op_api 参数校验拦截（161002/161001，A2/3 既有逻辑零改动，A5 自动继承） |

**TilingKey 数量定稿口径**：本节维持 DESIGN_PREP 基线 8。收敛选项（maskedTarget 统一按 int64 语义读取、int32 输入先零开销扩展，可降为 4）保留至 1.3R 评审裁定；若采纳收敛，TilingKey=4，PLAN.md `iteration_count` 由 3 同步调整为 2。本节后续内容按 8 规划。

模板分发机制：`ASCENDC_TPL_ARGS_DECL`（模板入参组合声明）+ 模板选择参数（`ASCENDC_TPL_SEL_PARAM`/`ASCENDC_TPL_SEL`/`ASCENDC_TPL_ARGS_SEL` 选择器族，`utils/tiling/template_argument.h`，V-6 已验证，仓 arch35 先例用法见 A-9），kernel 入口按选择器实例化 8 组模板并 `if constexpr` 分派；**全文禁用废弃宏 `TILING_KEY_IS` 与 `BEGIN_TILING_DATA_DEF`**（自研 tiling 数据一律 plain struct）。

### 3.3 TilingData 结构体

自研 tiling 数据为 plain struct（`alignas(8)`，仓 arch35 先例口径），组合引用 CANN 自有库结构 `optiling::TCubeTiling`（其 `BEGIN_TILING_DATA_DEF` 定义属 CANN 基建，仅消费不自研）：

```cpp
// op_kernel/arch35/flceg_tiling_data.h（自研 plain struct，禁用 BEGIN_TILING_DATA_DEF）
#pragma pack(push, 8)
struct alignas(8) FlcegTilingData {
    // ── 全局维度与模式 ──
    int64_t  bt;                // 样本数（spec BT ∈ [0, 2^63-1]，支持 BT=0 空 tensor）
    int64_t  v;                 // 本卡词表分片（spec V ≥ 128）
    int64_t  h;                 // 隐藏维（spec H ∈ [0, 2^63-1]，支持 H=0 空输出）
    uint32_t tilingKey;         // mode×inDtype×idxDtype（与模板选择一致）
    uint32_t mode;              // 0=高性能 1=省显存（运行期镜像）
    uint32_t blockDim;          // 实际参与核数（运行期动态获取，禁硬编码）
    // ── 段1：fwdGemm（省显存模式；stripe 局部 tiling）──
    optiling::TCubeTiling fwdT;  // SetShape(R, V, H)，transB=true；host 保证 singleCoreN % vecVTile == 0
    uint32_t stripeRows;        // R：stripe 行数（16 对齐、≥ vecBtTile 且为其整数倍，默认 128）
    uint32_t stripeCnt;         // ceil(BT / R)
    uint32_t stripeTailRows;    // 尾 stripe 行数
    uint32_t fwdMBlocksPerStripe; // ceil(R / fwdT.singleCoreM)
    // ── 段2：Vector ──
    uint32_t vecBtTile;          // 行方向 tile rb（默认 16；≤32：DAV_3510 2D strided 搬运 blockCount 隐式上限）
    uint32_t vecVTile;           // 列方向 tile cb（默认 512，host 自适应缩小；8/16 对齐保证 UB 行 32B 对齐）
    uint32_t vecColCnt;          // ceil(V / cb)
    uint32_t vecColTail;         // 尾列块有效长度
    // ── 段3：双反向 GEMM（全问题 tiling）──
    optiling::TCubeTiling dgradT; // SetShape(BT, H, V)：A=U(transA=false)、B=weight
    optiling::TCubeTiling wgradT; // SetShape(V, H, BT)：A=U(transA=true)、B=input
    uint32_t dgradBlockCnt;       // ceil(BT/dgradT.singleCoreM) × ceil(H/dgradT.singleCoreN)
    uint32_t wgradBlockCnt;       // ceil(V/wgradT.singleCoreM) × ceil(H/wgradT.singleCoreN)
    int32_t  dgradTailM, dgradTailN;
    int32_t  wgradTailM, wgradTailN;
    // ── workspace 布局 ──
    int64_t  wsUSize;             // U：BT×V×sizeof(inDtype)，32B 对齐
    int64_t  wsLogitsSize;        // 省显存：2×R×V×4B（stripe 双缓冲槽）；高性能模式为 0
};
#pragma pack(pop)
```

- 字段支撑能力覆盖：模板选择（tilingKey）、shape 推导（bt/v/h + 各 tile 计数）、tile 大小（R/rb/cb）、循环次数（stripeCnt/vecColCnt/blockCnt）、边界处理（stripeTailRows/vecColTail/TailM/TailN）、workspace/UB 规划（wsUSize/wsLogitsSize + tiling 内 depth/db 字段）。
- 尺寸预算：3×TCubeTiling（每份约 45 个 int32 字段 ≈ 190B，DESIGN_PREP §2.4 实测口径）≈ 570B + 标量区 ≈ 150B ≈ **720B ≤ 2048B**（共享注册 `max_tiling_data_size` 默认值；若 POC/构建发现注册值更小，按 DESIGN_PREP D-2 在同一注册语句调整 size，属最小注册修改口径）。
- kernel 侧加载：`GET_TILING_DATA` 宏（仓 arch35 先例 A-8 同款）加载到 stack-resident 变量；TCubeTiling 子结构以 stack 指针传给 `Matmul::Init`（api-matmul 反模式：TilingHeader 严禁经 UB/L1，否则 MPU address access invalid）。

### 3.4 Host 侧 Tiling 方案

Host tiling 实现位于新文件 `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp`（A5 独立目录，物理隔离）；共享 `op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp` 仅含运行期 soc 分发桩（`GetPlatformInfo→GetCurNpuArch()==DAV_3510 → return A5 入口`，非 #ifdef，D-1 决策点）。流程：

1. **输入读取（对应 spec.yaml 规则）**：从 `TilingContext` 读取输入 desc：`grad.shape[0]=BT`、`input.shape=[BT,H]`、`weight.shape=[V,H]`、`maskedTarget.shape[0]=BT`、`targetMask.numel×8≥BT`；dtype 组合校验对应 spec `dtype_policy`（4 组，op_api 已拦截非法组合）；属性 `labelSmoothing` 仅 0（op_api 已拦 161002）。
2. **模式判定**：依据 `TilingContext` 可选输入判空信息：`softmaxOptional` 非空 → highPerf（KEY 高 4 位 mode=0；此时 logitsMax/sumExp 被忽略，spec `composition` 注释口径）；为空 → memSave（mode=1，要求 logitsMax/sumExp 同时有效，op_api 已拦 161001 组合）。
3. **TilingKey 计算**：KEY = mode×4 + inDtype×2 + idxDtype（fp16=0/bf16=1；int64=0/int32=1），`SetTilingKey(KEY)`，与 kernel 侧 `ASCENDC_TPL_ARGS_DECL` 模板组合一一对应。
4. **平台参数获取（禁硬编码）**：`TilingContext::GetPlatformInfo()`（V-10）→ `platform_ascendc::PlatformAscendC` 获取 AIC/AIV 核数、`GetCoreMemSize(UB/L0C)`。核配比与 blockDim 组成按所选 KFC/MIX 组合要求（如 `KERNEL_TYPE_MIX_AIC_1_2`）由 P-1 POC 定稿，取值一律运行期获取。
5. **GEMM tiling ×3（`MatmulApiTiling`，V-4/V-5）**：
   - fwdT（仅 memSave）：`SetShape(R, V, H)` + 转置/精度配置（transB=true，A/B=input dtype，C=FP32）→ `GetTiling(fwdT)`；随后强制覆写 M/N/Ka/Kb（api-matmul 检查清单）；host 调整 `singleCoreN` 为 `vecVTile` 整数倍（多核切分扩展的收缩循环中保持 `ALIGNED_H=16` 对齐且不小于 `baseN`）。
   - dgradT：`SetShape(BT, H, V)`（transA=false，C=input dtype）；wgradT：`SetShape(V, H, BT)`（**transA=true**：A 逻辑形状 [V,BT]、物理存储为 U [BT,V]，`SetTensorA(gm, isTransposeA=true)` 直接表达，免物化转置）。
   - 每份 tiling 独立执行多核切分扩展：`totalBlock < AIC 核数` 时交替对半缩小 `singleCoreM/N`（保持 16 对齐、≥ baseM/baseN），同步刷新 `dgrad/wgradBlockCnt` 与尾块字段；`enAtomic` 路径不使用（确定性）。
 6. **Vector/stripe tiling（自研，迭代三性能定稿）**：`cb` 默认 **1024**（V 小于 1024 时取 `alignUp(min(V,1024),16)` 自适应，保证 FP32 行 8 元素/FP16 行 16 元素的 32B 对齐）；`rb=16`（≤32 约束）；`R` 默认 128（16 对齐、≥ rb 且为 rb 整数倍、满足 `2×R×V×4B` workspace 预算）。**cb=1024 实证依据**（probe_regbase_vector 全工作量口径——DB 预取链完整拷贝数据；SB 计时组缺列块拷贝不可比，迭代三复核更正）：16×1024 较 16×512 提速 ~3%（0.6824→0.6606ms），扩列 2048 无进一步收益（8×2048=0.6571ms 持平）；主线实测对比见 `tests/reports/iter3-perf-compare.md`。推导 `vecColCnt/vecColTail/stripeCnt/stripeTailRows/fwdMBlocksPerStripe`。**对齐分级对照（BC-7）**：Broadcast 范式按合轴后维数分级——OneDim 128B (CACHE_LINE) / 多维 256B (REPEAT)；本算子行广播合轴后为 2 维（§3.5「行广播范式推导」），分级取**多维档 256B (REPEAT)**，OneDim 128B 档不适用（无 OneDim 分支；行系数 1D 搬入为辅助数据路径，rbe×4B 以 32B 硬对齐保证即可）。32B 对齐是 DataCopy/UB 起址的硬约束下限（正确性边界），256B 分级是向量运算 REPEAT 满载的性能准则：主路径 `cb=1024` 下 FP32 行 4096B / FP16-BF16 行 2048B，均为 256B 整数倍，满足 REPEAT 分级；自适应缩小（V<1024，如 V=144 时 FP32 行 576B）与列尾块（cbe<cb，行 pitch pad 到 32B）为尾部路径，可能低于 256B——每问题至多一个尾列块，且以 32B 硬对齐保证搬运正确性，REPEAT 满载损失仅限尾部，按「主路径走 256B 性能分级、尾块走 32B 正确性下限」取舍，不在尾块强求 256B。
 7. **多核任务映射（负载均衡，P-1 定稿 + 穿刺定量实证）**：核心组（1 AIC + 2 AIV，MIX_AIC_1_2）为最小编排单元。省显存模式按 **wave 级编排**（见 §3.5 修订）：每 wave 的 fwd 块任务与两 stripe 槽的 vector tile 任务分别在全部 AIV 间**轮转分块**（task t → AIV 全局核号 t, t+aivStride, …）；高性能模式 vector 任务同款轮转；段3 任务 = `dgradBlockCnt + wgradBlockCnt` 的并集在全部 AIV 间**轮转分块**（每任务归属与 mIdx/nIdx 由 kernel 侧按计数推导，TilingData 只存计数与尾块）。**轮转映射实证**（probe_regbase_vector GEMM 实验，NPU 定量）：统一任务池下连续分块把单块耗时 2× 的 dgrad 块集中到少数核 → 核间负载失衡，实测 **+55.2% 劣化**（22.59 vs 14.54ms）；轮转映射把异构任务均匀撒到全部核，耗时 ≈ 两 GEMM 理论串行和，零失衡零气泡；launch=任务数的硬件调度形态额外 +31.7%（每 block Init 开销显性化），禁止在块数≫核数时使用。
8. **workspace 计算**：`wsUSize = alignUp(BT×V×sizeof(inDtype), 32)`；`wsLogitsSize = mode==memSave ? alignUp(2×R×V×4B, 32) : 0`。BT=0 时两者为 0（走清零短路路径）。
9. **序列化与下发**：`FlcegTilingData` 序列化到 device tiling buffer（blocking copy），校验 `sizeof(FlcegTilingData) ≤ max_tiling_data_size`（D-2）。
10. **注册与返回**：`SetTilingKey(KEY)`、`SetBlockDim(按核配比动态计算)`、`SetWorkspaceSize`；返回 tiling 成功。V<128/labelSmoothing≠0/可选输入组合非法不进入 tiling（共享 op_api 已拦截）。

**与 spec 的 shape/dtype 对应关系**：BT/V/H 全部取自输入 desc（不重新推导）；`inputGradOut.shape=(BT,H)`、`weightGradOut.shape=(V,H)`、两输出 dtype=input dtype 由 op_api infershape 保证（共享层零改动），tiling/kernel 不重复校验。非连续 Tensor：全部输入基线声明支持非连续（REQUIREMENTS §4.3.2），本设计按"GM 输入为连续 ND 布局"实现，非连续规整由共享 op_api 层承接（与 A2/3 行为一致、零改动继承）；共享层的具体规整策略（规整为连续 or 直传）列为待确认项（见完成报告），确认动作不改其行为。

### 3.5 Kernel 侧计算方案

kernel 入口与模板实例化（`op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp`）：

```cpp
// TilingKey/TPL 声明（op_kernel/arch35/flceg_tiling_key.h，引用 ascendc/host_api/tiling/template_argument.h）
ASCENDC_TPL_UINT_DECL(...)            // mode × inDtype × idxDtype 组合声明（8 组，A-9 先例形态）
ASCENDC_TPL_ARGS_DECL(FlcegKernel, MODE, T_IN, T_IDX, ...)  // 编译期 if constexpr 分派

__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(
    GM_ADDR grad, GM_ADDR input, GM_ADDR weight, GM_ADDR targetMask, GM_ADDR maskedTarget,
    GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional, GM_ADDR softmaxOptional,
    GM_ADDR inputGradOut, GM_ADDR weightGradOut, GM_ADDR workspace, GM_ADDR tiling)
```

参数序与 def/共享 op_api 声明一致（labelSmoothing 为 host 标量属性，不进 kernel 参数）。

**边界短路（与 spec `shape_constraints`/边界情况逐项一致）**：

| case | 判定 | 处理 |
| --- | --- | --- |
| H == 0 | input 第 2 维为 0 | inputGradOut `[BT,0]`、weightGradOut `[V,0]` 均无元素，两角色直接 return |
| BT == 0 | grad 第 1 维为 0 | inputGradOut `[0,H]` 空；weightGradOut `[V,H]` 为对 0 行求和 = **全 0**：全部 AIV 分块清零 weightGradOut（`Duplicate(0)` + `DataCopyPad` 循环写出）后 return，GEMM/Vector 段全部跳过 |
| V < 128 / labelSmoothing≠0 / 可选输入组合非法 | — | 共享 op_api 已拦（161002/161001），kernel 不再处理（防御性 assert 可选） |
| BT 非 8 倍数 | 位图打包 | targetMask 为 LSB-first 位图、尾部 padding bit 置 1（上游契约）；kernel **只读取前 BT 个 bit**（行索引 i<BT 才访问），padding bit 永不读取 |
| NaN 传播 | 输入含 NaN | FP 运算自然传播，不做任何抑制/特判（spec extreme_inputs 口径，ST 覆盖） |

**角色与段编排**：kernel 以 Mix 形态在同一二进制内含 AIC（Cube）与 AIV（Vector）角色，编译期 `ASCEND_IS_AIC`/`ASCEND_IS_AIV` 分支隔离（api-crosscore-sync 口径；核配比与 KFC 类选择为 P-1 项）。同步设计（**迭代二修订：原 CrossCore flag 握手形态在 KFC 模型下不可实现，落地为 wave 级编排**）：

- **省显存 wave 级编排（落地形态，替代原 stripe 级 flag 握手）**：KFC 编程模型下 AIC 分区在 `REGIST_MATMUL_OBJ` 宏内进 KfcServer 服务循环、无用户态代码，原设计「AIC 产出 stripe 后 Set ready flag → AIV Wait」的 CrossCore 握手无 AIC 侧挂载点。落地形态：logits 双缓冲槽（slot = stripe%2，2×[R,V] FP32，不物化全量 [BT,V] logits）按 wave 推进——每 wave 由 AIV client 轮转驱动本 wave 两 stripe 的 fwdGemm 块（`IterateAll` sync=true 保证逐请求 fixpipe 完成 GM 可见）→ `SyncAll()`（AIV 全核，槽全量就绪）→ AIV 消费两槽（softmax 重建 + U 物化，tile 轮转分块）→ `SyncAll()`（消费完毕、槽可复用；末 wave 兼作段2→段3 屏障）。wave 循环内 SyncAll 为 KFC 约束下的正确性编排；跨 wave 生产/消费重叠（细粒度流水）经穿刺实证不采纳（§4.2 修订）。
- **段2→段3 唯一一次全参与屏障**：U 全量物化完成后、段3 读 U 前，一次 `SyncAll()`（P-3 定稿：KFC 模型下 AIC 已在服务循环内，取 AIV-only 屏障；AIV 侧 tile 级 outQue DeQue 已保证自身 MTE3 排空）。
- ~~flagId 分配：自定义通道取 {8,9,10}~~（wave 级编排下无自定义 flag 通道需求，保留区规则仅作后续扩展参考）。

**段1：省显存 prologue（仅 mode=memSave，AIC 服务循环承载）**——`logits = input·weight^T` 重算，按 stripe 流式产出、**不物化全量 [BT,V] logits**（**迭代二修订：落地为 wave 级编排**，AIV client 驱动，AIC 侧 KfcServer 按请求服务）：

对每个 wave w（消费 stripe 对 `{2w, 2w+1}`，槽 slot = stripe%2；尾 stripe 行数 stripeTailRows）：

1. AIV client 轮转分块驱动本 wave 两 stripe 的全部 fwd 块任务（`for t = aivGlobalIdx; t < totalBlocks; t += aivStride`）：`SetSingleShape(curM, curN, H)`（尾块用 min(sc, 剩余行) / curN 泛化）→ `SetTensorA(inputGm + 行偏移, false)` → `SetTensorB(weightGm + n0·H, true)`（transB=true 列切片表达 `weight^T`，物理行 [n0, n0+curN)）→ `IterateAll(logitsSlot[s%2] + 列偏移, /*enAtomic=*/0)`（C=FP32 直写 GM workspace；`IterateAll` sync=true 保证逐请求 fixpipe 完成 GM 可见）。
2. `SyncAll()`（AIV 全核）：两槽全量就绪，段2 可消费。
3. （段2 消费两槽后）`SyncAll()`：消费完毕、槽可复用；末 wave 兼作段2→段3 屏障。

**行广播范式推导（Broadcast 范式公共前置：BC-2 合轴（DimensionCollapse）→ BC-3 场景判定 → BC-4 广播方式决策链）**：

本算子 `broadcast: none` 仅约束输入间无 shape 对齐广播契约（§3.2）；Vector 段公式内含算子内部行广播对（广播轴均为轴 1/V 维）：两模式公共 2 处——`P[BT,V] × grad[:,None]`、`onehot[BT,V] × (1−maskBit)[:,None]`（spec composition `updateScale` 原语）；省显存模式另有 2 处——`logitsR[BT,V] − logitsMax[:,None]`（`shiftSub`）、`expLogits[BT,V] ÷ sumExp[:,None]`（`normDiv`）。4 处广播对同构（满维侧 [BT,V] × 行系数侧 [BT,1]），按 broadcast/patterns.md「合轴（DimensionCollapse）」执行公共前置推导：

① **补维**：行系数物理输入 rank=1（[BT]），spec formula 显式以 `reshape(BT, 1)` / `unsqueeze(-1)` 在**末位（轴 1）补 1**（`grad.reshape(BT,1)`、`logitsMaxOptional.reshape(BT,1)`、`sumExpLogitsOptional.reshape(BT,1)`、`(1.0 − maskBit).reshape(BT,1)`），补维方向由公式语义锁定（区别于 broadcast 输入对齐场景"维度不足左侧补 1"的默认规则），广播轴即补出的末维；满维侧不补维。

② **标记广播轴 flag**（记号沿 patterns.md：2 输入，bit0=y 行系数侧、bit1=x 满维侧，输入在该轴 dim=1 → 对应 bit 置 1）：轴 0：x=BT≠1、y=BT≠1 → flag=00；轴 1：x=V≠1（V≥128 恒成立）、y=1 → flag=01（y 需要广播）。（BT=1 时轴 0 双侧 dim=1、BT=0 走短路路径，均不改变下方 stride 表结论。）

③ **合并相邻同 flag 轴**：轴 0 flag=00 ≠ 轴 1 flag=01 → 不合并，合轴后保持 2 维 [BT,V]。

④ **计算 stride**（从右到左累乘，广播轴 stride 置 0）：满维侧与输出按连续 [BT,V] 布局 strides=[V,1]；行系数侧物理数据为 BT 个连续元素，补维后 [BT,1]：最内轴 strides[1]=1，因轴 1 广播（dim=1 而输出 dim=V>1）置 0；strides[0]=物理内层乘积=1 → 行系数 strides=**[1, 0]**（y[i,j] = data[i·1 + j·0] = data[i]，行 i 全列共享第 i 个系数，与公式语义一致）。

**合轴后输入输出 shape/stride 表**（4 处广播对共用，行系数侧完全一致）：

| 角色 | 张量 | 合轴后 shape | strides | 广播轴 |
| --- | --- | --- | --- | --- |
| 满维侧 x | P（softmaxOptional 或 pRebuilt）/ logitsR / expLogits / onehot | [BT, V] | [V, 1] | 无 |
| 行系数侧 y | grad / logitsMaxOptional / sumExpLogitsOptional / (1−maskBit) | [BT, 1] | **[1, 0]** | 轴 1（stride=0） |
| 输出 | logitsShifted / pRebuilt / u | [BT, V] | [V, 1] | 无 |

该表即 §3.5 步骤 4/5 / §3.6 中「stride-0 广播形态」的推导来源（轴 1 stride=0 为合轴规则 ④ 的产物）；onehot 满维侧在实现中不物化构造（以逐行 1 元素散射减等价落地，见步骤 4），不改变本推导结论。

**场景判定流程（BC-3 Step 0/Step 1）落地结论**：

- **Step 0**（合轴后维数判定）：合轴后 dims=2（[BT,V]）≠ 1 维 → **非 OneDim 分支**（多维分支）。
- **Step 1**（DAV_3510 → 广播发生阶段判定）：
  - **GM→UB 搬入阶段？否（基线）**：行系数以真实 [BT] 数据按 tile 行区间批量搬入 UB（下文段 2 步骤 2 的 1D `DataCopyPad`，每批 rbe 个元素），搬入过程不做 stride=0 硬件广播展开；满维侧（softmax/logits tile）亦为真实数据 2D 搬入。
  - **UB 内部广播？是（基线）**：行系数在 UB 内逐行标量读取（`LocalTensor::GetValue`，每行 1 次）后作为标量系数参与行宽 cbe 的向量运算，广播扩展发生在 **UB 内部计算阶段**（标量读取后沿行展开）。
  - **判定结论**：基线广播发生阶段 = **UB 内部**，承载机制 = 标量变体（无数据广播物化展开）；范式为该阶段指向的动态 UB Broadcast 动态接口（rank 1~9，本算子合轴后 2 维满足 rank 约束），仅当优化迭代将行系数物化为广播数据时启用（§3.7 待验证条目）。

**DAV_3510 广播方式决策链（BC-4）逐级套用**——判定对象为「需要广播的输入」= 行系数（grad/logitsMax/sumExp/(1−maskBit)，dtype=FP32，广播轴=尾轴/轴 1）：

| 优先级 | 决策链条件 | 本算子套用 | 结论 |
| --- | --- | --- | --- |
| 1 | 用户强制指定 NDDMA 或 UB BRC | REQUIREMENTS/spec 均无广播机制强制约束 | 不触发 |
| 2 | NLast 场景（尾轴不需广播 stride≠0、非尾轴需广播 stride=0）且尾轴 ≥ dcache/2 → UB BRC | 本算子恰好相反：**广播轴=尾轴**（轴 1，stride=0），非尾轴（轴 0）不需广播 → 非 NLast | 不命中 |
| 3 | dtype INT8/FP16/BF16 且尾轴 32B 对齐 → UB BRC | 行系数 dtype=FP32（spec dtype_policy：grad/logitsMax/sumExp 恒 FP32），不满足 BRC dtype 前置 | 不命中 |
| 4 | 其他 → NDDMA | 形式落入本级；但 NDDMA 为 GM→UB 搬入阶段硬件广播，与 Step 1 阶段判定（UB 内部）不符，且基线每行仅 1 个系数、无数据展开需求 | 基线 **N/A** |

**决策链路由结论留痕**：基线 = 标量变体（下文段 2 步骤 3/4），逐级套用后**不触发任何硬件广播路径**——优先级 2/3 前置不满足（非 NLast、dtype FP32），优先级 4 的 NDDMA 与阶段判定（UB 内部）不符且无数据展开需求，基线按标量变体承载（标量访问频率符合 scalar-access 白名单：每 512 元素行 1 次、<2%）。优化候选启用时的决策链定位：若以 GM→UB 阶段 stride=0 广播搬入行系数 → 按链落**优先级 4 → NDDMA**（`MultiCopyParams`/`DataCopy<T,5,config>`，§3.7 待验证）；若在 UB 内部将行系数物化为广播数据 → **BC-3 阶段判定直接指向动态 UB Broadcast**（rank 1~9，不经决策链）。两者均维持「待验证/优化候选」状态，不改变基线实现选型。

**段2：Vector 段（两模式共享，AIV 角色）**——产出 `U = (P − (1−maskBit)[:,None]·onehot(maskedTarget))·grad[:,None]`（one-hot 散射减先行、整行乘 grad 后行；乘序修订 v1.3）并物化到 GM workspace U（dtype = input dtype）：

对组内本核的每个 vector tile（行块 `[r0, r0+rbe)`（rbe = rb 或行尾）、列块 `[c0, c0+cbe)`（cbe = cb 或 vecColTail））：

1. **wave 门控**（memSave）：本 tile 所属 wave 的前置 `SyncAll()`（段1 侧）已在 wave 循环内完成，槽数据全量就绪，无需 tile 级握手（迭代二 wave 级编排，替代原 stripe ready-flag 门控）。
2. **批量搬入**（多行一次 2D `DataCopyPad`，blockCount=rbe≤32，遵守 DAV_3510 2D strided 搬运行数隐式上限）：
   - in tile（FP32）：memSave ← workspace logits slot（行距 `(V−cbe)×4B` 字节 srcStride）；highPerf ← `softmaxOptional` GM 直读（同款行距）。blockLen = `cbe×4B` 字节粒度；UB 侧行 pitch 对齐到 32B（尾块 pad），dstStride 为 pad 差的 32B 块数。**GM 侧仅要求元素类型对齐**，任意 V 的行起点合法（api-datacopy 实测口径）。
   - 行向量辅助（每 tile 各一次 1D 搬入）：`grad[r0..r0+rbe)`、（memSave）`logitsMax`/`sumExpLogits`、`maskedTarget[r0..)`、`targetMask` 覆盖行区间所需字节段。
3. **P 来源**：
   - memSave（FP32 重建链，逐行执行）：`shifted_i = Sub(logits行_i, max_i)`（减**给定**全局行最大，AP-004）→ `e_i = Exp(shifted_i)`（max-shift 后 ≤0，结果 ∈ (0,1]）→ `p_i = Div(e_i, sum_i)`（除**给定**全局行和）。行系数（max_i/sum_i/grad_i）为每行一次的 UB 标量读取（`LocalTensor::GetValue`）：访问频率为每 512 元素行 1 次，占向量工作量 <2%，符合 scalar-access 白名单的频率判据（数据已批量搬入 UB，规避 GM 侧 GetValue 黑名单）——「标量读取后在 UB 内沿行广播」即 BC-3 场景判定的基线承载形态（见本节「行广播范式推导」）。
   - highPerf：`p_i = softmax行_i` **按值原样消费**（不再归一化/再稳定化，spec 消费语义注意）。
4. **one-hot 行散射减先行（每行 1 元素；乘序修订 v1.3——减法作用于 P，先于行乘 grad）**：逐行 i：`idx_i = clamp(GetValue(idxUB,i), 0, V−1)`（与 formula 的 `np.clip` 对齐；上游契约保证 ∈[0,V)）→ `bit_i = (GetValue(maskUB, i>>3) >> (i&7)) & 1`（LSB-first 解包，spec §11 位图口径）→ `upd_i = 1.0f − bit_i`（范围内 bit=0 → upd=1 在目标位减 1；越界 bit=1 → upd=0 本卡不减）→ 若 `idx_i ∈ [c0, c0+cbe)`：对 UB 上 FP32 P tile 的 `i×pitch + (idx_i−c0)` 位置做 1 元素减写（`SetValue`）。**1 元素定位写为结构性例外**：one-hot 位置由运行期索引决定，无等价向量化路径（构造 one-hot 需 arange+compare+select 全新 API 链，pass 数更多；同 api-scalar-access #16 的"无向量化路径"论证），每行仅 1 次、非逐元素。
5. **行广播乘 grad 后行**：逐行 `u_i = Mul(p_i, grad_i)`（FP32；操作对象为步骤 4 已减过的行——减项随行乘 grad，对齐库上权威乘序 `U = (P − onehot·(1−maskBit))·grad`。行系数侧合轴后 strides=[1,0]——「stride-0 广播形态」即合轴规则 ④ 广播轴 stride 置 0 的产物，推导见本节「行广播范式推导」；基线以标量变体向量算子承载，数据广播形态与 BC-4 决策链路由结论见 §3.6）。
6. **U 舍入物化**：整块向量 `Cast`（FP32→input dtype，就近舍入）→ out tile；2D `DataCopyPad` 写出 U 分片（GM dstStride=`(V−cbe)×2B` 字节，UB 侧 pad 差/32B 块；UB 写出侧起址 32B 对齐由行 pitch 保证）。
7. （memSave）本 wave 组内全部 tile 完成、slot 数据读毕 → wave 尾 `SyncAll()` 放行槽复用（迭代二 wave 级编排，替代原回压 flag Set）。

**段3：双反向 GEMM（AIC 服务循环承载，AIV client 驱动）**——U 全量物化后（全参与屏障放行）执行统一任务映射（`dgradBlockCnt + wgradBlockCnt` 并集，**轮转分块**（P-1 定稿；穿刺定量实证：统一任务池连续分块把单块耗时 2× 的 dgrad 块集中到少数核，劣化 +55.2%；轮转映射均匀撒核零失衡），无跨核依赖）：

- dgrad 任务（t < dgradBlockCnt，mIdx/nIdx 由计数推导）：`SetSingleShape(curM_d, curN_d, V)` → `SetTensorA(uGm + mIdx 行偏移, false)` → `SetTensorB(weightGm, false)` → `IterateAll(inputGradGm + 偏移, 0)`。
- wgrad 任务：`SetSingleShape(curM_w, curN_w, BT)` → `SetTensorA(uGm, /*isTransposeA=*/true)`（物理 U [BT,V] 上表达逻辑 `U^T` [V,BT]）→ `SetTensorB(inputGm, false)` → `IterateAll(weightGradGm + 偏移, 0)`。K=BT 大 K 规约在单核内以固定序 FP32 L0C 累加完成。
- 尾块：`curM/curN` 按尾核尾块规则取 `dgradTailM/N`、`wgradTailM/N`；K 维不跨核，无 K 尾合并。
- 两 GEMM 的 `isTrans` 标志与 `MatmulType<..., IS_TRANS>` 模板参数严格一致（api-matmul 转置一致性检查项）；`End()` 收尾。

**数值语义合规点（对照 spec `numerical_stability`/`math_semantics`）**：

1. 重建链（logits 重算 C=FP32、max-shift 减、exp、除）全 FP32 ✓；高性能模式 P 直通 ✓。
2. 两个 GEMM 以 FP32（`accumulator_dtype`）在 L0C 累加，输出 fixpipe 到 FP16/BF16 **单次舍入** ✓。
3. **U 物化舍入声明**：U 物化为 input dtype（FP16/BF16）相对 spec formula 的 FP32 `u` 引入一次中间舍入。依据：DAV_3510 Cube 原生 MMAD 仅支持 FP16/BF16 操作数（FP32 累加），FP32 的 U 无法直接进入 Cube（硬件实在论）；该舍入发生在 FP32 计算链之后、FP32 GEMM 累加之前，单元素相对误差 ~2^-8 量级（BF16 尾数 7bit）/~2^-11（FP16 尾数 10bit），处于 ops-precision-standard 混合容差（REQUIREMENTS §4.5：bf16 atol 1.0 / fp16 atol 0.1 量级）内；A2/3 基线同等硬件约束下口径一致。**该点提请 1.3R 评审裁定**：若评审判定违反 AP-007"输出前仅做一次舍入"的字面口径，需回 spec-generation 修订该条（现路线内无消除手段；FP32 操作数路径不存在，hi/lo 拆分双 GEMM 被评估为容差体制下不必要且成本翻倍，不采纳）。
4. FP16 U 的值域上界：|u| ≤ max|grad|+1（p ≤ 1、one-hot 项 ≤ 1），|grad|+1 ≲ 65504 时 FP16 可精确表达；超界 grad 的边界行为由 ST 按 spec extreme_inputs 用例对齐（风险 R-2 承接，见 §5）。

**尾块/边界汇总**：stripe 尾（stripeTailRows）、vector 行尾（rbe<rb）、vector 列尾（cbe<cb，UB 行 pitch pad 到 32B）、GEMM M/N 尾（SetSingleShape + mBaseTail/nBaseTail 规则）、维非 16 对齐（Matmul `SetOrgShape` 内部 ND 对齐 + DataCopyPad 字节粒度，3510 KFC 非对齐支持面并入 P-1，ST 覆盖非对齐 V/BT/H 用例）。

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名（要点） | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| TilingKey 模板分发 | `ASCENDC_TPL_ARGS_DECL` + 模板选择器（`ASCENDC_TPL_SEL_PARAM`/`ASCENDC_TPL_SEL` 族） | 选择器组合实例化 + `if constexpr` | 已验证（V-6，3510 容器头文件实测） | — | 禁用 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`；仓先例 A-9 | 无（机制唯一） |
| Host GEMM tiling ×3 | `matmul_tiling::MatmulApiTiling` | `SetShape(m,n,k)`、`GetTiling(TCubeTiling&)`、`SetMatmulConfigParams` | 已验证（V-4/V-5） | A/B fp16/bf16 | GetTiling 后强制覆写 M/N/Ka/Kb；totalBlock<核数时按 ALIGNED_H=16 缩 singleCoreM/N 且 ≥ baseM/baseN；fwdT.singleCoreN 对齐 vecVTile | 自研 tiling（不采纳，违反复用原则） |
| fwdGemm（logits 重算） | `AscendC::Matmul`：`SetTensorA(gm,false)`/`SetTensorB(gm,true)`/`SetSingleShape`/`IterateAll(gm,0)`/`End` | 转置经 isTranspose 标志表达 | KFC 路由已验证（A-3）；用法组合待验证（P-1） | A/B=fp16/bf16，**C=fp32**（POC 确认支持面） | enAtomic=0；`SetOrgShape` 用对齐后维度；C=FP32 直写 workspace | 直调 MMAD（路线 B 备份，V-11） |
| dgradGemm | 同上（`SetTensorA(U,false)`+`SetTensorB(weight,false)`） | M=BT,N=H,K=V | 同上 | C=fp16/bf16 | K=V 单核固定序累加 | 同上 |
| wgradGemm | 同上（`SetTensorA(U,true)`+`SetTensorB(input,false)`） | M=V,N=H,K=BT，isTransposeA=true | SetTensorA 转置签名已验证（A-4） | 同上 | K=BT 大 K：K 维不跨核、固定序 FP32 L0C 累加；转置标志与 `MatmulType::IS_TRANS` 模板参数一致 | 同上 |
| softmax 重建 exp | `AscendC::Exp(dst, src, mask, ...)` | LocalTensor 系，mask 形态 | 已验证（V-7） | fp32 | exp 前已减给定全局 max（AP-004：禁本地重算） | 无 |
| 归一化除 | `AscendC::Div` | 二元向量除（含标量变体族） | 已验证（V-8） | fp32 | 除给定全局 sum（禁本地重算 sum） | 无 |
| 行广播乘/减 | `AscendC::Mul`/`Sub`（标量变体或 stride-0 广播形态） | LocalTensor 系 | 族已验证存在（V-9）；标量变体/stride-0 形态**待验证** | fp32 | 每行 1 次标量系数（频率判据见 §3.5）；合轴/场景判定/BC-4 决策链结论见 §3.5「行广播范式推导」（基线不触发硬件广播路径：非 NLast、系数 FP32 不满足 BRC dtype 前置、广播在 UB 内部由标量变体承载） | 动态 UB `Broadcast`（待验证，优化；BC-3 阶段判定指向的 UB 内部分支）/ NDDMA stride=0 搬入广播（待验证，优化；BC-4 优先级 4 路由落点）/ RegBase `DIST_BRC`（迭代优化） |
| U 舍入物化 | `AscendC::Cast`（FP32→FP16/BF16 向量舍入） | 整块向量转换 | **待验证**（新 API，basic_api 层） | fp32→fp16/bf16 | AR-4：禁元素级标量 cast 漏斗，一律 vector Cast | 无（必需步骤） |
| one-hot 散射修正 | `LocalTensor::GetValue`/`SetValue`（1 元素定位减写）+ 位图标量读取 | 行内偏移写 | **待验证**（新 API，basic_api 层） | fp32/int64/int32/uint8 | GM 侧 GetValue 黑名单已规避（先批量搬 UB）；1 元素定位写为结构性例外（§3.5 论证） | compare+select 全向量化 one-hot（需 arange/compare/select 新 API 链，pass 更多，不采纳） |
| GM↔UB 搬运 | `DataCopy(dst,src,count)` / `DataCopyPad`（`DataCopyExtParams` 2D blockCount+stride，统一 Ext 版本） | blockLen 字节粒度；GM 侧 stride 字节、UB 侧 stride 32B 块 | 族已验证存在（V-9）；具体形态随 POC | fp32/fp16/bf16/int64/int32/uint8 | `DataCopy(count)` 需 32B 对齐否则静默截断；UB 侧起址必须 32B 对齐（GM 侧元素对齐即可）；blockCount≤4095；**DAV_3510 2D strided 搬运 blockCount 隐式上限 ~29-32 行（静默丢行）→ rb=16 且 host 钳制**；逐 tile 批量一次 flag 配对 | NDDMA 5 维搬运（待验证，优化） |
| 行向量批搬入 | `DataCopyPad` blockCount 模式（grad/max/sum/idx/mask） | 一批多行一次搬运 | 同上 | 同上 | 遵守"多行一次 2D 搬运、一批一次 Set/Wait flag"纪律（api-datacopy） | 无 |
| 段间/stripe 同步 | **落地（迭代二定稿）**：wave 级编排 + `SyncAll()`（AIV 全核，默认 isAIVOnly=true）；KFC 模型下 AIC 在服务循环内、无用户态 flag 挂载点 | 每段一次全核屏障 | **已验证（P-3 闭合，迭代一/二 ST 21/21）** | — | 段2→段3 屏障在 KFC 模型下取 AIV-only（AIC 侧由 KfcServer 请求序隐式同步）；原 `CrossCoreSetFlag/WaitFlag` 形态不可实现，保留区规则仅作后续扩展参考 | def 级 `softsync.flag`（P-2 先例：gemm_v3 950；本算子未采用 def 级配置） |
| BT=0 清零路径 | `AscendC::Duplicate(0)` + `DataCopyPad` | 分块清零写出 | Duplicate **待验证**（新 API） | fp16/bf16 | weightGradOut 全量清零；分块循环 | 向量全零构造 + 写出 |
| Host 平台参数 | `TilingContext::GetPlatformInfo()` → `PlatformAscendC`（`GetCoreNumAiv/Aic`、`GetCoreMemSize`） | 运行期获取 | 已验证（V-10） | — | 核数/UB/L0C 禁硬编码（950PR 形态差异 28/32 核） | 无 |
| tiling 加载 | `GET_TILING_DATA` | GM→stack | 已验证存在（仓 arch35 先例 A-8） | — | tiling 元数据严禁经 UB/L1（api-matmul 反模式） | 手写 GM→stack 循环（同语义，先例已含宏） |

### 3.7 API 验证记录

本表全部"已验证"条目来自 DESIGN_PREP.md §3 API 验证记录（容器 w30038782 / CANN 9.0.1 实测，附录 A 摘录）；"待验证"条目为本节 API 映射缺口，已在完成报告中上报，**禁止在验证闭合前按已验证使用**。

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `AscendC::Matmul`（matmul_intf.h） | `$CANN/x86_64-linux/asc/include/adv_api/matmul/matmul_intf.h` | 存在；L17-21：`__NPU_ARCH__==2201\|\|3510 → kfc/kernel_kfc.h` | 已验证存在；**用法组合待验证（P-1 POC）** | SPLIT_CORE_CUBE/SPLIT_CORE_VEC/ASCENDC_MATMUL_AICORE 宏组合 → MatmulImpl/MatmulClient/MatmulServiceAux 选择（L28-120） |
| `SetTensorA`/`SetTensorB` | `asc/impl/adv_api/detail/matmul/matmul_impl_base.h` L103-115 | `SetTensorA(const GlobalTensor<SrcAT>&, bool isTransposeA=false)` 及 LocalTensor/标量重载 | **已验证** | wgrad 转置表达依据（A-4） |
| `IterateAll`/`Iterate`/`SetBias`/`End` | 同上 impl 目录（matmul_impl.h L61-130） | 存在 | 已验证存在；细粒度 Iterate 调用面待 POC | **enAtomic 禁用**（确定性） |
| `matmul_tiling::MatmulApiTiling` | `asc/include/tiling/matrix/matmul_tiling(.h/_base.h)` | `SetShape(m,n,k)`/`GetTiling(TCubeTiling&)`/`SetMatmulConfigParams`/`SetFinalTiling` | **已验证** | CANN 9.x 形态，无 8.x 的 SetATile/SetBTile（A-5） |
| `optiling::TCubeTiling` | `asc/include/tiling/matrix/matmul_tilingdata.h` | 字段 M/N/Ka/Kb/singleCore*/base*/depthA1,B1/step*/dbL0*/share*（CANN 自有基建，我方仅消费） | **已验证** | — |
| `ASCENDC_TPL_*` 模板参数机制 | `asc/include/utils/tiling/template_argument.h` | UINT/FORMAT/BOOL/TILING_STRUCT/KERNEL_TYPE/DETERMINISTIC/SHARED_KERNEL_TYPE 选择器族 | **已验证** | 仓先例 `loss/cross_entropy_loss_grad/op_kernel/arch35/*_tiling_key.h`（A-9） |
| `AscendC::Exp` | `asc/include/basic_api/kernel_operator_vec_unary_intf.h` L86 | `Exp(const LocalTensor<T>&, const LocalTensor<T>&, uint64_t mask[], ...)` | **已验证** | — |
| `AscendC::Div` | `asc/include/basic_api/kernel_operator_vec_binary_intf.h` | 二元向量除；`kernel_operator_vec_binary_scalar_intf.h`（标量变体族文件）存在 | **已验证**（Div 主体）；标量变体族中 Mul/Sub 待确认 | — |
| `AscendC::Mul`/`Sub` 及 DataCopy 族 | `kernel_operator_vec_binary_intf.h` 等 basic_api 层 | 存在（仓 arch35 kernel 普遍使用） | **已验证存在**（族） | 广播经行向量复制/标量系数形态实现（本节 §3.5 细化） |
| `TilingContext::GetPlatformInfo` | `$CANN/include/exe_graph/runtime/tiling_context.h` L438 | `fe::PlatFormInfos* GetPlatformInfo() const` | **已验证** | 平台参数运行期获取（A-10） |
| `kernel_operator_mm_intf.h`（直调 MMAD） | `asc/include/basic_api/` | 存在 | 已验证存在 | 后备路线 B 专用（V-11） |
| `__VEC_SCOPE__`（RegBase 域） | 仓内 `loss/cross_entropy_loss_grad/op_kernel/arch35/*.h` | 存在 | 已验证存在 | Vector 段性能备选（V-12） |
| Softmax 归约类高阶 API | `asc/include/adv_api/softmax/` | 存在 | 不需要 | max/sum 由上游给定，AP-004 禁本地重算（V-13） |
| `AscendC::Cast`（FP32→FP16/BF16） | basic_api 向量类型转换层 | 未单独实测 | **待验证** | U 物化必需；随 P-1 POC 批次容器实测签名与 round mode |
| `LocalTensor::GetValue`/`SetValue` | basic_api 通用 tensor 层 | 未单独实测 | **待验证** | 行系数读取 + 1 元素定位写；GM 侧同名接口为黑名单（已规避） |
| `AscendC::Duplicate` | basic_api 向量填充层 | 未单独实测 | **待验证** | BT=0 清零路径 |
| `Mul`/`Sub`/`Div` 标量变体 | `kernel_operator_vec_binary_scalar_intf.h` | 文件存在（A-7 备注）；逐 op 待确认 | **待验证** | 行广播乘/减基线机制之一 |
| 动态 UB `Broadcast`/`GetBroadcastTilingInfo` | skill 参考 `ascendc-tiling-design/references/broadcast/dynamic-ub-broadcast.md`（DAV_3510 专用，rank 1~9，无对齐限制） | skill 文档有 API 语义；容器实测未做 | **待验证** | 行广播优化候选；BC-3 阶段判定（§3.5）指向的 UB 内部广播分支（合轴后 2 维 ⊆ rank 1~9） |
| NDDMA `MultiCopyParams`/`DataCopy<T,5,config>` | skill 参考 `.../broadcast/nddma-broadcast.md`（DAV_3510，GM→UB stride=0 硬件广播，最大 5 维） | 同上 | **待验证** | 广播/多维搬运优化候选；BC-4 决策链（§3.5）优先级 4 路由落点（行系数 FP32、非 NLast，形式落「其他→NDDMA」级；仅当优化启用 GM→UB 阶段 stride=0 广播搬入时生效） |
| `CrossCoreSetFlag`/`CrossCoreWaitFlag`/`SyncAll<false>` | skill 参考 `ascendc-api-best-practices/references/api-crosscore-sync.md`（头文件 `basic_api/kernel_operator_block_sync_intf.h`；950 官方 arch35 仓示例：chunk_gated_delta_rule、matmul_reduce_scatter_v2） | skill 文档有签名/规则/示例 | **P-3 已闭合（迭代一/二）**：落地为 `SyncAll()`（AIV-only）+ wave 级编排；CrossCore flag 形态经 KFC 约束评估不采纳（AIC 分区无用户态挂载点） | `SyncAll` 语义/保留区规则以实测为准（迭代一/二 ST 全量通过） |
| `GET_TILING_DATA` | 仓 arch35 先例（transpose_batch_mat_mul） | `GET_TILING_DATA(tilingData, tilingGM)` 实际使用 | 已验证存在（先例） | tiling GM→stack 加载 |

未验证清单（全部纳入 POC/开发迭代闭合，与 DESIGN_PREP §1.6 一致）：P-1（Matmul KFC 用法组合、C=FP32 支持面、非对齐维支持面、多 Matmul 对象共存 Init 的 L1/UB 行为、asc_opc 编译）、P-2（def 950 `ExtendCfgInfo` softsync 语义）、P-3（段间同步编排）、V-3 细粒度 Iterate 尾块调用面，以及本节新增待验证 API（Cast/GetValue/SetValue/Duplicate/标量变体/Broadcast/NDDMA/CrossCore 族）。除此之外无待验证 API。

### 3.8 数据流设计

**workspace 布局（GM，host 计算，32B 对齐）**：

```
workspace:
├─ U   [BT, V] × sizeof(inDtype)   ← 段2 写入，段3 双 GEMM 共读（单一物化两用，零二次转置）
└─ logits 槽 ×2（仅 memSave）[R, V] × FP32 ×2  ← 段1 双缓冲产出，段2 消费（不物化全量 [BT,V]）
```

**省显存模式（mode=memSave，迭代二定稿 wave 级编排）**：

1. （全部 AIV 并行）wave w：AIV client 轮转驱动段1 fwdGemm 块（两 stripe 的 `[R_tail, V]` FP32 分片 → 槽 2w%2 / (2w+1)%2，`IterateAll` sync=true 逐请求可见）→ `SyncAll()`（槽全量就绪）。
2. 段2 AIV 按 `[rb, cb]` tile（轮转分块）从槽 s%2 读 logits 分片 → UB in tile（TQue 双槽串行消费）；同批搬入 grad/max/sum/idx/mask 行向量。两槽消费完毕 → `SyncAll()`（槽可复用；末 wave 兼作段2→段3 屏障）。
3. UB 计算链（FP32）：减给定行 max → Exp → 除给定行和 → one-hot 行散射减（LSB-first 位图解码，先减）→ 乘 grad（行系数，后乘）→ 向量 Cast 舍入为 input dtype → out tile。
4. out tile → 2D `DataCopyPad` 写出 U 分片（GM）。
5. （末 wave 尾 `SyncAll()` 即全参与屏障）。
6. 段3 AIV client 统一任务映射（轮转分块，AIC 服务循环承载）：dgrad `U·weight`（K=V）写 `inputGradOut [BT,H]`；wgrad `U^T·input`（K=BT，isTransposeA）写 `weightGradOut [V,H]`；FP32 L0C 累加、fixpipe 单次舍入直写 GM 输出。
7. `End`，kernel 返回。

**高性能模式（mode=highPerf）**：无段1/无 logits 槽（workspace 仅 U）。段2 直接从 `softmaxOptional` GM 按 tile 读入（原样消费，不写回）；其余与省显存模式步骤 3-7 相同。

**数据流要点**：`softmaxOptional` 只读（workspace 中转语义，零输入写回，spec §4.3.2/疑点 5 设计自由度）；U 单一物化被 dgrad/wgrad 共读（对 U 的读覆盖 ≥2 遍 + 写 1 遍，带宽画像见 REQUIREMENTS §10.1，由 §4/§7 性能迭代 profiling 复核）；两输出互不依赖、与 U 只读依赖，段3 内任务无跨核依赖。

### 3.9 内存管理

**UB（AIV，Vector 段，每核 248KB 池内）**：

| Buffer | 公式（字节） | 说明 |
| --- | --- | --- |
| in（logits/softmax tile，FP32） | 2 × rb × cb × 4 = 2×64KB（cb=1024） | TQue 双槽串行消费（tile 级 MTE2→V 事件配对；**非预取流水**，见下方「双缓冲流水修订」）；尾块行 pitch 按 32B 对齐 |
| out（U tile，FP16/BF16） | 2 × rb × cb × 2 = 2×32KB（cb=1024） | TQue 双槽串行消费（V→MTE3 事件配对 + MTE3 排空余量）；写出前 Cast 完成 |
| 行向量辅助 + 行系数 scratch | grad: rb×4；max/sum: rb×4×2（memSave）；idx: rb×8（int64）；mask 字节段 64B；gRow scratch: cb×4 | 合计 ~4.4KB（cb=1024 档） |
| 标量/临时 | — | 行系数寄存器化；Div/Exp 内部 tmp 由 API 语义管理，预留余量 |

dtype 对 element size 的影响：FP32=4B（32B 对齐 = 8 元素）、FP16/BF16=2B（= 16 元素）、INT64=8B、INT32=4B、UINT8=1B；`cb` 的 16 元素对齐约束即由 UB 侧行 32B 对齐推导（32B 为 DataCopy/UB 起址的硬对齐下限）。**与 BC-7 对齐分级的关系**：本算子行广播合轴后为 2 维（§3.5「行广播范式推导」），Broadcast 范式对齐分级取多维档 256B (REPEAT)（OneDim 128B/CACHE_LINE 档不适用）；32B 硬对齐为正确性下限，256B 分级为主路径性能准则——`cb=1024` 主路径 FP32 行 4096B、FP16/BF16 行 2048B 均满足 256B 整数倍，尾列块与小 V 自适应块以 32B 下限承载（取舍论证见 §3.4 步骤 6）。AIC 侧（GEMM 段）UB 由 Matmul KFC 自管（tiling 内 `shareUbSize` 等，P-1 已确认）；MIX split-core 下 AIC/AIV 为不同物理核、各持 248KB 独立 UB 池，两侧 buffer 规划互不挤占。

**双缓冲流水修订（迭代三，实证）**：原 §3.9/§4.2「Vector 段 in/out 双缓冲流水（CopyIn/Compute/CopyOut 三段重叠）」为**假设项**，主线落地形态自迭代一起即为**串行 tile 消费**（每 tile 内 Alloc→CopyIn→EnQue→DeQue→Compute→Cast→EnQue→DeQue→CopyOut→Free，tile 间不预取，TQue 双槽仅提供 MTE3 排空余量），三段重叠从未发生。迭代三对「TQue 双槽预取流水（DB）」做 NPU 实证复核（probe_regbase_vector + 迭代三主线复核）：**穿刺 SB 对照组存在实现缺陷**（列块循环仅拷入块 0、块 1+ 消费陈旧数据，迭代三以 V=256/cb=128 复现 matched_ratio=0.7075），其"SB 提速 13.8% / DB 劣化 2.1×"结论**无效**；穿刺 **DB 组（全工作量、预取链完整）数据有效**：16×1024 较 16×512 提速 ~3%，扩列无收益。**决策**：主线维持串行消费 + TQue 双槽形态（迭代一/二 21/21 ST 已验证形态，槽位 MTE3 排空余量为正确性余量），不引入预取流水机制（无正向实证收益）；如后续追求 tile 间流水收益，需手动 TBuf + MTE2/V 事件对照实验或 msprof MTE2/V timeline 归因后重验（见 issue_20261121_probe_sb_missing_copy_1）。

**L1 / L0A / L0B / L0C（AIC，Matmul 自管）**：`depthA1/depthB1`、`dbL0A/dbL0B/dbL0C`、`shareL1Size` 由 `MatmulApiTiling` 给出（`TCubeTiling` 字段）；L0C 为 C 累加面，约束 `baseM×baseN×4B ≤ 256KB`（如 128×256 FP32=128KB），由 GetTiling 保证，无需手工规划。3 个 Matmul 对象（fwd/dgrad/wgrad）在同核上的使用生命周期互斥（fwd 与 dgrad/wgrad 不同段），顺序 Init/复用，资源行为 P-1 确认。

**workspace（GM）**：`U = alignUp(BT×V×2, 32)`（inDtype 2B）；`logits 槽 = alignUp(2×R×V×4, 32)`（仅 memSave）。典型形态（BT=8192, V=16384）：U ≈ 256MB，logits 槽 ≈ 16MB（R=128），与 DESIGN_PREP §2.2 预算一致。U 无需清零（段3 读前全量写满；BT=0 路径不使用 U）。

**stack（标量元数据）**：`FlcegTilingData`（≈720B）经 `GET_TILING_DATA` 加载为 stack-resident；TCubeTiling 子结构以 stack 指针供 `Matmul::Init`（api-matmul 反模式：严禁 UB/L1 中转，否则 MPU 507015 异常）。

**double buffer 决策（迭代三修订后）**：Vector 段 in/out 为 **TQue 双槽串行消费**（非预取流水，见上方「双缓冲流水修订」）；省显存 logits 槽 stripe 级双缓冲（slot=stripe%2，wave 级编排衔接）保留；GEMM 段内部 dbL0* 由 GetTiling 给出。事件/flag 纪律：批量数据一次 Set/Wait，逐行/逐 tile 配对为性能反模式（api-datacopy 纪律）。

### 3.10 UB 容量验证

目标架构 UB 预算：DAV_3510 总 UB 248KB/核，向量可用按 248KB 估算（运行期经 `PlatformAscendC::GetCoreMemSize(CoreMemType::UB)` 动态获取，禁硬编码）。

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |
| DAV_3510（Ascend 950PR/950DT，迭代三主线定稿） | 248KB/核（动态获取） | 峰值（cb=1024，FP32 in + FP16 out，TQue 双槽串行）：2×16×1024×4 + 2×16×1024×2 + 行辅助+scratch(~4.4KB) = 128KB + 64KB + ~4.4KB ≈ **196.4KB** | **196.4KB ≤ 248KB ✓**（余量 ~52KB） |
| DAV_3510（迭代一保守档，cb=256，已废弃） | 248KB/核 | 2×16×256×4 + 2×16×256×2 + ~3KB = 32KB + 16KB + ~3KB ≈ **51KB** | 51KB ≤ 248KB ✓（余量 197KB，tile 未扩满——迭代三按穿刺实证扩至 cb=1024） |
| DAV_3510（AIC 侧 GEMM 段） | 248KB/核（AIC/AIV 各持独立物理核 UB） | Matmul KFC 自管（TCubeTiling `shareUbSize`/内部深度字段） | P-1 已确认；MIX split-core 下 AIC/AIV 为不同物理核，与 Vector 段 UB 规划互不挤占 |

L0C 旁证：wgrad/fwd 的 base tile 面 `baseM×baseN×4B ≤ 256KB`（L0C 256KB/核）由 `MatmulApiTiling` 内建保证（tile 可缩：128×128 FP32=64KB 起，R-3 缓解项）。

核数：`GetBlockDim()`/平台接口动态获取（950PR PCIE 28 核 / Server 32 核，形态可变，禁写死）；段间任务映射按运行期核数分块。

若需更精确预算（KFC 模式下 Matmul 对 UB/L1 的实际占用、L2 行为），须通过平台文档或运行环境（容器 w30038782）在 P-1 POC 中实测确认，本节不引未经证实数字。

## 4. 性能优化

### 4.1 并行策略

本算子为 MatMul 主导的纵向融合算子，采用**单 kernel 入口、内部三段编排**（省显存模式：fwdGemm → Vector 段 → 双反向 GEMM；高性能模式：Vector 段 → 双反向 GEMM），段间全核同步、段内多核并行。并行策略要点如下：

| 并行维度 | 策略 | 依据 |
| --- | --- | --- |
| GEMM 段核间切分 | 两个反向 GEMM（dgrad `[BT,H]`、K=V；wgrad `[V,H]`、K=BT）与省显存模式 fwdGemm（`[BT,V]`、K=H）均**只按 M/N 方向切分多核，K 维不跨核切分**；单核 tile 由 host 侧 `matmul_tiling::MatmulApiTiling::SetShape(m,n,k) + GetTiling(TCubeTiling&)` 逐 GEMM 计算（共 3 份 TCubeTiling） | spec `determinism`（固定累加顺序）；DESIGN_PREP §2.2/§2.4 |
| K 维累加 | 单 tile 内 K 循环**固定序 FP32 L0C 累加**，输出前仅一次 FP32→FP16/BF16 舍入；不引入跨核原子归约（`enAtomic` 禁用） | spec `numerical_stability.fp32_intermediate_and_accumulator`（AP-007）、`determinism.accumulation_order: tree` |
| 多核利用率扩展 | 当 GEMM 总块数 `< 核数`（小 BT/小 V 场景，如 BT=1、V=128 边界）时，缩小 `singleCoreM/singleCoreN` 扩充并行块数（保持 tile 对齐约束、不低于 baseM/baseN，并同步更新尾块派生字段）；tile 对齐与 base 参数以容器 CANN 9.0.1 实测 `MatmulApiTiling` 输出为准，POC（P-1）复核 | MatMul 高阶 API 方法论（ascendc-api-matmul-tiling.md「多核切分扩展」）；DESIGN_PREP V-4/V-5 |
| Vector 段核间切分 | `[BT,V]` 流式 elementwise + 行广播乘 + 每行 1 元素 one-hot 散射修正，按 `[rb,cb]` tile 任务在全部 AIV 间**轮转分块**（P-1 定稿：task t → AIV 全局核号 t, t+aivStride, …；带宽型负载，核间均分 tile 数） | DESIGN_PREP §1.4/§4.2；P-1 定稿（迭代一/二 ST 验证） |
| 负载均衡 | dgrad 与 wgrad 任务形状不同（M=BT vs M=V），需分别核算 `usedCoreNum` 与整核/尾核分配（核间 base 块数差 ≤ 1）；段间全核同步保证两段任务映射互不干扰 | REQUIREMENTS §10.2 风险 4；DESIGN_PREP §4.3 |
| 核数获取 | 核数经 `GetBlockDim()` / `TilingContext::GetPlatformInfo() → PlatformAscendC` **运行期动态获取，禁止硬编码**（950PR Cube 核数 28（PCIE 形态）/32（Server 形态），形态可变） | DESIGN_PREP §4.3 性能优化基线、V-10 |
| 内存层次利用 | GM↔UB 分块流式搬运；L0C 承载 GEMM FP32 累加面；**U 中间量 `[BT,V]` 单一物化、双 GEMM 复用**（wgrad 经 `SetTensorA(U, isTransposeA=true)` 直接表达转置，零额外转置搬运、无二次物化） | DESIGN_PREP §2.2/§4.3 |

### 4.2 流水线设计

| 流水环节 | 设计 | 说明 |
| --- | --- | --- |
| Vector 段 tile 消费（**迭代三修订**：原「双缓冲三段重叠」假设不采纳） | softmax/logits tile 搬入与 U 写出为**串行 tile 消费**（TQue 双槽：MTE2→V / V→MTE3 事件配对 + MTE3 排空余量，tile 间不预取）；tile 尺寸 cb=1024 扩满摊销单 tile 开销（§3.4/§3.10） | 「CopyIn/Compute/CopyOut 三段重叠」为原假设项，从未在主线发生；穿刺 DB 预取链全工作量数据有效但无对照收益（SB 组缺拷贝无效，迭代三复核更正，issue_20261121_probe_sb_missing_copy_1）；主线维持迭代二已验证串行形态 |
| 行向量常驻复用 | `grad`/`logitsMaxOptional`/`sumExpLogitsOptional`/targetMask 位图/`maskedTarget` 等行级小向量每 tile 一批读入 UB 复用（每核每 tile 一次） | 带宽型负载下冗余读是首要退化源（broadcast 性能方法论：源常驻化） |
| fwdGemm→Vector 流水衔接 | 省显存模式 fwdGemm **按 wave 产出 stripe 对 logits 分片（双缓冲槽 slot=stripe%2，2×[R,V] FP32 workspace），不物化全量 `[BT,V]` logits**；wave 内 SyncAll 编排生产-消费交接（迭代二定稿） | `[BT,V]` FP32 全量（典型 512MB）远超 UB/L2，必须分块流式（REQUIREMENTS §10.1/§10.2）；跨 wave 细粒度流水（生产-消费重叠）为后续迭代候选，需专门实验 |
| GEMM 段内流水 | L1（depthA1/depthB1）与 L0（dbL0A/dbL0B/dbL0C）双缓冲由 `MatmulApiTiling` 输出的 TCubeTiling 字段承载 | 高阶 API 自管，参数以 CANN 9.0.1 实测为准 |
| 段间同步 | GEMM→Vector→GEMM 段间 `SyncAll()`（AIV 全核；P-3 已闭合：KFC 模型下 AIC 在服务循环内，AIV-only 屏障 + client sync 语义保证 C 面 GM 可见）；tile 间以 TQue 事件/BufferID 机制同步 | KFC 路径 Cube/Vector 协同已由迭代一/二 ST 全量验证 |
| one-hot 行散射修正 | 每行仅 1 个位置减 update（每行 1 元素标量修正），以行内偏移写/标量寻址实现，成本可忽略；RegBase/`__VEC_SCOPE__`（SIMT）标量寻址为性能优化备选 | DESIGN_PREP §1.4、V-12 |
| 精度贯穿 | 流水设计不得改变累加顺序：GEMM K 循环 FP32 L0C 固定序累加、输出单次舍入在任意 tile/双缓冲配置下保持不变（确定性约束优先于流水优化） | spec `determinism`；DESIGN_PREP §2.2 |

### 4.3 性能目标与基线

**需求未给出明确性能基线，后续以功能正确和基础带宽利用率为验收起点。**

承接 REQUIREMENTS §7 与 §10 的性能口径：

| 项 | 内容 |
| --- | --- |
| 量化指标 | 基线 aclnn 文档与开发日志均未设定量化性能指标；如后续需要量化验收（利用率/带宽/延迟基线），由主 Agent 在性能验收阶段补充设定，本设计不自行编造指标 |
| 定性目标 | 合理利用 DAV_3510 的 Cube（GEMM）与 Vector（更新/exp/除法）能力，整体效率与 A2/3 版本相当或更优，不引入明显性能回退 |
| 负载画像（典型形态 BT=8192、V=16384（128K 词表/8 卡）、H=4096） | 高性能模式 2 个 GEMM ≈ 4·BT·V·H ≈ 2.2 TFLOP，softmax `[BT,V]` FP32 ≈ 512MB（读 1~2 次）、weight/input FP16 ≈ 128MB/64MB、输出 ≈ 192MB；省显存模式另加前向重算 GEMM ≈ 6·BT·V·H ≈ 3.3 TFLOP 与 logits 生成/消费访存 |
| 平台带宽/算力参考 | 950PR Cube 核数 28（PCIE）/32（Server）、频率 1.65GHz；HBM 带宽 1.6/1.4 TB/s（PCIE/Server）；相对 A2 的 Buffer 增强（L0C 128→256KB、UB 192→248KB）有利于更大 tile 与更少搬运轮次 |
| 验收起点 | 功能正确（§5.2 精度口径全量通过）+ 基础带宽利用率（大 shape 用例按输出/访存字节折算带宽，方法：同环境 A/B 对比、多轮取 min 排除抖动、改 kernel 必须先重建再测） |

## 5. 风险评估

### 5.1 API 风险

API 状态全部引自 DESIGN_PREP.md §3「API 验证记录」；「待验证」项与 DESIGN_PREP §1.6/§6 保持一致。

| # | 风险 | 状态（DESIGN_PREP） | 影响 | 缓解 |
| --- | --- | --- | --- | --- |
| A-1 | `AscendC::Matmul` 在 DAV_3510 KFC 路径（`matmul_intf.h` 条件编译路由 `impl/adv_api/detail/kfc/`）下的用法组合（`SPLIT_CORE_CUBE/SPLIT_CORE_VEC/ASCENDC_MATMUL_AICORE` 宏组合 → `MatmulImpl/MatmulClient/MatmulServiceAux` 选择）未在 ops-nn 构建体系（asc_opc）下验证 | V-1 **已验证存在，用法组合待验证（P-1）** —— **高** | 3 个 GEMM 的主路线不可用即阻塞开发 | 容器内最小 POC kernel 强制先行（P-1：编译 + 单测跑通）；POC 失败即切换后备路线 B（直调 MMAD `kernel_operator_mm_intf.h`，V-11 已验证存在） |
| A-2 | def 950 配置的 `ExtendCfgInfo`（`opFile.value` / `softsync.flag`，仓先例两种形态）对 kernel 装载/同步的实际要求未定 | P-2 **待验证** | 影响构建产物装载与段间同步 | POC 构建 + aclnn 运行验证；结论回填 §3.6/§3.7 与 DESIGN_PREP |
| A-3 | KFC 模式下 Cube/Vector 协同（softsync）与「GEMM→Vector→GEMM」段间全核同步的编排方式未定 | P-3 **待验证** | 段间数据依赖不成立会导致结果错误或卡死 | POC + 仓内 arch35 先例走查；机制定稿前 §3.8 数据流标注依赖 |
| A-4 | `Iterate`/`IterateAll` 细粒度调用面（尾块、非整 tile 迭代）未逐一确认 | V-3 **已验证存在，调用面待 POC** | M/N 尾块、BT 非 8 倍数场景迭代出错 | POC 覆盖尾块用例；不确定处按「待验证」标注，禁止凭记忆补验证结论 |
| A-5 | 平台实现路径差异：DAV_3510 的 `AscendC::Matmul` 走 KFC 实现树，与 A2/3（DAV_2201 走 `matmul.h` 路径）不同；MatMul 高阶 API tiling 方法论文档标注「不适用 950」 | V-1 路由已实测（`matmul_intf.h` L17-21）；方法论参数需 9.0.1 实测替换 | 方法论经验值（baseM/baseN 对齐等）不能直接照搬 | 参数以容器 CANN 9.0.1 头文件实测（V-4/V-5）与 POC 输出为准；方法论仅作策略参照 |
| A-6 | 通用范式路由表对 DAV_3510 MatMul 类推荐 Blaze/tensor_api 路线，与本项目选定路线不一致 | DESIGN_PREP §1.3 路线 A **不可达，不采纳**（容器 CANN 9.0.1 全树无 blaze/tensor_api 源、构建体系零引用，附录 A-1） | 路线偏差需在评审中显式说明，避免后续被误改回 Blaze | 设计全程按 DESIGN_PREP §1.5 最终路线执行；Blaze 仅作为「环境不可达」的备选说明出现，不得覆盖最终路线 |
| A-7 | dtype/参数约束：Matmul 模板参数（A/B/C dtype）须编译期确定；`SetTensorA/B` transpose 重载、`Exp`/`Div`（FP32）、TPL 模板分发机制均已实测存在 | V-2/V-6/V-7/V-8 **已验证** | 低 | 已验证项按 §3.7 记录直接使用；`enAtomic` 参数禁用（确定性） |

### 5.2 精度风险

承接 spec `numerical_tolerance`、`numerical_stability`、`extreme_inputs`、`determinism` 与 `boundary_conditions`。

| # | 风险 | spec 依据 | 应对 |
| --- | --- | --- | --- |
| P-1 | **grad_weight 大 BT 规约误差累积**：wgrad K=BT（万级 token）FP32 累加误差随 K 近似线性累积，输出单次舍入后须满足 dtype 硬上限 | `numerical_tolerance.per_dtype`：fp16 rtol/atol=2^-9、max_abs_error_limit=0.1；bf16 rtol/atol=2^-6、max_abs_error_limit=1.0；required_matched_ratio=0.99；notes 明确「绝对误差随 BT 近似线性累积，ST 必须覆盖大 BT（万级 token）」 | K 维不跨核切分 + L0C FP32 固定序累加 + 单次舍入（§4.1）；ST 强制覆盖 BT=8192+ 大 BT 用例（boundary 已含）；若超限按 ops-precision-standard 流程上报，不得擅自放宽 |
| P-2 | **exp 溢出 / 数值稳定**：大 logits 下 exp 溢出；省显存模式若本地重算 max 会破坏全局语义 | `numerical_stability.given_max_subtraction`（AP-004）：exp 前必须减**给定的**全局行最大值 `logitsMaxOptional`（all-reduce 结果），禁止本地重算 max/sum 替代给定值；shifted ≤ 0 → exp ∈ (0,1] | 省显存模式统一消费 `logitsMaxOptional/sumExpLogitsOptional` 给定值；extreme 用例「input_=6e4 → logits=2.4e5 超 fp16 上限 65504，max-shift 后 exp(0)=1 无溢出」验证 AP-004 生效 |
| P-3 | **中间量精度**：FP16/BF16 中间量溢出与规约累加精度损失 | `numerical_stability.fp32_intermediate_and_accumulator`（AP-007）：logits 重算/softmax 重建/除法走 FP32 语义；两 GEMM 与 BT 维规约 FP32 累加（`dtype_policy.accumulator_dtype: float32`）；输出前仅一次舍入 | Vector 段 exp/除法以 FP32 语义执行；U 物化 dtype 为 input dtype（FP16/BF16，GEMM 输入面），但两 GEMM 累加面 FP32 |
| P-4 | **两模式输出等价性**：高性能模式 P=softmaxOptional 直通、省显存模式 P=重建，两模式在相同数学输入下必须等价 | `math_semantics.formula` 注释：高性能模式按值原样消费（不重新归一化/再稳定化）；省显存模式必须用给定全局 max/sum | golden 按 REQUIREMENTS §4.2.3 统一语义以 CPU 高精度实现（FP64/FP32 累加，§4.5 比对口径）构造，**两模式分别取 P 的来源**；ST 双模式交叉比对（同输入两模式输出均须过容差） |
| P-5 | **掩码极性语义**：targetMask bit=1 ⟺ 越出本卡分片范围（update=0 不减 1）；bit=0 ⟺ 范围内（maskedTarget 位置减 1）；极性接反属高危缺陷 | spec `extreme_inputs`：targetMask 全 0（标准 one-hot 减法）/全 1（U=P·grad）；「grad 全零且 targetMask 全 1 → U≡0 两输出全零（对掩码极性接反、更新项缺失类缺陷敏感）」；boundary：BT 非 8 倍数时尾部 padding bit 置 1、仅读前 BT bit | spec extreme/boundary 用例逐条落 ST；位图 LSB-first 解包按 REQUIREMENTS §11 生产语义（`alignNum=(BT+7)/8*8`，padding bit 置 1） |
| P-6 | **NaN 传播语义**：grad/logitsMaxOptional/input_ 注入 NaN 须按行传播到两输出，不得被掩码/饱和逻辑吞掉 | spec `extreme_inputs` 前三条（`nan_propagates`：grad NaN → 行梯度 NaN；logitsMax NaN → softmax 重建 NaN；input_ NaN → logits 行 NaN） | NaN 注入用例落 ST，机器判定 nan_propagates |
| P-7 | **确定性**：任何隐式原子累加/乱序合并都会破坏「相同输入必产生相同输出」 | spec `determinism`：required=true，accumulation_order=tree，bitwise_reproducible=false（跨 tiling 配置不保证 bitwise，同配置固定序必须成立） | 设计级排除（禁 enAtomic、K 不跨核、固定切分+固定序合并）；UT/ST 同配置双跑一致性抽查；跨 tiling 配置不作为验收口径 |
| P-8 | **BT=0 空 tensor**：inputGradOut `[0,H]` 为空、weightGradOut `[V,H]` 必须全 0（对 0 行求和） | spec `boundary_conditions` 首条（`returns_empty`）；REQUIREMENTS §4.3.3 | tiling 拦截短路：kernel 直写 0（或清零路径）；ST 断言 weightGradOut 全 0 |

### 5.3 性能风险

| # | 风险 | 依据 | 影响 |
| --- | --- | --- | --- |
| F-1 | `[BT,V]` 中间量访存：softmax FP32（典型 512MB）读 1~2 次 + U 物化 `[BT,V]` 读写 ≥ 3 遍（Vector 写 1、dgrad 读 1、wgrad 读 1） | REQUIREMENTS §10.1/§10.2；DESIGN_PREP R-4 | 带宽为主要瓶颈；超长 V（128K 级词表分片）下 dgrad K=V 大 K 访存进一步放大 |
| F-2 | UB/L0C 资源约束：Vector 块（248KB/核）与 wgrad tile 累加面（L0C 256KB/核）竞争 | DESIGN_PREP §4.1/§4.2、R-3 | tile 过大导致编译失败或越界；tile 过小导致搬运轮次增多 |
| F-3 | workspace 尺寸：U 全量 `2·BT·V` 字节（典型 BT=8192、V=16384 ≈ 256MB）+ logits tile 双缓冲（tile 级，~MB 级）+ 辅助；随 BT×V 线性增长 | DESIGN_PREP §2.2 workspace 模型 | 大 shape 下 workspace 申请失败风险；host `GetWorkspaceSize` 必须动态计算 |
| F-4 | broadcast/行散射对性能的影响：`[BT,V]` 行广播乘（grad 列扩展）、max/sum 行广播为带宽型负载；每行 1 元素散射修正成本可忽略；列广播展开方式（行向量复制 vs Broadcast API）影响 Vector 段指令效率 | spec `broadcast.kind: none`（输入间无广播契约，广播均为 formula 内部行为）；broadcast 范式方法论（DAV_3510 UB 内广播可走动态 Broadcast API，无 32B 对齐限制） | 广展开开选择不当会引入冗余读或矢量指令开销 |
| F-5 | 尾块与非对齐：BT 非 8 倍数（位图 padding）、GEMM M/N 尾块、V%H、H<16 等场景 tiling 分支增多 | spec `boundary_conditions`（BT=13、V=128、BT=1）；DESIGN_PREP §2.3（尾块不模板化，运行时处理） | 尾块路径性能低于主路径；非 32B 对齐搬运需 DataCopyPad 单块模式兜底 |
| F-6 | 多 dtype 影响：8 个 TilingKey 模板实例（mode×input dtype×maskedTarget dtype）编译与装载体积；bf16 容差宽但 exp/除法仍须 FP32 语义 | DESIGN_PREP §2.3；spec `dtype_policy`（4 组有效组合） | 模板实例增多拖慢构建；运行期按 TilingKey 精确分发，无额外开销 |
| F-7 | 两 GEMM 任务形状不同（`[BT,H]` vs `[V,H]`）造成的核间负载不均 | REQUIREMENTS §10.2 风险 4 | wgrad M=V 大、dgrad M=BT 大时各自核算，避免一段饿核 |
| F-8 | 确定性约束限制自由归约：wgrad K=BT 大 K 禁原子累加，只能单核 K 固定序或确定性两阶段 split-K（固定顺序合并） | spec `determinism`；REQUIREMENTS §8.3 | 放弃部分并行度换取确定性；两阶段 split-K 增加 workspace 与一次合并访存 |

### 5.4 应对措施

1. **POC 先行（阻塞级）**：进入 §3 定稿与开发前，容器 w30038782 内完成 P-1~P-3 POC（最小 GEMM kernel 走通 `build.sh --soc=ascend950` 编译 + aclnn 单测运行）；P-1 失败即启动后备路线 B（直调 MMAD），并在 §3.1/§3.7/DESIGN_PREP 同步修订；POC 闭合前相关 API 在 §3.7 保持「待验证」。
2. **ST 全覆盖**：spec 15 条 `boundary_conditions`（含 10 条参数校验报错、BT=0/BT=1/V=128/BT=13/BT=8192）与 7 条 `extreme_inputs`（NaN×3、fp16 上溢边界、targetMask 全 0/全 1、grad 全零+全越界）逐条落 ST；两模式 × 4 组 dtype 组合全覆盖；golden 按 §5.2 P-4 口径分别构造。
3. **大 BT 精度专项**：BT=8192+ 用例验证 grad_weight `max_abs_error` 不越过 dtype 硬上限（fp16 0.1 / bf16 1.0）；超限按 ops-precision-standard 流程上报，不得擅自放宽容差。
4. **资源核算门禁**：§3.10 逐项核算 Vector 段 UB 预算（≤ 可用 248KB/核）与 wgrad L0C tile 面（≤ 256KB/核）；tile 具备可缩能力（FP32 累加面 128×128=64KB 起）；生命周期不重叠的 buffer 复用同一 TBuf 池。
5. **A2/3 隔离回归（硬性验收）**：910b/910_93 双 soc 构建前后 kernel 二进制与 binary.json **diff 为空**作为隔离验收项；def/CMakeLists 修改保持「最小注册修改」口径（A2/3 注册与逻辑零改动）。
6. **确定性抽查**：同配置 UT/ST 双跑输出一致性抽查（同配置必须 bitwise 一致）；跨 tiling 配置不纳入确定性验收（`bitwise_reproducible: false`）。
7. **性能验证方法**：同环境 A/B 对比、多轮取 min 排除抖动、改 kernel 必须先重建再测；大 shape 用例按输出/访存字节折算带宽对照 HBM 参考（1.6/1.4 TB/s）；迭代三以 profiling 复核 `[BT,V]` 访存与两 GEMM 负载均衡（§7）。
8. **决策点闭环**：D-1（A2/3 tiling.cpp 3 行运行期分发桩 vs 严格零触碰）、D-2（共享注册 `max_tiling_data_size` 与 A5 tiling 数据 ≈700B 预算匹配）、D-3（def 950 dtype 声明集与 A2/3 binary.json 8 签名同集）三项由主 Agent/用户确认后方可冻结 host 接入；确认前相关条目按「待确认」标注。
9. **参数校验继承**：161001（空指针）/161002（shape/dtype/属性越界）由共享 op_api 层既有校验拦截，A5 自动继承，A5 侧不新增、不改动校验逻辑。

## 6. 交付件清单

| 交付件 | A5 侧交付内容 | 验收口径 |
| --- | --- | --- |
| `op_api/` | **零改动**（A2/3 共享通用层，`ACLNNTYPE aclnn_exclude` 两段式接口 + 参数校验 + 错误码自动覆盖 950） | A2/3 既有文件不动；对外接口、dtype、shape 约束、两种模式、错误码与基线完全一致 |
| `op_host/` | 新增 `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp/.h`（MatmulApiTiling×3 + vector tiling + workspace 计算 + SetTilingKey/SetBlockDim）；最小注册修改：`_def.cpp` 新增 950 `AddConfig` 块（含 `ExtendCfgInfo`，P-2 定稿）、`_tiling.cpp` 3 行运行期 soc 分发桩（D-1 待确认）、`op_host/CMakeLists.txt` COMPUTE_UNIT/TILING_DIR 配对；`op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json`（构建产物入库） | A2/3 既有注册与 IO/Attr 声明零触碰；binary.json dtype 签名集与 A2/3 同集（8 bin） |
| `op_kernel/` | 新增 `op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp`（kernel 入口 + TPL 实例化）、`flceg_tiling_key.h`（ASCENDC_TPL_ARGS_DECL）、`flceg_tiling_data.h`（plain struct，含 3×TCubeTiling 组合引用）、`flceg_stage_*.h`（fwd_gemm/vector/dgrad_wgrad 三段实现，§3 定稿拆分）；新建 `op_kernel/CMakeLists.txt`（块1：A2/3 缺省源；块2：950 arch35 源 + 仓先例编译选项） | 与 A2/3 kernel 文件零共享、零 `#ifdef`；不参考/不复制仓内已有实现（含历史分支） |
| `op_graph/` | 无独立 IR 交付（REQUIREMENTS §6：基线无独立 IR 定义，GE 图模式随 registry 注册默认支持，不自行定义） | 不适用 |
| `tests/ut/` | A5 UT：arch35 tiling（键值/shape 映射/workspace 尺寸/3 份 TCubeTiling）+ kernel（mode/dtype/maskedTarget 分支、尾块、BT=0 短路） | 覆盖 §3.2 全部 TilingKey 分支 |
| `tests/st/` | ST 用例：两模式 × 4 组 dtype 组合；15 条 boundary + 7 条 extreme 全落例；大 BT（8192+）精度专项；BT=0 断言 weightGradOut 全 0 | golden 按 §5.2 P-4 口径构造；容差按 spec `numerical_tolerance`（fp16 2^-9 / bf16 2^-6，ratio 0.99，max_abs 0.1/1.0） |
| `CMakeLists.txt` | 同 `op_host/`、`op_kernel/` 行（`op_kernel/CMakeLists.txt` 为新建，属新增交付件而非修改） | 双 soc 回归构建 diff 为空 |
| `README.md` | 算子说明文档（A5 平台支持情况更新；能力口径与 A2/3 基线一致，不增不减不改） | 与 master 基线文档口径一致 |
| `docs/TEST.md` | 测试说明（UT/ST 范围、golden 构造口径、运行方式） | 与 §5 风险应对项对齐 |
| `docs/PLAN.md` | 迭代执行计划（本流程 05 分段生成，与 §7 迭代规划保持同一划分，iteration_count=3） | 与 PLAN.md frontmatter 一致 |

> 隔离硬性验收（贯穿全部交付件）：A2/3 双 soc（ascend910b/ascend910_93）构建前后 kernel 二进制与 binary.json diff 为空；A2/3 的 op_api/op_host/op_kernel/config 既有文件零改动（REQUIREMENTS §9、DESIGN_PREP §5.4）。

## 7. 迭代规划

iteration_count = 3。依据：DESIGN_PREP 模板选型 TilingKey 基线 = 8（mode 2 × input dtype 2 × maskedTarget dtype 2）≥ 7，按规则强制 3 个迭代；与 PLAN.md 保持同一划分。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建（POC 闭合 + 高性能模式链路打通） | POC 闭合 P-1~P-3；单 TilingKey（highPerf × fp16 × int64）+ 核心路径（updateScale → dgradGemm/wgradGemm，U 物化 + `isTransposeA` 复用）+ 工程接入（arch35 新文件、950 构建、binary.json 入库、双 soc 回归基线建立） | 核心路径用例（arch35 tiling 键值/shape 映射、kernel 主循环/尾块） | L0 基础用例（高性能模式 fp16×int64 基础 shape，含 BT=1） |
| 迭代二 | 策略完善（省显存模式 + TilingKey 组合扩展） | 多 TilingKey 穿刺：省显存模式（fwdGemm 重算 + softmax 重建 prologue：shiftSub/expOp/normDiv）+ maskedTarget int32 扩展 + bf16（全 dtype 组合）；双 GEMM 完整（wgrad 大 K 固定序、M/N 尾块） | Tiling 分支覆盖（mode × input dtype × maskedTarget dtype 组合分支） | 多 shape 用例（两模式对照、BT 非 8 倍数（BT=13）、V=128 下界、H 非对齐） |
| 迭代三 | 规格完整（全组合定稿 + 精度/性能 + 回归入库） | 全 8 TilingKey 定稿 + BT=0 空直写 + 性能优化（tile 扩满、fwdGemm→Vector 流水细化、两 GEMM 负载均衡核算；RegBase/`__VEC_SCOPE__` Vector 段优化按需启用） | 全覆盖用例（8 TilingKey 全分支 + workspace/BT=0 短路） | 全 dtype × 边界 × 极端输入（15 boundary + 7 extreme）+ 大 BT（8192+）精度专项 + NaN 传播 + A2/3 隔离回归构建（diff 为空验收） |

说明：

- 本算子输入间无广播契约（spec `broadcast.kind: none`，`input_alignment: fixed_contract`），模板行中的「广播」项由计算内部固定列方向扩展（grad 列广播、one-hot 行散射）在迭代二/三的 Vector 段用例中承接。
- 若 §3 定稿将 maskedTarget 统一按 int64 语义读取使 TilingKey 收敛为 4，须同步修订本表与 PLAN.md 的迭代划分（iteration_count 变为 2），保持两文档一致；基线按 8 规划。
- 穿刺任务 TilingKey/dtype 组合取自 DESIGN_PREP §2.3 与 spec `dtype_policy.supported_combinations`（4 组），与 PLAN.md 一致。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 | 强制约束（逐条可追溯） |
| --- | --- | --- |
| Programming Model | §3.1 | ① GEMM 段走标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 KFC 路径），Vector 段走经典 MemBase 兼容 API（Exp/Div/Mul/Sub/DataCopy），单 kernel 入口内部三段编排（DESIGN_PREP §1.5）；② 禁止引入 Blaze/tensor_api（目标环境无源，不可达）；直调 MMAD 仅作后备性能升级路线，首版不采用；③ A5 代码物理隔离：实现全部位于 `op_kernel/arch35/`、`op_host/arch35/` 新文件 + `config/ascend950/` 独立目录，禁止在 A2/3 现有文件添加 `#ifdef`，禁止参考/复制仓内已有实现（含历史分支）（REQUIREMENTS §9）；④ 对外能力与 A2/3 基线一致，不增不减不改 |
| Compute Chain | §3.5, §3.6 | ① 计算分解以 spec `composition.primitives` 为唯一真值：省显存模式 7 primitive（fwdGemm→shiftSub→expOp→normDiv→updateScale→dgradGemm→wgradGemm）、高性能模式 3 primitive（updateScale→dgradGemm→wgradGemm）；中间量（logitsR/logitsShifted/expLogits/pRebuilt/u）不外漏（`no_leak`）；② P 来源分派：高性能模式 softmaxOptional 按值原样消费（不重新归一化/再稳定化）；省显存模式 P=exp(input·weight^T − logitsMaxOptional)/sumExpLogitsOptional，必须使用给定全局 max/sum，禁止本地重算（AP-004）；③ U 物化为 GM `[BT,V]`（dtype=input dtype）单一物化双 GEMM 复用；wgrad 经 `SetTensorA(U, isTransposeA=true)` 表达转置，不物化转置（DESIGN_PREP §2.2）；④ targetMask bit=1 ⟺ 越出本卡分片范围（softmax_update=0，不减 1），bit=0 在 maskedTarget 位置减 1；LSB-first 解包，仅读前 BT bit（spec formula 注释、REQUIREMENTS §11）；⑤ **U 乘序（v1.3 修订，强制）**：one-hot 散射减作用于 P 之后整行（含被减元素）再乘 grad——`U = (P − onehot·(1−maskBit))·grad`，禁止先乘后减的旧序（spec formula / REQUIREMENTS §4.2.3 v1.1 / iter-fix-onemul-order） |
| API Constraints | §3.6, §3.7 | ① API 结论只引用 §3.7 验证记录；「待验证」项（P-1 KFC 用法组合、P-2 def 950 `ExtendCfgInfo`、P-3 段间同步编排、V-3 细粒度 Iterate 尾块调用面）在 POC 闭合前不得当作已验证使用；② `Iterate`/`IterateAll` 的 `enAtomic` 原子归约参数一律禁用（spec `determinism`）；③ TilingKey 分发仅用模板参数 `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`），全文禁用废弃宏 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`；自研 tiling 数据一律 plain struct（`alignas(8)`），CANN 自有 `TCubeTiling` 仅作为被消费的库结构组合引用（DESIGN_PREP §2.3）；④ 核数/UB/L0C 等平台参数运行期经 `TilingContext::GetPlatformInfo() → PlatformAscendC` 动态获取，禁止硬编码（DESIGN_PREP §4.3） |
| Precision Strategy | §4.2, §5.2 | ① `accumulator_dtype=FP32`：两 GEMM K 维与 grad_weight BT 规约 FP32 累加，logits 重算/softmax 重建/除法走 FP32 语义，输出前仅一次 FP32→FP16/BF16 舍入（AP-007）；② exp 前减给定的全局行最大值（all-reduce 结果），禁止本地重算 max/sum（AP-004）；③ determinism required：K 维不跨核切分、固定切分+固定序累加（tree 口径）、split-K 仅允许确定性两阶段固定顺序合并；同配置双跑必须一致，跨 tiling 配置不保证 bitwise（`bitwise_reproducible: false`）；④ 容差与判定：fp16 atol/rtol=2^-9、bf16=2^-6，required_matched_ratio=0.99，max_abs_error_limit=0.1/1.0；ST 必须覆盖万级 BT 验证线性累积不越限；⑤ BT=0：inputGradOut `[0,H]` 空、weightGradOut `[V,H]` 必须全 0；⑥ NaN 按 `nan_propagates` 语义传播，不得被吞没 |
| Memory Strategy | §3.9, §3.10 | ① UB 248KB/核、L0C 256KB/核运行期动态获取；Vector 段 UB 预算逐项列表核算且 ≤ 可用 UB（§3.10），生命周期不重叠的 buffer 复用同一 TBuf 池、tile 在 UB 上限内扩满（DESIGN_PREP §4.1/§4.2）；② wgrad tile 累加面 ≤ L0C 256KB（tile 可缩，FP32 面 128×128=64KB 起）；③ workspace：U 全量 `2·BT·V` 字节 + logits tile 双缓冲（不物化全量 logits）+ 少量辅助，host `GetWorkspaceSize` 动态计算，不设固定上限假设（DESIGN_PREP §2.2）；④ 遵循 32 字节对齐惯例（REQUIREMENTS §8.2，CANN 通用约定） |
