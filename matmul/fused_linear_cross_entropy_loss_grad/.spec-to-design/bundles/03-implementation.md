# spec-to-design 输入包：03-implementation

算子：`fused_linear_cross_entropy_loss_grad`

请只生成以下 DESIGN.md 章节：

- `## 3. 实现方案`

规则：
- 必须使用简体中文。
- 必须使用模板摘录中的 `##` 标题，标题文字不可改名。
- 只能使用本输入包中的 spec 切片、需求摘要和模板摘录。
- 不要包含文档标题；只返回指定章节 markdown。
- 不要保留模板说明性文字或占位符。
- 对无法从 spec 或需求确认的信息，写"待补充/需回到 spec-generation 修订"，不要编造。
- API 支持状态必须来自可信来源；如果本输入包没有验证证据，只能写"待验证"。
- **必须阅读「参考材料」中列出的所有文件**，将其中的设计模式、避坑指南、API 约束应用到本章节内容中。

## 参考材料（必须阅读）

所有 `patterns.md` 位于本 skill 的 references/ 下。**必须先逐个 Read 阅读**，再根据各 `patterns.md` 内部的相对路径**继续 Read 阅读二级文件**。所有设计模式、API 约束、避坑指南必须取自这条完整路径，禁止跳过任何一层直接动笔。

### 补充参考材料（paradigm 路由 — 组合叠加）

以下由 op.paradigms 自动路由，是叠加在主特征上的**补充知识**。
在主参考材料基础上，按需 Read 阅读以获取额外的设计约束和避坑指南。

- /home/m00813309/gitcode/cannbot-skill-master/cannbot-skills/plugins-official/ops-registry-invoke/.opencode/skills/ascendc-tiling-design/references/matmul/patterns.md
- /home/m00813309/gitcode/cannbot-skill-master/cannbot-skills/plugins-official/ops-registry-invoke/.opencode/skills/ascendc-tiling-design/references/broadcast/patterns.md

## spec.yaml 切片

```yaml
op:
  name: fused_linear_cross_entropy_loss_grad
  version: "1.0"
  description: "Vocabulary-parallel cross-entropy loss gradient: produces grad_input [BT,H] and grad_weight [V,H] in one call; high-performance mode consumes upstream softmax, memory-saving mode recomputes logits and rebuilds softmax via given global max/sum"
  category: FusedComposite
  paradigms: [Contraction, Broadcast, ScatterUpdate, MaskPredicate, NumericalStable, FusedComposite]
  lifecycle: stable
  # 错误语义类别（runtime-agnostic；具体 ACLNN 错误码见 REQUIREMENTS §5.3：
  # 161001=null_input、161002=shape_mismatch/dtype_not_supported/attribute_value_out_of_range）
  error_codes:
    - null_input
    - shape_mismatch
    - dtype_not_supported
    - attribute_value_out_of_range
  platform_constraints:
    supported_chips: [Ascend950PR, Ascend950DT]   # A5（DAV_3510）；REQUIREMENTS §2
    requires_hccl: false                          # 算子内部无跨卡通信（max/sum 由上游 all-reduce 产出后传入）
  # 全部基础范式在两种模式下均按序参与计算（纵向融合）；两模式仅 P 的来源不同
  paradigm_groups:
    - kind: fusion
      paradigms: [Contraction, Broadcast, ScatterUpdate, MaskPredicate]

inputs:
  - name: grad
    role: tensor
    description: "上游损失对该节点输出的梯度，每 token 一个标量（aclnn 参数 grad）"
    dtype_set: [float32]
    unsupported_dtypes: []
    unsupported_layouts: []
    rank_range: [1, 1]
    layout: ND
    shape:
      symbolic: ["BT"]
  - name: input_
    role: tensor
    description: "前向线性层左矩阵（叶子节点，aclnn 参数 input；spec 别名 input_）"
    dtype_set: [float16, bfloat16]
    unsupported_dtypes: [float32, int8]   # REQUIREMENTS §4.4：fp32/int8 明确不支持
    unsupported_layouts: []
    rank_range: [2, 2]
    layout: ND
    shape:
      symbolic: ["BT", "H"]
  - name: weight
    role: tensor
    description: "前向线性层右矩阵（叶子节点，本卡词汇表分片权重）"
    dtype_set: [float16, bfloat16]
    unsupported_dtypes: [float32, int8]
    unsupported_layouts: []
    rank_range: [2, 2]
    layout: ND
    shape:
      symbolic: ["V", "H"]
  - name: targetMask
    role: tensor
    description: "词 ID 掩码位图：每 1 bit 代表 1 个样本，bit=1 ⟺ 词 ID 越出本卡分片范围（LSB-first 打包，尾部 padding bit 置 1，REQUIREMENTS §11）"
    dtype_set: [uint8]
    unsupported_dtypes: []
    unsupported_layouts: []
    rank_range: [1, 1]
    layout: ND
    shape:
      symbolic: ["MASK_BYTES"]
  - name: maskedTarget
    role: tensor
    description: "目标词映射到本卡分片的局部索引：范围内为 target−vocabStartIndex（∈[0,V)），越界为 0"
    dtype_set: [int64, int32]
    unsupported_dtypes: []
    unsupported_layouts: []
    rank_range: [1, 1]
    layout: ND
    shape:
      symbolic: ["BT"]
  - name: logitsMaxOptional
    role: tensor
    description: "全局 logits 行最大值（上游 all-reduce 结果）；省显存模式必填"
    dtype_set: [float32]
    unsupported_dtypes: []
    unsupported_layouts: []
    rank_range: [1, 1]
    layout: ND
    optional: true
    shape:
      symbolic: ["BT"]
  - name: sumExpLogitsOptional
    role: tensor
    description: "全局 exp 行和（上游 all-reduce 结果）；省显存模式必填"
    dtype_set: [float32]
    unsupported_dtypes: []
    unsupported_layouts: []
    rank_range: [1, 1]
    layout: ND
    optional: true
    shape:
      symbolic: ["BT"]
  - name: softmaxOptional
    role: tensor
    description: "上游已归一化的 softmax 中间量；非空时为高性能模式（此时 logitsMax/sumExpLogits 被忽略）"
    dtype_set: [float32]
    unsupported_dtypes: []
    unsupported_layouts: []
    rank_range: [2, 2]
    layout: ND
    optional: true
    shape:
      symbolic: ["BT", "V"]

attributes:
  - name: labelSmoothing
    type: float32
    default: 0.0
    semantics: "标签平滑系数；目前仅支持取值 0（非 0 报 161002，REQUIREMENTS §4.3.1）"
    machine_constraint: {kind: float_in_range, lower_inclusive: 0.0, upper_inclusive: 0.0}

outputs:
  - name: inputGradOut
    description: "叶子节点 input 的梯度（grad_input）；shape=[BT,H]，dtype 与 input_ 相同"
    unsupported_dtypes: [float32, int8]
    unsupported_layouts: []
    shape_rule_kind: numpy_expr
    shape_rule: |
      inputGradOut.shape = (input_.shape[0],) + (weight.shape[1],)
    dtype_rule_kind: numpy_expr
    dtype_rule: |
      inputGradOut.dtype = input_.dtype
    layout: ND
    aliasing: none
  - name: weightGradOut
    description: "叶子节点 weight 的梯度（grad_weight）；shape=[V,H]（REQUIREMENTS §12 疑点 2 采纳：以公式与调用示例为准），dtype 与 input_ 相同"
    unsupported_dtypes: [float32, int8]
    unsupported_layouts: []
    shape_rule_kind: numpy_expr
    shape_rule: |
      weightGradOut.shape = (weight.shape[0],) + (input_.shape[1],)
    dtype_rule_kind: numpy_expr
    dtype_rule: |
      weightGradOut.dtype = input_.dtype
    layout: ND
    aliasing: none

# 两种模式（REQUIREMENTS §4.1/§5.3 可选输入组合规则）：
#   softmaxOptional 非空 → 高性能模式（logitsMax/sumExpLogits 被忽略，无需提供）
#   softmaxOptional 为空 → 省显存模式（logitsMax 与 sumExpLogits 必须同时提供）

shape_constraints:
  symbols:
    BT: {kind: dim, range: [0, 9223372036854775807]}      # 样本 token 数；支持空 tensor（BT=0，REQUIREMENTS §4.3.3）
    V: {kind: dim, range: [128, 9223372036854775807]}      # 本卡词汇表分片大小；V ≥ 128（REQUIREMENTS §5.3）
    H: {kind: dim, range: [0, 9223372036854775807]}        # 隐藏层大小；下界未在基线声明，取中性 0
    MASK_BYTES: {kind: dim, range: [0, 9223372036854775807]}  # 位图字节数；MASK_BYTES*8 ≥ BT
  global_constraints:
    - "grad.numel == input_.shape[0] == maskedTarget.shape[0] == logitsMaxOptional.shape[0] == sumExpLogitsOptional.shape[0] == BT"
    - "input_.shape[1] == weight.shape[1] == H"
    - "softmaxOptional.shape == (BT, V)，其中 V == weight.shape[0]"
    - "targetMask.numel * 8 >= BT（位图 LSB-first，padding bit 置 1）"
    - "weight.shape[0] == V >= 128"
  notes:
    - "maskedTarget 值域由上游生产算子契约保证：范围内 ∈ [0, V)，越界为 0；越界值行为未在基线声明，不构成契约"
    - "内存重叠：基线未声明任何输入/输出间允许 overlap，按不支持处理（REQUIREMENTS §4.3.2）"
    - "softmaxOptional 为中间量性质输入：算子可原位更新或 workspace 中转，调用后内容不构成对外契约（REQUIREMENTS §4.3.2/§12 疑点 5）"

dtype_policy:
  promotion: numpy_promote
  # 4 组有效组合 = input_/weight/两输出 ∈ {FP16, BF16} × maskedTarget ∈ {INT64, INT32}（REQUIREMENTS §4.4）
  supported_combinations:
    - {inputs: {grad: float32, input_: float16, weight: float16, targetMask: uint8, maskedTarget: int64, logitsMaxOptional: float32, sumExpLogitsOptional: float32, softmaxOptional: float32}, outputs: {inputGradOut: float16, weightGradOut: float16}}
    - {inputs: {grad: float32, input_: float16, weight: float16, targetMask: uint8, maskedTarget: int32, logitsMaxOptional: float32, sumExpLogitsOptional: float32, softmaxOptional: float32}, outputs: {inputGradOut: float16, weightGradOut: float16}}
    - {inputs: {grad: float32, input_: bfloat16, weight: bfloat16, targetMask: uint8, maskedTarget: int64, logitsMaxOptional: float32, sumExpLogitsOptional: float32, softmaxOptional: float32}, outputs: {inputGradOut: bfloat16, weightGradOut: bfloat16}}
    - {inputs: {grad: float32, input_: bfloat16, weight: bfloat16, targetMask: uint8, maskedTarget: int32, logitsMaxOptional: float32, sumExpLogitsOptional: float32, softmaxOptional: float32}, outputs: {inputGradOut: bfloat16, weightGradOut: bfloat16}}
  accumulator_dtype: float32   # Contraction 范式：GEMM/规约累加 ≥ fp32（REQUIREMENTS §4.5/§8.3）

# 输入间不做 shape 对齐广播（各输入 shape 由接口契约固定，如 GEMM 类多输入算子；
# REQUIREMENTS §5.3 "广播规则：不适用"）。input_alignment=fixed_contract 为该契约的
# 显式声明：broadcast_legality 据此跳过以 elementwise 同形输入为模型的对齐模拟。
# 算子计算内部的固定列方向扩展（grad.unsqueeze(-1)、max/sum 的 [:,None]）为
# formula 内部行为，属纵向融合的 Broadcast 范式，不构成输入间广播契约。

broadcast:
  kind: none
  input_alignment: fixed_contract

math_semantics:
  formula_kind: numpy_expr
  # 统一语义（REQUIREMENTS §4.2.3）的可执行正则 —— 以省显存模式为 canonical（覆盖全链）：
  #   P ∈ R^{BT×V} 为每行合法概率分布，两模式同源：
  #     高性能模式：P = softmaxOptional 直接消费（无下方重算链；semantic_cases: highPerformance）
  #     省显存模式：P = exp(input_·weight^T − logitsMaxOptional) / sumExpLogitsOptional（本式）
  #   U[i,j] = P[i,j]*grad[i] − 1{j == maskedTarget[i]} * (1 − target_mask_bit[i])
  #   （bit=1 ⟺ 词 ID 越出本卡分片范围 → softmax_update = 1 − bit = 0，本卡不减 1）
  #   inputGradOut[i,h] = Σ_j U[i,j]*weight[j,h]；weightGradOut[j,h] = Σ_i U[i,j]*input_[i,h]
  # 消费语义注意：高性能模式对 softmaxOptional 按值原样消费（不做再归一化/再稳定化）；
  # 省显存模式必须使用给定的全局 max/sum（all-reduce 结果），不得本地重算行 max/sum。
  formula: |
    BT = grad.shape[0]
    V = weight.shape[0]
    logits = np.matmul(input_.astype(np.float32), weight.astype(np.float32).T)
    p = np.exp(logits - logitsMaxOptional.reshape(BT, 1)) / sumExpLogitsOptional.reshape(BT, 1)
    maskBit = np.unpackbits(np.reshape(targetMask.astype(np.uint8), -1), bitorder='little')[:BT].astype(np.float32)
    maskedIdx = np.clip(maskedTarget.astype(np.int64), 0, V - 1)
    onehot = np.zeros((BT, V), dtype=np.float32)
    onehot[np.arange(BT), maskedIdx] = 1.0
    u = p * grad.reshape(BT, 1) - onehot * (1.0 - maskBit).reshape(BT, 1)
    inputGradOut = np.matmul(u, weight.astype(np.float32)).astype(input_.dtype)
    weightGradOut = np.matmul(u.T, input_.astype(np.float32)).astype(input_.dtype)

  reference_oracle:
    framework: torch
    available_for_dtype: [float16, bfloat16]
    absent: true
    governance:
      reason: >-
        无框架单 API 等价实现：融合算子含位图解码（uint8 unpackbits）、按 maskedTarget
        的行 scatter 更新与两个反向 GEMM，无法由框架原子 API 组合为 DAG oracle。
        ST golden 按 REQUIREMENTS §4.2.3 统一语义以 CPU 高精度实现（FP64/FP32 累加，
        §4.5 比对口径）构造，两模式分别取 P 的来源。
      status: "absent 声明待 1.2.6 spec 评审与 CP1.5 人工确认"

  invariants:
    # algebraic 组：BT 维分批结合律 —— inputGradOut 行间独立、weightGradOut 对 BT 求和
    # 可分批按固定顺序合并（REQUIREMENTS §4.2.3 的求和结构 + §8.3 确定性 split-K 的数学基础；
    # 不依赖 formula 形式独立成立）
    - name: batch_split_associativity
      kind: associative_along_batch
      tolerance_inherit: true
    # structural 组：composition 中间量（logitsR/logitsShifted/expLogits/pRebuilt/u）不外漏
    - name: no_leak
      kind: no_leak_intermediates
      tolerance_inherit: false

  # FusedComposite 白盒分解（两模式共享公共核心；P 的来源依 softmaxOptional 是否为空分派）
  composition:
    primitives:
      # ── 省显存模式 prologue（softmaxOptional 为空时激活；semantic_cases: memorySaving）──
      - id: fwdGemm          # logits = input_·weight^T（前向 GEMM 重算）
        op: gemm
        inputs: [input_, weight]
        outputs: [logitsR]
      - id: shiftSub         # 减去给定的全局行最大 logitsMaxOptional（all-reduce 结果）
        op: elementwise_binary
        inputs: [logitsR, logitsMaxOptional]
        outputs: [logitsShifted]
      - id: expOp            # exp（max-shift 后 ≤ 0，结果 ∈ (0,1]，数值稳定）
        op: elementwise_unary
        inputs: [logitsShifted]
        outputs: [expLogits]
      - id: normDiv          # 除以给定的全局行和 sumExpLogitsOptional（all-reduce 结果）
        op: elementwise_binary
        inputs: [expLogits, sumExpLogitsOptional]
        outputs: [pRebuilt]
      # ── 高性能模式无 prologue：P := softmaxOptional 直通（semantic_cases: highPerformance）──
      # ── 公共核心（P 依模式取 softmaxOptional 或 pRebuilt；见 formula 注释）──
      - id: updateScale      # U = P*grad[:,None] − (1−maskBit)[:,None]·onehot(maskedTarget)
        op: elementwise_binary
        inputs: [softmaxOptional, pRebuilt, grad, targetMask, maskedTarget]
        outputs: [u]
      - id: dgradGemm        # inputGradOut = U·weight（K=V）
        op: gemm
        inputs: [u, weight]
        outputs: [inputGradOut]
      - id: wgradGemm        # weightGradOut = U^T·input_（K=BT，大 K 规约）
        op: gemm
        inputs: [u, input_]
        outputs: [weightGradOut]
    dataflow:
      intermediates: [logitsR, logitsShifted, expLogits, pRebuilt, u]
      no_leak: true
      fusable_groups:
        - [fwdGemm, shiftSub, expOp, normDiv, updateScale, dgradGemm, wgradGemm]   # 省显存模式全链融合
        - [updateScale, dgradGemm, wgradGemm]                                       # 高性能模式核心链

# NumericalStable 范式（REQUIREMENTS §8.1：中间量数值为每行合法概率分布；exp 前已减全局 max）

numerical_stability:
  required: true
  techniques:
    - name: given_max_subtraction
      applies_to: "省显存模式 exp 之前减去给定的全局行最大值 logitsMaxOptional（all-reduce 结果）；不得本地重算 max 替代给定值"
      rationale: "shifted ≤ 0，exp 结果 ∈ (0,1]，防止大 logits 下 exp 溢出（REQUIREMENTS §8.1）"
      anti_pattern_id: AP-004
    - name: fp32_intermediate_and_accumulator
      applies_to: "logits 重算/softmax 重建/除法走 FP32 语义；两个 GEMM 与 grad_weight 的 BT 维规约在 FP32（accumulator_dtype）累加，输出前仅做一次舍入"
      rationale: "防止 FP16/BF16 中间量溢出与规约累加精度损失（REQUIREMENTS §4.5/§8.3）"
      anti_pattern_id: AP-007
  affects_invariants: false

# ops-precision-standard 浮点计算类混合容差（REQUIREMENTS §4.5）：
# 逐元素 |actual − golden| ≤ atol + rtol*|golden|，且 matched_ratio ≥ required_matched_ratio、
# max_abs_error ≤ max_abs_error_limit；required_matched_ratio/max_abs_error_limit 为该标准的
# 整体判定量，由 ST 测试器消费。
```

## REQUIREMENTS.md 摘要

```markdown
# fused_linear_cross_entropy_loss_grad 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本：A5（Ascend 950PR/950DT，DAV_3510）平台重新开发需求分析，能力基线对齐 A2/3（master 分支 aclnn 文档 + README） | 2026-11-20 | luzx66 |

> **信息来源声明**（本需求分析的证据链，全部只读，未读取任何 op_kernel/op_host 实现代码）：
> - **[基线文档]** `docs/aclnnFusedLinearCrossEntropyLossGrad.md`（master 分支，A2/3 能力基线唯一权威：函数原型、参数、dtype、shape 约束、两种模式、错误码）
> - **[基线文档]** `README.md`（算子目录，master 分支）
> - **[开发日志]** `docs/LOG.md`（用户原始需求、语义澄清、环境信息）
> - **[上游文档]** `matmul/fused_linear_online_max_sum/docs/aclnnFusedLinearOnlineMaxSum.md`、`loss/fused_cross_entropy_loss_with_max_sum/docs/aclnnFusedCrossEntropyLossWithMaxSum.md`（仅用于澄清本算子输入的生产语义：targetMask 极性、maskedTarget 定义、位图打包方式）
> - **[精度标准]** `ops-precision-standard` skill（浮点计算类混合容差）
> - **[架构资料]** `npu-arch` skill（A5/DAV_3510 架构参数）、`ascendc-blaze-best-practice` skill（950 MatMul 类算子公开约束）

## 1. 需求背景

### 1.1 需求来源

- **平台扩展需求**：本算子在 A2（Ascend 910B）/A3（Ascend 910_93）已上线，基线 aclnn 文档产品支持情况中 Ascend 950PR/950DT 当前为 ×（不支持）。本次任务在 A5（Ascend 950PR/950DT，DAV_3510）上**重新开发**本算子：
  - **支持能力与 A2/3 保持一致**（对外接口、输入/输出/属性、dtype、shape 约束、两种模式均不变）；
  - **代码与 A2/3 物理隔离**（独立文件 + 独立 `config/ascend950` 目录，禁止改 A2/3 现有文件加 `#ifdef`）；
  - **不参考现有实现**（不参考/复制 ops-nn 仓本算子的 op_kernel/op_host 实现代码，含历史分支上的 A5 尝试，A5 侧独立全新设计）。
- **业务场景**：词汇表并行（vocabulary parallel）场景下交叉熵损失的反向梯度计算。上游算子 `aclnnFusedLinearOnlineMaxSum` 的 aclnn 文档已标记 Ascend 950PR/950DT 支持（√），本算子补齐 A5 后，"线性层+词汇表并行交叉熵"整条训练链路方可在 A5 上完整运行。
- **本任务性质**：算子扩展场景——**平台扩展**（A2/3 → A5），非功能扩展（不新增 dtype、不新增模式、不变更接口）。

### 1.2 基线对齐

- [x] 用户给定公式（aclnn 基线文档中的两种模式计算公式，语义源自 Megatron fused vocabulary-parallel cross-entropy 的反向实现，公式转录见 §4.2）
- [x] 框架 API（接口行为对齐 Megatron 词汇表并行交叉熵梯度语义；以 aclnn 基线文档公式为唯一权威）
- [ ] 论文公式（不适用）

### 1.3 模型结构分析（融合算子场景）

- **模型结构分析**：大模型训练 LM Head 层反向。前向为 `logits = input·weight^T`（词汇表按 TP 分片，各卡仅持本分片 weight），损失为词汇表并行交叉熵；本算子为该模块的反向，一次调用同时产出叶子节点 `input` 的梯度（grad_input，`[BT,H]`）与 `weight` 的梯度（grad_weight，`[V,H]`），上游依赖 `aclnnFusedLinearOnlineMaxSum`、`aclnnFusedCrossEntropyLossWithMaxSum` 的中间结果及 logits 相关全局通信（all-reduce）结果。
- **设计演进趋势**：为解决超大规模词汇表下 `[BT,V]` 中间量的显存与计算效率问题，业界（Megatron）演进方向是减少 `[BT,V]` 物化与跨卡通信。本算子通过**两种模式**承接该取舍：
  - **高性能模式**（softmaxOptional 非 nullptr）：上游已产出 `[BT,V]` softmax 中间量，本算子直接消费，省一次前向重算 GEMM；
  - **省显存模式**（softmaxOptional 为 nullptr）：不保留 `[BT,V]` softmax，本算子内部用 `logitsMaxOptional`/`sumExpLogitsOptional`（全局通信结果）重算前向 logits 与 softmax，以计算换显存。

## 2. 运行环境

- **服务器型号**：Atlas A5 训练/推理系列（本次目标形态 Ascend 950PR）；A2/3 为既有基线平台（Atlas A2 训练/推理系列、Atlas A3 训练/推理系列）
- **芯片号**：Ascend 950PR / Ascend 950DT（A5）；目标设备实测为 `Ascend950PR_958b`
- **编译宏架构**：DAV_3510（`__NPU_ARCH__=3510`，算子仓目录简称 arch35，构建系统内部宏 `__DAV_C310__` 等价于 `NpuArch::DAV_3510`，不可按数值推断）

**目标环境详情**（引自 docs/LOG.md，主 Agent 实测）：

| 项目 | 内容 |
|------|------|
| 本地开发机 | 无 NPU（x86_64），CANN 9.1.0，ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0 |
| A5 目标环境 | 远程 NPU 主机 123.60.114.41 docker 容器 w30038782（镜像 cann:9.0.1-950-ubuntu22.04-py3.12，x86_64） |
| 目标设备 | Ascend950PR_958b（/dev/davinci0，torch_npu available=True） |
| 目标 CANN | 9.0.1（timestamp 20260625） |
| 目标软件栈 | torch 2.14.0.dev20260719+cpu + torch_npu 2.14.0.dev20260824；容器内含 cmake/git/sshpass |
| 远程主机 driver | 7.0.t9.0.B887 |
| 远程访问方式 | 跳板 123.60.114.238:10136，封装脚本 `/tmp/opencode/npu_ssh.sh`；容器内先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| A2/A3 环境 | 本次为 A5 独立开发，A2/3 能力以 master 分支文档为基线，不要求 A2/3 运行环境 |

## 3. 调用方式

| 调用方式 | 是否支持 | 说明 |
|---------|---------|------|
| ACLNN 调用 | ✅ | 基线唯一文档化调用方式（两段式接口），A5 保持一致；样例 `examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp`（基线已有，A5 侧不修改其 A2/3 行为） |
| torch_npu 单算子 | ❌ | 基线未提供，无需求 |
| torch.compile 入图 | ❌ | 基线未提供，无需求 |
| GE 图模式-静态 shape | 默认支持 | 随 registry 注册默认支持（默认口径，非本次开发验收项） |
| GE 图模式-动态 shape | 默认支持 | 同上（默认口径） |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**：`fused_linear_cross_entropy_loss_grad`（aclnn 接口：`aclnnFusedLinearCrossEntropyLossGrad`）
- **算子功能描述**：词汇表并行场景下交叉熵损失计算模块的梯度部分，解决超大规模词汇表下的显存和计算效率问题。用于计算叶子节点 `input` 和 `weight` 的梯度：
  - 输入 `grad` 为上游损失梯度（每样本一个标量），`input`/`weight` 为前向线性层左/右矩阵，`targetMask`/`maskedTarget` 为目标词在本卡分片的掩码与局部索引，`logitsMaxOptional`/`sumExpLogitsOptional`/`softmaxOptional` 为前向链路的中间量（可选）；
  - 输出 `inputGradOut`（grad_input）与 `weightGradOut`（grad_weight）；
  - **两种路径（模式）**，切换条件为 **`softmaxOptional` 是否为空指针**：
    - **高性能模式**：`softmaxOptional != nullptr`，直接基于上游产出的 softmax 更新并做两个 GEMM；
    - **省显存模式**：`softmaxOptional == nullptr`，需提供有效的 `logitsMaxOptional`、`sumExpLogitsOptional`，算子内部重算 `input·weight^T` 得到 logits 并重建 softmax，再做同样的更新与两个 GEMM；
  - 两模式在相同数学输入下输出等价。
- **仓规划**：`ops-nn-a5` 仓（新克隆，master 基线 e03c2c959），分支 `flceg-a5-redev`，算子目录 `matmul/fused_linear_cross_entropy_loss_grad`；A5 实现与 A2/3 代码物理隔离（见 §9）。

### 4.2 数学公式

**符号约定**（与基线文档一致）：
- `BT`：样本 token 数（= grad 长度 = input 第 1 维）
- `V`：本卡词汇表分片大小 partition_vocab_size（= weight 第 1 维，`V ≥ 128`）
- `H`：隐藏层大小（= input 第 2 维 = weight 第 2 维）
- `⊙`：逐元素乘；`·`：矩阵乘；`x.unsqueeze(-1)`：列向量广播；`x.view(-1)`：展平

#### 4.2.1 高性能模式（softmaxOptional 非 nullptr）

$$
\text{softmax} \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = \mathbf{1} - \text{target\_mask}.view(-1) \in \mathbb{R}^{BT}
$$

$$
\text{softmax}[\text{arange\_1d}, \text{masked\_target}] \leftarrow \text{softmax}[\text{arange\_1d}, \text{masked\_target}] - \text{softmax\_update}
$$

$$
\text{softmax} \leftarrow \text{softmax} \odot \text{grad}.unsqueeze(-1) \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{softmax} \cdot \text{weight}^T \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{softmax}^T \cdot \text{input} \in \mathbb{R}^{V \times H}
$$

> 记号说明（见 §12 疑点 1）：按 shape 约束 weight = `[V,H]`，上式中 `grad_input` 的维度自洽形式为 `grad_input = softmax · weight`，即 `grad_input[i,h] = Σ_v softmax[i,v]·weight[v,h]`，与省显存模式公式一致；两模式数学语义不受该记号差异影响。

#### 4.2.2 省显存模式（softmaxOptional 为 nullptr）

$$
\text{vocab\_parallel\_logits} = \text{input} \cdot \text{weight}^T \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{logits\_sub} = \text{vocab\_parallel\_logits} - \text{logits\_max}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} = \exp(\text{logits\_sub}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} \gets \frac{\text{exp\_logits}}{\text{sum\_exp\_logits}.unsqueeze(-1)} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_logits} = \text{exp\_logits} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_2d} = \text{grad\_logits}.view(-1, \text{partition\_vocab\_size}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \quad \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = 1 - \text{target\_mask}.view(-1) \quad \in \mathbb{R}^{BT}
$$

$$
\text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] \gets \text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] - \text{softmax\_update}
$$

$$
\text{grad\_logits} \gets \text{grad\_logits} \odot \text{grad}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{grad\_logits} \cdot \text{weight} \quad \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{grad\_logits}^T \cdot \text{input} \quad \in \mathbb{R}^{V \times H}
$$

#### 4.2.3 统一语义（供 spec 生成 / ST golden 构造使用）

两种模式先得到同一中间量 `P ∈ R^{BT×V}`（每行合法概率分布），再统一更新与投影：

$$
P[i,j] = \text{softmaxOptional}[i,j] \qquad \text{(高性能模式)}
$$

$$
P[i,j] = \frac{\exp\big((\text{input}\cdot\text{weight}^T)[i,j] - \text{logits\_max}[i]\big)}{\text{sum\_exp\_logits}[i]} \qquad \text{(省显存模式)}
$$

$$
U[i,j] = P[i,j]\cdot\text{grad}[i] - \mathbb{1}\{j = \text{masked\_target}[i]\}\cdot\big(1 - \text{target\_mask\_bit}[i]\big)
$$

$$
\text{grad\_input}[i,h] = \sum_{j=0}^{V-1} U[i,j] \cdot \text{weight}[j,h] \qquad \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight}[j,h] = \sum_{i=0}^{BT-1} U[i,j] \cdot \text{input}[i,h] \qquad \in \mathbb{R}^{V \times H}
$$

其中 `target_mask_bit[i]` 为 targetMask 第 i 个 bit（语义见 §4.3 与 §11：bit=1 表示词 ID 越出本卡分片范围，此时 `softmax_update=0`，本卡不做减 1；bit=0 表示在范围内，在 `masked_target[i]` 位置减 1，即标准交叉熵梯度的 one-hot 减法）。`masked_target[i] = target[i] − vocabStartIndex`（范围内）或 0（越界，见 §11）。

### 4.3 输入输出规格

#### 4.3.1 参数总表（以基线 aclnn 文档为唯一权威）

| 参数名 | 输入/输出 | 语义 | 数据类型 | 格式 | 维度 | shape / 约束 | 非连续Tensor |
|-------|----------|------|---------|------|------|-------------|:---:|
| grad | 输入 | 当前节点（loss）的梯度，公式中的 grad | FLOAT32 | ND | 1 | `[BT]`，支持空 tensor | √ |
| input | 输入 | 矩阵乘的输入矩阵（叶子节点），公式中的 input | FLOAT16、BFLOAT16 | ND | 2 | `[BT,H]`，第 1 维长度与 grad 相同，支持空 tensor | √ |
| weight | 输入 | 矩阵乘的权重矩阵（叶子节点），公式中的 weight | FLOAT16、BFLOAT16 | ND | 2 | `[V,H]`，dtype 与 input 相同；**第 1 维长度不支持小于 128（V ≥ 128）**；第 2 维长度与 input 第 2 维相同 | √ |
| targetMask | 输入 | 中间变量，词 ID 掩码位图，公式中的 target_mask | UINT8 | ND | 1 | 每 1 bit 代表 1 个布尔值（0=false，1=true，极性语义见 §11：1=越出本卡分片范围）；**shape 长度（字节）× 8 ≥ BT** | √ |
| maskedTarget | 输入 | 中间变量，词 ID 映射到本卡分片的局部索引，越界目标由 targetMask 掩码，公式中的 masked_target | INT64、INT32 | ND | 1 | `[BT]`，shape 长度与 grad 相同 | √ |
| labelSmoothing | 输入（host 标量） | 标签平滑系数 | FLOAT32 | - | - | **目前仅支持取值为 0** | - |
| logitsMaxOptional | 可选输入 | 中间变量，全局 logits 的最大值（all-reduce 结果），公式中的 logits_max | FLOAT32 | ND | 1 | `[BT]`；支持 nullptr（此时必须提供有效 softmaxOptional） | √ |
| sumExpLogitsOptional | 可选输入 | 中间变量，处理后的 logits（exp 和，all-reduce 结果），公式中的 sum_exp_logits | FLOAT32 | ND | 1 | `[BT]`；支持 nullptr（此时必须提供有效 softmaxOptional） | √ |
| softmaxOptional | 可选输入 | 中间变量，矩阵乘后归一化的 softmax，公式中的 softmax | FLOAT32 | ND | 2 | `[BT,V]`：第 1 维长度与 grad 相同，第 2 维长度与 weight 第 1 维相同；支持 nullptr（此时必须提供有效 logitsMaxOptional、sumExpLogitsOptional）；**非 nullptr 时 logitsMaxOptional/sumExpLogitsOptional 无效** | √ |
| inputGradOut | 输出 | 叶子节点 input 的梯度，公式中的 grad_input | FLOAT16、BFLOAT16 | ND | 2 | `[BT,H]`：第 1 维长度与 grad 相同，第 2 维长度与 weight 第 2 维相同；dtype 与 input 相同 | √ |
| weightGradOut | 输出 | 叶子节点 weight 的梯度，公式中的 grad_weight | FLOAT16、BFLOAT16 | ND | 2 | `[V,H]`：第 1 维长度与 weight 第 1 维相同，第 2 维长度与 input 第 2 维（H）相同；dtype 与 input 相同（文档参数表文字描述与公式有出入，以公式 V×H 与调用示例 `{V,H}` 为准，见 §12 疑点 2） | √ |
| workspaceSize | 输出 | Device 侧 workspace 大小 | uint64_t* | - | - | - | - |
| executor | 输出 | op 执行器 | aclOpExecutor** | - | - | - | - |

#### 4.3.2 内存重叠 / stride 约束

- **stride（非连续）**：上表全部 tensor 参数均支持非连续 Tensor（基线文档"非连续Tensor"列全部为 √）。
- **内存重叠（alias）**：基线文档未声明任何输入/输出间允许内存重叠，按**不支持**处理；A5 侧实现与 ST 用例均不得构造输入输出重叠（含 softmaxOptional 与输出的重叠）。
- **softmaxOptional 的中间量性质**：其为"中间变量"性质的输入，公式中对 softmax 有原位更新（`←`）记号；基线文档未声明调用后其内容是否保留原值。ST 不校验其调用后内容；A5 实现可自由选择原位更新或 workspace 中转（设计自由度，不构成对外契约）。

#### 4.3.3 边界情况处理

| 边界情况 | 处理 |
|---------|------|
| 空 tensor（grad、input 支持，即 BT=0） | 基线声明支持；此时 inputGradOut 为 `[0,H]`，weightGradOut 为 `[V,H]`（对 0 行求和，数学上为全 0），具体行为以 ST 验证对齐基线 |
| BT 非 8 的倍数 | targetMask 按位图打包，生产侧将尾部 padding bit 置 1（越界语义，见 §11）；本算子仅读取前 BT 个 bit |
| V < 128 | 参数校验报错（ACLNN_ERR_PARAM_INVALID，161002） |
| labelSmoothing ≠ 0 | 参数校验报错（ACLNN_ERR_PARAM_INVALID，161002） |
| 三可选输入全空 / 组合不满足模式条件 | 参数校验报错（ACLNN_ERR_PARAM_NULLPTR，161001），见 §5.3 |

### 4.4 数据类型支持

- [x] fp16
- [x] bfloat16
- [ ] fp32（input/weight/输出不支持；FP32 仅出现在标量/向量辅助输入 grad、logitsMaxOptional、sumExpLogitsOptional、softmaxOptional 与 host 标量 labelSmoothing）
- [ ] int8 / fp8 / 其他（不支持，A5 与 A2/3 基线一致，不做扩展）

**dtype 组合矩阵**（A5 与 A2/3 完全一致）：

| 参数 | FLOAT16 | BFLOAT16 | FLOAT32 | UINT8 | INT32 | INT64 |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| grad | - | - | ✅（固定） | - | - | - |
| input | ✅ | ✅ | - | - | - | - |
| weight | 与 input 相同 | 与 input 相同 | - | - | - | - |
| targetMask | - | - | - | ✅（固定） | - | - |
| maskedTarget | - | - | - | - | ✅（二选一） | ✅（二选一） |
| labelSmoothing | - | - | ✅（host float，仅 0） | - | - | - |
| logitsMaxOptional | - | - | ✅（固定） | - | - | - |
| sumExpLogitsOptional | - | - | ✅（固定） | - | - | - |
| softmaxOptional | - | - | ✅（固定） | - | - | - |
| inputGradOut | 与 input 相同 | 与 input 相同 | - | - | - | - |
| weightGradOut | 与 input 相同 | 与 input 相同 | - | - | - | - |

即有效组合为：**input/weight/inputGradOut/weightGradOut 同属 {FP16, BF16} 之一（输出跟随输入）× maskedTarget ∈ {INT32, INT64}，共 2×2=4 组**；两种模式（高性能/省显存）对全部 4 组均适用。


<!-- 中间内容已省略；如需要，请直接读取 REQUIREMENTS.md 原文。 -->


## 6. 图模式 IR 定义（可选）

不适用：基线 aclnn 文档未提供独立 IR 定义，本次 A5 开发以 aclnn 接口能力为契约；GE 图模式随算子 registry 注册默认支持（§3），无独立 IR 需求，不自行定义。

## 7. 性能要求（可选）

- 基线 aclnn 文档与开发日志均**未设定量化性能指标**（LOG.md 中 3.2 性能达标验收为可选项）。
- **定性目标**：A5 实现应合理利用 DAV_3510 的 Cube（GEMM）与 Vector（更新/exp/除法）能力，整体效率与 A2/3 版本相当或更优，不引入明显性能回退。
- 如后续需要量化验收（利用率/带宽/延迟基线），由主 Agent 在性能验收阶段补充设定；本需求分析不自行编造指标。

## 8. 约束与要求

### 8.1 计算约束

- `labelSmooting` 仅支持 0（不支持标签平滑路径，非 0 报 161002）；
- `V ≥ 128`（weight 第 1 维，不满足报 161002）；
- 空 tensor：grad、input 支持空 tensor（BT=0）；
- 中间量 `[BT,V]`（softmax / grad_logits）数值为每行合法概率分布（省显存模式经 max 减、exp、归一化重建，数值稳定）；中间计算不得产生溢出（exp 前已减全局 max，exp 结果 ≤ 1 量级）；
- 省显存模式内部重算 `input·weight^T`（前向 GEMM 重算），高性能模式不重算。

### 8.2 资源约束（可选）

- 基线文档未声明 workspace 上限、对齐、核数等资源约束；A5 侧无新增资源约束要求。
- 实现遵循通用 CANN 约定（如 32 字节对齐惯例）属设计/实现层事项，不构成对外契约。

### 8.3 确定性计算（适用：含 Reduce / 矩阵运算）

- **默认支持**：是（基线文档约束说明："aclnnFusedLinearCrossEntropyLossGrad 默认确定性实现"，A5 保持一致）。
- **累加顺序**：grad_weight 对 BT 维规约、两个 GEMM 的 K 维累加均需**固定累加顺序**（相同输入必产生相同输出）；并行/split-K 类切分必须采用确定性合并次序。
- **数值精度**：确定性要求不与高精度累加冲突（建议 FP32 累加，见 §4.5）。
- **性能影响**：确定性可能限制自由归约（如原子累加、乱序合并），设计阶段在满足确定性与精度的前提下优化。
- **实现策略**：固定切分 + 固定序累加，或确定性两阶段 split-K（先分片后按固定顺序合并）；由 1.3 方案设计确定。

### 8.4 特殊约束

- **代码隔离（硬性要求，详见 §9）**：A5 实现独立文件、独立 `config/ascend950` 目录，禁止修改 A2/3 现有文件加 `#ifdef`，禁止参考/复制仓内已有实现（含历史分支）。
- **接口不得变更**：对外 aclnn 接口（签名、参数语义、dtype、shape 约束、两种模式、错误码）与基线完全一致，本次开发仅新增 A5 平台支持。
- 其余输入 shape、dtype、广播规则、边界情况等约束已在 §5.3 说明，此处不重复。

## 9. 代码隔离要求（A5 独立开发核心约束）

引自用户原始需求与 LOG.md 语义澄清，为本次开发的**硬性验收项**：

1. **独立文件**：A5 的 kernel / host / tiling / api 实现全部放入新增独立文件，不复用、不修改 A2/3 既有实现文件；
2. **独立构建目录**：A5 平台适配放入独立 `config/ascend950` 目录（A2/3 的既有 config 目录不动）；
3. **禁止 #ifdef 侵入**：严禁在 A2/3 现有文件中添加任何 `#ifdef`/条件编译分支来承载 A5 逻辑；
4. **禁止参考现有实现**：不参考、不复制 ops-nn 仓本算子已有 op_kernel/op_host 实现代码（含历史分支如 flceg-a5-final、fused_linear_cross_entropy_loss_grad-ascend950 上的 A5 尝试）；A5 侧独立全新设计（能力对齐的信息来源仅限 master 分支 aclnn 文档 + README）；
5. **能力一致**：对外能力（§4、§5 全部内容）与 A2/3 基线一致，不增不减不改。

## 10. 可行性评估（A5 / DAV_3510）

### 10.1 负载画像

以典型词汇表并行训练形态估算（示例 BT=8192、V=16384（128K 词表/8 卡）、H=4096）：

| 路径 | 计算量 | 主要访存 |
|------|--------|---------|
| 高性能模式 | 2 个 GEMM：`[BT,V]×[V,H]`（grad_input）+ `[V,BT]×[BT,H]`（grad_weight）≈ 4·BT·V·H ≈ 2.2 TFLOP | softmax `[BT,V]` FP32 ≈ 512MB（读 1~2 次）；weight/input FP16 ≈ 128MB/64MB；输出 ≈ 192MB |
| 省显存模式 | 高性能模式全部 + 1 个前向重算 GEMM `input·weight^T` ≈ 6·BT·V·H ≈ 3.3 TFLOP | 另加 logits `[BT,V]` 的生成与消费（写+读） |
| Vector 逻辑 | softmax_update 行 scatter 减法（每行 1 元素）+ `[BT,V]` 广播乘 +（省显存模式）exp/除法 | 与上述访存重叠 |

### 10.2 A5 能力匹配初判（依据 npu-arch 公开架构参数）

- **算力（Cube）**：DAV_3510 Cube 原生支持 FP16/BF16 MMAD（本算子不需要 FP8/MX 等新格式），950PR Cube 核数 28（PCIE 形态）/32（Server 形态）、频率 1.65GHz。TFLOP 级 GEMM 负载由 Cube 阵列承载，无算力缺口；950 上 MatMul 类融合算子推荐走 Blaze/tensor_api 路线（`ascendc-blaze-best-practice` 适用范围：Basic MatMul 及其融合变体）。
- **访存（MTE/HBM）**：`[BT,V]` FP32 中间量（示例 512MB）远超单核 UB（248KB/核）与 L2（950PR 112~128MB），必须分块流式处理；950PR 公开 HBM 带宽 1.6/1.4 TB/s（PCIE/Server），配合按块复用（GEMM 分块天然复用 A/B 矩阵）可承载。A5 相对 A2 的 Buffer 增强（L0C 128→256KB、UB 192→248KB、BT buffer 1→4KB）有利于更大 tile 与更少搬运轮次。
- **Vector 侧**：行更新（scatter 减 1，每行 1 元素，成本可忽略）与 `[BT,V]` 广播乘/exp/除法为带宽型负载；DAV_3510 Vector 为 **SIMD-Regbase + SIMT** 架构（A2 为 SIMD-Membase），MemBase 风格代码可兼容编译，性能敏感路径建议 RegBase 编程（设计阶段决策）；A5 新增 L0C→UB 等 CV 直通通路对 GEMM 与 Vector 段的衔接（如 softmax 中间量直送）有利。
- **grad_weight 大 K 规约**：K=BT（可达数万）的 GEMM，需 split-K/分块累加；结合 §8.3 确定性要求，须固定合并顺序——Blaze 累加模式可表达，属设计层问题而非架构阻塞。
- **模式差异**：省显存模式多一个前向重算 GEMM，且 softmax 重建（exp+除）需与前向 GEMM 出数衔接；工程上即"GEMM→Vector→GEMM→GEMM"多段流水编排，A5 上无架构级不可行点。

### 10.3 结论与风险清单

**结论：A5 实现可行，无架构级阻塞。** 风险集中在工程实现层，移交 1.3 方案设计解决：

| # | 风险点 | 缓解方向 |
|---|--------|---------|
| 1 | `[BT,V]` FP32 中间量的分块/流式与 GEMM 融合调度（两模式差异大） | Blaze 分块 + Vector epilogue/prologue 融合；高性能模式直接消费上游 softmax |
| 2 | grad_weight 大 K 规约 + 确定性累加顺序 | 固定序 split-K，FP32 累加 |
| 3 | 行 scatter 更新与广播乘的 Vector 实现 | RegBase/SIMT 路线；注意 BT 非 8 倍数的位图尾部处理 |
| 4 | 多核切分与负载均衡（28/32 Cube 核，两 GEMM 形态不同） | Tiling 设计（1.3/1.4 阶段） |
| 5 | 空 tensor（BT=0）边界 | 走查 + ST 边界用例 |

## 11. 上游数据流与输入语义来源

本算子为词汇表并行交叉熵模块的梯度段，输入由以下链路产生（均为仓内文档佐证，非实现代码）：

```
aclnnFusedLinearOnlineMaxSum(input, weight, target, vocabStartIndex, vocabEndIndex)
  ├─ targetMaskOut（UINT8 位图）──────────┐
  ├─ maskedTargetOut（INT32/INT64）──────┤
  ├─ logitsMaxLocalOut / sumExpLogitsLocalOut ──→ 全局通信（all-reduce：max / sum）
  │                                        ├─ logitsMaxOptional（全局行最大值）
  │                                        └─ sumExpLogitsOptional（全局 exp 行和）
  └─ vocabParallelLogitsOutOptional ──→ aclnnFusedCrossEntropyLossWithMaxSum
                                          └─ softMaxOutOptional（FP32 softmax）──→ softmaxOptional
```

**关键生产语义**（引自 `aclnnFusedLinearOnlineMaxSum` 文档，用于澄清本算子输入的极性与取值）：

1. **targetMask 极性**：`targetMask = (target < vocabStartIndex) | (target > vocabEndIndex)`，即 **bit=1（true）⟺ 词 ID 越出本卡分片范围**；对应本算子 `softmax_update = 1 − target_mask` 中：范围内样本 update=1（在目标位置减 1，标准 CE 梯度 one-hot 减法），越界样本 update=0（本卡不改动）。基线文档中"是否在目标范围内"的措辞以上游定义为准澄清（见 §12 疑点 3）。
2. **maskedTarget 取值**：范围内为 `target − vocabStartIndex`（∈ [0, V)）；越界为 0（合法下标，减 0 无副作用）。
3. **位图打包**：`alignNum = (BT + 7) / 8 * 8`；第 p 个 bit（p < BT）为该样本 mask，**padding bit（BT ≤ p < alignNum）置 1**；字节 k 打包第 8k~8k+7 个 bit（LSB-first）。故本算子只需读取前 BT 个 bit，约束"字节长度×8 ≥ BT"由此而来。
4. **softmaxOptional 语义**：`aclnnFusedCrossEntropyLossWithMaxSum` 的 `softMaxOutOptional = exp(vocabParallelLogits − logits_max) / sum_exp_logits`（FP32，使用全局 all-reduce 后的 max/sum），即省显存模式在本算子内重算的同一量。
5. **grad 语义**：上游损失对标量输出的梯度，每 token 一个标量（`[BT]`，FP32）。

## 12. 基线文档疑点与澄清记录

> 以下为本需求分析过程中发现的基线 aclnn 文档内部不一致/含糊点。**本次开发不得擅自变更基线文档接口规格**，处理原则如下，供 1.2.5 spec 生成与后续评审采纳：

| # | 疑点 | 现状 | 采纳结论 | 依据 |
|---|------|------|---------|------|
| 1 | 高性能模式公式 `grad_input = softmax · weight^T` 与 weight=`[V,H]` 的 shape 约束维度不自洽（`[BT,V]·[H,V]` 不成立） | 基线文档公式原文如此 | 按维度自洽语义采纳：`grad_input = softmax · weight`，即 `grad_input[i,h] = Σ_v softmax[i,v]·weight[v,h]`；与省显存模式公式 `grad_logits · weight`、§4.2.3 统一语义、调用示例一致，两模式数学等价性不受影响 | §4.2.2、§4.3.1 shape 约束、调用示例 `{BT,H}` 输出 |
| 2 | weightGradOut 参数表描述"第 2 维长度与输入 grad 长度相同"与公式 `grad_weight ∈ R^{V×H}` 及示例 `{V,H}` 矛盾 | 基线文档参数表文字 | 采纳公式与调用示例：**weightGradOut = `[V,H]`**（第 1 维=weight 第 1 维，第 2 维=input 第 2 维=H）；与 dW 梯度语义一致（同形状于 weight 供优化器更新） | §4.2.1/4.2.2 公式、调用示例 weightGradOutShape={V,H} |
| 3 | targetMask 参数表描述"代表对应词ID是否在目标范围内，1=true"若按字面（1=在范围内）与公式 `softmax_update = 1 − target_mask` 的数学意义（应在范围内减 1）相反 | 基线文档措辞含糊 | 以上游生产算子文档公式为准澄清：**bit=1 ⟺ 越出本卡分片范围**（`target < vocabStart || target > vocabEnd`），此时 update=0 不减；bit=0 ⟺ 范围内，update=1 在目标位减 1。公式与上游语义完全自洽 | `aclnnFusedLinearOnlineMaxSum` 文档计算公式 5/6/8 |
| 4 | 任务书提及的英文版文档 `aclnnFusedLinearCrossEntropyLossGrad_en.md` 在 master 与开发分支均不存在 | `git ls-tree` 核实仅有中文版 | 能力基线以中文版 aclnn 文档为唯一权威，无影响 | git ls-tree master/HEAD |
| 5 | softmaxOptional 被原位更新（公式 `←` 记号）但对外仅声明为"输入"，调用后内容是否保留未声明 | 基线文档未声明 | 不构成对外契约：ST 不校验其调用后内容；A5 实现可选原位更新或 workspace 中转（设计自由度） | §4.3.2 |

---

**下一步**：进入 1.2.5 spec 生成（L0 数学契约 + 12-stage 校验），本文件的 §4.2.3 统一语义、§4.4 dtype 组合矩阵、§4.3.1 shape 约束、§4.5 容差、§12 澄清结论为 spec 的直接输入。
```

## 模板摘录

```markdown
## 3. 实现方案

### 3.1 技术路径决策

技术路径选型：RegBase / MemBase / SIMT / 混合。说明选型理由及架构约束。

### 3.2 模板划分总览

基于 `dtype_policy`、`outputs[].shape_rule`、`broadcast`、`boundary_conditions`、目标芯片和性能目标规划 TilingKey/模板。

必须包含：
- 模板划分表
- 每个模板的触发条件
- dtype 覆盖
- shape/layout 覆盖
- 该模板存在的原因

若 `op.paradigm_routing` 存在，模板划分表必须增加「范式分区」列，按 paradigm_routing.cases 分行。每个分区对应独立的 Kernel 模板架构（不同的数据流、Buffer 模型和 API 调用序列），TilingKey 须编码分区标识。示例表头：

| 模板 ID | 范式分区 | 激活范式 | 触发条件 | dtype 覆盖 | shape 覆盖 | 原因 |
| --- | --- | --- | --- | --- | --- | --- |

### 3.3 TilingData 结构体

设计 TilingData 字段。字段必须能支撑模板选择、shape 推导、tile 大小、循环次数、边界处理和 workspace/UB 规划。

### 3.4 Host 侧 Tiling 方案

说明 Host 侧如何读取输入 shape/dtype/属性，如何计算 TilingKey、TilingData 和 workspace。

要求：
- shape 和 dtype 规则必须直接对应 `spec.yaml`。
- 不得使用废弃宏 `BEGIN_TILING_DATA_DEF` 或 `TILING_KEY_IS`。
- TilingKey 选择建议使用模板参数和 `ASCENDC_TPL_SEL_PARAM`。
- 若 `op.paradigm_routing` 存在，Host 侧必须读取 `paradigm_routing.attribute` 属性值，映射到对应的范式分区 ID，并写入 TilingKey/TilingData。不同分区的 TilingData 字段可不同。

### 3.5 Kernel 侧计算方案

描述 Kernel 模板实例化、Init、Process、主循环、尾块处理、边界 case 和输出写回。

要求：
- 算法步骤必须足够具体，使开发者能按文档实现。
- 空 Tensor、标量、广播、rank 边界等有效 case 必须与 spec 一致。

### 3.6 API 映射

用表格记录计算步骤到 Ascend C API 的映射：

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |

不得把未验证 API 写成“已验证”。如果文档未查到，标记“待验证”并说明后续动作。

### 3.7 API 验证记录

记录每个关键 API 的可信来源：

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |

可信来源只包括官方文档和用户明确提供的资料。

### 3.8 数据流设计

说明每个模板的数据搬入、计算、临时缓冲、数据搬出。可使用 Mermaid 或编号步骤。

### 3.9 内存管理

列出 UB、L1、workspace、scalar/register 元数据和 double buffer 决策。

必须包含 Buffer 大小公式，并说明 dtype 对 element size 的影响。

### 3.10 UB 容量验证

用目标架构的 UB 预算验证：

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |

已知默认值：
- DAV_2201: 总 UB 192 KB，向量可用按 184 KB 估算。
- DAV_3510: 总 UB 248 KB，向量可用按 248 KB 估算。

若算子需要更精确预算，写明需要通过平台文档或运行环境确认。
```
