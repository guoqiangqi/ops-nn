# SPEC_REVIEW — fused_linear_cross_entropy_loss_grad（CP1.5 前置独立评审）

**状态**: ✅通过

**spec.yaml 路径**: matmul/fused_linear_cross_entropy_loss_grad/docs/spec.yaml
**REQUIREMENTS.md 路径**: matmul/fused_linear_cross_entropy_loss_grad/docs/REQUIREMENTS.md

**评审方法**: 17 条 SPEC-* 条款逐项对照 spec ↔ REQUIREMENTS 机器可判项；独立重跑 12-stage 校验器（`validate_spec.py`，python3.12）；核对 5 个注册表（chip / error_code / category_paradigm / machine_check / anti_pattern）；formula 与 REQUIREMENTS §4.2.3 统一语义逐行数学核对；§12 三处基线疑点采纳落位核对。

**12-stage 独立复核结果**（与生成记录一致）:
- stage 1–8、11、12 = PASS；stage 9/10 = SKIP（`reference_oracle.absent=true`，预期内）
- stage 11 附加 INFO：2 条 invariants（`batch_split_associativity` / `no_leak`）kind 暂不支持机器执行，值校验未实际执行
- stage 12 附加 INFO：7 条 extreme 中 3 条 `matches_oracle` 因 oracle 不可达跳过对拍、1 条 `equals` kind 不支持机器复核；3 条 `nan_propagates` 实际执行
- overall = **PASS**

---

## 17 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---------|------|-------------|------------------|------------|
| SPEC-CHIP-1 | ✓ | `supported_chips: [Ascend950PR, Ascend950DT]` | §2 芯片号 Ascend 950PR / Ascend 950DT（目标设备 Ascend950PR_958b） | 集合相等；chip_registry 中两芯片均注册且 `DAV_3510: [Ascend950PR, Ascend950DT]` 映射一致；A2/3 为既有基线平台非本次目标，spec 仅列 A5 正确 |
| SPEC-DAV-1 | ⚠ | v1 暂缓 | §2 编译宏 DAV_3510（`__NPU_ARCH__=3510`） | `dav_macros` 尚未纳入 spec schema，由 REQUIREMENTS / DESIGN 承载 |
| SPEC-DTYPE-1 | ✓ | `supported_combinations` 4 组：input_/weight/两输出 ∈ {fp16, bf16} × maskedTarget ∈ {int64, int32}，grad/targetMask/logitsMax/sumExp/softmax 固定 dtype | §4.4 dtype 组合矩阵："2×2=4 组"，两模式对全部 4 组均适用 | 逐组对照完全一致（fp16×int64 / fp16×int32 / bf16×int64 / bf16×int32）；输出 dtype=input_ dtype 与 §5.3 类型推导规则一致；可选输入在组合表中按固定 dtype 填入 |
| SPEC-DTYPE-2 | ✓ | grad=[float32]、input_/weight=[float16,bfloat16]、targetMask=[uint8]、maskedTarget=[int64,int32]、logitsMax/sumExp/softmax=[float32]；输出 `dtype_rule = input_.dtype` | §4.4 dtype 矩阵逐参数 dtype | 每个输入的 dtype_set 与 REQ 逐项相等；FP32 仅出现在标量/向量辅助输入（grad 等 4 个 + host 标量 labelSmoothing→attributes），与 §4.4 "fp32（input/weight/输出不支持）"一致 |
| SPEC-IO-1 | ✓ | 8 tensor 输入（grad, input_, weight, targetMask, maskedTarget, logitsMaxOptional, sumExpLogitsOptional, softmaxOptional）+ 2 输出（inputGradOut, weightGradOut） | §5.1 ACLNN 签名 / §4.3.1 参数总表 | 数量与名字集合对齐；`input_` 为 aclnn 参数 `input` 的强制别名（表达式沙箱将 `input` 列入禁用标识符），spec 头部注明一一对应，spec→aclnn 映射无歧义；labelSmoothing（host 标量）正确归入 attributes；workspaceSize/executor 为 aclnn 机制性输出不入 spec，正确 |
| SPEC-ATTR-1 | ✓ | `attributes = [labelSmoothing]`（float32，default 0.0，machine_constraint float_in_range [0,0]） | §5.1 签名中唯一非张量参数 labelSmoothing；§4.3.1 "目前仅支持取值为 0" | 集合相等；无凭空注入的 dim/keep_dims 类归约轴 attribute（本算子无归约轴参数，axis_source 处理正确）；"仅 0" 约束由 machine_constraint [0.0, 0.0] 显式表达，对应 161002-① |
| SPEC-ARG-1 | ⚠ | v1 暂缓 | §5.1 参数顺序 | `interface_binding.arg_order` 尚未纳入 schema，待扩展后启用 |
| SPEC-ERROR-1 | ⚠ | `error_codes: [null_input, shape_mismatch, dtype_not_supported, attribute_value_out_of_range]`（runtime-agnostic 语义类别） | §5.3 错误码表：161001（①非可选空指针 ②省存模式缺可选）/ 161002（①labelSmoothing≠0 ②dtype ③format ④shape 含 V<128）/ 361001（平台不支持） | 可表达类别全覆盖：161001①②→null_input（boundary 3 条 raises_error 用例）、161002①→attribute_value_out_of_range、②→dtype_not_supported、④→shape_mismatch（boundary 5 条用例）。**两条 REQ 条目无对应语义类别**：161002-③ format 不在支持范围——error_code_enum.yaml（权威枚举仅 6 值）无 format 类别，spec 无法表达且不可自行添加（stage 1 会 FAIL）；361001 平台检查属 runtime 层，registry 定位"仅输入/属性非法类"，平台白名单已由 SPEC-CHIP-1 承载。属 schema/registry 表达力边界而非 spec 可修复缺漏，不构成 ❌，但 ST 层需知悉（见必看清单） |
| SPEC-PERF-1 | ⚠ | v1 暂缓 | §7 性能要求（基线与开发日志均未设定量化指标，仅定性目标） | `performance_baseline` 尚未纳入 schema；REQ 本身亦无可转录的量化指标 |
| SPEC-RES-1 | ⚠ | v1 暂缓 | §8.2 资源约束（基线未声明 workspace 上限/对齐） | `performance_budget` 尚未纳入 schema |
| SPEC-FORMULA-1 | ⚠ | formula（numpy_expr，省显存模式正则）引用 7/8 输入：grad、input_、weight、targetMask、maskedTarget、logitsMaxOptional、sumExpLogitsOptional | §4.2.2 省显存公式 / §4.2.3 统一语义 / §4.1 两模式 | **softmaxOptional 未出现在 formula 字符串**（字面检查不满足）。属有意设计：formula 以省显存模式为 canonical（覆盖全链 GEMM→max-shift exp→归一化→更新→两反向 GEMM），高性能模式（P=softmaxOptional 直通）语义在头部注释、`semantic_cases.highPerformance.required=[softmaxOptional]`、composition `updateScale.inputs`（P 依模式取 softmaxOptional 或 pRebuilt）中完整补全。单条 numpy_expr 无法表达按 nullptr 分派的双模式（schema 无 mode_formula 字段）。已引用 7 输入的数学语义逐行核对与 §4.2.3 一致（见下方"formula 数学核对"）。列入必看清单人确认 |
| SPEC-FORMULA-2 | ⚠ | stage 10 = **SKIP**（oracle absent=true） | §4.2 两模式公式 / §4.5 比对口径 | 按判定细则②：SKIP = 未验证，记 ⚠ 不记 ✓。替代机器校验亦有缺口：stage 11 两条 invariants 均为 kind_not_executable（值校验跳过）；stage 12 中 3 条 matches_oracle（fp16 上溢边界 / targetMask 全 0 / 全 1）因 oracle 不可达跳过对拍、1 条 equals（全零输出）不支持机器复核；仅 3 条 nan_propagates 实际执行。**公式-语义等价性当前无任何机器验证证据**，ST golden（CPU 高精度按 §4.2.3 构造）是唯一锚点——列入必看清单保留验证缺口 |
| SPEC-LAYOUT-1 | ✓ | 全输入 layout=ND，2D 矩阵 [BT,H]/[V,H]/[BT,V]，无通道轴 | §4.3.1 全参数 ND；§5.3 "广播规则：不适用" | 三查均过：① 规约轴显式——formula 以 np.matmul 表达 K=V（dgrad）/K=BT（wgrad）两 GEMM 轴向，位图轴由 global_constraints `targetMask.numel*8 >= BT` + formula `unpackbits(...)[:BT]` 显式；② 用例自洽——15 条 boundary + 7 条 extreme 逐条核对（grad/maskedTarget/logitsMax/sumExp 长度==BT、targetMask 字节数×8≥BT 含故意的 56<64 报错用例、softmaxOptional=(BT,V) 与 weight.dim0 一致）全部自洽；③ 无 NCHW/NHWC 通道位问题——2D 矩阵布局与调用框架（PyTorch 线性层）直接对应，无 transpose/适配层需求 |
| SPEC-ORACLE-1 | ✓ | `invariants: [batch_split_associativity(kind: associative_along_batch), no_leak(kind: no_leak_intermediates)]`；`reference_oracle.absent=true` | §4.2.3 求和结构 / §8.3 确定性 split-K 数学基础 | absent=true 下①强制满足：`batch_split_associativity` 为**值级代数不变量**（weightGradOut 对 BT 维求和的分批结合律），可由 REQ §4.2.3 的 Σ_i 求和结构**不依赖 formula 形式独立推出**，非 formula 自反重述；`no_leak` 为结构项。判定细则①②③均过。**强度问题**（人复核）：结合律对一切"行独立"计算普遍成立，卡不住掩码极性反/one-hot 错位类缺陷——此类锚点实际由 extreme 的 targetMask 全 0/全 1/全零输出用例承载，见必看清单 |
| SPEC-PARADIGM-1 | ✓ | `paradigms: [Contraction, Broadcast, ScatterUpdate, MaskPredicate, NumericalStable, FusedComposite]`；`paradigm_groups: [{kind: fusion, paradigms: [Contraction, Broadcast, ScatterUpdate, MaskPredicate]}]` | §4.1/§4.2 计算语义 / §8.1 数值稳定 / §11 掩码语义 | category=FusedComposite 必含 [FusedComposite] ✓ + 基础范式 4 条 ≥2 ✓（Elementwise 被吸收不计）；修饰范式均有 REQ 依据：Contraction（2~3 个 GEMM）、Broadcast（§5.3 固定列广播方向）、ScatterUpdate（softmax[arange, masked_target] 行 scatter 减）、MaskPredicate（targetMask 位图门控）、NumericalStable（§8.1 max-shift）。NumericalStable 内部约束满足（required=true + 2 条 techniques，AP-004/AP-007 均已注册；extreme 含 fp16 上溢边界 case）。grad_weight 的 BT 维规约属 GEMM K 维累加（Contraction + accumulator_dtype=float32），不需独立 Reduction 范式，正确。无互斥对冲突。范式选择/组合方式列必看清单 |
| SPEC-LIFECYCLE-1 | ✓ | `lifecycle: stable` | §1.1 A2/3 已上线算子的平台扩展（能力基线成熟、接口不变） | stable 与"已上线算子能力平移至 A5"的契约定位匹配 |
| SPEC-INTERFACE-1 | ⚠ | v1 暂缓 | §5 ACLNN 接口 / §6 GE IR | `interface_binding.*` 尚未纳入 schema，待扩展后启用 |

**状态判定（R5）**: 无任何 ❌ → **✅通过**（⚠ 项提示用户但不阻塞 CP1.5）。

---

## formula 数学核对（SPEC-FORMULA-1/2 证据补充）

formula 逐行与 REQUIREMENTS §4.2.2/§4.2.3 对照，**语义全部一致**：

| formula 语句 | REQ 来源 | 核对 |
|---|---|---|
| `logits = matmul(input_.f32, weight.f32.T)` | §4.2.2 vocab_parallel_logits = input·weight^T | ✓ FP32 语义重算（§4.5 中间链路精度） |
| `p = exp(logits − logitsMax[:,None]) / sumExp[:,None]` | §4.2.2 exp/归一化；§8.1 max-shift | ✓ 使用**给定全局** max/sum（all-reduce 结果），formula 注释明确禁止本地重算 |
| `maskBit = unpackbits(targetMask, bitorder='little')[:BT]` | §11 位图 LSB-first、仅读前 BT bit | ✓ padding bit 不读 |
| `u = p·grad[:,None] − onehot(arange, maskedTarget)·(1−maskBit)[:,None]` | §4.2.3 U[i,j] = P[i,j]·grad[i] − 1{j==maskedTarget[i]}·(1−bit[i]) | ✓ **疑点 3 采纳落位正确**：bit=1（越界）→ 不减 1；bit=0（范围内）→ 目标位减 1（标准 CE one-hot）；targetMask.description 极性表述与 §11 一致 |
| `inputGradOut = matmul(u, weight).astype(input_.dtype)` | §4.2.3 grad_input[i,h] = Σ_v U[i,v]·weight[v,h] | ✓ **疑点 1 采纳落位正确**（softmax·weight 维度自洽形式，[BT,V]·[V,H]）；输出前单次舍入（§4.5） |
| `weightGradOut = matmul(u.T, input_).astype(input_.dtype)` | §4.2.3 grad_weight[j,h] = Σ_i U[i,j]·input[i,h] | ✓ **疑点 2 采纳落位正确**（[V,H]，以公式与调用示例为准） |
| `maskedIdx = clip(maskedTarget, 0, V−1)` | §11 范围内 ∈[0,V)、越界为 0（上游保证） | 防御性 clip，对合法输入无操作；notes 已声明"越界值行为不构成契约" |

fp16 上溢边界 extreme 用例的期望值手工复核：input_=6e4、weight=1、logitsMax=2.4e5（=4×6e4 ✓）、sumExp=128 → p=1/128、targetMask 全 1（不减）→ u=1/128 → inputGradOut=Σ_j(1/128)·1=1.0 ✓；weightGradOut=Σ_i(1/128)·6e4=BT·60000/128=3750（fp16 表示范围内）✓——case 注释的期望值数学正确。

---

## 必看清单（CP1.5 人工 review 用）

> 以下每一项为强制必看项（即使 agent 判 ✓ 也须人工过目）。

⚠ **公式数学意图**：formula 以**省显存模式为 canonical 正则**（省存全链），高性能模式（P = softmaxOptional 直通、不做再归一化/再稳定化）**不在 formula 字符串中**，由 semantic_cases + composition + 头部注释承载。
   ⚠ 注意：单条 numpy_expr 无法表达按 nullptr 分派的双模式，当前 schema 亦无 mode_formula 字段——此为表达力限制下的设计取舍。
   → 人工确认：① 该 canonical 选择是否接受；② **ST 用例必须两模式分别构造 golden**（高性能模式 P 直取 softmaxOptional，省存模式 P 重算），仅按 formula 构造会漏测高性能模式；③ 高性能模式"按值原样消费 softmaxOptional"的语义（上游传什么用什么，不重稳定化）是否为预期契约。

⚠ **tolerance 数值合理性**：fp16 atol=rtol=2^-9≈1.95e-3 / max_abs_error_limit=0.1、bf16 2^-6≈1.56e-2 / 1.0、required_matched_ratio=0.99——与 REQUIREMENTS §4.5 表及 ops-precision-standard 浮点计算类混合容差**逐字一致**。
   → 人工确认：grad_weight 为对 BT 维大 K 规约输出，绝对误差随 BT 线性累积（spec notes 已要求 ST 覆盖万级 token 用例、不得擅自放宽容差）；0.99 matched_ratio 对本融合算子（含逐元素修正 + GEMM）是否需要收紧。

⚠ **boundary case 业务覆盖**：15 条 boundary（BT=0 / BT=1 / V=128 下界 / BT=13 非 8 倍数位图 / 大 BT=8192 / 5 类 161002 报错 / 3 类 161001 报错）+ 7 条 extreme（NaN×3 / fp16 上溢 / 掩码极性全 0 全 1 / 全零输出），覆盖 REQ §4.3.3 边界表 + §5.3 约束全量。
   ⚠ 注意：**BT=0 用例的 `machine_check: returns_empty` 只断言了 inputGradOut（空 [0,H]），weightGradOut 的 [V,H] 全 0 期望未被机器断言覆盖**（returns_empty 语义="输出 shape 含 0 维"，weightGradOut 不含）——ST 设计时需按 case 文字对 weightGradOut 补"全 0"断言（可拆两条或用 equals 0.0）。
   → 人工确认：大 BT 用例 8192 是否足够代表业务万级 token；H 维仅用 4 是否需要补大 H 用例（ST 测试配置层决策）。

⚠ **composition 拆分合理性**：7 primitives = 省存 prologue 4 条（fwdGemm/shiftSub/expOp/normDiv）+ 公共核心 3 条（updateScale/dgradGemm/wgradGemm）；fusable_groups 表达两模式链路（省存全链 / 高性能核心链）。
   ⚠ 注意：**updateScale 单 primitive 混合了广播乘与 one-hot scatter 减**（inputs 含 5 个张量，ScatterUpdate 范式无独立 primitive），拆分粒度偏粗；op 名义 elementwise_binary 实含 scatter 语义。
   → 人工确认：该拆分粒度是否符合 1.3 方案设计的融合预期（如设计需要更细的 scatter 独立段，需回修 spec.composition）。

⚠ **reference_oracle 选择**：`absent=true`（无框架单 API 等价：位图解码 + 行 scatter + 双反向 GEMM 无法由原子 API 组合为 DAG oracle），ST golden 为 CPU 高精度实现（FP64/FP32 累加）按 §4.2.3 统一语义构造。
   → 人工确认：① absent 理由是否成立（governance.status 标注"待 1.2.6 spec 评审与 CP1.5 人工确认"——本次评审认为理由充分，请 CP1.5 签认）；② golden 的 P 构造须按模式分派（同"公式数学意图"项）。

⚠ **范式选择正确性**：spec.paradigms = [Contraction, Broadcast, ScatterUpdate, MaskPredicate, NumericalStable, FusedComposite]。
   → 人工确认：两模式（高性能/省存）是否均被现有范式覆盖——本评审判断是（省存=全链，高性能=子链，无独立第三路径；模式切换条件是**输入存在性**而非属性值，无需 Elementwise 分支/paradigm_routing）。请复核是否存在遗漏的独立计算路径。

⚠ **范式组合方式（paradigm_groups）**：`fusion`（纵向融合，4 基础范式按序串联）。
   → 人工确认：两模式对范式子集的消费差异（高性能模式跳过 prologue 4 primitives）由 semantic_cases + composition fusable_groups 表达而非 paradigm_groups 分支——fusion 声明是否符合下游 design 的分区 TilingKey 生成预期。

⚠ **REQ「调用框架默认 format」判定是否可靠（SPEC-LAYOUT-1 ③）**：本算子全输入 ND、2D 矩阵 [BT,H]/[V,H]，与 PyTorch 线性层张量布局直接对应，无 NCHW/NHWC 通道位歧义、无 transpose/适配层需求。
   → 人工确认：ST 黑盒直调 aclnn 传参无需 layout 变换（③ 无风险场景，复核即可）。

⚠ **不变量是否真独立 & 覆盖是否够（SPEC-ORACLE-1）**：`batch_split_associativity`（BT 维分批结合律）可由 §4.2.3 求和结构独立推出、非 formula 自反，**但强度有限**——对一切行独立计算普遍成立，卡不住掩码极性反、one-hot 错位、P 归一化错等缺陷；这类语义锚当前由 extreme 的"targetMask 全 0 / 全 1 / grad 全零→输出全零"3 条值级用例承载。
   → 人工确认：invariants + extreme 联合锚点是否足以卡住 formula 的常见错（如需更强可考虑加"范围内全 one-hot 行时 Σ_j U[i,j] 与 grad[i]·1−update 的代数关系"类不变量——由 architect 评估后决定是否回修）。

### 附加提示（非模板强制项，一并请用户过目）

- **SPEC-FORMULA-2 验证缺口**：stage 9/10 SKIP（oracle absent）+ stage 11 两条 invariants 不可机器执行 + stage 12 之 3 条 matches_oracle 跳过对拍——**当前 spec 公式与独立语义锚点之间无任何机器对拍证据**，语义正确性完全依赖 ST 阶段的 CPU 高精度 golden（设计上 acceptable，但 CP1.5 需知情签认）。
- **SPEC-ERROR-1 表达力边界**：161002-③（数据格式不在支持范围）在 spec 语义类别枚举（error_code_enum.yaml）中无对应值，spec 无法声明；本算子全 ND、ST 传 ND 不触发该路径，属低风险缺口。361001（平台不支持）由 supported_chips + runtime adapter 承载。
- **semantic_cases.highPerformance.forbidden 字面歧义**：`forbidden: [logitsMaxOptional, sumExpLogitsOptional]` 的准确语义是"该模式下**不消费**"（REQ §5.3：被忽略、**不报错**），非"出现即非法"。spec 的 inputs.softmaxOptional.description 已澄清"被忽略"。→ ST 设计时**不得**把"高性能模式 + logitsMax 非空"生成为报错用例（基线无此报错）。
- **输入名别名**：spec 输入名 `input_` = aclnn 参数 `input`（沙箱禁用 `input` 标识符的强制别名，spec 头部已注明）。下游 design/ST 生成代码时需做 `input_`→`input` 名字回映射。

---

## 问题清单（仅状态=❌时必填）

不适用（状态=✅通过，无 ❌ 项）。
