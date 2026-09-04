# lp_norm_reduce spec.yaml 独立评审报告（SPEC_REVIEW）

**状态**: ✅通过

**spec.yaml 路径**: operators/lp_norm_reduce/docs/spec.yaml（`/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/docs/spec.yaml`）
**REQUIREMENTS.md 路径**: operators/lp_norm_reduce/docs/REQUIREMENTS.md

**评审轮次**: 第 1 轮（CP1.5 前置，不触达用户）
**评审日期**: 2026-09-04

## 评审上下文

- **11-stage 复跑结果**（本次评审实测）：stage 1-9、11 全 PASS；stage 10 规范 SKIP
  （`formula_oracle_equiv.composition_not_supported`：oracle 为 composition DAG 模式，
  stage 10 值等价校验暂不支持——属工具已知边界，按 SPEC-FORMULA-2 判定细则视为通过）。
- **无 aclnn 接口**：REQUIREMENTS §3/§5 明确本算子无公开 aclnn 入口（仅 GEIR 图模式），
  SPEC-IO-1 按 GE IR / REG_OP 契约（§10）评审，SPEC-ARG-1 / SPEC-INTERFACE-1 天然 N/A。
  docs/ 下 `aclnnLpNormReduce.md` 为"不适用声明"占位文档（明示无 aclnn API），与
  REQUIREMENTS §5 立场一致，无冲突。
- **canndev REG_OP 契约原文**（math_ops.h L1188-1222）已逐字比对，作为契约红线交叉参考。

## 17 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---------|------|-------------|------------------|------------|
| SPEC-CHIP-1 | ✓ | `supported_chips: [Ascend950PR, Ascend950DT]` | §2 芯片号 Ascend950PR / Ascend950DT | 集合相等；chip_registry 中两者均 DAV_3510 且支持 fp16/bf16/fp32（dtype-chip 兼容，stage 2 PASS）；A2/A3 未混入，符合 §2/§8.2 平台隔离红线 |
| SPEC-DAV-1 | ⚠ | v1 暂缓（schema 顶层 `additionalProperties:false`，无 dav_macros 字段） | §2 编译宏 DAV_3510 | DAV 宏由 REQUIREMENTS / DESIGN 承载；chip_registry 已含 DAV_3510→{950PR,950DT} 反向映射，无信息丢失 |
| SPEC-DTYPE-1 | ✓ | `supported_combinations`: x:{fp16,fp32,bf16} → y 恒同输入，3 组恒等组合 | §4.4 支持表（FP16/FP32/BF16 ✓，INT8 ✗） | 输入 dtype 集合相等 {fp16,fp32,bf16}；输出恒同输入与 §4.2/§8.1.3 契约红线一致（无 V2 的 x=FP16→y=FP32）；**BF16 红线项在列**（§8.1.4，未照抄兄弟算子收窄） |
| SPEC-DTYPE-2 | ✓ | `inputs[x].dtype_set: [float16, float32, bfloat16]` | §4.4 | 集合相等；INT8 契约外，两侧均不含 |
| SPEC-IO-1 | ✓ | inputs=[x]，outputs=[y] | 无 aclnn（§3/§5），按 §6 GE IR + §10 REG_OP 评审：`.INPUT(x)` / `.OUTPUT(y)` | 数量与名称一一对应；REG_OP `TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16})` 与 dtype_set 一致；无凭空增删 IO |
| SPEC-ATTR-1 | ✓ | `{p:int64=2, axes:list[int64]=[], keepdim:bool=false, epsilon:float32=1e-12}` | §4.3 属性表 + §10 REG_OP 四条 ATTR | 名称/类型/默认值与 REG_OP **逐字一致**；无凭空注入（`reduction.axis_source: attribute` 正确反映 axes 为 ListInt 属性，未误注入 dim/keep_dims）；epsilon 保留且 semantics 明示"reduce 段不参与计算"（§4.3/§8.1.1 红线），与 REG_OP 契约对齐 |
| SPEC-ARG-1 | ⚠ | v1 暂缓（`interface_binding.arg_order` 未纳入 schema） | §5 不适用（无 aclnn 接口） | 条款天然 N/A，无评审对象 |
| SPEC-ERROR-1 | ✓ | `error_codes: [attribute_value_out_of_range]` | §8.1.7：空 Tensor + p=±inf → 报错（契约原文"cannot reduce the whole tensor or reduce over an empty dimension"） | REQUIREMENTS 唯一错误行为已覆盖；枚举值合法（error_code_enum.yaml）；3 条 `raises_error` boundary 用例锚定两种空法（全空 [0,4]×INT_MAX/INT_MIN + 归约维空 [2,0,3]×INT_MAX）；负 p 不报错（输出 inf）与 §8.1.8 一致；REQUIREMENTS 未声明的错误（如 axes 越界）spec 未凭空添加 |
| SPEC-PERF-1 | ⚠ | v1 暂缓（`performance_baseline` 未纳入 schema） | §7 未设定硬性性能指标（可选项） | REQUIREMENTS 本身无硬指标，无信息丢失 |
| SPEC-RES-1 | ⚠ | v1 暂缓（`performance_budget` 未纳入 schema） | §8.2 资源约束（atvoss 框架统一管理，无特殊限制） | tiling data 精简（删 recp/epsilon 字段）由 REQUIREMENTS / DESIGN 承载 |
| SPEC-FORMULA-1 | ✓ | formula 引用唯一输入 x（`np.abs(x)` / `x.dtype`）+ 属性 p/axes/keepdim | §4.1 y=Σ\|x\|^p、§4.5 分支表 | 7 分支（INT_MAX/INT_MIN/0/1/2/3/其他含负 p）与 §4.5 逐项对应；P2 用 \|x\|²（与 x² IEEE 精确等价） |
| SPEC-FORMULA-2 | ✓ | stage 10 规范 SKIP（composition DAG 模式）→ 判定细则视为通过 | §4.5 分支语义 + §1 基线对齐（torch 2.7.1 实测） | SKIP 原因已注明。**人工补验**（本评审实测）：① DAG 恒等式 `vector_norm(x,ord=p,dim,keepdim)**p ≡ Σ\|x\|^p` 在 p∈{1,2,3,4,-1,-2} 上 allclose=True（含 0 元素负 p 双侧均 inf）；② p=0/±inf 分支 DAG 与 formula 发散（vnorm(ord=0)\*\*0=1≠计数；ord=INT_MAX→inf≠max\|x\|）——spec 注释已如实声明"以 formula 为准"，且 3 条 `equals` boundary 用例锚定（p=0→4.0、±inf→2.5，期望值已验算正确）；③ axes=[] 时 torch `dim=[]` 实测 ≡ `dim=None`（全轴归约），DAG kwargs 字面替换语义正确；④ formula P0 用 mask 计数避开 numpy `0**0=1` 陷阱（实测 mask 法=2，`0**0`=1）。详见必看清单"reference_oracle 选择" |
| SPEC-LAYOUT-1 | ✓ | reduce 轴由 axes 属性显式决定（formula `_ax = None if len(axes)==0 else tuple(axes)`，四分支均带 `axis=`/`keepdims=`）；layout ND，无通道轴 | §4.2 shape 规则、§4.4 format ND、§3 仅 GEIR | ① 轴显式（formula 可判）；② boundary/extreme 用例无 (C,) 类通道张量，自洽；③ 契约即 ND、无私有格式（§4.4），调用形态仅 GEIR（§3），无 PyTorch/TF 默认 format 通道位冲突——本算子非 NCHW/NHWC 类，条款③平凡满足，判定基础可靠 |
| SPEC-ORACLE-1 | ✓ | `invariants`: nonneg_output（elementwise_ge 0）+ zero_input_zero_output_when_p_nonneg（equals 0.0）；`absent: false`（torch.linalg.vector_norm DAG） | §4.1 y=Σ\|x\|^p 非负性；§4.5 全零输入 + p≥0 → 0（含 P0 计数=0、±inf max/min\|0\|=0） | 两条均为**值级**语义不变量、可由 REQUIREMENTS 数学独立推出（非 formula 自反、非结构断言）；stage 11 invariant_exec PASS（机器验证）；absent=false 指向真实外部实现，①为超额满足。强度是否足够卡住真实语义错 → 必看清单 |
| SPEC-PARADIGM-1 | ✓ | `category: Reduction`, `paradigms: [Reduction]` | §4.1 归约段语义；§8.1.1 不开根不夹 epsilon | 与 category 必含映射一致（stage 2 PASS）；无归一化 → 非 ReductionComposite；p 分支切换不改变 Reduction 范式（无 reduction=none→Elementwise 类模式切换）；`data_distribution: normal` 满足累加类 Reduction 强校验 |
| SPEC-LIFECYCLE-1 | ✓ | `lifecycle: stable` | §1/§10：canndev 已发布公开契约的 950 平台补齐（REG_OP 一字不改） | V1 为已发布公开契约，stable 匹配；§8.4.1 V2 替代预告属未来演进食（当前 V1 未 deprecated），不改变 lifecycle 判定 |
| SPEC-INTERFACE-1 | ⚠ | v1 暂缓（`interface_binding.*` 未纳入 schema） | §3/§6 仅 GEIR 图模式 | GE IR 侧 REG_OP 复用 ops-nn 既有定义（§6/§8.4.2，与 canndev 逐字一致）由 REQUIREMENTS 承载 |

**汇总**: 12 ✓ + 5 ⚠（全部为 v1 暂缓类，无实质缺陷）+ 0 ❌ → **状态 = ✅通过**

## 机器验证证据明细（本评审实测）

| # | 验证项 | 方法 | 结果 |
|---|--------|------|------|
| 1 | 11-stage 校验 | 复跑 `validate_spec.py` | stage 1-9/11 PASS，stage 10 规范 SKIP（DAG 模式），overall PASS |
| 2 | DAG 恒等式 | torch 实测 p∈{1,2,3,4,-1,-2} | `vector_norm**p` ≡ `Σ\|x\|^p` allclose=True（p=2/3/4 有 sqrt 往返 ~1e-7 误差，在容差内）；负 p 含 0 双侧均 inf |
| 3 | p=0/±inf DAG 发散 | torch 实测 | vnorm(ord=0)=计数 5 → **0=1.0（≠formula 计数）；ord=2147483647→inf（≠max\|x\|）——与 spec 注释声明一致，这些分支以 formula + equals 用例为准 |
| 4 | axes=[] → dim=[] 映射 | torch 实测 | `vector_norm(x, dim=[])` ≡ `dim=None`（全轴归约），DAG 字面替换语义正确 |
| 5 | P0 mask 计数 | numpy 实测 | mask 法计数=2（正确）；numpy `0**0=1`（spec 注释所述陷阱真实存在，formula 已正确规避） |
| 6 | 负 p 期望值 | numpy 实测 | all_same(2.0)×4、p=-1 → 2.0 ✓；含 0 元素 → inf ✓（与 boundary/extreme 用例期望一致） |
| 7 | fp16 上溢边界 | numpy 实测 | 60000² 累加：fp16 直算=inf；fp32 内部累加（1.44e10）→cast fp16=inf——两种路径一致，与 extreme 用例期望 "+inf" 一致 |
| 8 | 空 Tensor 语义 | numpy 实测 | 空 reduce 维 sum→0、max→raise；batch 空 + reduce 非空 → 输出空 Tensor——与 3 类空法 boundary 用例一致 |
| 9 | shape 规则 | numpy 实测 | axes=[] → 0 维标量 ()；keepdim=true 全轴 → 全 1 维——与 §4.2 InferShape 规则一致 |
| 10 | 容差三档 | 对照 §4.6 表 | fp16 (1e-3,1e-3)、bf16 (5e-3,5e-3)、fp32 (1e-4,1e-4) 逐值一致；fp16=生成器默认，bf16/fp32 为家族口径且均严于 ops-precision-standard 基线（1.56e-2 / 9.77e-4），未触 stage 7 紧度阈值 |
| 11 | boundary 期望值 | 逐条验算 | 17 条 boundary/extreme 期望值（2.5/4.0/10.0/16.0/2.0/0/inf/空）全部验算正确 |
| 12 | boundary 最低集 | 对照 boundary_min_cases.yaml | Reduction 必含 3 case（reduce_axis_size_1 / rank_zero_scalar / empty_tensor）tags 显式声明，全覆盖（stage 6 PASS） |

## 必看清单（CP1.5 人工 review 用）

> 以下各项 agent 已尽力给出证据，但**最终判定需人工确认**。

⚠ **公式数学意图**：spec.formula = 7 分支 Σ|x|^p（INT_MAX→max|x|、INT_MIN→min|x|、0→非零计数、1/2/3/其他含负 p→Σ|x|^p），**不开 p 次根、不夹 epsilon**，与 REQUIREMENTS §4.1/§8.1.1 功能红线一致；P0 用 mask 计数（0^0 按计数语义记 0）。
   → 人工确认：归约段语义（输出 Σ|x|^p 而非 ‖x‖_p）确为业务意图——这是与 vector_norm 的关键差异，开根由 LpNormUpdate 承担，两段式分工不可颠倒。

⚠ **tolerance 数值合理性**：fp16 (1e-3,1e-3)、bf16 (5e-3,5e-3)、fp32 (1e-4,1e-4)，与 §4.6 逐值一致；依据为家族先例（lp_norm_v2 arch35 ST 实测口径）+ 严于标准基线 + fp32 累加机制分析，三条依据链完整。
   → 人工确认：P_OTHER（含负 p）`Vec::Power` 路径固有精度差是否按 §4.6 口径验收 + README caveat 即可，或需对负 p 单独放宽。

⚠ **boundary case 业务覆盖**：17 条用例覆盖 Reduction 最低集 + p 全 7 分支 + 空 Tensor 三种空法（全空×p=2/±inf、归约维空×p=2/+inf、batch 空）+ 负轴/keepdim/全轴。**唯一缺口：重复 axes 无用例**（REQUIREMENTS §4.2 声明合法——"重复 axes 不影响输出 shape，tiling 层去重"；formula 现状对重复 axes 会 raise，见"建议 A"）。
   → 人工确认：① 是否要求 spec 补"重复 axes"boundary 用例（方案设计 §7 TTK 已计划覆盖 axes 重复，建议补齐形成锚点）；② 归约维空 × p=INT_MIN 组合未单列（与已测 INT_MAX 同代码路径，对称成立），是否接受。

⚠ **composition 拆分合理性**：oracle DAG = `torch.linalg.vector_norm` → `torch.pow(·, p)` 两步拆分。**仅在有限 p 下与 formula 数学等价**（实测 p∈{1,2,3,4,-1,-2} allclose）；p=0/±inf 分支 DAG 发散（给 1/inf 而非 计数/max|min），spec 注释已声明这些分支以 formula 为准并由 equals 用例锚定。
   → 人工确认：接受"DAG 锚定有限 p + equals 用例锚定 p=0/±inf"的分层锚定策略。

⚠ **reference_oracle 选择**：torch.linalg.vector_norm（torch 2.7.1，REQUIREMENTS §1 基线对齐实测含负 p）。注意 torch 侧 ord=INT_MAX/INT_MIN **不**映射为 ±inf（实测 ord=2147483647 → inf），±inf 分支语义只能来自 formula/用例锚定。
   → 人工确认：无更贴切的独立 oracle（linalg 体系内现状选择合理）；接受 p=0/±inf 分支不由 oracle 锚定的边界。

⚠ **范式选择正确性**：spec.paradigms=[Reduction] 单范式。
   → 人工确认：p 的 7 分支（含负 p Power 路径、±inf max/min 路径）均为归约语义、不构成独立计算范式路径，无漏范式（无 reduction=none→逐元素类退化）。

✓ **范式组合方式（paradigm_groups）**：单范式，无 paradigm_groups 声明——结构上无模式切换属性（p 切换的是计算链分支而非范式），无需 combination/fusion 声明。证据：stage 2 PASS。
   → 人工确认（低风险）：无隐藏的模式切换属性。

✓ **REQ「调用框架默认 format」判定是否可靠（SPEC-LAYOUT-1 ③）**：§3 唯一调用形态为 GEIR 图模式，契约 format ND、无私有格式（§4.4），无多框架并列/主次不清问题；非 NCHW/NHWC 通道轴类算子，③ 的判定基础可靠。

⚠ **不变量是否真独立 & 覆盖是否够（SPEC-ORACLE-1）**：两条值级不变量（输出非负、全零输入+p≥0→0）均可由 REQUIREMENTS 数学独立推出、非 formula 自反，stage 11 机器 PASS。但强度偏弱——未含更强锚点（如齐次性 f(c·x)=c^p·f(x)、p=2 时 Σx²≥max² 之类分支特异性质）。
   → 人工确认：两条不变量 + 17 条 equals/matches_oracle 用例的组合锚定强度是否足够卡住 formula 的常见错。

## 建议（不阻塞，供 spec-generation 后续修订参考）

| # | 建议 | 理由 | 建议处置 |
|---|------|------|---------|
| A | formula / shape_rule 对**重复 axes** 会 raise（`np.sum(x, axis=(1,1))` → ValueError，实测确认）；REQUIREMENTS §4.2 声明重复 axes 合法（"重复 axes 不影响输出 shape"，tiling 层去重），spec 自身 `axes` machine_constraint 亦未排除重复；方案设计 §7 TTK 计划覆盖重复 axes | 语义已在 `axes.semantics` 文档化（"InferShape 层不排序不去重"），L0 契约未缺失行为，且 17 条款无对应机械 FAIL，故不阻塞；但属 latent 缺口——未来任何对 spec.formula 的机械求值遇到重复 axes 即崩溃 | formula 增保序去重（如 `_ax = tuple(dict.fromkeys(axes))`，归约对轴序不敏感）或补一条重复 axes boundary case（如 axes=[1,1] 等价 axes=[1]） |
| B | `inputs[x].shape.symbolic: ["D0","D1"]` 为 2D 代表性标注，rank 0-8 的一般性由 shape_rule + global_constraints 承载（reduce_sum 范例用 `"...x"` 变长前缀表达任意阶） | 纯表达性/措辞类，stage 3 已 PASS | 可改为 `["...x"]` 风格增强表达，非必须 |
| C | `p` 的 machine_constraint 限 int32 域 [INT_MIN, INT_MAX]——与 ±inf 哨兵映射域一致；REG_OP Int 物理为 int64，\|p\|>int32 行为契约未定义 | spec 取哨兵域为合法域可辩护；`p.semantics` 已注明 V1 契约 p≥0 + 负 p 处理决策 | 可在 semantics 补一句"\|p\| 超 int32 域为契约外未定义"，非必须 |

## 结论

spec.yaml 与 REQUIREMENTS.md（及其权威来源 canndev REG_OP 契约）在 17 条机器可判条款上**一致**：
dtype 支持面（含 BF16 红线）、属性契约（名称/类型/默认值逐字一致）、芯片白名单（仅 950）、
容差三档、错误行为（空 Tensor×±inf）、7 分支 p 语义、shape 规则均逐项对齐；11-stage 复跑
PASS（stage 10 对 DAG oracle 模式规范 SKIP，人工补验 DAG 恒等式成立）。无 ❌ 阻塞项。

**状态: ✅通过**（5 ⚠ 均为 v1 暂缓类条款；3 条建议为非阻塞改进项，其中建议 A——重复 axes
的 formula 覆盖缺口——建议在后续 spec 修订时优先处理）。
