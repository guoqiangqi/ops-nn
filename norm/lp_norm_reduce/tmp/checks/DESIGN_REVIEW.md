# DESIGN_REVIEW — lp_norm_reduce 整份方案评审（design-review）

> 评审对象：`ops-nn/norm/lp_norm_reduce/docs/DESIGN.md`（v1.0，1012 行）
> 评审依据：`docs/REQUIREMENTS.md`（v1.0）、`docs/spec.yaml`（L0 数学契约，真值源）、`docs/PLAN.md`、`docs/DESIGN_PREP.md`（API 验证真值源）、`tmp/checks/MDE_REVIEW.md`（范式审查，14 条差距处置复核）
> 评审方式：条款级逐维度评审 + API 全量本地白盒查证（CANN 包 `Ascend/cann-9.2.0/` 头文件/源码行号逐一比对 + ops-nn 仓家族先例源码比对），未采信任何凭记忆的 API 结论
> 评审日期：2026-09-04

**状态**: ✅通过

**条款总数**: 15 | 通过: 15 | 发现问题(HIGH): 0 | 需关注(MED): 0 | 建议(LOW): 3

---

## 1. 评审总述

- **API 真实性**：DESIGN §3.7 共 39+5 项验证记录，本轮对其中约 45 处关键声明（含全部 High 风险项：ReduceSch 模板签名、ReduceOpTilingData 全字段、GetInputParam L223 重载、Tiling4ReduceOp 4 重载、GEN_REDUCE_TILING_KEY、Vec::Power/Compare/Select/Cast、bf16 Cast 双向 Tuple、GetPowerTmpBufferFactorSize、GetInt int64、ReduceTensorEmpty、pattern 常量族、Buffer 模型、ProcessGroup/SetGroupTiling、DoCaching/PadValue 单位元、GetSchLoopInfo 编码、UB=253952B、vector_core_cnt、V2 DAG 7 分支"删尾节点前缀子集"、ChechReduceAxisIsOne、REG_OP L2332 逐字一致）做了独立白盒复核，**全部与 CANN 包及 ops-nn 仓真实文件一致（文件路径 + 行号 + 签名三重吻合）**，无凭记忆、无虚假"已验证"标注（唯一按先例采信项 `GET_TILING_DATA_WITH_STRUCT` 已透明标注采信方式，且 broadcast_sch.h L44 / V2 kernel L48 先例实测成立）。
- **MDE_REVIEW 处置复核**：范式审查 14 条差距（HIGH 1 / MED 9 / LOW 4）在当前 DESIGN.md 中**全部处置到位**——#3 全载/分载 → §3.2（c）四行映射 + ubFactorR 量化；#1/#2/#4/#7 → §3.2（a）（b）（d）+ §3.5 Group 展开 + §3.7 表(5) 补录；#6 → §3.6 双路径表；#8/#14 → §3.4 步骤 11 / §3.10 数值化核算；#9/#10/#11/#12/#13 → §3.6/§3.9 对照段。无遗漏、无敷衍承接。
- **跨交付文档一致性**：DESIGN / PLAN / spec 三方对 TilingKey 划分（7 档 TemplateNum，P_NINF=4/P_INF=5 照抄 V2）、dtype（3 组合 x≡y per-dtype binary）、迭代计划（iteration_count=3，三迭代目标/穿刺点逐一对应）、容差（fp16 1e-3 / bf16 5e-3 / fp32 1e-4）、边界用例（boundary 17 + extreme 5）**无任何互斥结论**。
- **UB 预算（C4）**：§3.10 预算表存在、显式列出 253952B 与分项公式，数值化不等式核算（最坏分支 basicBlock ≤ 21299B）+ 构造性不变式 + 家族先例三重论证成立，未超限。
- **需求承接（C5）**：REQUIREMENTS §4 全部规格（4.1–4.6）及 §3/§6/§8 约束均被承接，无缺项。

## 2. 评审维度结论（条款级）

| 条款 ID | 检查点 | 结论 | 关键证据 |
|---------|--------|------|----------|
| DESIGN-ALGO-1 | 数学公式语义一致 | ✅通过 | §1.3 七分支公式与 spec `math_semantics.formula` 逐字一致（spec formula 原文块完整引用）；P2 写 Σx² 与 spec 通用式 Σ\|x\|² 数学等价；P0 计数语义（0^0 记 0）与 spec 注释一致 |
| DESIGN-ALGO-2 | 边界条件显式承接 | ✅通过 | §1.3 语义边界 7 条（不开根/空×±inf 报错/空×sum→0/负 p→inf/NaN/表示域/keepdim）+ §3.5 边界表 + §7/PLAN 全覆盖 spec 17 boundary + 5 extreme case |
| DESIGN-ROUTE-1 | 技术路径选型与目标架构匹配 | ✅通过 | §3.1 atvoss ReduceSch（lp_norm_v2 同款）；4 条选型依据实测成立（V2 binary json 5 条 dtype 条目实存、ReduceSch L40-42 签名实核、"框架模板+底层 RegBase 代码生成"与 reduce_operator.h MicroAPI 实现吻合）；红线（仅 950/arch35 目录隔离）完整 |
| DESIGN-ROUTE-2 | 算子范式匹配、选型理由有据 | ✅通过 | Reduction 范式（spec `paradigms: [Reduction]`，无 paradigm_routing）；范式方法论（合轴/AR-ARA/全载分载/S3/S5/S6）由框架 `DoReduceTiling` 内建承接且逐条给出框架等价方法与声明行号（§3.2（a）-（e）） |
| DESIGN-TIL-1 | 多核切分均衡 | ✅通过 | §4.1 框架 factorA/RCntPerCore 切分 + `GetCoreNumAiv()` 动态核数（禁止写死，V2 tiling L421 先例实核）；§3.10 第 7 条 SKU 动态（950z=8/950x=16 经 platform_config ini 实测） |
| DESIGN-TIL-2 | UB 预算 ≤ 可用 UB 且显式列表 | ✅通过 | §3.9 分项公式与 reduce_sch.h L195-209 逐项吻合；§3.10 不等式 `[2+Ratio×N_temp]×basicBlock + 3×resultBlock + 16384 ≤ 253952` 系数表经 dag.h 计数规则独立复算全部分支系数正确（P0/P3@FP16/BF16=10、P_INF@FP16=4 等）；253952B 经双 ini 实测 |
| DESIGN-TIL-3 | TilingKey 与分支一一对应 | ✅通过 | §3.2 模板划分表 7 行 TemplateNum 0..6 ↔ p 七分支一一对应，编号与 V2 `lp_norm_v2_dag.h` L29-35 实测一致；TilingKey 组成（IsContiguous/BatchInvariant/PatternID 8bit/LoopAR 8bit/LoopInnerAR 8bit/TemplateNum 4bit）与 `REDUCE_TPL_KEY_DECL_BATCH_INVARIANT` L21-25 + BIT_WIDTH=8 实测一致；dtype 不进 TilingKey、由 3 条 per-dtype binary 承载（V2 binary json 机制实核） |
| DESIGN-API-1 | API 参数单位/范围/平台支持经文档演练确认 | ✅通过 | §3.6 两张 API 映射表 + §3.6 双路径/rLength 对照/跨 chunk 合并/二分累加四个机制段，全部参数公式（DataCopyPad blockCount/blockLen/srcStride、SetGroupTiling {groupR×outSize} RA 矩阵等）与框架源码逐字吻合 |
| DESIGN-API-2 | API 参数演练（dtype 支持矩阵） | ✅通过 | bf16 升/降精度 Tuple（L1378/L1372）实测支持；FP16 ±inf 不升精度（V2 GetPromoteType L25-42 + tiling L165-173 注释实核）；promote 规则三分支与 V2 kernel 完全一致 |
| DESIGN-API-3 | 平台支持（DAV_3510/arch35） | ✅通过 | 所有 API 均在 cann-9.2.0 dav_3510 实现路径白盒核实；`__ASC_USE_RESERVED_UBUF__` 附带发现如实披露并有处置 |
| DESIGN-API-4 | §3.7 验证记录完备、无虚假"已验证" | ✅通过 | 39 项全部"✅已验证"（含真实路径+行号，本轮独立复核全部吻合）；唯一先例采信项（GET_TILING_DATA_WITH_STRUCT）透明标注"按先例采信"并给出双先例证据，不属虚假标注；表(5) 5 项框架机制按"声明级/源码级"分级如实标注，libnnopbase.so 实存（4.3MB） |
| DESIGN-BRANCH-1 | 分支场景覆盖完备；§2.3 不重复写 TilingKey | ✅通过 | §3.2 表 7 分支 × dtype 覆盖（per-dtype binary）× shape 覆盖（ND rank 0-8 全 pattern）× 边界注记（P_INF/P_NINF 空输入拦截、P_OTHER 含 0→inf）完备；§2.3 开篇显式声明"TilingKey/模板划分统一由 §3.2/§3.4 承接，此处不重复"且全文无 TilingKey 细节 |
| DESIGN-REQ-1 | REQUIREMENTS §4 每条规格均被承接 | ✅通过 | 4.1 基本信息→§1.1；4.2 输入输出+shape 规则→§1.2/§3.4；4.3 属性→§1.2/§3.4；4.4 dtype（BF16 红线）→§1.1/§3.2；4.5 七分支→§1.2/§1.3/§3.2；4.6 精度→§5.2；§3 调用方式（仅 GEIR）→§2.4；§6 IR→§2.1/§2.2；§8.1 九条计算约束/§8.2 资源/§8.3 确定性/§8.4 特殊约束→§3.1/§3.3/§5.2/§8 Design Contract，无缺项 |
| DESIGN-SPEC-1 | spec 一致性（含「spec.yaml 一致性映射」章节） | ✅通过 | §1.4「spec.yaml 一致性映射」章节存在（8 行映射表，结论"无需回 spec-generation 修订"）；dtype/shape/boundary/tolerance 逐项一致（详见下节核对表）；见 LOW-1 映射表补行建议 |
| DESIGN-PERF-1 | 流水线拆分、DoubleBuffer 有论证 | ✅通过 | §4.2/§3.8/§3.9：框架内建 ping-pong（PRE_MTE2_NUM_TOTAL×2，reduce_sch.h L121-126 实核）+ 事件同步 + 算子侧不叠加；全载/分载、group 两阶段、Empty 短路均有机制论证；性能目标与 REQUIREMENTS §7"未设硬性指标、以 V2 为定性基线"一致 |

## 3. API 演练记录

> 验证方式：本地白盒（CANN 包 `Ascend/cann-9.2.0/x86_64-linux/` 与 ops-nn 仓真实文件 sed 行级比对）。API 文档均为本地头文件/源码，**无内嵌图片**，故"已读配图"列统一记"—（本地源码白盒，无配图）"。路径缩写：`ATVOSS=pkg_inc/op_common/atvoss`，`ASC=asc`，`V2=ops-nn/norm/lp_norm_v2`。

| API | 文档路径 | 已读配图 | 关键参数推导 | 结论 |
|-----|----------|----------|--------------|------|
| `ReduceSch` 模板/构造/Init/Process/SetVar | ATVOSS/reduce/reduce_sch.h L40-42/L178/L180-181/L287-303/L568-574 | — | 5 模板参数签名、`ReduceSch(const ReduceOpTilingData*)`、Process 按 IsEmpty/IsTensorMove/loopRCount 四路分派（L293-301）、SetVar 写 OpScalars_ | ✅ 逐行吻合 |
| `ReduceSch::Init` Buffer 模型 | reduce_sch.h L195-209 + L121-126 + L51-53 | — | `preBuf+postBuf+resBuf+CACHE_BUF_SIZE(16KB)`；ELEMENT_ONE_REPEAT=VRegSize/sizeof(T)（L51）、UB_BLOCK=GetUbBlockSize()（L52）；乒乓×2（GetPreMte2Num ×CONST2，ReduceOpPos==1 才 ×4，L61-62） | ✅ 与 §3.9/§3.10 公式逐项吻合 |
| `ReduceOpTilingData` 全字段 | ATVOSS/reduce/reduce_tiling_data.h L22-43 | — | 16 字段名+行号逐一比对（factorACntPerCore L23 … sliceStride L42，MAX_DIM=9 于 reduce_util.h L53） | ✅ 全部一致 |
| `GetInputParam`（L223 重载） | ATVOSS/reduce/reduce_tiling.h L209/L223/L243/L265 | — | axes 为属性时用带 `ReduceTilingKey&` 的重载；V2 tiling L247 用法实核 | ✅ 吻合 |
| `Tiling4ReduceOp`（4 重载） | reduce_tiling.h L467-500 | — | `Tiling4ReduceOp<OpDag>(context, opInput, key, compileInfo, &reduceTiling)`；V2 L93-97 用法实核（含 BF16 复用 Dag<half,float,half>） | ✅ 吻合 |
| `DoTiling` 调用链 / `DoReduceTiling` / 合轴族 | reduce_tiling.h L295-310 / L363 / L357-368 / L373-378 / L404-408 / L422-423 | — | ParamCheck→PreProcessInput→PreProcessOptionalParam→DoReduceTiling；EliminateOne/MergeAxis/TransformShape/PadDimOne/CalcBasicBlock/TryGetReduceBlock/ComputeAWithRFullLoad·CannotFullLoad/IsUseNddma 声明行号全中；实现体在 libnnopbase.so（实存 4.3MB），声明级白盒+V2 先例，与 DESIGN 标注方式一致 | ✅ 声明级吻合 |
| `GEN_REDUCE_TILING_KEY` / `GET_TPL_TILING_KEY` / `ASCENDC_TPL_SEL_PARAM` | reduce_tiling.h L504-507 + ASC/include/tiling/template_argument.h L287/L327-331 | — | 宏展开链与 UINT 索引编码（L297-310）实测；V2 tiling_key.h L19-58（BIT_WIDTH=4、TemplateNum 0..6、11 组 SEL）实测 | ✅ 吻合 |
| pattern 常量族 / GROUP SEL | ATVOSS/reduce/reduce_tiling_key_decl.h L20-52/L54/L85-107 | — | AR=11/ARA=20/ARAR=31/ARARA=40/ARARAR=51/ARARARA=60/ARARARAR=71/ARARARARA=80；BIT_WIDTH=8；AR_GROUP 附 `ASCENDC_TPL_MIX_AIV_1_0` + A1R2（个位>0） | ✅ 吻合 |
| `ReduceTensorEmpty` | ATVOSS/reduce/reduce_tensor_empty.h L24-123 | — | Empty 按 Process(arg0) 填充不报错；bf16 输出 CAST_RINT 特判（L55-56）；outSize<=0 不写（L89-91）——空输入 ±inf 必须 tiling 期自加检查的设计定案依据成立 | ✅ 吻合 |
| `ProcessGroup` / `SetGroupTiling` / `SyncAll` | reduce_sch.h L243-285/L305-325/L256 | — | Phase1 输出重定向 workspace（SchTypeR 第四参 &workspace_）；SetGroupTiling 构造 {groupR×outSize} RA 矩阵（ubFactorA=ELEMENT_ONE_REPEAT、stride[0]=CeilAlign(outSize,ELEMENT_ONE_REPEAT)） | ✅ 与 §3.5 Group 展开逐字吻合 |
| `LinearComputeR` / `UpdateCache` / `DoCaching` / `GetCacheID` / `BisectionPreHandle` / `PadValue` | reduce_sch_aux_base.h L177-214/L286-294 + reduce_sch_aux_util.h L154-157 + reduce_operator.h L391-431/L464-468/L537-541/L483-503/L556-578/L1487-1491/L1506-1511 | — | bisectionTail 配对（L185-191）+二叉树主体；DoCaching SUM→MicroAPI::Add（L418-426）；GetCacheID=popcount(idx^(idx+1))−1；Sum 填 0 / Max 填 HALF_MIN_VALUE(−INFINITY) / Min 填 HALF_MAX_VALUE(+INFINITY)；"normal R 轴全载，使用A轴索引开pingpong"注释在 L196-199 原文存在 | ✅ 与 §3.6 跨 chunk 合并/二分累加段逐字吻合 |
| `GetSchLoopInfo0-5` / `GetGroupSchLoopInfo` | reduce_sch_aux_util.h L274-389 | — | 十位/个位编码（patternID=PatternID/10、loopRCount=LoopARCount%10）、reduceDichotomy=CONST1 全部硬编码、group Phase2 固定 RA（loopAAxis={DIM1}、loopInnerRAxis={DIM0}） | ✅ 吻合 |
| `CopyInAux` 双路径 / `InitDataCopyPadParams` / `CopyInWithNddma` / `CopyOutAux` | reduce_sch.h L516-536/L357-371/L406-481/L633-645 | — | isBlockAligned 分派；blockCount=axis[1].repeat、blockLen=axis[0].repeat×sizeof(T)、srcStride=(axis[1].srcStride−axis[0].repeat)×sizeof(T)；CopyOut 32B 对齐跳搬 | ✅ 与 §3.6 双路径/rLength 对照表吻合 |
| `Vec::CopyIn/CopyOut/Cast/Abs/Mul/Power/Compare/Select/Duplicate/Maxs` | ATVOSS/util/vec.h L725-734/L770-778/L198-211/L189-196/L454-461/L632-657/L562-577/L660-684/L149-156/L401-415 | — | Power=AscendC::Power<T,false,{DOUBLE_FLOAT_TECH}> 三构造（tensor^tensor/tensor^scalar/scalar^tensor）；Select tensor/scalar 模式 VSEL_TENSOR_SCALAR_MODE；Cast 转发 RoundMode；同型 NoOp 消除（dag.h L44-48） | ✅ 吻合 |
| `ReduceSumOp/MaxOp/MinOp`（Compute AR/RA） | reduce_operator.h L1452/L435/L508 + L439-446/L512-519/L1456-1478 | — | AR→`AscendC::ReduceSum<T,Pattern::Reduce::AR,true>(dst,src,srcShape,false)`；RA batchInvariant 且非 B64→ReduceRAImpl 寄存器折叠 | ✅ 吻合 |
| `AscendC::Cast` bf16 双向支持 | ASC/impl/basic_api/dav_3510/kernel_operator_vec_vconv_impl.h L1372/L1378 | — | 升精度 Tuple<float,bfloat16_t>∈cast_none（L1378）；降精度 Tuple<bfloat16_t,float>∈cast_round_all（L1372，CAST_RINT 可用）——BF16 红线 dtype 的关键支撑 | ✅ 吻合 |
| `GetPowerTmpBufferFactorSize` + 引入口 | ASC/include/adv_api/math/power_tiling.h L50-52 + ASC/include/tiling/tiling_api.h L65 | — | 6 参签名逐一吻合；V2 tiling L185/L208 先例实核 | ✅ 吻合 |
| RoundMode/CMPMODE/SELMODE 枚举 | ASC/impl/basic_api/utils/kernel_utils_mode.h L94-107/L111-118/L120-124 | — | CAST_NONE=0/CAST_RINT=1；EQ=2；VSEL_TENSOR_SCALAR_MODE=1 | ✅ 吻合 |
| `REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT` | kernel_utils_macros.h L385 + 先例 broadcast_sch.h L44、V2 kernel L48 | — | 宏定义实测；GET_TILING_DATA_WITH_STRUCT 在 asc/include、pkg_inc 全文无 #define（本轮 grep 复核），先例采信标注诚实 | ✅ 吻合（按先例采信，标注诚实） |
| `gert::RuntimeAttrs::GetInt` | include/exe_graph/runtime/runtime_attrs.h L28-39 | — | GetInt 返回 const int64_t*（Int 属性底层 int64），INT_MIN 无溢出 | ✅ 吻合 |
| `GetUbBlockSize/GetVRegSize/GetCacheLineSize` / `EnsureNotScalar` | include/op_common/op_host/util/platform_util.h L75/L84/L108 + ops-nn/common/inc/op_host/tiling_util.h L50-56 | — | 0 维→g_vec_1_shape（shape {1}）；V2 tiling L231/L314 用法实核 | ✅ 吻合 |
| V2 家族先例（GetPromoteType / 7 分支 DAG / tiling 实例化 / ChechReduceAxisIsOne / batchInvariant / std::set 去重 / GetCoreNumAiv / GetCoreMemSize / Empty val / SetVar VAR_INDEX_1） | V2 op_kernel/lp_norm_v2_apt.cpp L25-48/L50/L77-95 + arch35/lp_norm_v2_dag.h L29-189 + op_host/arch35/lp_norm_v2_tiling_arch35.cpp L93-97/L185/L208/L227-239/L245/L247/L310-352/L421/L427-451 | — | 7 分支"删尾节点（Sqrt/Power-recp/Maxs）前缀子集"逐一比对属实；FP16 ±inf 不升精度（Dag<half,half,half>）；tiling data {reduceTiling,epsilon,p,recp}→本算子删 recp/epsilon 成立；ChechReduceAxisIsOne 函数实存（L227-239）且红线禁用正确 | ✅ 全部吻合 |
| 硬件事实（UB / 核数 / REG_OP 复用） | data/platform_config/Ascend950PR_950z.ini、Ascend950DT_950x.ini + ops-nn/common/inc/op_graph/op_nn_proto_extend.h L2332 | — | ub_size=253952（双 ini 同值）；vector_core_cnt 950z=8/950x=16；REG_OP(LpNormReduce) 恰在 L2332，与 canndev 契约逐字一致 | ✅ 吻合 |

## 4. spec.yaml 一致性映射核对（DESIGN-SPEC-1）

DESIGN §1.4 含「spec.yaml 一致性映射」章节（8 行映射表）。逐字段核对：

| spec 字段 | DESIGN 承接位置 | 是否一致 |
|-----------|-----------------|----------|
| `op.name/category/paradigms`（lp_norm_reduce/Reduction/[Reduction]） | §1.1 | ✅ 一致 |
| `op.platform_constraints.supported_chips`（仅 950PR/DT，requires_hccl false） | §1.1/§2.1/§3.1/§8-PGM#2 | ✅ 一致（仅 AddConfig("ascend950")，arch35 目录隔离） |
| `op.error_codes`（attribute_value_out_of_range） | §1.3 语义边界/§3.4 步骤 3/§5.4-#3 | ✅ 一致（tiling 期 OP_LOGE+GRAPH_FAILED） |
| `inputs.x`（dtype_set fp16/fp32/bf16、rank 0-8、ND、0 维支持） | §1.2 输入表 | ✅ 一致 |
| `attributes.p`（int64 默认 2、INT_MAX/INT_MIN ±inf 映射、range [-2^31,2^31)） | §1.2/§1.3/§3.4 步骤 2/4 | ✅ 一致（GetInt int64 整数比较分派） |
| `attributes.axes`（list[int64] 默认 {}、负轴 +rank 归一、归一+保序去重语义、契约域 [-rank,rank)） | §1.2/§1.3 `_ax`/§3.4 步骤 2 | ✅ 一致（std::set 去重与保序去重归约等价，[-1,1] 同轴异写归一后去重，论证成立） |
| `attributes.keepdim`（bool 默认 false） | §1.2/§2.1 InferShape | ✅ 一致 |
| `attributes.epsilon`（float32 默认 1e-12，不参与计算） | §1.2/§3.4 步骤 2（tiling 不读取） | ✅ 一致 |
| `outputs.y.dtype_rule`（y.dtype=x.dtype） | §1.1/§1.2/§2.1（InferDataType）/§3.2（无 V2 交叉组合） | ✅ 一致 |
| `outputs.y.shape_rule`（np.reduce_shape：axes 空→全轴/负轴归一/keepdim/重复 axes 不影响 shape） | §1.2 规则表/§2.1 InferShape/§3.4 | ✅ 一致 |
| `outputs.y.aliasing: none` / `layout: ND` | §1.2 | ✅ 一致 |
| `reduction.axis_source: attribute` | §1.4 行 2/§3.4 步骤 5（GetInputParam L223 重载） | ✅ 一致 |
| `dtype_policy`（3 组合 x≡y、promotion same_as_first_input、accumulator float32） | §1.1/§3.2 实例化矩阵/§3.5 promote 规则/§6 交付件 | ✅ 一致 |
| `broadcast.kind: none` | §1.4 行 4/§3.2（无 broadcast 维度）/§5.3/§7 注记 | ✅ 一致 |
| `math_semantics.formula`（7 分支） | §1.3（spec formula 原文逐字引用 + 分支表） | ✅ 一致 |
| `math_semantics.reference_oracle`（torch vector_norm**p，有限 p；重复 axes 不能用 oracle） | §1.3 基线对照/§5.2(3) 重复 axes 行 | ✅ 一致 |
| `math_semantics.invariants`（nonneg_output / zero_input_zero_output_when_p_nonneg） | §1.3 formula 逐字承接（非负性由七分支公式蕴含）+ §5.2(3) 全零输入行 | ✅ 一致（未显式入 §1.4 表，见 LOW-1） |
| `numerical_stability`（promote_to_fp32_accumulation） | §1.2 精度机制/§5.2(2) | ✅ 一致 |
| `numerical_tolerance.per_dtype`（fp16 1e-3/1e-3、bf16 5e-3/5e-3、fp32 1e-4/1e-4，max_relative） | §5.2(1)/§8-PS#5 | ✅ 一致 |
| `boundary_conditions`（17 case：reduce_axis_size_1/rank_zero_scalar/empty×{p=2,±inf 报错}/归约维长 0×{p=2,+inf 报错}/非归约维 0/负轴/keepdim/axes 空/p∈{INT_MAX,INT_MIN,0,1,3,-1}） | §1.3 语义边界/§3.4 步骤 3/§3.5 边界表/§7/PLAN 迭代三 | ✅ 一致（17 case 全承接） |
| `extreme_inputs`（5 case：NaN/全零/负 p 含 0→+inf/fp16 溢出 60000→+inf/重复 axes→12.0） | §3.5/§5.2(3)/§7/PLAN | ✅ 一致（5 case 全承接） |
| `determinism`（required/stable_in_axis/bitwise_reproducible） | §3.4 步骤 8（batchInvariant=level==3）/§5.2(4) | ✅ 一致 |
| `shape_constraints`（rank≤8、0 维→标量、shape=1 维精度差注记） | §1.2/§3.2/§3.5 边界表 | ✅ 一致 |

**结论**：dtype 矩阵 / shape / invariant / boundary case / tolerance 与 spec.yaml 字段值一一对应，「spec.yaml 一致性映射」章节存在（§1.4），无"需回到 spec-generation 修订"项。DESIGN-SPEC-1 **通过**。

## 5. 问题清单

| 条款 ID | 严重度 | 证据(DESIGN位置) | 文档依据 | 修复建议 |
|---------|--------|------------------|----------|----------|
| DESIGN-SPEC-1 | LOW | §1.4（L149-160，8 行映射表） | 场景二 DESIGN-SPEC-1（映射章节 + dtype/shape/invariant/boundary/tolerance 一一对应） | 映射表未列 `inputs.x`、`attributes.*`、`math_semantics.invariants`、`numerical_stability`、`op.error_codes`、`platform_constraints` 字段行（正文 §1.2/§1.3/§5.2 均有实质承接，见上节核对表）。建议补行提升映射表对 spec 全字段的机读完整性；尤其 invariants 两条（nonneg_output、zero_input_zero_output_when_p_nonneg）建议显式标注承接位置。不影响唯一实现路径，非阻断 |
| DESIGN-TIL-2 | LOW | §3.10 第 4 条（L820） | 场景二 DESIGN-TIL-2（UB 预算显式列表、≤ 可用 UB） | "post 阶段本算子 temp=1（Cast）< V2 temp=2（Cast+Maxs）→ postBufSize 系数 2 < V2 的 3"一句中，V2 post temp 计数（2）未展开 Sqrt/Power-recp 节点是否占独立 temp buffer 的推导（取决于 DAG liveness 分析，temp 实际值可能为 3）。方向性结论不受影响（本算子 post 节点集 {Cast,CopyOut} 为 V2 {Sqrt\|Pow,Maxs,Cast,CopyOut} 的严格子集，UB ≤ V2 恒成立），且 §3.10 第 5 条已预留 RUN_LOG 实现期校准。建议实现期以 RUN_LOG 实测计数复核该句措辞 |
| DESIGN-REQ-1 | LOW | §5.2(3) P0 行 + §6 golden 交付件（L895/L940） | REQUIREMENTS §4.6"P0 输出为精确非负整数，逐位一致（bitwise）" | P0 × FP16/BF16 输出 × 大计数场景（fp16 整数精确域 ≤2048、bf16 ≤256）下，kernel 为"FP32 精确计数 → 单次 RINT cast"，golden.py 若照抄 spec formula 的 `astype(x.dtype)` 后逐步累加，在计数超出精确域时两者舍入路径不同。建议在 golden 设计（转 ascendc-ops-test-design 阶段）明确 P0 计数按"精确整数计数 → 单次输出 cast"实现，与 kernel 语义 bitwise 对齐；DESIGN 层"ST 按精确值断言"表述已足够，属测试设计阶段提示项 |

## 6. 复核说明

- 本轮为 design-review 场景首轮评审（含 MDE_REVIEW 14 条差距处置复核，全部到位）。
- 按 C6 约束，本报告只评审、不修改 DESIGN.md；LOW 条目均不阻断、不计入重试，供后续阶段（design-fix 或测试设计）参考处置。
- 判定依据 C7：无 HIGH（无设计逻辑/数学语义错误、无 spec 一致性违规、无跨文档互斥结论、UB 预算存在且未超限、需求无缺项、无虚假"已验证"标注）→ **状态 = ✅通过**。
