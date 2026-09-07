# MDE_REVIEW — 03-implementation.md 分段范式审查（impl-inspect）

## 审查者自述

- 我得到的提示词: scene: impl-inspect。审查 `03-implementation.md`：内部按自然章节切为 3 个互不重叠区间，逐区间串行深审，找出偏离 pattern 的结构性差距，合并输出单份差距清单。审查文件 `ops-nn/norm/lp_norm_reduce/.spec-to-design/sections/03-implementation.md`，参考资料 `/workspace/cannbot-skills/ops/ascendc-tiling-design/references/reduction/patterns.md`（Reduction 范式，含二级参考可按需展开），输出 `tmp/checks/MDE_REVIEW.md`。审查重点：tiling 切分模式、AR/ARA 模式覆盖、reduce 轴处理、UB/Buffer 规划、边界处理结构是否符合 Reduction 范式结构性要求，不要求复述文档内容。
- 我的任务: 以 Reduction 范式 `patterns.md`（含其直接引用的二级参考文档）为标尺，对 `03-implementation.md` 做条款级结构性审查，产出差距清单（不判 ✅/❌，不改文件）。
- 我打算怎么做: ①先通读 patterns.md 与 03-implementation.md；②按 M6 枚举 patterns.md 全部结构性强制项（合轴规则、场景判定流程 Step 0-2、S1/S2 全载分载二级分支、S3 多轴变换、S5/S6 跨核与全局归约、正交维度四策略、rLength/rLengthAlign 通用规则、tiling-fields 设计原则与 tmpBufSize 公式、Tiling 字段表），并按需展开全部相关二级参考文档；③将全文切为 3 个互不重叠区间，逐区间独立深审，每条差距标注章节/段落并给出 patterns.md（或其二级参考）章节条款为依据；④按 M7 校准严重度（强制结构项缺失→HIGH；有承接声明但证据/映射缺失→MED；机制已在仅欠对照/展开→LOW）；⑤合并为单份清单。
- 阅读清单: patterns.md 全文（合轴 / 场景判定流程 / 通用规则 / S1 / S2 / S3 / S4 / S5 / S6 / 跨场景参考）；二级参考全文：tiling-fields.md、multi-axis-transform.md、algorithms.md、ar-fullload.md、ar-colsplit.md、ara-fullload.md、ara-rowsplit.md、alg-group-reduce.md、alg-dichotomy.md、multi-output-buffer.md、with-index.md（标题与差异表级，确认不适用）；03-implementation.md 全文（§3.1~§3.10，L1-342）。
- 区间划分: 区间1 §3.1 技术路径决策 ~ §3.4 Host 侧 Tiling 方案（L1-120）/ 区间2 §3.5 Kernel 侧计算方案 ~ §3.7 API 验证记录（L122-272）/ 区间3 §3.8 数据流设计 ~ §3.10 UB 容量验证（L274-342）。三区间互不重叠，合并覆盖全文。

### patterns.md 强制项枚举（M6 穷举，审查前建立核对基线）

| 类别 | 强制项 | 依据章节 |
|------|--------|----------|
| 场景判定 | 合轴：A/R 标记 → 消除冗余维度（size=1 且内存连续）→ 合并相邻同类型轴 | patterns.md「合轴」 |
| 场景判定 | Step 1 单轴/多轴判定；Step 2 A0=1→AR 模式（Level 2 Reduce API）、A0>1→ARA 模式（Pattern::Reduce::RA） | patterns.md「场景判定流程」 |
| 分支覆盖 | AR 二级分支：AR-FullLoad（UB 至少 1 整行）/ AR-ColSplit（分载 + 跨 chunk 合并） | patterns.md S1 决策树 + ar-fullload.md / ar-colsplit.md |
| 分支覆盖 | ARA 二级分支：ARA-FullLoad / ARA-RowSplit（R 分 chunk + 跨 chunk 合并）；alignedCols 32B 对齐 | patterns.md S2 决策树 + ara-fullload.md / ara-rowsplit.md |
| 分支覆盖 | 多轴（S3）：三步变换为 A/R 交替序列；≥5 维 PadDimOne 统一到 8/9 维；每层 R 轴独立走 AR/ARA 判定 | patterns.md S3 + multi-axis-transform.md |
| 策略维度 | 多核策略 Group Reduce：R 大单核不完 + A 小不并行 → 两阶段 + workspace 公式 `coreNum × CeilAlign(outAAlign×2×sizeof(int32_t), 256)`；groupR>1 触发 | patterns.md 正交维度 + S5 + tiling-fields.md 字段表 + alg-group-reduce.md |
| 策略维度 | 精度策略二分累加：大向量 sum 精度敏感 → 二叉树折叠，相近量级先加 | patterns.md 正交维度 + alg-dichotomy.md |
| 策略维度 | 全局归约（S6）：全轴归约 → 按核均分 + 两阶段合并（Atomic 或显式 Merge） | patterns.md S6 + 常见特例「全轴归约→AR 模式」 |
| 策略维度 | Welford / With-Index / 归约后广播（Adds/Muls、src1RepStride=0）/ 多输出 Buffer 方程 | patterns.md 正交维度 + S1/S2 附注 + multi-output-buffer.md（本算子单统计量、无 index 输出、无广播回写、单输出 → **不适用**） |
| 通用规则 | rLength vs rLengthAlign 四行对照（DataCopyPad blockLen 与 Reduce count 用 rLength；rowOffset 与 Buffer 大小用 rLengthAlign） | patterns.md「通用规则」 |
| 通用规则 | Tiling 设计原则：直接公式计算；a0TileBase=VECTOR_REG_WIDTH/sizeof(T) 最小对齐单位；约束取最小（UB/A0/多核均衡）；API 限制传导（repeatTimes≤255→R_max）；全载 vs 分载判定（全部 Buffer ≤ UB_SIZE） | tiling-fields.md「Tiling 设计原则」 |
| 通用规则 | tmpBufSize 公式（ComputeReduceBufSize，最小 4KB） | tiling-fields.md + 各分支文档 §2.2 |
| 通用规则 | 基础归约 Tiling 字段表（factorA/R CntPerCore、factorA/R TotalCnt、ubFactorA/R、groupR、outSize、basicBlock、resultBlock、coreNum、useNddma、shape[8]/stride[8]） | tiling-fields.md「基础归约 Tiling」 |
| 数据搬运 | 非连续多轴搬运：DAV_3510 用 CopyInWithNddma；DAV_2201 用 DataCopyPad blockCount/blockLen/srcStride | multi-axis-transform.md「非连续多轴的数据搬运」 |
| 边界结构 | 跨 chunk 合并（Max 取最大 / Sum 累加）；合并初值（Max=-∞ / Sum=0）；尾 chunk 边界（lastChunkSize） | ar-colsplit.md §4.2-4.3 / ara-rowsplit.md §4.2-4.3 |
| 边界结构 | FP16 混合精度：Sum/Mean/Prod 计算归约场景 BF16/FP16 输入、FP32 计算、原 dtype 输出 | ar-fullload.md §6.2 / ara-fullload.md §6.2 |
| 边界结构 | Double Buffer：InitBuffer(que, 2, size) 开启 CopyIn/Compute/CopyOut 并行 | ar-fullload.md §4.2/§6.1 |

> 良好承接（核对通过，不记差距）：多核切分核数动态获取 + factorA/RCntPerCore/coreNum 字段（§3.3/§3.4 步骤 10/§3.10 第 6 条）；32B 对齐与 VReg 宽度经 GetUbBlockSize/GetVRegSize 获取（§3.10）；FP16/BF16 升 FP32 计算、Sum 类全升精度 + Max/Min 例外有据（§3.5 promote 规则，符合 ar-fullload.md §6.2）；框架 ping-pong 双缓冲与不额外叠加（§3.8/§3.9，符合 Double Buffer 条款）；axes 负轴归一 + 去重、空 Tensor/0 维/非归约维 0 边界承接（§3.4/§3.5，属 spec 承接，范式无对应条款，注明不计入范式差距）。算子特有偏离（不做开根/epsilon 夹紧/ChechReduceAxisIsOne 捷径、p 整数分派、负 p 进 P_OTHER）为 spec 强制的算子语义差异，**不计入范式差距**。

## 差距清单

按章节顺序列出全部区间的差距（M4：仅差距清单，不给整体 ✅/❌ 判定；严重度按 M7 校准）：

| # | 位置 | 偏离描述 | 参考资料依据 |
|---|------|---------|------------|
| 1 | §3.2（L39，区间1） | **[MED]** 合轴承接仅有声明、无证据链：设计声称"合轴、A/R 标记、pattern 判定均由框架 `ReduceOpTiling::DoReduceTiling` 内建实现"，但 §3.7 API 验证记录（自称 39 项全量）**不含 `DoReduceTiling` 条目**——范式核心承接依赖的行为（合轴、A/R 标记）未经白盒核实即作为设计依据；且 patterns.md 合轴第 1 步"**消除冗余维度（size=1 且内存连续）**"在全文无任何对应承接说明（§3.5 边界表"axes 含 shape=1 维→精度差"是契约行为记录，非冗余维消除的承接） | patterns.md「合轴」节（消除冗余维度 / 合并相邻同类型轴）；M6/C-6 验证留痕要求 |
| 2 | §3.2（L47，区间1） | **[MED]** 单轴场景判定映射缺失：patterns.md Step 2 要求"A0=1 → AR 模式（Level 2 Reduce API）/ A0>1 → ARA 模式（Pattern::Reduce::RA）"。设计仅罗列 PatternID 常量（AR_PATTERN=11、ARA_PATTERN=20，出处 `reduce_tiling_key_decl.h` L45-52）与 §3.6 的"Compute<Pattern>（AR/RA 特化）"，但**无 A0 判定到框架 pattern 选择的映射说明**；且 pattern 常量值本身（L45-52）未出现在 §3.7 验证记录任何条目中 | patterns.md「场景判定流程」Step 2 + S1/S2「关键 API 调用」；M6/C-6 |
| 3 | §3.2~§3.4（L43-49/L93/L100-118，贯穿区间1，全文性） | **[HIGH]** 全载/分载二级分支维度零承接：patterns.md S1/S2 在 AR/ARA 之下各有一棵"UB 能否容纳整行/整块 → FullLoad（全载，中间结果直接复用不重复搬入）/ ColSplit・RowSplit（分载，R 分 chunk + 跨 chunk 合并）"决策树，tiling-fields.md 另有"全载 vs 分载判定：全载 = 加载数据 + 计算过程全部 Buffer ≤ UB_SIZE"条款。设计全文（模板划分表、TilingData 字段、Host 流程、§3.9 内存管理、§3.10 UB 验证）**无任何全载/分载概念或其框架等价机制的说明**——仅罗列 ubFactorA/R、basicBlock（BASIC_BLOCK=64KB 上限、按 UB 容量反推）字段，未说明其与全载/分载判定的关系（R ≤ ubFactorR 时是否整行驻留、全载中间结果复用、超限时分 chunk 的触发逻辑），范式场景路由的第二层主维度整体缺失承接 | patterns.md S1/S2 分支决策树与分支表；tiling-fields.md「Tiling 设计原则·全载 vs 分载判定」；ar-fullload.md / ar-colsplit.md / ara-fullload.md / ara-rowsplit.md（4 个分支文档整体以此为划分维度） |
| 4 | §3.2（L48，区间1） | **[MED]** 多轴归约（S3）承接缺失：LoopARCount/LoopInnerARCount 仅注"框架按 shape 决定"，其语义（对应"每层 R 轴独立走 AR/ARA 判定"的嵌套循环展开）未说明；multi-axis-transform.md 的"≥5 维经 PadDimOne() 填充统一到 8 维（ARARARAR）/9 维（ARARARARA）"变换机制在设计中无承接说明（仅 pattern 常量值隐含支持，本算子 rank 0-8 任意 axes 必然命中多轴场景） | patterns.md S3 + multi-axis-transform.md「高维 Pattern（≥5 维）的统一处理」「Kernel 侧执行方式（每层 R 轴的 AR/ARA 判定）」 |
| 5 | §3.3（L93，区间1） | **[LOW]** tiling 字段说明不完整：`ReduceOpTilingData` 字段列举含 factorA/RCntPerCore、ubFactorA/R、groupR、outSize 等，但未含 tiling-fields.md 基础归约 Tiling 字段表中的 `factorATotalCnt` / `factorRTotalCnt`（A/R 轴总工作单元）——若框架结构体实有该字段则属罗列遗漏，削弱字段级核对完整性 | tiling-fields.md「基础归约 Tiling（ReduceOpTilingData）」字段表 |
| 6 | §3.3（L93 useNddma，区间1） | **[MED]** 非连续多轴数据搬运机制未说明：multi-axis-transform.md 规定 DAV_3510 非连续多轴场景用 `CopyInWithNddma()` 多维 DMA 自动处理 stride 跳跃。设计仅在字段清单中罗列 `useNddma`，未说明非连续场景（如 axes=[0,2] 使 R 轴散布内存）的搬运策略——§3.6 的 `Vec::CopyIn` 标注为 DataCopyPad 封装，与 useNddma/NDDMA 路径的关系（框架何时切换、对 stride 的承载）未澄清，DAV_3510 + rank 0-8 任意 axes 场景下该机制直接决定正确性 | multi-axis-transform.md「非连续多轴的数据搬运」 |
| 7 | §3.4（L108-118，区间1） | **[MED]** Group Reduce 触发条件与全轴归约场景映射缺失：patterns.md 正交维度规定"R 太大单核处理不完 + A 太小不足以并行 → Group Reduce"（tiling-fields.md：groupR>1 触发），S6 规定全轴归约"所有元素按核均分，各核独立归约后两阶段合并（Atomic 或显式 Merge）"，常见特例规定"全轴归约 → 所有维度合并为 R，A0=1，AR 模式"。设计有 groupR 字段、ProcessGroup 分派、workspace 声明等**部件**，但未说明：①什么 shape/dtype 条件触发 groupR>1（框架判定逻辑）；②本算子 spec 明确的全轴归约场景（axes 空→全轴、0 维输入）走何种模式、与 S6 两阶段合并的对应关系（ProcessGroup 的 Phase1/Phase2 结构等价性未论证） | patterns.md「正交维度·多核策略」+ S5 + S6 +「常见特例」；tiling-fields.md 字段表（groupR 注释）；alg-group-reduce.md §3.1-3.3 |
| 8 | §3.4 步骤 11（L118，§3.9 L320 重现，区间1） | **[MED]** workspace 容量未对照范式公式论证：设计采用框架固定 16MB（`reduce_tiling.h` L35），但 patterns.md S5 给出 workspace 定量公式 `coreNum × CeilAlign(outAAlign × 2 × sizeof(int32_t), 256)`（multi-output-buffer.md 跨核合并方程同理）。设计未做"16MB ≥ 公式上界（极端 coreNum=72 × 大 outSize）"的核对或适用范围论证，仅声明"框架固定、无新增需求" | patterns.md S5「Workspace」条款；multi-output-buffer.md「跨核合并时 Workspace 方程」 |
| 9 | §3.4（L100-118，区间1） | **[LOW]** API 参数限制传导未承接：tiling-fields.md Tiling 设计原则第 4 条"若 Reduce API 的 repeatTimes ≤ 255，且传入值与 R 相关，则 R_max = min(R_max, 255)"。设计未说明框架归约 API（ReduceSumOp/ReduceMaxOp/ReduceMinOp）的 count/repeat 限制如何传导进 tiling 切分（ubFactorR/basicBlock 是否受该约束钳制） | tiling-fields.md「Tiling 设计原则」第 4 条；ara-fullload.md §3.1（R_max = min(R_max, 255u)） |
| 10 | §3.6（L178-179，区间2） | **[LOW]** rLength/rLengthAlign 使用区分未显式对照：范式通用规则四行对照表要求 DataCopyPad blockLen 与 Reduce API count 用 rLength（有效数据）、UB 内 rowOffset 与 Buffer 大小分配用 rLengthAlign（对齐后）。设计的等价机制分散存在（Vec::CopyIn blockLen=count×sizeof(T)、PadValue 尾部对齐填充、§3.10 ubblock 32B 对齐获取），但未对照说明"Reduce 归约计数用有效长度、UB buffer 布局按对齐长度"的区分由框架哪个机制承接 | patterns.md「通用规则·rLength vs rLengthAlign 参数使用对照表」；ar-fullload.md §4.1「关键要点」 |
| 11 | §3.6（L188-190，区间2） | **[MED]** 跨 chunk 合并机制未展开：分载模式的核心结构是跨 chunk 合并（ReduceMax 取最大 / ReduceSum 累加）、合并初值（Max 初始化 -INFINITY、Min 初始化 +∞、Sum 初始化 0）与尾 chunk 边界（lastChunkSize 可能小于 chunkCols）。设计仅在 API 备注中出现 "UpdateCache" 名词（§3.6/§3.7 表格）而**未展开其语义是否即跨 chunk/tile 合并**；§3.6 所注"Sum 填充值=0、Max/Min 填充值=极值单位元"明确限定为"尾部对齐 padding，非空输入语义"，与跨 chunk 累积初值是不同机制，后者全文无承接说明；尾 chunk 大小边界处理同样未提及 | ar-colsplit.md §4.2-4.3「关键注意点」（跨 chunk 合并/边界处理/初始化）；ara-rowsplit.md §4.2-4.3；alg-group-reduce.md §3.2（partial 初始化） |
| 12 | §3.6（L188）/ §3.7（L246）（区间2） | **[MED]** 二分累加精度策略仅 API 名承接、无策略说明：patterns.md 正交维度"精度策略：大向量 sum 精度敏感 → 二分累加（二叉树折叠，相近量级先加）"。本算子 7 分支中 5 个为 sum 类（P0/P1/P2/P3/P_OTHER）、rank 0-8 任意维长（R 可极大），恰为该策略的目标场景。设计仅在 ReduceSumOp 备注中出现 "BisectionPreHandle" API 名，无启用条件、无大向量 sum 精度收益/取舍的策略级叙述（范式要求"根据算子特征和数据规模选择"的策略决策留痕） | patterns.md「正交维度·精度策略」；algorithms.md 算法选择对照表（Sum 精度敏感→二分累加）；alg-dichotomy.md 全文 |
| 13 | §3.9（L313 resBufSize，区间3） | **[LOW]** 归约 tmpBuf 公式对照缺失：范式规定 Level 2 Reduce API / Pattern::Reduce::RA 所需 tmpLocal 的 tmpBufSize 公式（ComputeReduceBufSize：perRepeat=256/typeSize、perBlock=32/typeSize、最小 4KB）。设计以框架 resBufSize=resultBlock 承载归约临时缓冲（推定），未对照说明框架公式与范式公式的一致性/差异 | tiling-fields.md「tmpBufSize（sharedTmpBuffer）计算」；ar-fullload.md §2.2 / ara-fullload.md §2.2 / ara-rowsplit.md §2.2 |
| 14 | §3.10（L330-342，区间3） | **[MED]** UB 容量验证无数值化阈值核算：范式 Tiling 设计原则要求"直接公式计算 + 保守估算（用 a0TileBase 计算 ubPerTileBase，实际 ≤ 估算值）"，各分支文档给出全载阈值/R_max 的显式 UB 方程计算。设计的 UB 验证采用"节点数 ≤ V2 同分支 → UB 用量 ≤ V2 + 家族先例 binary 可运行 + BASIC_BLOCK 64KB 机制上限"的定性论证，**未给出任何分支的数值化不等式核算**（如最坏分支 P_OTHER 的 preBuf+postBuf+resBuf+16KB 上界 vs 253952B），第 7 条自认"如需更精确逐 case 预算需另行确认"——以先例替代范式要求的公式化推导 | tiling-fields.md「Tiling 设计原则」（直接公式计算/保守估算）；ar-fullload.md §3.1 全载阈值计算 / ara-fullload.md §3.1 / ara-rowsplit.md §3.1（R_max UB 方程） |

## 差距统计与说明

- **统计**: 共 14 条 —— HIGH 1 条（#3）、MED 9 条（#1/2/4/6/7/8/11/12/14）、LOW 4 条（#5/9/10/13）。
- **HIGH 根因**: #3（全载/分载二级分支维度零承接）为全文性结构缺口，是范式场景路由（S1/S2 决策树 + 4 个分支文档）的第二层主维度；其余 MED 多为"框架承接声明存在但映射/证据/展开缺失"型，LOW 为"机制已在、欠显式对照"型。
- **不适用项**（枚举核对后确认，不计差距）: Welford Online（本算子单统计量，非 reduce_var/std 双统计量）；With-Index 索引跟踪（spec 无 index 输出）；归约后标量/向量广播（patterns.md S1/S2 附注，本算子归约结果直接 CopyOut，无广播回写）；多输出 Buffer 方程（单输出算子）；TwoPass（单遍归约）。
- **算子特有偏离（spec 强制，不计范式差距）**: 不做开根/epsilon 夹紧（LpNormUpdate 职责）、不做 ChechReduceAxisIsOne→P1 捷径（数学语义不成立）、p 整数比较分派、负 p 进 P_OTHER、空输入 ±inf tiling 期拦截、输出 dtype 恒等于输入——均为 spec/REQUIREMENTS 锁定的算子契约，且与 Reduction 范式无冲突。
- **修复建议方向**（供主 Agent 转 `ascendc-ops-designer` 参考，本报告不改文件）: #3/#11 需补"框架分载机制承接"章节（ubFactorR 与全载/分载判定关系、UpdateCache 语义=跨 chunk 合并、合并初值与尾 chunk 边界）；#1 需将 `DoReduceTiling`（合轴/A-R 标记/pattern 判定）补入 §3.7 验证记录；#2/#4/#7 需补 patterns.md 场景 ↔ 框架 PatternID/SEL/ProcessGroup 的映射表；#8/#14 需补公式化核算（workspace 上界、最坏分支 UB 不等式）。
