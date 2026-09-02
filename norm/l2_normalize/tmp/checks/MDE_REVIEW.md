# MDE_REVIEW — 03-implementation.md 分段范式审查（impl-inspect）

**状态**: 已完成 — impl-inspect 差距清单（共 11 条：HIGH 2 / MED 6 / LOW 3；本场景不做 ✅/❌ 通过判定，通过/失败判定由 1.3R design-review 负责）

## 审查者自述

- 我得到的提示词: `scene: impl-inspect`——审查 03-implementation.md，内部按自然章节切为 3 个互不重叠区间，逐区间串行深审，找出偏离 pattern 的结构性差距，合并输出单份差距清单（必须落盘本文件）。
- 我的任务: 以三份 patterns.md 为标尺（elewise / reduction / broadcast，对应本算子命中的三个范式分区），深度审查 `ops-nn/norm/l2_normalize/.spec-to-design/sections/03-implementation.md`（全文 473 行，§3.1–§3.10 + 尾注），产出条款级差距清单。只评审、不改文件。
- 我打算怎么做: 先通读三份 patterns.md 并按 M6 枚举全部强制项（判定流程 / 通用规则 / 分支决策树 / patterns.md 路由指向且被设计直接引用的详细范式文档条款），再将 03-implementation.md 切为 3 个互不重叠区间，逐区间串行深审、逐项打勾或记差距，最后合并为单份清单并按 M7 校准严重度。
- 阅读清单:
  - 标尺：`references/elewise/patterns.md`（全文）、`references/reduction/patterns.md`（全文）、`references/broadcast/patterns.md`（全文）
  - 标尺路由指向且被设计文档直接引用的详细范式文档：`elewise/tiling.md`、`reduction/ar-fullload.md`、`reduction/ar-colsplit.md`、`reduction/ara-fullload.md`、`reduction/ara-rowsplit.md`、`reduction/multi-axis-transform.md`、`reduction/tiling-fields.md`、`reduction/algorithms.md`、`broadcast/dynamic-ub-broadcast.md`
  - 被审文件：`.spec-to-design/sections/03-implementation.md`（全文 473 行）
- 区间划分: 区间 1 `### 3.1 技术路径决策 ~ ### 3.3 TilingData 结构体`（行 1–145）/ 区间 2 `### 3.4 Host 侧 Tiling 方案 ~ ### 3.6 API 映射`（行 147–341）/ 区间 3 `### 3.7 API 验证记录 ~ ### 3.10 UB 容量验证 + 尾注`（行 343–473）。三区间互不重叠、合并覆盖全文。

## patterns.md 强制项枚举与核对（M6，先枚举后逐项打勾）

### A. elewise/patterns.md（分区 A：axis == []）

| 强制项 | 设计落地位置 | 核对结论 |
|---|---|---|
| Step 1：输入输出同形 → EleWise，展平 dim0 1D 线性处理 | §3.2 分区 A、§3.5(1) 展平 1D | ✅ 落地 |
| Step 2：dtype × 运算判定（Add/Sub+FP16/BF16 → 升精度分支，K 份 FP32 中间 Buffer 计入 UB；乘法/除法暂未覆盖 → 沿用原 dtype 直算分支） | 本算子为 Mul/Sqrt/Div 链，spec 强制 FP16 全链 FP32 中间计算且 RegBase 寄存器内 Cast 不物化 | ✅ 落地（spec 强制偏离，见下方注明段 a，不计差距） |
| 通用规则：多核对齐 512（ELEM_ALIGN_FACTOR）、每核至少 4KB | §3.3 blockFormer/ELEM_ALIGN_FACTOR=512、§3.4 coreNum 公式（MIN_TILING_BITS 4KB） | ✅ 落地 |
| 通用规则：UB 按 256B 对齐 | §3.3 ubFormer（256B 对齐）、§3.4 ubFormer 公式 | ✅ 落地（字段用途措辞歧义见差距 #3） |
| 通用规则：区分首/尾 block（循环次数与 tail 不同） | §3.3 ubLoopOfFormerBlock/ubTailOfFormerBlock/ubLoopOfTailBlock/ubTailOfTailBlock 四字段 + §3.5(1) `isLastBlock = (blockIdx == blockNum − 1)`（显式引用 tiling.md §三） | ✅ 落地 |
| tiling.md：coreNum/blockFormer/blockNum/ubFormer/ubLoop*/ubTail* 公式与最小可执行模板字段 | §3.3 ELEWISE TilingData 字段集、§3.4 Step 4 ELEWISE 公式（与 tiling.md §一/二/四逐条等价） | ✅ 落地 |

### B. reduction/patterns.md（分区 B：axis 非空）

| 强制项 | 设计落地位置 | 核对结论 |
|---|---|---|
| 合轴：标记 A/R → 消除 size=1 且内存连续冗余维 → 合并相邻同类型轴 | §3.4 Step 3 合轴（DimensionCollapse，reduction/broadcast 公共前置） | ✅ 落地 |
| 判定流程 Step 1：单轴 vs 多轴（多轴 → 三步变换 + 嵌套循环，每段 R 按 Step 2 判定） | §3.4 判定表优先级 3–6（segCount 判 MULTI_SEG）、§3.5(5) | ✅ 落地 |
| 判定流程 Step 2：A0=1 → AR 模式；UB 至少 1 整行 → FullLoad，否则 ColSplit | §3.2 AR_FULLLOAD/AR_SPLIT_D 两模板 + §3.4 全载阈值（rSize ≤ 阈值，运行时按 UB 推导） | ✅ 落地 |
| 判定流程 Step 2：A0>1 → ARA 模式；UB 能容纳所有 R×tileA0Len（32B 对齐）→ FullLoad，否则 RowSplit | §3.2 仅 ARA_STRIDED 单模板（rChunk 运行时分批），§3.4 判定表无 ARA 全载/分载判定条件 | ❌ 差距 #1 |
| S1：AR 两模式均使用 Level 2 Reduce API（数据连续，无需 Pattern） | §3.5(2)/§3.6 用 `ReduceSum<float, Pattern::Reduce::AR>` 批量行归约 + 2VL 行对齐 | ❌ 差距 #6 |
| S1 note：AR 归约后标量广播用 Adds/Muls 一次调用（替代 Duplicate+Add/Mul） | §3.5(2) 用 `DataCopy<float, LoadDist::DIST_BRC_B32>` 广播 load + Div（VF 一次操作，语义等价） | ✅ RegBase 路线适配（见注明段 b，不计差距） |
| S2：Pattern::Reduce::RA、`srcShape={R, alignedCols}`、alignedCols 公式、DataCopyPad blockCount=R/blockLen=tileA0Len×es/srcStride=(A0−tileA0Len)×es/dstStride=0 | §3.5(4) 全部一致（含 `srcShape[1] 必须用 alignedCols`） | ✅ 落地 |
| S2 note：ARA 归约后广播用 BinaryRepeatParams `src1RepStride=0` 行广播 | §3.5(4) 分母向量常驻 VF 寄存器逐行复用（显式声明"等价 src1RepStride=0 语义，零物化"） | ✅ 落地（显式等价映射） |
| 通用规则：rLength vs rLengthAlign 参数使用对照表（blockLen/count 用 rLength；rowOffset/Buffer 大小用 rLengthAlign） | §3.5(4) 边界显式引用对照表；§3.5(2) blockLen=有效长度 | ✅ 落地 |
| S3 + multi-axis-transform：多轴嵌套展开、每段 R 依"右侧是否有 A"走 AR/ARA；≥5 维 PadDimOne 统一到 **8 或 9** 维（A 结尾序列 → 9 维；R 开头序列前置 A[1]） | §3.5(5) 嵌套展开与每段 AR/ARA 判定落地；但仅声明"统一到 8 维口径"且 `shape[8]`/`strides[8]` 无 9 维容量 | ❌ 差距 #2 |
| 正交维度表（Welford / Group Reduce / 二分累加 / With-Index，按算子特征与数据规模选择） | 仅 §3.4 Step 6 workspace=0 间接否定 Group Reduce；全轴归约（A1=1 单核）场景未评估；二分累加未评估 | ❌ 差距 #5 |
| tiling-fields.md 设计原则 4：Reduce API repeatTimes ≤ 255 且传入值与 R 相关 → `R_max = min(R_max, 255)`（前提：R_max 先按 UB 推导，见 ara-fullload §3.1 两步公式） | §3.4 `rChunkMax = min(R, 255)` 仅含 repeat 约束，缺 UB 侧推导 | ❌ 差距 #4 |
| ar-fullload/ar-colsplit Buffer 规划：tmpBuf（ComputeReduceBufSize，最小 4KB）计入总 UB；ar-colsplit §4.2 chunk 归约 API（Level 2 ReduceSum + tmpLocal） | AR_FULLLOAD：§3.5(2) 调用传 tmpBuffer 但 §3.9/§3.10 未预算（ARA 分支则完整预算）；AR_SPLIT_D：chunk 内求和 API 未命名 | ❌ 差距 #7、#8 |
| 常见特例：axis=0 → ARA；全轴归约 → 合并为 R、A0=1、AR；Norm 类 → 归约走 AR/ARA + 变换为应用层逻辑 | §3.2/§3.4 合轴口径天然覆盖；§3.5 归约+Div 变换结构 | ✅ 落地（全轴归约单核隐患并入差距 #5） |

### C. broadcast/patterns.md（分区 B：内部广播）

| 强制项 | 设计落地位置 | 核对结论 |
|---|---|---|
| 判定流程：DAV_3510 UB 内部广播（中间计算结果需广播）→ UB Broadcast 动态接口（rank 1~9）→ dynamic-ub-broadcast.md | §3.6/§3.8 明确不采用动态 Broadcast API，以 VF 寄存器广播（DIST_BRC_B32 / 分母向量常驻复用）替代并给出零物化论证 | ❌ 差距 #10（路线驱动有意偏离，有留痕） |
| 合轴 DimensionCollapse（补维/广播轴 flag/广播轴 stride=0） | 广播对象为计算中间量（分母），非输入 tensor，flag/stride=0 口径不适用 | N/A（见注明段 d） |
| 输入广播方式决策链（NLast / dcache / 32B 对齐 → UB BRC vs NDDMA） | 本算子无输入侧广播需求 | N/A |
| 通用规则：UB 切分 / 多核切分 / maxElemNum 公式（针对广播 buffer 分配） | 设计零广播 buffer 物化，不分配广播输出 buffer | N/A |

## 差距清单

按章节顺序列出全部区间的差距（M2：标注区间与章节/段落；M3：依据为 patterns.md 章节或条款，必要处附路由指向的详细范式文档；M7：严重度校准）：

| # | 位置 | 严重度 | 偏离描述（当前设计 vs 范式要求） | 参考资料依据 |
|---|------|--------|----------------------------------|--------------|
| 1 | 区间1 · §3.2 模板划分表（ARA_STRIDED 行）、§3.4 Step 3 判定表优先级 5 | MED | 范式要求 ARA 模式按"UB 能否容纳全部 R×tileA0Len（32B 对齐）"拆分 FullLoad / RowSplit 两个分支（与 AR 侧 FullLoad/ColSplit 对称，设计 AR 侧也确实拆成 AR_FULLLOAD/AR_SPLIT_D 两模板）；当前设计将 ARA 两分支合并为 ARA_STRIDED 单模板 + rChunk 运行时分批，§3.4 Host 判定表中无 ARA 全载/分载判定条件行，分支判定决策未显式留痕（功能上由 rChunk 分批覆盖 RowSplit 语义，但范式分支结构不对称、判定依据不可追溯） | reduction/patterns.md「S2: ARA模式」分支决策树及分支表（FullLoad/RowSplit 两行）；ara-fullload.md / ara-rowsplit.md 两份分支文档并存 |
| 2 | 区间1 · §3.3 `shape[8]`/`strides[8]` 字段与"rank ≥ 5 经 PadDimOne 统一到 8 维口径"（§3.5(5) 同） | MED | 范式规定变换后 ≥5 维的统一处理是"PadDimOne 统一到 **8 维（ARARARAR）或 9 维（ARARARARA）**"：A 结尾序列 pad 到 9 维（5 维 ARARA → 9 维、7 维 ARARARA → 9 维），且 R 开头序列需前置 A[1]（bn_training_reduce 示例：RNC… → ARAR）；当前设计仅声明"统一到 8 维口径"且 `shape[8]`/`strides[8]` 只有 8 槽，无法容纳范式要求的 9 维口径，A 结尾/奇数段交替序列（rank 5/7 的合法 spec 输入）与 R 开头序列的展开口径未定义，实现路径不唯一 | reduction/patterns.md「S3: 多轴归约」→ multi-axis-transform.md「高维 Pattern（≥5 维）的统一处理」（8 或 9 维对照表）与「实际算子示例」（前置 A[1]） |
| 3 | 区间1 · §3.3 `ubFormer` 字段用途列 | LOW | 字段用途写"UB tile 元素数（256B 对齐，fp32=64 元素/fp16=128 元素）"——64/128 实为 256B 对齐的 alignFactor（对齐粒度），非 ubFormer 取值（ubFormer = maxElemNum 向下对齐 256B，典型值远大于 64/128）；措辞易被误读为 ubFormer 恒等于 64/128 元素 | elewise/patterns.md「通用规则」UB 对齐条 + elewise/tiling.md §二（ubFormer = (maxElemNum / alignFactor) × alignFactor） |
| 4 | 区间2 · §3.4 Step 4 ARA_STRIDED（rChunkMax 公式）；§3.10 ARA 行约束列同病 | HIGH | 范式要求 R_max 先按 UB 容量推导、再与 repeatTimes ≤ 255 取 min（两步公式）；§3.3 亦自declare rChunkMax"受 repeat ≤ 255 与 **UB** 双重约束"。但 §3.4 公式仅写 `rChunkMax = min(R, 255)`（只有 repeat 约束），UB 侧求解公式缺失，与 §3.3 声明、§3.10 数值演算（"R'·C 上限约 1.2 万元素量级"）自相矛盾。按现公式 rChunk 可取 255：fp32 最小 tile（C=alignedCols=64）时 Buffer 总和 = 20×255×64 = 326400B ≈ 319KB，超出 248KB UB（含 8KB reserved 后预算 245760B），存在物理超限风险；tileA0Len 三约束（用完整 R）无法替代该约束（R 超限时 factorMax 被 clamp 到 1，[255, 64] tile 仍放不下） | reduction/patterns.md「S2」→ ara-fullload.md §3.1 全载阈值（R_max 先按 UB 推导再 `min(R_max, 255u)`）；tiling-fields.md「Tiling 设计原则」第 4 条（API 参数限制传导，前提为 UB 推导已完成） |
| 5 | 区间2 · §3.4 全局（正交维度评估缺失；波及 §3.4 Step 6） | MED | 范式在分支确定后提供正交维度选择表（Welford / Group Reduce / 二分累加 / With-Index，"根据算子特征和数据规模选择"），要求逐项评估取舍；当前设计仅以 §3.4 Step 6 workspace=0 论证间接否定 Group Reduce，未逐项评估留痕。尤其：全轴归约（spec 允许 axis 覆盖全部轴）时合轴后 A1=1、a0Size=1，AR 按行均分退化为**单核**逐行×列 chunk 两遍扫描，恰命中范式 S5 Group Reduce 适用条件（"R 太大单核处理不完 + A 太小不足以并行"），该场景的多核取舍未评估；大 R 平方和的二分累加精度策略亦未评估 | reduction/patterns.md「正交维度」表、「S5: Group Reduce（R 跨核）」；algorithms.md 算法选择对照表（"分载 + 单核处理不完 R 且 A 小 → Group Reduce"、"Sum 精度敏感 → 二分累加"） |
| 6 | 区间2 · §3.5(2) ArFullLoad、§3.6 API 映射"批量行归约（AR）"行 | MED | 范式明文规定 AR 模式（每行 R 元素连续）"两种模式都使用 **Level 2 Reduce API**（数据连续，无需 Pattern）"，ar-fullload.md §4.1 进一步标注"推荐 Level 2 接口（逐行处理），更简单且**无对齐要求**"；当前设计主选 `ReduceSum<float, Pattern::Reduce::AR>` 批量行归约，为此引入 colsAlign2VL 2VL 行对齐 + 行尾补零复杂度，§3.6 替代方案列仅提"WholeReduceSum（回退，逐行）"，未对标范式 Level 2 处方做选型论证或偏离标注（功能等价、有批量性能动机，但偏离范式明文处方且无留痕） | reduction/patterns.md「S1: AR 模式（最内维归约）」决策树末行（"两种模式都使用 Level 2 Reduce API"）；ar-fullload.md §4.1 核心 API 调用（Level 2 逐行 ReduceSum/ReduceMax + rLength count） |
| 7 | 区间2 · §3.5(2) 与 §3.6 / 区间3 · §3.9、§3.10（AR_FULLLOAD 跨节矛盾） | HIGH | §3.5(2) 的调用 `ReduceSum<float, Pattern::Reduce::AR>(tmpSumLocal, sqLocal, **tmpBuffer**, srcShape={ubFactorN, colsAlign2VL}, ...)` 传入 tmpBuffer；但 §3.6 API 映射的 AR 签名为 `(dst, src, srcShape[], srcInnerPad)`——**无 tmpBuffer 形参**（RA 行则有）；§3.9 Buffer 表与 §3.10 UB 不等式（`(2·es+2·es+4)·U·B + ⌈U/VL⌉×4`）均未为 AR_FULLLOAD 预算 tmpBuf（ARA 分支则完整预算 `max(ComputeReduceBufSize(rChunk×alignedCols), 4096)`）。三处互相矛盾，二者必居其一：若 Pattern AR 需要 tmpBuffer，则 AR_FULLLOAD UB 预算**漏项**（范式要求 tmpBufSize 计入总 UB），存在超限风险；若不需要，则 §3.5(2) 调用写法错误。无论哪种，开发者均无法确定唯一实现路径 | reduction/patterns.md「通用规则」（Buffer 大小分配用 rLengthAlign，指向 tiling-fields.md tmpBufSize 公式）；ar-fullload.md §2.1 Buffer 规划（总 UB = … + tmpBufSize）与 §2.2 ComputeReduceBufSize；对照 ara-fullload.md §2.1/2.2（ARA 侧 tmpBuf 预算的范式样板） |
| 8 | 区间2 · §3.5(3) ArSplitD Pass1、§3.6 API 映射（无对应行）；区间3 · §3.9 AR_SPLIT_D `tmpSumBuf` 行 | MED | 范式对 AR-ColSplit 的 chunk 归约有明确 API 处方（Level 2 `ReduceSum(chunkResultLocal, xLocal, tmpLocal, chunkSize, false)` + GetValue，tmpLocal 计入 Buffer 规划）；当前设计 Pass1 仅写"VF LoadAndCast → Mul（寄存器内）→ chunk 部分和跨 chunk += 合并到行累加器"，**chunk 内一维求和的具体 API 未命名**（寄存器内归约用何 Reg 级/WholeReduceSum/单行 Pattern AR 未定），§3.6 API 映射表无对应条目，§3.9 `tmpSumBuf`"VL×4 量级｜chunk 级寄存器归约回收"描述模糊，实现路径不唯一 | reduction/patterns.md「S1」→ ar-colsplit.md §4.2 核心 API 调用（chunk 归约 Level 2 处方 + tmpLocal）与 §2.1 Buffer 规划（chunkResultBuf/tmpBuf） |
| 9 | 区间2 · §3.5(3) / 区间3 · §3.9 AR_SPLIT_D Buffer 行 | LOW | 范式 ar-colsplit 分载分支的 Buffer 规划为 **Single Buffer 模式**（分 chunk 串行处理：`InitBuffer(inQueueX, 1, chunkCols×4)` 等）；当前设计 inQueueX/outQueueY 均 DB=2 双缓冲，仅在 §3.5(3) 附注"Pass1/Pass2 复用同一 inQueue（DB=2 交错）"，未对标范式 Single Buffer 处方说明偏离理由（属有动机的增强，非错误） | ar-colsplit.md §2.1 Buffer 规划（"Single Buffer 模式（分 chunk 处理）"） |
| 10 | 区间2 · §3.5/§3.6（分母广播各行）/ 区间3 · §3.8 广播说明 | MED | broadcast 范式判定流程规定：DAV_3510 且"UB 内部广播（中间计算结果需要广播）"→ **UB Broadcast 动态接口（rank 1~9）** → dynamic-ub-broadcast.md（无对齐限制、Tiling 内部管理 tmpBuffer）；当前设计整体绕过该处方，以 VF 寄存器广播（`DIST_BRC_B32` 标量广播 / 分母向量常驻寄存器逐行复用）实现零物化，并在 §3.6 替代方案列与 §3.8 说明"动态 UB Broadcast API（需物化，本设计不采用）"。偏离属 RegBase 路线驱动的有意选择且有零物化论证，但 broadcast 范式的判定流程（合轴后维度 → DAV_3510 → UB 内部广播分支）在设计文档中无对标走查痕迹，未论证"为何本算子可不走 dynamic-ub-broadcast 分支"（如 rank/对齐/物化代价对比） | broadcast/patterns.md「场景判定流程」（DAV_3510 → UB 内部广播 → 动态接口 rank 1~9）；dynamic-ub-broadcast.md（API/约束/数据流） |
| 11 | 区间3 · §3.9 MULTI_SEG Buffer 行 | LOW | §3.5(5) 声明段间累加器为"最内 A0 列向量**或标量**"（AR 局部段为每行标量、ARA 局部段为列向量）；§3.9 MULTI_SEG 行仅列"段间 partial 累加器（alignedCols × 4 列向量）｜按最保守分支（ARA 形态）核算"，混合段（ARAR：一段 AR + 一段 ARA）的累加器布局与 UB 核算口径未闭合（列向量口径是否覆盖 AR 段的行标量组未说明） | reduction/patterns.md「S3: 多轴归约」→ multi-axis-transform.md「Kernel 侧执行方式」（每层 R 轴独立 AR/ARA 判定，累加器跨段合并） |

## 算子特有 / spec 强制的偏离（不计入范式差距，按要求注明）

| 偏离项 | 说明 | 依据 |
|---|---|---|
| a. ELEWISE 分区 FP16→FP32 升精度不物化 K 份 FP32 Buffer | spec `numerical_stability.fp16_upcast_to_fp32` 强制 FP16 全链 FP32 中间计算；elewise patterns Step 2 升精度分支针对 Add/Sub 累加链（乘法/除法"暂未覆盖，沿用原 dtype 直算分支"），其"K 份 FP32 中间 Buffer 计入 UB 预算"在 RegBase 路线（寄存器内 Cast、不物化）下不适用。设计 §3.9 已按直算分支口径（bufferNum=4）核算并显式论证 UB 优势 | elewise/patterns.md Step 2 + elewise/tiling.md §六（K 份 Buffer 预算的适用前提）；spec numerical_stability |
| b. AR 归约后标量广播用 DIST_BRC_B32 替代 Adds/Muls | 范式 S1 note 推荐 `Adds/Muls(dst, src, scalar, count)` 一次调用（MemBase UB 层口径，替代 Duplicate+Add/Mul）；设计在 VF 层用广播 load + Div，一次操作完成广播的语义等价，属 RegBase 路线适配 | reduction/patterns.md S1「AR 归约后的标量广播操作」note |
| c. EMPTY 兜底分支（totalNum == 0） | spec `pending_device_probes.empty_tensor` 驱动的保护分支，三份范式均无此分支；设计已声明"不对外承诺语义，上板探测后修订契约" | spec shape_constraints / pending_device_probes |
| d. broadcast 范式输入侧条款 N/A | 本算子无输入侧广播需求（单输入 x，广播对象为计算中间量"分母"），故 broadcast/patterns.md 的输入广播决策链（NLast/dcache/32B → UB BRC vs NDDMA）与通用规则 UB 切分/多核切分公式（针对广播 buffer 分配）不适用 | broadcast/patterns.md「广播方式决策链」「通用规则」适用范围 |

## 审查结论摘要

- 区间 1（§3.1–§3.3）：3 条（#1 MED、#2 MED、#3 LOW）。选型承接与 TilingData 骨架对范式落地良好，差距集中在 ARA 分支粒度与多轴 PadDimOne 口径。
- 区间 2（§3.4–§3.6）：6 条（#4 HIGH、#5 MED、#6 MED、#7 HIGH、#8 MED、#9 LOW）。两条 HIGH 均为 UB 预算/约束推导不完整且跨节自相矛盾（rChunkMax 缺 UB 约束；AR_FULLLOAD tmpBuffer 三处矛盾），另有 AR 归约 API 偏离 Level 2 处方、AR_SPLIT_D chunk 归约 API 空白、内部广播绕过范式处方。
- 区间 3（§3.7–§3.10 + 尾注）：2 条（#10 MED 主述在区间 2、#11 LOW）。§3.7 验证记录诚实标注待验证项（REGISTER_NONE_TILING / GET_TILING_DATA_WITH_STRUCT），§3.10 数值演算与 §3.9 公式内部自洽（已独立复算 AR_FULLLOAD fp32/fp16 各档 U_max），无新增独立差距；区间 3 的问题主要与区间 2 同源（tmpBuf 漏项、rChunkMax 约束缺失在 §3.9/§3.10 的对应表现，已并入 #4/#7）。
- 本清单为 impl-inspect 产出，不做 ✅/❌ 通过判定；修复由主 Agent 重发 `ascendc-ops-designer` 对应场景完成，修复后由 1.3R design-review 做条款级判定。
