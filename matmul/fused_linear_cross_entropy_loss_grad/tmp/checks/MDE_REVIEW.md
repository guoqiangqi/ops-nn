# MDE_REVIEW — 03-implementation.md 分段范式审查（impl-inspect）

- 被审文件: `operators/fused_linear_cross_entropy_loss_grad/.spec-to-design/sections/03-implementation.md`（§3.1–§3.10，共 316 行）
- 标尺 1（Contraction）: `.opencode/skills/ascendc-tiling-design/references/matmul/patterns.md`
- 标尺 2（Broadcast）: `.opencode/skills/ascendc-tiling-design/references/broadcast/patterns.md`
- 审查日期: 2026-11-20

## 审查者自述

- 我得到的提示词: scene: impl-inspect —— 审查 03-implementation.md，内部按自然章节切为 3 个互不重叠区间、逐区间串行深审，找出偏离 pattern 的结构性差距，合并输出单份差距清单；参考资料为命中的两个 paradigm（matmul/patterns.md 与 broadcast/patterns.md，均需对照）；目标平台 A5（Ascend 950PR/950DT，DAV_3510），最终路线为标准 AscendC::Matmul（KFC）+ MemBase 兼容 Vector API，matmul/patterns.md 的 Blaze 平台路由在本环境实测不可达、属已知背景、不作为差距判据；本算子 category=FusedComposite（Contraction+Broadcast 双基础范式），ScatterUpdate/MaskPredicate 无专属 paradigm 走通用方法论；输出本文件与日志摘要。
- 我的任务: 以两份 patterns.md 为唯一标尺，条款级审查 03-implementation.md 是否落地范式强制项，产出合并差距清单；只评审、不改被审文件；不给整体 ✅/❌ 判定（M4，判定归 1.3R design-review）。
- 我打算怎么做: 先通读两份 patterns.md 与被审文件全文 → 按 M6 强制穷举，先枚举两份 patterns.md 的全部强制项/条款并逐项打勾/记差距 → 按 M1 将全文切为 3 个互不重叠区间 → 逐区间串行深审（M2：每条差距标注区间/章节/段落；M3：每条差距给出 patterns.md 章节/条款依据）→ 合并为单份差距清单并按 M7 校准严重度。UB 预算、需求承接、spec 一致性等属 1.3R design-review 条款，非本场景标尺，本报告不判定（仅在区间记录中留事实备注）。
- 阅读清单: ① matmul/patterns.md 全文（平台路由表 / A2/A3 路径 / A5 路径）；② broadcast/patterns.md 全文（合轴 DimensionCollapse / 场景判定流程 / 需要广播的输入的广播方式决策链（DAV_3510）/ 通用规则（UB 切分·多核切分·对齐·NDDMA>5 轴）/ 跨场景参考）；③ 佐证性上下文（非差距标尺，仅用于核对设计 §3.7 机制描述准确性）：broadcast/dynamic-ub-broadcast.md、broadcast/nddma-broadcast.md；④ 被审文件 03-implementation.md 全文。
- 区间划分: 区间1 = §3.1 技术路径决策 ~ §3.3 TilingData 结构体（L1–111）/ 区间2 = §3.4 Host 侧 Tiling 方案 ~ §3.6 API 映射（L113–225）/ 区间3 = §3.7 API 验证记录 ~ §3.10 UB 容量验证（L227–316）。三区间以自然章节为界，互不重叠，合并覆盖全文。

## patterns.md 强制项枚举与逐项核对（M6，先枚举后核对）

### 标尺 1：matmul/patterns.md（Contraction）

| 项 | patterns.md 位置 | 条款摘要 | 核对结果 |
|---|---|---|---|
| MM-1 | 「平台路由」表 | 按目标平台（NpuArch）路由开发路径 | 平台判定已落地（§3.1：DAV_3510、`__NPU_ARCH__=3510`）；路径选择偏离 Blaze → 豁免记录 N-1 |
| MM-2 | 「A5 路径（DAV_3510）」 | A5 统一采用 Blaze/tensor_api，**不使用** `MatmulImpl`/`MatmulApiTiling`；`ascendc-api-matmul-tiling.md`/`gmm-tiling` 为禁止路径 | 设计采用标准 `AscendC::Matmul`（KFC）+ `MatmulApiTiling`，形式落入禁止路径 → 豁免记录 N-1 |
| MM-3 | 文首说明 | 确定平台与路径后进入对应文档继续设计 | Blaze 对应文档（tiling-selection 合同）不可达；设计以 DESIGN_PREP 证据链 + POC 门（P-1/P-2/P-3）+ 后备路线 B 替代 → 并入 N-1 |
| MM-4 | 「A2/A3 路径（DAV_2201）」 | GroupedMatmul→gmm-tiling 等 | N/A（非 DAV_2201 平台、非 GroupedMatmul 形态） |
| MM-5 | 全文 | 文档结构类强制项（MANDATORY/Write 子节/代码块语言 tag/Pre-flight Checklist/验证自测步骤/逐步 trace） | 该 patterns.md 为纯路由文档，**无任何**此类条款 → C-1/C-2/C-3/C-5/C-6/C-7 在此标尺下无对应项 |

### 标尺 2：broadcast/patterns.md（Broadcast）

| 项 | patterns.md 位置 | 条款摘要 | 核对结果 |
|---|---|---|---|
| BC-1 | 文首 | 不明确 DAV_* 时先经 npu-arch 确认 SoC→DAV_* | ✓ 已落地（§3.1：DAV_3510 / `Ascend950PR_958b` 实测 / 构建短名 ascend950，承接 DESIGN_PREP §1.1） |
| BC-2 | 「合轴（DimensionCollapse）」 | 合轴是**所有 Broadcast 分支的公共前置步骤**：① 补维 ② 标记广播轴 flag ③ 合并相邻同 flag 轴 ④ 从右到左计算 stride、广播轴（dim=1 而输出 dim>1）stride 置 0 | ✗ 缺失 → 差距 #1（HIGH） |
| BC-3 | 「场景判定流程」Step 0/Step 1 | 合轴后判定分支（1 维→OneDim；>1 维→按 arch 选广播方式）；DAV_3510 须判定**广播发生阶段**（GM→UB 搬入阶段→决策链；UB 内部广播→动态 UB Broadcast rank 1~9） | ✗ 未执行 → 差距 #3（HIGH） |
| BC-4 | 「需要广播的输入的广播方式决策链（DAV_3510）」 | 4 级优先级路由：用户强制→NLast+尾轴≥dcache/2→UB BRC；INT8/FP16/BF16+尾轴 32B 对齐→UB BRC；其他→NDDMA | ✗ 未应用、无路由结论留痕 → 差距 #4（MED） |
| BC-5 | 「通用规则-UB 切分」 | ubSplitAxis/maxElemNum 切分算法（含 bufferNum/maxDtypeBits 公式） | 悬置：属"Broadcast 分支"的物化 tiling 算法，适用性随差距 #3 的判定结论裁定；本算子 Vector 段已有自洽 tile/尾块/多核方案（§3.4 步骤 6/7），功能面覆盖同一关切，不单列差距、不静默省略 |
| BC-6 | 「通用规则-多核切分」 | fusedProduct/blockFormer/blockNum/blockTail + 核利用率不足时循环缩小 maxElemNum | 同 BC-5，悬置（视 #3 裁定） |
| BC-7 | 「通用规则-对齐」 | OneDim: 128B (CACHE_LINE) / 多维: 256B (REPEAT) 对齐分级，适用于所有 Broadcast 分支 | ✗ 未对照（设计仅以 32B 硬对齐为唯一准则）→ 差距 #2（LOW） |
| BC-8 | 「通用规则-NDDMA 超过 5 轴时的处理（DAV_3510）」 | ≤5 轴 WithoutLoop / >5 轴 WithLoop | N/A（本算子广播相关 shape ≤2D；§3.7 "最大 5 维"描述与 nddma-broadcast.md 核对一致 ✓） |

### C-1~C-7 范式无关核对框架映射（条款均以两份 patterns.md 实际条款为准）

| 类别 | 两份标尺下的条款情况 |
|---|---|
| C-1 前置门禁 | 两份 patterns.md 均无 Pre-flight/Prerequisites 条款 → 无差距 |
| C-2 子节完整性 | 两份 patterns.md 均为路由/方法论文档，未规定 03-implementation.md 的强制子节结构 → 无结构性子节差距（方法论条款落地情况见上表 BC-2~BC-8） |
| C-3 代码块 tag | 两份 patterns.md 均无代码块语言 tag 规则 → 无差距 |
| C-4 推导段 | 合轴（BC-2）、场景判定流程（BC-3）为范式强制推导段 → 差距 #1、#3 |
| C-5 强制表格 | 两份 patterns.md 均无强制表 → 无差距 |
| C-6 验证步骤 | 两份 patterns.md 均无规定验证/自测步骤（被审文件 §3.7 的待验证纪律源自 DESIGN_PREP，非 patterns 条款）→ 无差距 |
| C-7 trace 深度 | 两份 patterns.md 均无逐步 trace 要求 → 无差距 |

## 逐区间深审记录（串行）

### 区间 1：§3.1 ~ §3.3（L1–111）

- §3.1 平台判定落地（DAV_3510），满足 BC-1；对 matmul 路由表偏离已由设计显式留痕（§3.1「与 paradigm 路由表的关系说明」，含 Blaze 不可达证据链 A-3/A-4/A-5、POC 门、后备路线 B）→ 豁免记录 N-1，不计差距。
- §3.2 声明「`broadcast: none`（输入间无 shape 对齐广播……算子内部的列方向扩展为 formula 内部行为）」：该声明本身承认存在算子内部广播语义（列方向扩展），但全文未按 BC-2 执行合轴公共前置推导 → 差距 #1 的起点与主要定性证据。
- §3.2 模板划分/TilingKey、§3.3 TilingData 结构体：两份 patterns.md 均无对应条款（MM-5），不判。§3.3 `vecVTile` 注释「8/16 对齐保证 UB 行 32B 对齐」为差距 #2 证据之一（32B 唯一准则、未对照 BC-7 的 128B/256B 分级）。

### 区间 2：§3.4 ~ §3.6（L113–225）

- §3.4 步骤 6：`cb` 仅按 32B 对齐推导（「保证 FP32 行 8 元素/FP16 行 16 元素的 32B 对齐」），未引用/对照 BC-7 对齐分级 → 差距 #2 主决策点。§3.4 步骤 7 多核任务映射为自洽连续分块方案，与 BC-6（物化分支算法）关系视差距 #3 判定结论裁定，不单列（见枚举表 BC-6 行）。
- §3.5 步骤 3/4：行广播乘/减的实现（「标量变体向量算子或 stride-0 广播形态」，二者以"或"并列、状态"待验证"）——`stride-0` 即合轴规则 ④ 的产物（广播轴 stride 置 0），但无任何合轴/flag/stride 推导来源；广播发生阶段（GM→UB vs UB 内部）未判定，候选机制横跨两阶段 → 差距 #1（延及证据）与 #3（主证据）。
- §3.5 步骤 5 one-hot 行散射减：属 ScatterUpdate/MaskPredicate，按任务背景无专属 paradigm、走通用方法论；设计已留结构性例外论证（api-scalar-access #16「无向量化路径」+ 频率判据），不计范式差距。
- §3.6「行广播乘/减」行：基线=标量变体（依据为 api-scalar-access 频率白名单，属 API 最佳实践判据而非范式路由），替代方案列「动态 UB Broadcast（待验证，优化）/ NDDMA stride=0 搬入广播（待验证，优化）/ RegBase DIST_BRC（迭代优化）」无 BC-4 决策链路由结论 → 差距 #3（延及证据）、#4（主证据）。
- §3.6 其余行（DataCopy/DataCopyPad、CrossCore、GET_TILING_DATA 等）：属 API 最佳实践范围，两份 patterns.md 无条款（MM-5），不判。

### 区间 3：§3.7 ~ §3.10（L227–316）

- §3.7「动态 UB Broadcast/GetBroadcastTilingInfo」「NDDMA MultiCopyParams/DataCopy<T,5,config>」两条目：机制能力描述与叶子文档核对一致（rank 1~9 无对齐限制 ✓；GM→UB 专用、最大 5 维 ✓），验证状态如实标「待验证」✓；但 GM→UB 阶段机制（NDDMA）与 UB 内部机制（UB Broadcast）并列悬置为「优化候选」，无 BC-3 阶段判定、无 BC-4 路由结论 → 差距 #3/#4 延及证据。
- §3.8 数据流设计：两份 patterns.md 无对应条款，不判；broadcast 相关数据流（softmax 直读、U 单一物化两用）无范式冲突。
- §3.9 内存管理：「cb 的 8/16 整数倍约束即由 UB 侧行 32B 对齐推导」为差距 #2 主推导表述；double buffer 有论证（范式无条款，仅记录）。
- §3.10 UB 容量验证：UB 预算核算属 1.3R design-review 条款（C4），非本场景标尺；事实备注：显式预算表存在且给出 ≤ 校验，本报告不判定。

## 差距清单（三区间合并，按章节顺序）

| # | 位置（区间/章节） | 偏离描述 | 严重度 | 参考资料依据 |
|---|---|---|---|---|
| 1 | §3.2「broadcast: none/列方向扩展为 formula 内部行为」；延及 §3.5 步骤 4、§3.6「行广播乘/减」（区间 1→2） | **合轴（DimensionCollapse）公共前置推导缺失**：设计对公式内两处广播对（`P[BT,V]×grad[BT,1]`、`(1−maskBit)[BT,1]×onehot` 项）未执行范式规定的合轴推导（补维→广播轴 flag 标记→合并相邻同 flag 轴→从右到左计算 stride、广播轴 stride 置 0）。设计直接使用合轴产物「stride-0 广播形态」（§3.5(4)/§3.6）但无推导来源；「列方向扩展为 formula 内部行为」的定性声明不能替代推导留痕——该声明本身即承认算子内部存在广播语义，且 Broadcast 已被上游判定为命中范式（FusedComposite 双基础范式）。 | HIGH | broadcast/patterns.md「合轴（DimensionCollapse）」：「合轴是所有 Broadcast 分支的公共前置步骤」+ 规则 1–4 |
| 2 | §3.4 步骤 6（cb 32B 对齐推导）；延及 §3.3 `vecVTile` 注释、§3.9 对齐推导（区间 1→3） | **Broadcast 分支对齐分级未对照**：范式规定 OneDim 128B (CACHE_LINE) / 多维 256B (REPEAT) 对齐分级且「适用于所有 Broadcast 分支」；设计 Vector tile 仅以 UB 32B 硬对齐为唯一准则（cb 8/16 元素推导）。默认形态（cb=512、FP32 行 2048B）满足 256B；自适应缩小与尾块行（V<512 时 `alignUp(min(V,512),16)`）可能低于 256B REPEAT 对齐，未按范式分级论证取舍。 | LOW | broadcast/patterns.md「通用规则-对齐」 |
| 3 | §3.5 步骤 3/4（行广播实现「标量变体或 stride-0」）；延及 §3.6「行广播乘/减」、§3.7 Broadcast/NDDMA 条目（区间 2→3） | **场景判定流程未执行**：范式 Step 1 要求判定广播分支（合轴后维数：OneDim/多维）与 DAV_3510 上广播发生阶段（GM→UB 搬入阶段→决策链；UB 内部广播→动态 UB Broadcast）。设计的候选机制横跨两个阶段（NDDMA=GM→UB、UB Broadcast=UB 内部、标量变体=无数据广播），未做阶段判定与分支结论留痕，机制集合以「待验证/优化候选」形态悬置，无范式判定结论。 | HIGH | broadcast/patterns.md「场景判定流程」Step 0/Step 1（含「DAV_3510 → 广播发生在哪个阶段？」判定） |
| 4 | §3.6「行广播乘/减」替代方案列；延及 §3.7 Broadcast/NDDMA 条目（区间 2→3） | **DAV_3510 广播方式决策链未应用**：范式对「需要广播的输入」给出 4 级优先级路由（NLast+尾轴≥dcache/2→UB BRC；INT8/FP16/BF16+尾轴 32B 对齐→UB BRC；其他→NDDMA）。设计以标量变体为基线（依据为 api-scalar-access 频率白名单，属 API 最佳实践判据而非范式路由），UB BRC/NDDMA 仅标「待验证，优化」，未按决策链给出路由结论。本算子行广播（尾轴即广播轴→非 NLast；系数 FP32）若判定需数据广播，按链默认应路由 NDDMA——该路由结论或其 N/A 理由均未留痕。基线机制自洽且实现路径可确定（标量变体），故归 MED 而非 HIGH。 | MED | broadcast/patterns.md「需要广播的输入的广播方式决策链（DAV_3510）」优先级表 |

## 已豁免偏离记录（不计入差距清单，供 1.3R design-review 复核）

| # | 位置 | 偏离内容 | 豁免理由 |
|---|---|---|---|
| N-1 | §3.1（技术路径决策、「与 paradigm 路由表的关系说明」） | matmul/patterns.md「平台路由」表与「A5 路径（DAV_3510）」条款规定 DAV_3510 统一走 Blaze/tensor_api（正确路径），且明令不使用 `MatmulImpl`/`MatmulApiTiling`、禁止 `ascendc-api-matmul-tiling` 路径；设计采用路线 C（标准 `AscendC::Matmul` KFC + `MatmulApiTiling`），形式上落入该范式「禁止路径」。 | 按任务背景豁免：Blaze 平台路由在本环境实测不可达（容器 CANN 9.0.1 全树无 Blaze/tensor_api 源、ops-nn-a5 构建体系零引用、Blaze 合同要求 `<project-root>/ops-tensor/` 源码根不存在），DESIGN_PREP 已按证据认识论否决；设计已在 §3.1 显式留痕否决依据（证据链 A-3/A-4/A-5、POC 门 P-1/P-2/P-3、后备路线 B 直调 MMAD），偏离留痕方式符合规范。建议 1.3R design-review 对该豁免与路线 C 的最终路由做条款级裁定。 |

## 审查结论说明（非判定，M4）

- 本清单仅记录偏离范式的结构性差距，不给通过/失败判定；判定归 1.3R design-review。
- 差距 #1/#3 为 Broadcast 范式判定推导层缺失（同一推导链的两步，按 M6 不归并），修复为设计文档级补推导留痕（合轴表 + 阶段/分支判定结论），不必然改变现有实现选型；差距 #4 为决策链路由结论补留痕项（MED），差距 #2 为对齐分级对照补留痕项（LOW）。
- Contraction 标尺（matmul/patterns.md）为纯路由文档，无文档结构与方法论条款，除豁免记录 N-1 外无其他可核项。
