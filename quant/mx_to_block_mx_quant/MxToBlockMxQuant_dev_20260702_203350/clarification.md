# 不明确项清单（Clarification）— MxToBlockMxQuant 增量改造

> ⚠️ 本节为 Stage 3（需求澄清）的输入。每项标注维度与问题描述，状态默认"待澄清"。
> 主 SKILL prompt 已对部分项给出倾向性结论，此处仍列出以供 Stage 3 确认。
> ✅ Stage 3 首轮已完成：10 项澄清结论全部落实（7 项用户 AskUserQuestion 确认 + 3 项预设结论）。
> ✅ Stage 3 场景C 迭代已完成：新增 CL-K1/K2/K3 共 3 项 kernel 实现设计点澄清全部落实（K1/K2 用户选 A，K3 用户选 B）。

---

## 已澄清项

### CL-01 ｜ TilingData 扩展方式：追加字段 vs 独立 struct [已澄清]
- **维度**：数据结构 / 兼容性
- **问题**：兜底模板的字段是追加到现有 `MxToBlockMxQuantTilingData`（共享一份 `REGISTER_TILING_DEFAULT`），还是新建独立 struct（如 `MxToBlockMxQuantFallbackTilingData`）？
- **倾向（来自主 SKILL）**：**追加字段**，保持单 `REGISTER_TILING_DEFAULT` 注册，device 侧 `REGISTER_TILING_DEFAULT(MxToBlockMxQuantTilingData)` 不变，kernel 入口 `GET_TILING_DATA_WITH_STRUCT` 不变。
- **影响**：追加方式下 rowMode=0 模板会多读几个未使用字段（无副作用，但 tilingData 体积增大）；独立 struct 方式需要双注册 + kernel 入口按 tilingKey 分支解析，复杂度更高。
- **状态**：已澄清
  **澄清结论（预设 CL-01）**：追加字段到现有 `MxToBlockMxQuantTilingData`，保持单 `REGISTER_TILING_DEFAULT` 注册。device 侧注册不变，kernel 入口 `GET_TILING_DATA_WITH_STRUCT` 不变。rowMode=0 模板会多读几个未使用字段（无副作用）。
  **理由**：技术上唯一合理选择——独立 struct 方式需要双注册 + kernel 入口按 tilingKey 分支解析，复杂度远高于追加方式，且违背"保留原行为完全不变"原则。Stage 2 主 SKILL 已明确倾向，技术事实强一致。

### 项 1 ｜ CL-02 列方向(K)非 512 倍数时兜底模板尾列块处理 [已澄清]
- **维度**：边界情况 / 算法一致性
- **问题**：兜底模板 `colTailLenPerBatch = K % 512`，其处理逻辑是否与原模板 `colTailLen` 完全一致（DataCopyPad 尾列补齐到 32B 对齐）？是否需要兜底 kernel（本次不实现）单独处理尾列块？
- **分析**：本次只做 host tiling，kernel 不实现，故 `colTailLenPerBatch` 字段值需正确计算并下发，但 device 侧消费逻辑留待后续。
- **状态**：已澄清
  **澄清结论（项 1 / CL-02）**：选项 A — `colTailLenPerBatch = K - (CeilDiv(K,512)-1)*512`（与原 `colTailLen` 同构，K%512==0 时为 512）。
  **理由**：与原 rowMode=0 模板的 `colTailLen` 公式保持一致，device 侧消费逻辑可复用 DataCopyPad 尾列补齐到 32B 对齐的模式，语义统一。

### CL-03 ｜ 2D 输入时 batchNum=1 的"不跨 batch"语义 [已澄清]
- **维度**：边界情况 / 退化场景
- **问题**：2D 输入 [M,K] 时 batchNum=1，"不跨 batch"约束是否退化为"整体按 64 切"（即与是否跨 batch 无关）？
- **倾向**：是。2D 时 batchNum=1，`totalBlockNum = 1 × Ceil(M,64) × Ceil(K,512)`，等价于整体按 64×512 切；尾行块 `rowTailLenPerBatch = M % 64`（若 M%64==0 则无尾行块）。
- **状态**：已澄清
  **澄清结论（预设 CL-03）**：2D 输入 [M,K] 时 batchNum=1，退化为整体按 64×512 切：`totalBlockNum = 1 × Ceil(M,64) × Ceil(K,512)`。尾行块 `rowTailLenPerBatch = M % 64`（若 M%64==0 则无尾行块，`rowTailLenPerBatch=64` 表示满块）。不跨 batch 约束在 batchNum=1 时自然满足。
  **理由**：数学等价——batchNum=1 时，"每 batch 独立 Ceil(M,64)" 与"整体 Ceil(M,64)" 结果相同，无需用户决策。

### CL-04 ｜ kernel 兜底入口预留程度 [已澄清]
- **维度**：实现范围 / 回退行为
- **问题**：本次 kernel 入口 rowMode=1 分支预留到什么程度？
  - 选项 A：仅 `if constexpr (rowMode==1) { return; }`（空函数体，最简）
  - 选项 B：加 TODO 注释 + 打印一条提示日志后 return
  - 选项 C：预留函数调用点（如 `ProcessFallback()`）但函数体为空
- **倾向（来自主 SKILL）**：选项 B（tilingKey 路由分支 + 注释 TODO，可加提示日志）。
- **风险**：选项 A/B 下，rowMode=1 二进制运行时**不产出任何输出**（y/scale1/scale2 为未初始化内存），调用方会拿到错误结果——需在文档/日志中明确"兜底模板本阶段为占位，不可用于生产"。
- **状态**：已澄清
  **澄清结论（预设 CL-04）**：采用选项 B——`tilingKey` 路由分支 + 占位 `return` + TODO 注释，可加一条提示日志。即 `if constexpr (rowMode == TPL_ROW_NOT_ALIGNED) { /* TODO: 兜底 kernel 计算，本阶段不实现 */ return; }`。不实现兜底 kernel 计算逻辑。
  **理由**：用户已在主 SKILL prompt 中明确"预留入口不实现"。选项 B 是选项 A（空函数体）与选项 C（预留函数调用点）的平衡：保留路由分支骨架 + 明确的 TODO 标记，便于后续迭代定位。
  **强警示**：rowMode=1 二进制本阶段**不产出任何输出**（y/scale1/scale2 为未初始化内存），**不可用于生产**。需在详细设计文档和 kernel 日志中显式标注。

### 项 2 ｜ CL-06 mode 判定时机与 rowNumPerBatch 语义 [已澄清]
- **维度**：条件分支 / 默认值
- **问题**：mode 判定用 `rowNumPerBatch % 64 == 0`，其中 `rowNumPerBatch` 指**单 batch 的 M**（=x.shape[-2]），而非合并后的 rowNum（=B*M 或 M）。需确认：
  - 3D 输入 [B,M,K]：只要**任意一个 batch 的 M** 不是 64 倍数就走兜底？还是所有 batch 的 M 都不是 64 倍数才走兜底？
  - 实际上 M 在 shape 中是公共维度（所有 batch 共享同一 M），所以 `M % 64` 对所有 batch 一致，判定无歧义。
- **倾向**：`rowNumPerBatch = x.shape[-2]`（即 M），`mode = (M % 64 == 0) ? 0 : 1`。3D/2D 一致。
- **状态**：已澄清
  **澄清结论（项 2 / CL-06）**：选项 A — `rowNumPerBatch = x.shape[-2]`（即单 batch 的 M），`mode = (M % 64 == 0) ? 0 : 1`，3D/2D 一致。
  **理由**：语义清晰，与字段名 -PerBatch 一致；M 在 shape 中是公共维度，所有 batch 的判定结果相同，无歧义。

### 项 3 ｜ CL-07 DoTilingFallback 中 batchNum 的计算来源 [已澄清]
- **维度**：并行策略 / 数据流
- **问题**：当前 `DoTiling` 中 `batchNum = (rank==3) ? x.shape[-3] : 1`。兜底模板同样从 x.shape 取 batchNum。但**当前 CalcAxisSize 把 rowNum 算成了 B*M（合并）**（`tiling_arch35.cpp:250-255`），兜底模板需要的是"单 batch M"而非"B*M"。
- **设计要点**：DoTilingFallback 内应直接从 xShape 取 `M = x.shape[-2]`、`B = (rank==3)?x.shape[-3]:1`，**不使用 CalcAxisSize 合并后的 rowNum**。需在 DoTilingFallback 内独立计算，避免与原 DoTiling 的合并 rowNum 混淆。
- **状态**：已澄清
  **澄清结论（项 3 / CL-07）**：选项 A — DoTilingFallback 内独立从 xShape 取 `M=x.shape[-2]`、`B=(rank==3)?x.shape[-3]:1`，不复用 CalcAxisSize 合并后的 rowNum。
  **理由**：隔离清晰，避免与原 DoTiling 的合并 rowNum 混淆；兜底模板字段语义（PerBatch 后缀）与单 batch 语义一致。

### 项 4 ｜ CL-EXTRA 头核多1块 vs 尾核多1块的分核约定 [已澄清]
- **维度**：并行策略 / 分核约定
- **问题**：DoTilingFallback 一维均匀分核时，余数块（`rem = totalBlockNum % usedCoreNum`）应分配给头核还是尾核？这影响 coreId 到 blockId 的映射公式和 headCoreNum/headCoreBlockNum/tailCoreBlockNum 字段的语义。
- **倾向**：头核多1块（与原 DoTiling/AutoTiling 的"前重后轻"惯例一致）。
- **状态**：已澄清
  **澄清结论（项 4 / CL-EXTRA）**：选项 A — 头核多1块：`headCoreNum=rem` 个核各处理 `base+1` 块，其余尾核处理 `base` 块。
  **blockId 映射**：`coreId < headCoreNum ? coreId*(base+1) : headCoreNum*(base+1)+(coreId-headCoreNum)*base`
  **理由**：与原 DoTiling/AutoTiling 的"前重后轻"惯例一致（负载均衡优化中通常让先完成的核多承担）；device 侧 coreId 从 0 递增，头核多块更符合 cache 预取和流水启动顺序。

### 项 5 ｜ CL-05 CheckShape 中 scale2 校验是否需同步调整 [已澄清]
- **维度**：校验一致性
- **问题**：CheckShape 中 `expectedScale2Dim3 = ((CeilDiv(secondLastDim,32)+1)/2)*2/2`，该公式用 CeilDiv(.,32) 不依赖 64 倍数。本次删除 `-2轴%64==0` 后，scale2 校验公式本身无需改；但需确认**删除 64 约束后，是否会有 secondLastDim 为奇数 32 倍数（如 32, 96）导致 scale2 shape 计算与上层框架预期不一致**。
- **分析**：scale2 的 -3 维 = `CeilDiv(M,32)` 再偶 pad，与 M 是否 64 倍数无关；InferShape 同公式，已自洽。
- **状态**：已澄清
  **澄清结论（项 5 / CL-05）**：选项 A — 不增加额外约束，secondLastDim 仅需 ≥1，scale shape 由 CeilDiv 公式自洽（与 InferShape 同公式）。
  **理由**：InferShape 已用同一公式计算 scale2 shape，CheckShape 与 InferShape 自洽即可；增加额外 32 约束会重新收紧限制，与"解放约束"目标矛盾。

### 项 6 ｜ CL-EXTRA tilingKey 数值规划是否需要单独设计 [已澄清]
- **维度**：数据结构 / TilingKey 规划
- **问题**：本次 mode 通过 `GET_TPL_TILING_KEY(mode)` 计算 tilingKey（mode=0/1）。是否需要对 tilingKey 数值空间做单独规划文档，还是直接复用现有 `GET_TPL_TILING_KEY` 宏的编码规则？
- **倾向**：直接复用现有宏，不做单独规划（mode 仅 0/1，编码空间充足）。
- **状态**：已澄清
  **澄清结论（项 6 / CL-EXTRA）**：选项 A — 直接复用现有 `GET_TPL_TILING_KEY(mode)` 宏，不做单独数值规划。
  **理由**：当前算子已有 `TPL_ROW_ALIGNED`/`TPL_ROW_NOT_ALIGNED` 两个模板常量和 `GET_TPL_TILING_KEY` 宏，tilingKey 由宏内部按 bit 拼接，mode 取值仅 0/1，编码空间充足。

### 项 7 ｜ CL-08 兜底模板 InitBuffer / UB 占用 [已澄清]
- **维度**：资源管理 / 回退行为
- **问题**：本次不实现 kernel，但 DCS 编译期会为 rowMode=1 生成二进制，kernel 类 `Init` 中的 `InitBuffer` 仍会按 SPLIT_M×SPLIT_N 申请 UB。需确认 rowMode=1 二进制编译期不会因 UB 不足而失败。
- **分析**：基本块仍为 64×512，与 rowMode=0 一致，UB 占用相同（详见 `CalcBytesPerBlock`），编译应无问题。
- **状态**：已澄清
  **澄清结论（项 7 / CL-08）**：选项 A — 确认 rowMode=1 基本块 = 64×512，与 rowMode=0 一致，UB 占用相同，编译应无问题（留待 Stage 5 实际编译验证）。
  **理由**：兜底模板基本块尺寸由 `SPLIT_M=64`/`SPLIT_N=512` 常量决定，与 rowMode 无关；InitBuffer 沿用相同尺寸，UB 占用与 rowMode=0 一致。Stage 5 编译会最终验证。

---

## 场景C 新增项（Stage 3 回退：兜底 kernel 实现设计点）— 已全部澄清

> 本节为 rowMode=1 兜底 kernel 实现的 3 个新设计点，编号 CL-K1/K2/K3。
> 前置 10 项澄清结论已落实（host tiling + 入口预留），本次澄清聚焦 device 侧 kernel 计算实现策略。
> ✅ 2026-07-03 场景C 迭代完成：3 项已澄清（K1=A, K2=A, K3=B）。

### CL-K1 ｜ 尾块（curRowNum<64 或 curColNum<512）的 VF 处理策略 [已澄清]
- **维度**：边界情况 / 算法一致性 / 实现风险
- **背景**：原 Compute 假设完整 64×512 块（loopNum=CeilDiv(64,32)=2，loopNumBlock=32，每 32 行组做 ReduceMax，列方向按 vfLen32=256 处理 512 列）。兜底模板会出现：
  - 尾行块（如 M=100 → 最后行块 curRowNum=36）：ReduceMax 循环次数和列方向 LoadAlign 次数都依赖行数
  - 尾列块（如 K=700 → 尾列块 curColNum=188）：列方向 FP4 unpack + Mul 次数依赖列数
- **问题**：尾块的 VF 计算如何处理？
  - **选项 A（推荐）**：CopyIn 时 pad 到完整 64×512——mxscale 用 0 pad（确保 ReduceMax 不受影响，因为 0 是 E8M0 最小指数），x 用 0 pad；Compute 完全复用原 64×512 逻辑；CopyOut 只搬有效 curRowNum×curColNum 行列。
  - **选项 B**：Compute 用部分 mask 只处理有效行/列——loopNum=CeilDiv(curRowNum,32) 且尾组部分行 mask，列方向按 curColNum 截断 mask。
- **倾向**：选项 A。理由：原 VF 代码高度优化固定尺寸（vfLen32=256、loopNumBlock=32 等硬编码），mask 改造风险高、工作量大、易引入精度问题；pad 0 在数学上安全（mxscale=0 → 2^-127，ReduceMax 必然忽略；x=0 → 量化结果 0，不影响 max）。
- **影响**：选项 A 下 Compute 零改造，但 CopyIn 需正确计算 pad 量、CopyOut 需精确截断有效区域；选项 B 下 Compute 需重写为参数化版本，工作量和风险都显著增加。
- **状态**：已澄清
  **澄清结论（CL-K1，用户选 A）**：尾块 CopyIn pad 到完整 64×512——mxscale 用 0 pad（E8M0 最小指数，ReduceMax 必然忽略），x 用 0 pad（量化结果为 0，不影响 max）；**Compute 完全复用原 64×512 固定尺寸逻辑（零改造）**；CopyOut 只搬有效 `curRowNum × curColNum` 行列（按行列有效长度截断 DataCopyPad 的行/列 count）。
  **理由**：原 VF 代码高度优化固定尺寸（vfLen32=256、loopNumBlock=32 等硬编码），mask 参数化改造风险高、易引入精度问题；pad 0 在数学上严格安全。Compute 零改造最大化复用已验证逻辑，把所有边界处理收敛到 CopyIn（pad 量计算）+ CopyOut（有效区域截断）两个明确边界点，便于单测和回归。

### CL-K2 ｜ scale2 交织输出在兜底模板的偏移公式与本轮实现范围 [已澄清]
- **维度**：数据布局 / 实现范围
- **背景**：scale2 输出 shape 为 [..., CeilDiv(M,32)/2 偶pad, K, 2]，每 32 行产生一组 scale2，且"每两行交织"（原 CopyOut 用 `DataCopyPad<uint8_t, PaddingMode::Compact>` + DIGIT_TWO 行）。原模板偏移公式：
  - `scale2GmOffset_ = coreRowIdx_*rowNormalBlockNum_*2*colNum_ + coreColIdx_*colNormalBlockNum_*2*512`
  - CopyOut `scale2Offset = rowLoopIdx*2*colNum_ + colLoopIdx*2*16*32`
- **问题**：兜底模板基于 blockId 线性遍历（batch→rowBlock→colBlock），scale2 偏移需重新推导；且本次是否必须实现 scale2 交织输出？
  - **选项 A**：本次 kernel 实现全部 5 个 tensor（x/mxscale/y/scale1/scale2）的 CopyIn/Compute/CopyOut，scale2 交织偏移按 (batch, rowBlock, colBlock) 严格对照原公式推导：`scale2Offset = batchIdx * (CeilDiv(M,32)/2偶pad) * K * 2 + rowBlock * (64/32=2组) * K * 2 + colBlock * 2(交织行) * 512`，需 s4 编码时严格对照原 rowMode=0 公式验证。
  - **选项 B**：本次 kernel 先实现 x/mxscale/y/scale1 四个 tensor 的完整流水，scale2 输出暂留 TODO（占位不写出），后续单独实现交织逻辑。
- **倾向**：取决于用户对"本轮交付完整性"的要求。选项 A 交付完整但需额外推导和验证交织偏移；选项 B 降低本轮复杂度但 scale2 输出缺失（调用方拿到错误 scale2）。
- **影响**：选项 A 下 s4 编码需精确推导 scale2 一维偏移公式并对照原二维公式做单测验证；选项 B 下需在文档中显式标注"scale2 暂未实现"，且 rowMode=1 仍不可用于生产（scale2 缺失）。
- **状态**：已澄清
  **澄清结论（CL-K2，用户选 A）**：本次 kernel 实现**全部 5 个 tensor（x/mxscale/y/scale1/scale2）完整流水**，scale2 交织偏移按 (batch, rowBlock, colBlock) 严格对照原公式推导。s4 编码阶段需精确推导 scale2 一维偏移公式，并对照原 rowMode=0 的 `scale2GmOffset_`（行方向核心索引）和 CopyOut `scale2Offset`（行循环×2×colNum + 列循环×2×16×32）二维公式做单测验证。
  **理由**：交付完整，rowMode=1 可用于生产（无缺失 tensor）。s4 需精确推导 scale2 一维偏移公式并对照原二维公式验证；推导工作量集中在 GetGmParams（基础偏移）+ CopyOut（块内偏移）两处，可控。选择 A 后 rowMode=1 从"占位 return"升级为"完整可用 kernel"。

### CL-K3 ｜ kernel 实现位置：扩展现有 class vs 独立兜底 class [已澄清]
- **维度**：代码结构 / 复用策略
- **背景**：现有 `MxToBlockMxQuant<T,U,rowMode>` class 的 Process/CopyIn/CopyOut 是为 rowMode=0 二维切分（coreRowIdx/coreColIdx）写的；GetGmParams 用 `coreColIdx_ = coreIdx_ % colTileNum_; coreRowIdx_ = coreIdx_ / colTileNum_` 推导。兜底需要基于 blockId 线性遍历（batch→rowBlock→colBlock）的 Process/CopyIn/CopyOut 和不同的 GetGmParams。
- **问题**：兜底 kernel 逻辑放在哪里？
  - **选项 A（推荐）**：扩展现有 class——用 `if constexpr(rowMode==TPL_ROW_NOT_ALIGNED)` 在 Process/GetGmParams/CopyIn/CopyOut 内走兜底分支，Compute 共享（若 CL-K1 选 pad 策略则 Compute 完全复用）。
  - **选项 B**：新建独立兜底 class（如 `MxToBlockMxQuantFallback<T,U>`），kernel 入口按 rowMode 实例化不同 class。
- **倾向**：选项 A。理由：rowMode 已是模板参数，buffer 定义（inQueueX_/inQueueMxScale_/outQueueY_/outQueueScale1_/outQueueScale2_ + scaleTmpBuffer_/tmpBuffer_/scale2InterleaveBuffer_）和 InitBuffer 尺寸完全可复用（CL-08 已确认基本块=64×512 一致）；若 CL-K1 选 pad 策略，Compute 函数可完全共享零改造。选项 B 隔离彻底但 buffer 定义重复、Init 函数重复。
- **影响**：选项 A 下 class 内多一组 `if constexpr` 分支，可读性略降但复用最大化；选项 B 下代码隔离清晰但重复代码多，且 kernel 入口需按 rowMode 选择实例化哪个 class。
- **状态**：已澄清
  **澄清结论（CL-K3，用户选 B）**：**新建独立兜底 class `MxToBlockMxQuantFallback<T,U>`**，kernel 入口按 rowMode 实例化不同 class（rowMode=0 → 原 `MxToBlockMxQuant`，rowMode=1 → `MxToBlockMxQuantFallback`）。buffer 定义和 Init 独立于原 class（尺寸相同，因 CL-08 确认基本块=64×512 一致）；**Compute 的 VF 逻辑从原 class 复制复用**（因 CL-K1=pad 策略，Compute 按 64×512 不变，可直接复制原 Compute 函数体）。
  **理由**：用户明确选择 B。隔离彻底，避免原 class 内 `if constexpr` 分支膨胀影响可读性；新 class 独立维护 GetGmParams（blockId→batch/rowBlock/colBlock 线性映射）、Process/CopyIn（pad 到 64×512）/CopyOut（截断有效区域），与原 rowMode=0 二维切分逻辑完全解耦。buffer/Init 虽定义重复但尺寸一致（CL-08），无额外 UB 风险。

---

## 已明确项（无需澄清，记录备查）

- **MAX_OFFSET 表**：由 (srcType, dstType) 编译期决定，与 rowMode 无关。
- **scale2 交织**：device 侧处理，host 不关心。
- **硬件参数获取**：已用 `PlatformAscendC` 动态获取，无硬编码。
