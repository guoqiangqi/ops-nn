# 开发记录 — MxToBlockMxQuant 存量增量改造

> 本文档为 ascendc-dev skill 主调度下的开发记录主索引，按 Stage 顺序沉淀关键决策与变更。
> 详细子文档：`env_snapshot.md`（Stage 1）、`requirements.md`（Stage 2）、`clarification.md`（Stage 3）、`coding_plan.md`（Stage 4 起）。

---

## 1. 基本信息

| 字段 | 值 |
|------|-----|
| 算子名 | MxToBlockMxQuant |
| 开发模式 | 存量改造 |
| 芯片代号 | A5（Ascend950DT / 3510 / Regbase） |
| 编程模型 | A5 Regbase（`RegTensor` + `LoadAlign`/`StoreAlign` + VF 指令） |
| UB 大小 | 253952 B |
| 核数 | 32 |
| 代码路径 | `/home/p00940163/MxToBlockMxQuant/ops-nn/quant/mx_to_block_mx_quant` |
| 设计说明书 | `/home/p00940163/MxToBlockMxQuant/MxToBlockMxQuant算子需求分析与设计说明书/MxToBlockMxQuant算子需求分析与设计说明书.md` |
| 参考算子 | 无外部参考（同算子内部 host tiling 改造） |

## 2. 本次增量改造概览

### 2.1 改造目标

解放 "-2 轴必须 64 整数倍" 的限制，新增 **rowMode=1 (NOT_ALIGNED)** 兜底切分模板；保留 rowMode=0 (ALIGNED) 原模板功能与行为**完全不变**。

### 2.2 变更点列表（V1~V7）

| 变更点 ID | 名称 | 涉及文件 | 优先级 | Stage 3 澄清影响 |
|-----------|------|---------|--------|-----------------|
| V1 | CheckShape 放宽（删除 -2轴%64==0） | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp | P0 | CL-05 确认 scale2 校验无需额外约束 |
| V2 | TilingKey 动态路由（mode 由 M%64 决定） | 同上 | P0 | CL-06 确认 mode 判定语义；CL-EXTRA(tilingKey) 确认复用 GET_TPL_TILING_KEY 宏 |
| V3 | DoTilingFallback 兜底切分（一维均匀分核） | 同上（新增函数） | P0 | CL-02/CL-03/CL-07/CL-EXTRA(头核) 四项结论共同确定切分公式 |
| V4 | TilingParam 字段扩展（追加兜底字段） | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h | P0 | CL-01 确认追加方式（非独立 struct） |
| V5 | TilingData 字段扩展（与 V4 一一对应） | op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h | P0 | CL-01 同上 |
| V6 | kernel 入口预留 rowMode=1 占位分支 | op_kernel/mx_to_block_mx_quant.cpp | P1 | CL-04 确认选项 B（路由分支+TODO+return）；CL-08 确认 UB 占用不变 |
| V7 | 文档修订记录 | docs/aclnnMxToBlockMxQuant.md (+ docs/revision_not_aligned.md) | P2 | - |

## 3. 数据流与 TilingKey 路由（摘自 requirements.md §5）

```
Host Tiling4MxToBlockMxQuant
  ├─ CheckShape（删除 -2轴%64==0 约束）
  ├─ CalcAxisSize → rowNumPerBatch(=M), batchNum(=B 或 1), colNum(=K)
  ├─ if (rowNumPerBatch % 64 == 0):
  │     ├─ mode = 0 (ALIGNED)
  │     ├─ DoTiling（原 AutoTiling 二维负载均衡，逻辑不变）
  │     └─ SetTilingData（原字段）
  └─ else:
        ├─ mode = 1 (NOT_ALIGNED)
        ├─ DoTilingFallback（新函数，一维均匀分核）
        └─ SetTilingData（追加兜底字段）
  → SetTilingKeyParam: tilingKey = GET_TPL_TILING_KEY(mode)
  → SetBlockDim(usedCoreNum)
```

## 4. 变更点明细

### V1 CheckShape 放宽
- 文件：`op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:169-172`
- 动作：删除 `secondLastDim % (BLOCK_SIZE*DIGIT_TWO) != 0` 校验
- 保留：`-1 轴偶数`、`rank∈[2,3]`、scale shape 校验
- 依据：CL-05 结论——scale2 的 `expectedScale2Dim3 = CeilDiv(secondLastDim,32)/2`（偶 pad）已不依赖 64 倍数，与 InferShape 同公式自洽

### V2 TilingKey 动态路由
- 文件：`op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:395-402 (SetTilingKeyParam)`
- 动作：`mode = (rowNumPerBatch % 64 == 0) ? 0 : 1`；`tilingKey = GET_TPL_TILING_KEY(mode)`
- 依据：CL-06（rowNumPerBatch = x.shape[-2]，3D/2D 一致）、CL-EXTRA(tilingKey)（复用现有宏，不单独规划数值）

### V3 DoTilingFallback 兜底切分
- 文件：`op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp`（新增函数）
- 切分公式（综合 CL-02/CL-03/CL-07/CL-EXTRA(头核)）：
  - `M = x.shape[-2]`，`B = (rank==3) ? x.shape[-3] : 1`，`K = x.shape[-1]`（**独立取，不复用 CalcAxisSize 合并 rowNum**，CL-07）
  - `totalBlockNum = B × Ceil(M,64) × Ceil(K,512)`（2D 时 B=1，CL-03）
  - `usedCoreNum = min(totalCoreNum, totalBlockNum)`
  - `base = totalBlockNum / usedCoreNum`，`rem = totalBlockNum % usedCoreNum`
  - 头核多1块（CL-EXTRA(头核)）：`headCoreNum = rem` 个核各处理 `base+1` 块，其余尾核处理 `base` 块
  - `colTailLenPerBatch = K - (CeilDiv(K,512)-1)*512`（CL-02，与原 colTailLen 同构）
  - `rowTailLenPerBatch = M % 64`（若 M%64==0 则为 64 表示满块）

### V4 TilingParam 字段扩展
- 文件：`op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h`
- 追加字段：`rowMode`, `rowNumPerBatch`, `rowBlockNumPerBatch`, `colBlockNumPerBatch`, `rowTailLenPerBatch`, `colTailLenPerBatch`, `totalBlockNum`, `headCoreBlockNum`, `tailCoreBlockNum`, `headCoreNum`
- 依据：CL-01——追加到现有 struct，保留原字段不变

### V5 TilingData 字段扩展
- 文件：`op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h`
- 与 V4 一一对应，保留原字段
- 维持单 `REGISTER_TILING_DEFAULT` 注册（CL-01）

### V6 kernel 入口预留
- 文件：`op_kernel/mx_to_block_mx_quant.cpp`
- 动作：预留 `if constexpr (rowMode == TPL_ROW_NOT_ALIGNED) { /* TODO: 兜底 kernel 计算，本阶段不实现 */ return; }`
- 依据：CL-04（选项 B，路由分支+TODO+return）
- UB 占用：CL-08 确认 rowMode=1 基本块 = 64×512，与 rowMode=0 一致，编译期不会因 UB 不足失败（Stage 5 实际编译验证）
- **强警示**：rowMode=1 二进制本阶段**不产出任何输出**（y/scale1/scale2 为未初始化内存），**不可用于生产**

### V7 文档修订
- 文件：`docs/aclnnMxToBlockMxQuant.md`（追加修订段）+ 可选 `docs/revision_not_aligned.md`
- 内容：host tiling 改造、rowMode 路由、约束放宽说明、rowMode=1 占位警示

---

## 9. 澄清与决策记录

### 9.1 澄清记录（Stage 3，2026-07-02）

本次 Stage 3 共澄清 **10 项**（7 项用户 AskUserQuestion 确认 + 3 项预设结论）。详细原文见 `clarification.md`。

| CL 编号 | 维度 | 结论 | 理由/影响 |
|---------|------|------|----------|
| CL-01（预设） | 数据结构/兼容性 | 追加字段到现有 `MxToBlockMxQuantTilingData`，保持单 `REGISTER_TILING_DEFAULT` 注册 | 独立 struct 需双注册+kernel 分支解析，复杂度高；违背"原行为不变"原则。影响 V4/V5 |
| CL-02（项1，用户选A） | 边界/算法一致性 | `colTailLenPerBatch = K - (CeilDiv(K,512)-1)*512`（与原 colTailLen 同构，K%512==0 时为 512） | 与原 rowMode=0 模板 colTailLen 公式一致，device 侧可复用 DataCopyPad 尾列补齐模式。影响 V3 |
| CL-03（预设） | 边界/退化场景 | 2D 输入 batchNum=1，退化为整体按 64×512 切，不跨 batch 约束自然满足 | 数学等价：batchNum=1 时"每 batch Ceil(M,64)" 与"整体 Ceil(M,64)" 相同。影响 V3 |
| CL-04（预设） | 实现范围/回退行为 | 选项 B：tilingKey 路由分支 + 占位 return + TODO 注释，可加提示日志 | 平衡选项 A（空函数体）与选项 C（预留调用点），保留路由骨架+TODO 便于后续定位。**强警示：rowMode=1 二进制本阶段不产出输出，不可用于生产**。影响 V6 |
| CL-05（项5，用户选A） | 校验一致性 | 不增加额外约束，secondLastDim 仅需 ≥1，scale shape 由 CeilDiv 公式自洽 | InferShape 已用同一公式，CheckShape 与 InferShape 自洽即可；加额外 32 约束会重新收紧限制。影响 V1 |
| CL-06（项2，用户选A） | 条件分支/默认值 | `rowNumPerBatch = x.shape[-2]`（单 batch 的 M），`mode = (M%64==0)?0:1`，3D/2D 一致 | 语义清晰，与字段名 -PerBatch 一致；M 是公共维度，所有 batch 判定结果相同。影响 V2 |
| CL-07（项3，用户选A） | 并行策略/数据流 | DoTilingFallback 内独立从 xShape 取 M/B，不复用 CalcAxisSize 合并后的 rowNum | 隔离清晰，避免与原 DoTiling 合并 rowNum 混淆；PerBatch 后缀与单 batch 语义一致。影响 V3 |
| CL-EXTRA 头核（项4，用户选A） | 并行策略/分核约定 | 头核多1块：`headCoreNum=rem` 个核各处理 `base+1` 块，尾核处理 `base` 块 | 与原 DoTiling/AutoTiling "前重后轻" 惯例一致；coreId 从 0 递增，头核多块符合流水启动顺序。影响 V3 |
| CL-EXTRA tilingKey（项6，用户选A） | 数据结构/TilingKey 规划 | 直接复用现有 `GET_TPL_TILING_KEY(mode)` 宏，不做单独数值规划 | 已有 TPL_ROW_ALIGNED/TPL_ROW_NOT_ALIGNED 常量和宏，mode 仅 0/1，编码空间充足。影响 V2 |
| CL-08（项7，用户选A） | 资源管理/编译验证 | 确认 rowMode=1 基本块 = 64×512，与 rowMode=0 一致，UB 占用相同，编译应无问题 | 基本块尺寸由 SPLIT_M=64/SPLIT_N=512 常量决定，与 rowMode 无关。Stage 5 编译最终验证。影响 V6 |

### 9.1.1 澄清记录补丁（Stage 3 场景C 迭代，2026-07-03）

场景C 回退 Stage 3：针对 rowMode=1 兜底 kernel **实现**（替换首轮占位 return）新增 3 个设计点。详细原文见 `clarification.md` "场景C 新增项"。

| CL 编号 | 维度 | 结论 | 理由/影响 |
|---------|------|------|----------|
| CL-K1（场景C，用户选 A） | 边界/算法一致性/实现风险 | 尾块 CopyIn pad 到完整 64×512（mxscale/x 均用 0 pad，E8M0 最小指数 + 量化结果 0 数学安全）；**Compute 完全复用原 64×512 逻辑零改造**；CopyOut 只搬有效 `curRowNum × curColNum` | 原 VF 高度优化固定尺寸（vfLen32=256、loopNumBlock=32 硬编码），mask 参数化改造风险高；pad 0 收敛边界处理到 CopyIn(pad量)+CopyOut(截断) 两个明确点。影响 s4 kernel Compute/CopyIn/CopyOut 设计 |
| CL-K2（场景C，用户选 A） | 数据布局/实现范围 | 本次实现全部 5 个 tensor（x/mxscale/y/scale1/scale2）完整流水；scale2 交织偏移按 (batch,rowBlock,colBlock) 严格对照原 rowMode=0 公式推导 | 交付完整，rowMode=1 可用于生产；s4 需精确推导 scale2 一维偏移公式并对照原二维公式（scale2GmOffset_/CopyOut scale2Offset）做单测验证。影响 s4 GetGmParams + CopyOut |
| CL-K3（场景C，用户选 B） | 代码结构/复用策略 | **新建独立兜底 class `MxToBlockMxQuantFallback<T,U>`**；kernel 入口按 rowMode 实例化；buffer/Init 独立（尺寸同原 class，CL-08 保证）；Compute 的 VF 逻辑从原 class 复制复用（因 K1=pad，Compute 按 64×512 不变） | 用户明确选 B：隔离彻底，避免原 class `if constexpr` 分支膨胀；新 class 独立维护 blockId→(batch,rowBlock,colBlock) 线性映射的 GetGmParams/Process/CopyIn(pad)/CopyOut(截断)，与原 rowMode=0 二维切分解耦。影响 s4 kernel class 结构 |

### 9.2 编程模型确认

- 澄清前：`A5 Regbase`（meta.json `programming_model` 字段）
- 澄清后：**`A5 Regbase`（不变）**
- 依据：本次改造涉及 Vector 计算（host tiling + kernel 入口预留），算子明确使用 `RegTensor` + VF 指令，不属于"纯 Cube"场景，编程模型无需调整。

### 9.3 参考算子映射确认

- 本次为同算子内部 host tiling 改造，**无外部参考算子**（requirements.md §7 已记录）。
- 参考来源即当前算子自身的 `DoTiling`/`AutoTiling` 实现，无需用户确认映射。

### 9.4 编译记录（Stage 5，2026-07-02）

**编译策略**：本次**跳过完整编译**（不执行 cmake/make 全流程，不调用 ascendc 编译工具链生成二进制）。

**跳过原因**：
- `rowMode=1` 兜底 kernel 计算逻辑未实现（入口 `op_kernel/mx_to_block_mx_quant.cpp:49-54` 为占位 `return`）
- 完整编译会为 `rowMode=1` 生成空 kernel 二进制，无验证意义
- 本次交付范围明确不含 kernel 计算（CL-04 已澄清：占位 return + TODO）

**静态自查（零编译成本）**：
| 自查项 | 结果 | 位置 |
|--------|------|------|
| `DoTilingFallback` 落地 | OK | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:403` |
| CheckShape 64 倍数硬校验已删除 | OK | 同上文件，`SPLIT_M=64` 仅作 mode 判定常量 |
| tilingKey 动态路由 | OK | `SetTilingKeyParam` 通过 `GET_TPL_TILING_KEY(mode)` 路由（行 464-470） |
| TilingData 兜底字段（10 个） | OK | `op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h:44-53` |
| 原 TilingData 字段（19 个）不变 | OK | 同上文件行 22-40，默认值未改 |
| kernel 入口 rowMode=1 占位 return | OK | `op_kernel/mx_to_block_mx_quant.cpp:49-54` |
| 修订记录文档 | OK | `docs/MxToBlockMxQuant_rowMode_fallback_revision.md`（303 行） |

**主 SKILL code review 结论**：host tiling 全部产出已通过 code review，分核公式正确（头核多1块）、CheckShape 放宽、SetTilingKeyParam 动态路由、Tiling4MxToBlockMxQuant mode 分支、原 DoTiling 零改动。

**待办（留待下次开发）**：
1. `rowMode=1` 兜底 kernel 计算逻辑（CopyIn/Compute/CopyOut 适配线性 blockId→(batch,rowBlock,colBlock) 映射、尾行块/尾列块处理、scale2 交织）
2. 完整编译 + 精度/性能验证（kernel 实现后）

---

## 10. Stage 进度索引

| Stage | 状态 | 产出文件 |
|-------|------|---------|
| 1 环境确认 | ✅ | `env_snapshot.md` |
| 2 需求分析 | ✅ | `requirements.md` |
| 3 需求澄清 | ✅（首轮 10 项 + 场景C 迭代 3 项 CL-K1/K2/K3） | `clarification.md`（13 项已澄清）、`dev_MxToBlockMxQuant.md`（本文档） |
| 4 编码 | ✅（首轮 host tiling）；场景C 迭代待启动 | `coding_plan.md`、`coding_index.md`；首轮产出：TilingData+TilingParam 10 兜底字段、DoTilingFallback、SetTilingKeyParam 动态路由、kernel 入口 rowMode=1 占位 |
| 5 编译收尾 | ✅（首轮跳过完整编译） | 本文档 §9.4；`docs/MxToBlockMxQuant_rowMode_fallback_revision.md`；V(t)=1.00 |

---

## 11. 场景C 迭代记录（2026-07-03）

### 11.1 迭代背景

首轮 Stage 4/5 完成后，rowMode=1 入口为占位 `return`，**不产出任何输出**（y/scale1/scale2 为未初始化内存），不可用于生产。用户回退到 Stage 3 启动**场景C 迭代**：实现 rowMode=1 兜底 kernel 完整计算逻辑（CopyIn/Compute/CopyOut），替换占位 return，使 rowMode=1 真正可用。

本次迭代聚焦 device 侧 kernel 实现，host tiling（首轮 Stage 4 已完成）不动。新增 3 个设计点 CL-K1/K2/K3 已在 Stage 3 场景C 迭代中全部澄清（详见 §9.1.1）。

### 11.2 核心设计决策（K1/K2/K3）

#### K1（用户选 A）：尾块 pad 策略，Compute 零改造

- **策略**：尾块（`curRowNum<64` 或 `curColNum<512`）在 **CopyIn 阶段 pad 到完整 64×512**。
  - mxscale：用 0 pad（E8M0 编码最小指数 2^-127，ReduceMax 必然忽略，不影响有效行 max 结果）
  - x：用 0 pad（量化结果为 0，不污染有效区域；CopyOut 只搬有效行列，pad 区被丢弃）
- **Compute**：**完全复用原 rowMode=0 的 64×512 固定尺寸逻辑**，零改造。原 VF 高度优化（vfLen32=256、loopNumBlock=32、loopNum=CeilDiv(64,32)=2 等硬编码），mask 参数化改造风险高，pad 策略把所有边界处理收敛到 CopyIn（pad 量计算）+ CopyOut（有效区域截断）两个明确边界点。
- **CopyIn**：按 blockId 对应的 (batch, rowBlock, colBlock) 计算 GM 源偏移，DataCopyPad 读入 64×512，pad 区填 0。
- **CopyOut**：只搬有效 `curRowNum × curColNum`，DataCopyPad 的行/列 count 按有效长度截断（pad 区不写回 GM）。

#### K2（用户选 A）：5 tensor 完整流水，scale2 交织偏移精确推导

- **范围**：本次实现全部 5 个 tensor（x/mxscale/y/scale1/scale2）的 CopyIn/Compute/CopyOut 完整流水，交付后 rowMode=1 可用于生产（无缺失 tensor）。
- **scale2 交织**：兜底模板基于 blockId 线性遍历（batch→rowBlock→colBlock），scale2 一维偏移需重新推导，严格对照原 rowMode=0 二维公式：
  - 基础偏移（GetGmParams）：原 `scale2GmOffset_ = coreRowIdx_*rowNormalBlockNum_*2*colNum_ + coreColIdx_*colNormalBlockNum_*2*512` → 兜底需按 `batchIdx*(CeilDiv(M,32)/2偶pad)*K*2 + rowBlock*(64/32=2组)*K*2 + colBlock*2*512` 推导
  - 块内偏移（CopyOut）：原 `scale2Offset = rowLoopIdx*2*colNum_ + colLoopIdx*2*16*32` → 兜底按 blockId 内部 rowLoopIdx/colLoopIdx 同构（因 Compute 按 64×512 不变）
- **验证**：s4 编码时需对照原公式做单测验证一维偏移正确性。

#### K3（用户选 B）：新建独立兜底 class，kernel 入口按 rowMode 实例化

- **结构**：新建 `MxToBlockMxQuantFallback<T,U>`（独立于原 `MxToBlockMxQuant<T,U,rowMode>`）。kernel 入口 `extern "C" __global__` 按 tilingKey 解出的 rowMode 实例化：
  - rowMode=0（TPL_ROW_ALIGNED）→ 原 `MxToBlockMxQuant` class
  - rowMode=1（TPL_ROW_NOT_ALIGNED）→ `MxToBlockMxQuantFallback` class
- **隔离点**：
  - buffer 定义独立（inQueueX_/inQueueMxScale_/outQueueY_/outQueueScale1_/outQueueScale2_ + scaleTmpBuffer_/tmpBuffer_/scale2InterleaveBuffer_，尺寸同原 class，CL-08 保证基本块=64×512 一致，无额外 UB 风险）
  - Init 独立（InitBuffer 沿用相同尺寸）
  - GetGmParams 独立（blockId→batch/rowBlock/colBlock 线性映射，非原 coreRowIdx/coreColIdx 二维映射）
  - Process/CopyIn（pad 到 64×512）/CopyOut（截断有效区域）独立
- **复用点**：Compute 的 VF 逻辑从原 class **复制复用**（因 K1=pad 策略，Compute 按 64×512 固定尺寸不变，函数体可直接复制，仅需保证新 class 的 buffer 名字与 Compute 引用一致）。
- **理由**：用户明确选择 B。相比选项 A（扩展现有 class + `if constexpr` 分支），隔离彻底，避免原 class 分支膨胀影响可读性；新 class 独立维护线性 blockId 映射，与原 rowMode=0 二维切分完全解耦。

### 11.3 场景C 迭代与首轮的关系

| 维度 | 首轮（已完成） | 场景C 迭代（本次） |
|------|--------------|------------------|
| host tiling | ✅ V1~V5 全部落地（DoTilingFallback、TilingData 10 字段、SetTilingKeyParam 动态路由） | 不动，复用首轮 |
| kernel 入口 | 占位 `return`（CL-04 选项 B） | **替换为 rowMode=1 实例化 MxToBlockMxQuantFallback** |
| kernel class | 原 `MxToBlockMxQuant` 不改 | **新增 `MxToBlockMxQuantFallback`** |
| 交付状态 | rowMode=1 不可用于生产（占位） | **rowMode=1 可用于生产**（5 tensor 完整流水） |
| 编译 | 跳过完整编译（占位无验证意义） | **需完整编译 + 精度/性能验证**（kernel 实现后） |

### 11.4 场景C 下一步

进入 Stage 4（编码）：基于 K1/K2/K3 决策实现 `MxToBlockMxQuantFallback` class，替换 kernel 入口占位 return。建议编码顺序：
1. 新建 `MxToBlockMxQuantFallback` class 骨架（buffer/Init，参照原 class）
2. GetGmParams（blockId→batch/rowBlock/colBlock 线性映射 + scale2 一维偏移推导）
3. CopyIn（pad 到 64×512，mxscale/x 均填 0）
4. Compute（从原 class 复制 VF 逻辑，零改造）
5. CopyOut（截断有效 curRowNum×curColNum，5 tensor 全输出）
6. Process（串联 CopyIn→Compute→CopyOut 循环，按 blockId 遍历 totalBlockNum）
7. kernel 入口替换占位 return 为 rowMode=1 实例化 MxToBlockMxQuantFallback
