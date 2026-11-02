# Conv 算子 innerBatch 分核规则

## 1. 概述

`innerBatch` 表示**单核内一次装载、一次参与 Cube 计算的 batch 数**。当单个 batch 的特征图较小（M 维不足）而 batch 数较多时，将多个 batch 的特征图拼接进同一块 AL1，权重只需加载一次即可服务多个 batch 的计算，从而：

- 减少 weight 的重复搬运（weight 搬运次数除以 innerBatch）；
- 拼大 M 维，提升 Cube 利用率；
- 减少核间分核数量需求，让每核分到更完整的任务。

本文基于 `conv/conv2d_v2` 及 `conv/common` 中 arch35 的 tiling 实现，梳理 innerBatch 的使能条件、取值规则、分核规则及 kernel 侧执行规则。适用于 conv2d_v2（及复用同一套公共 tiling 算法的 quant_conv2d / extend_conv2d 等）。

## 2. 关键数据结构

| 字段 | 位置 | 含义 |
| --- | --- | --- |
| `tilingData.innerBatch` | `conv2d_v2_api_tilingdata.h` | 单核内一次搬运/计算的 batch 数，1 表示不启用 |
| `tilingData.singleCoreBatch` | 同上 | 单核负责的 batch 数 = `CeilDiv(batch, batchDim)` |
| `tilingData.batchDim` | 同上 | batch 维度的核间切分数 |
| `tilingKeyPara.innerBatch` | `conv2d_v2_base_tiling_tilingkey.cpp` | tiling key 中的 innerBatch 场景枚举 |
| `enableInnerBatch` | `conv_api_tiling_base.h` | host 侧中间开关 |

tiling key 枚举（`conv/common/op_kernel/arch35/conv_tilingkey.h:65`，与 `conv_config.h:85` 的 `ConvInnerBatch` 对应）：

| 值 | 枚举 | 含义 |
| --- | --- | --- |
| 0 | `SINGLE_BATCH` | 不启用多 batch |
| 1 | `KERNEL_1X1_MULTI_BATCH` | 1x1 卷积 + 无 pad + stride/dilation 为 1 的多 batch（多 batch 在 M 方向连续拼接） |
| 2 | `MULTI_BATCH` | 普通多 batch（各 batch 独立成矩阵） |

三层关系：

```
batch ──(核间切分 batchDim 份)──> singleCoreBatch = CeilDiv(batch, batchDim)
      ──(核内按 innerBatch 一组)──> 循环 CeilDiv(singleCoreBatch, innerBatch) 次
```

## 3. 使能条件

innerBatch 仅在 **M 切分模式（mSplitMode）** 下生效，且有两条独立的决策路径。

### 3.1 公式化模式：`ConvTilingAlgorithmMmode::CalFormulaicInnerBatch`

位置：`conv/common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_Mmode.cpp:908`。
在 L0 tiling 决策完成后调用（`GetL0Tiling` 末尾）。

以下场景**直接禁止**（不设置 innerBatch，保持 1）：

- `groups > 1`（group 卷积）；
- DMA 场景（`isDmaFlag`）；
- featuremap 格式为 NCDHW / NDHWC（3D）；
- `singleM > mL0`（M 维无法满载 L0，M 还需要切分，无空间拼 batch）；
- `isC04Flag && disContinuousFlag`；
- `singleBatch == 1`（batch 维不分核时没有可拼的 batch）；
- `mDim != 1`，其中 `mDim = CeilDiv(orgHo * orgWo, singleM)`，即整个 Ho×Wo 平面必须能放进一个 M 块。

### 3.2 BasicBlock（BB）模式：`ConvBasicBlock::EnableInnerBatch`

位置：`conv/common/op_host/op_tiling/arch35/conv_basic_block.cpp:141`。
在 `SelectMModeAlgorithm` 中选定初始 mTile/nTile 后调用。

- `strategy->SupportsInnerBatch()` 为 false 时禁止（conv2d 的 `Conv2DBasicBlockStrategy` 返回 true，conv3d 策略不支持）；
- `enableC04Flag`（小通道 C04 模式）、group 卷积、DMA 场景禁止；
- 由 L1 剩余空间反推 innerBatch 上限（见 4.2）；
- **核数充足性检查**（basic_block.cpp:180）：若 `fCut * nCut <= aicoreNum && CeilDiv(batch, aicoreNum) == 1` 则关闭——每核本来就能分到不超过 1 个 batch 时，无需在核内拼 batch。

## 4. innerBatch 取值规则

### 4.1 公式化模式：四个上限取最小 + 均分修正

`CalFormulaicInnerBatch`（Mmode.cpp:927-970）：

| 上限 | 公式 | 约束来源 |
| --- | --- | --- |
| limit1 | NHWC 且 1x1：`l0ASize / (2 * fmapDtypeSize * orgWi * orgHi * kL0)`；否则 `l0ASize / (2 * fmapDTypeSize * mL0 * kL0)` | L0A 容量 |
| limit2 | `l0CSize / (mL0 * nL0 * madTypeSize * 2)`（2 为 double buffer） | L0C 容量 |
| limit3 | `(l1Size - biasL1 - weightL1) / currentFmapK`，其中 currentFmapK 为单 batch 特征图占 L1 的 K 向大小 | L1 剩余空间 |
| limit4 | `singleBatch` | 单核 batch 数 |

```cpp
innerBatch = min(min(limit1, limit2), min(limit3, limit4));
// 均分修正：让 batch 尽量均分到每个核，避免尾部核空转
innerBatch = min(innerBatch, CeilDiv(singleBatch, CeilDiv(singleBatch, innerBatch)));
if (innerBatch == 1) { enableInnerBatch = false; }
```

任一 limit 为 0 则整体关闭。均分修正的含义：若 `batch=10`、初始 `innerBatch=4`，则 `CeilDiv(10,4)=3`，修正为 `CeilDiv(10,3)=4` 不变；若 `batch=9`、`innerBatch=4`，`CeilDiv(9,4)=3`，修正为 `CeilDiv(9,3)=3`，保证 3 核每核 3 个 batch 均分。

### 4.2 BasicBlock 模式：basicBlockM 约束回退

`EnableInnerBatch`（basic_block.cpp:150-172）：

1. `basicBlockM = l0cSize / 4 / nTile`，向下对齐到 m0；
   - fp16 × int8 且 `co <= 64` 时上限取 512，否则上限取 1024；
2. `innerBatchTemp = availableL1 / fmapDtypeSize / 4 / k0 / (wi * hi)`（availableL1 已扣除 bias/scale）；
3. `innerBatch = clamp(1, batch, innerBatchTemp)`；
4. `mTileInnerBatch = min(innerBatch * AlignB(ho * wo, m0), basicBlockM)`，再回退
   `innerBatch = mTileInnerBatch / AlignB(ho * wo, m0)`——保证拼接后的 M 不超过 L0C 决定的 basicBlockM；
5. `innerBatch <= 1` 则关闭。

## 5. 分核规则

### 5.1 常规（非 ASWT）路径

BlockDim 设置（`conv2d_v2_base_tiling.cpp:738-743`）：

```
BlockDim = batchDim × mDim × nDim × groupDim        （M 切分模式）
BlockDim = batchDim × hoDim × woDim × nDim × groupDim（HW 切分模式）
```

- **公式化模式**：先由 `NumBlocksDecisionMsplitMode`（代价模型回溯搜索，`conv_base_numblocks_decision.cpp:379`）确定 batchDim/mDim/nDim/groupDim，之后才在 API tiling 内计算 innerBatch。即 **innerBatch 不改变 batchDim，属于“核内”并行**；约束 `innerBatch <= singleCoreBatch = CeilDiv(batch, batchDim)`。
  - batchDim 候选范围：batch 的因子与 aicoreNum 因子的并集；`batch >= 4 * aicoreNum` 时直接采用 aicoreNum 的因子集（`GetNumBlocksRangeCommon`）。
- **BB 模式**：innerBatch 与 (mDim, batchDim) **联合决策**（`Conv2DBasicBlockStrategy::ExecuteBatchMDimDecision`，`conv2d_basic_block_strategy.h:62`）：
  - `batchCut = CeilDiv(batch, innerBatch)`（batch 按 innerBatch 分组）；
  - 候选 (mDim, batchDim) 中选取代价最小：`cost = CeilDiv(batchCut, batchDim) * CeilDiv(mForCost, mDim) + 1/batchDim`；
  - `fCut` 同样按 innerBatch 缩放（`BasicBlockFWDimCandidates`，basic_block.cpp:315-322）。

### 5.2 ASWT 路径（Anti-Sharing-Weight-Tiling）

位置：`Conv2dBaseTiling::CalcASWTStrategy`（`conv2d_v2_base_tiling.cpp:747`）与 kernel 侧 `SetASWTTile` / `Conv2dASWTKernelImpl`（`conv2d_v2.h:376-453`）。

支持条件（basic 前提）：DAV_5102 架构 + mSplitMode + 普通卷积 + `groups == 1` + 非 disContinuous + 非 small kernel + a16w16 / a8w8 / a16w8 + `innerBatch / hoL1 / nBL1` 均非 0。

分核公式（host，`PostTiling` / `CalcASWTStrategy`）：

```
mBlocks     = innerBatch > 1 ? 1 : CeilDiv(ho * wo, hoL1)   // innerBatch 模式下单核吃满整个 M 平面
nBlocks     = CeilDiv(co, nBL1)
batchBlocks = CeilDiv(batch, innerBatch)                    // batch 按 innerBatch 分块
totalBlocks = batchBlocks × mBlocks × nBlocks
BlockDim    = min(totalBlocks, aicoreNum)
mWindows    = min(batchBlocks × mBlocks, ceil(sqrt(aicoreNum)) 向上取偶)
```

kernel 侧任务映射（`SetASWTTile`）：

- `batchTile = innerBatch`，`batchIdxStart = index.mBlock * innerBatch`；
- `singleCoreBatch = min(innerBatch, batch - batchIdxStart)`（尾部块自动收缩）；
- `mIdxStart = 0`、`singleCoreM = ho * wo`（M 平面不切分，batch 偏移是 GM 偏移而非 M 坐标）。

### 5.3 kernel 侧常规路径的核内 batch 循环

- 核间映射不变：`InitSingleCoreData`（`conv2d_v2.h:255`）按 blockIdx 与 batchDim 计算 `batchIdxStart / singleCoreBatch`，innerBatch 不参与；
- 核内循环次数（`InitBatchDirectionValue`，`conv/common/op_kernel/arch35/conv_iterate_base_impl.h:61`）：

```cpp
if (isInnerBatchFlag) {
    ddr2l1LoopBatch = CeilDiv(singleCoreBatch, innerBatch);
    innerBatchTail  = singleCoreBatch % innerBatch;  // 为 0 时取 innerBatch
} else {
    ddr2l1LoopBatch = singleCoreBatch;
}
```

## 6. Kernel 侧执行规则

### 6.1 tiling key → 模板参数

`GetEnableInnerBatch`（`conv2d_v2_base_tiling_tilingkey.cpp:314`）：

```
innerBatch > 1 且 kh==kw==1 且 pad 全 0 且 strideH/W==1 且 dilationH/W==1 → KERNEL_1X1_MULTI_BATCH
innerBatch > 1 其他                                                          → MULTI_BATCH
innerBatch == 1                                                              → SINGLE_BATCH
```

编译期常量 `CONV_CFG::innerBatch`（`conv2d_v2.h:45`）与运行期 `isInnerBatchFlag`（`conv2d_v2_intf.h:130`）由此确定。

### 6.2 LoadAL1 搬运（`conv2d_v2_instr_base_impl.h:98-290`）

- **GM 偏移**：`aL1GmOffset += batchIter * innerBatch * fmapOneBatchSize`（一次搬运跨 innerBatch 个 batch 的 GM 数据）；
- **指令参数**：`dnNum / ndNum = innerBatch`；
- **两种拼接布局**：
  - `KERNEL_1X1_MULTI_BATCH`：`dstNzC0Stride = innerBatch * realHixWi`、`nValue = innerBatch * orgHixWi`，多 batch 在 M 方向**连续拼接**成一个大矩阵；1x1 场景 `Load3DSetFMatrixCal(innerBatch * hiLoadL1, orgWi)`；
  - `MULTI_BATCH`：`dstNzC0Stride = realHixWi`、各 batch 独立成 NZ 矩阵，`Load3DSetFMatrixCal(hiLoadL1, orgWi)`。
- **L1 空间**：AL1 需容纳 innerBatch 份 fmap——host 侧所有 L1 校验（`CheckMinL1Tiling`、`CheckL1Buffer`、`fmapFullLoadL1Size` 等）均乘以 `innerBatch`；`CalcAL1SpaceSize` 最终 `AlignB(fmSize) * innerBatch`（C04 + innerBatch>1 时按 `C04_CIN_SIZE * orgHi * orgWi` 特殊计算）。

## 7. 与其他特性的互斥/联动

| 特性 | 与 innerBatch 的关系 | 位置 |
| --- | --- | --- |
| OptGroup preload | 要求 `innerBatch == 1` 才允许 preload | `conv_api_tiling_algorithm_base.cpp:141` |
| MN fullload K partial | 要求 tilingKey `innerBatch == SINGLE` | `conv2d_v2_base_tiling.cpp:662` |
| M L1 fullload 判定 | `innerBatch > 1` 时改用 `innerBatch == singleCoreBatch` 判定满载 | `conv2d_v2_base_tiling_tilingkey.cpp:114` |
| L0C double buffer | k 满载且 `innerBatch >= singleBatch` 时 AL0 置单 buffer（一次装完无需乒乓） | `conv_api_tiling_algorithm_Mmode.cpp:981` |
| C04（小通道） | `isC04 && disContinuous` 禁止；`isC04 && innerBatch>1` 时 AL1 空间按 C04 特殊公式 | Mmode.cpp:917、conv2d_v2_api_tiling.cpp:433 |
| ASWT | 要求 `innerBatch != 0`；innerBatch 模式下 mBlocks 固定为 1 | conv2d_v2_base_tiling.cpp:773/783 |
| repo / cache tiling | 直接使用库中缓存的 innerBatch，不重新决策 | `conv2d_v2_base_tiling_repo.cpp:156` |

## 8. 决策流程总览

```
Tiling 入口
 ├─ GetTilingFromCache / GetTilingFromRepo ──────────────> 直接取 innerBatch，跳过决策
 └─ GetTilingFromFastTiling
     ├─ M 切分模式？
     │   ├─ 是 ─ BasicBlock 可用？
     │   │     ├─ 是 ─ SelectMModeAlgorithm: 初始 mTile/nTile
     │   │     │        └─ EnableInnerBatch            [BB: L1 反推 + basicBlockM 回退 + 核数充足检查]
     │   │     │        └─ BasicBlock(): FW/nDim 决策（fCut 按 innerBatch 缩放）
     │   │     │           └─ ExecuteBatchMDimDecision [BB: batchCut=CeilDiv(batch,innerBatch) 联合选 (mDim,batchDim)]
     │   │     └─ 否 ─ NumBlocksDecisionMsplitMode    [公式化: 先定 batchDim/mDim/nDim, 与 innerBatch 无关]
     │   └─ 否 ─ NumBlocksDecisionHWsplitMode（innerBatch 不生效）
     ├─ GetConv2dApiTiling（Mmode 算法）
     │     └─ GetL0Tiling → CalFormulaicInnerBatch    [公式化: 四上限取最小 + 均分修正, ≤ singleCoreBatch]
     ├─ CalcASWTStrategy                               [ASWT: batchBlocks=CeilDiv(batch,innerBatch), mBlocks=1]
     ├─ SetTilingKey（GetEnableInnerBatch → 1x1/普通枚举）
     └─ PostTiling（SetBlockDim）
```

## 9. 关键代码索引

| 模块 | 文件:行号 | 函数 |
| --- | --- | --- |
| 公式化取值 | conv/common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_Mmode.cpp:908 | `CalFormulaicInnerBatch` |
| L0A 上限 | 同上:896 | `GetBatchLimitFromL0ASize` |
| BB 取值 | conv/common/op_host/op_tiling/arch35/conv_basic_block.cpp:141 | `ConvBasicBlock::EnableInnerBatch` |
| BB 联合分核 | conv/common/op_host/op_tiling/arch35/conv2d_basic_block_strategy.h:62 | `ExecuteBatchMDimDecision` |
| ASWT 分核 | conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.cpp:747 | `CalcASWTStrategy` |
| BlockDim 设置 | 同上:705 | `PostTiling` |
| tiling key 枚举 | conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp:314 | `GetEnableInnerBatch` |
| tilingData 下发 | conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_api_tiling.cpp:391 | `SetTilingData` |
| 核内 batch 循环 | conv/common/op_kernel/arch35/conv_iterate_base_impl.h:61 | `InitBatchDirectionValue` |
| AL1 搬运 | conv/conv2d_v2/op_kernel/arch35/conv2d_v2_instr_base_impl.h:98 | `LoadAL1ToolsInnerBatch` |
| ASWT kernel 映射 | conv/conv2d_v2/op_kernel/arch35/conv2d_v2.h:377 | `SetASWTTile` |
| ConvInnerBatch 枚举 | conv/common/op_kernel/arch35/conv_config.h:85 | — |
