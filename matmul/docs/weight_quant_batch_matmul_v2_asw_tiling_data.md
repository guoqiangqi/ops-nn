# WeightQuantBatchMatmulV2 ASW Tiling — tilingData 字段生成逻辑

> 入口文件：`matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`
> 结构体定义：`matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h:95-105`

```cpp
struct WeightQuantBatchMatmulV2ASWTilingDataParams {
    uint32_t hasBias;
    uint32_t mTailTile;
    uint32_t nTailTile;
    L2CacheMode l2CacheDisable;
    uint32_t shiftValue;
    uint32_t reserved1;
    TCubeTiling matmulTiling;                    // CANN 标准结构
    WeightQuantBatchMatmulV2BatchParams params;  // batch 信息
};
```

## 调用链

`TilingBaseClass::DoTiling()`（`common/inc/op_host/tiling_base.h:70-102`）依次执行：

1. `GetShapeAttrsInfo()`：填充 `matmulInfoPtr_`（dtype/attr/shape/batch 信息，实现 `weight_quant_batch_matmul_v2_tiling.cpp:285-325`）
2. `IsCapable()`：ASW 未重写，基类恒 true（`weight_quant_batch_matmul_v2_tiling.h:133`）。ASW 注册优先级 11 几乎垫底（`REGISTER_TILING_TEMPLATE(..., ASW_PRIORITY=11)`，cpp:454），是**兜底模板**——SplitK(0)/MsdGroup(1)/Msd(2)/CustomNzSplitK(3)/Custom(4)/Fixpipe(5)/WeightNz(6)/AdaptiveSplit(7)/AntiReg(8)/Iterbatch(9) 全部不匹配时才落到 ASW
3. `DoOpTiling()`（cpp:40-51）：`AnalyseSlidingWinInfo` → `CalL1Tiling` → `SetTilingData` → `SetBatchParams`
4. `DoLibApiTiling()`（cpp:361-405）：填充 `matmulTiling`
5. `GetWorkspaceSize()`：固定 16MB（asc 要求最低 workspace）
6. `PostTiling()`（cpp:415-430）：校验 tilingDataSize 8 字节对齐 → memcpy 到 RawTilingData → `SetBlockDim(usedCoreNum)`

`tilingDataSize_ = sizeof(WeightQuantBatchMatmulV2ASWTilingDataParams)`（头文件 :76），之后不再修改。

## 顶层字段

| 字段 | 生成逻辑 |
|---|---|
| `hasBias` | = `matmulInfoPtr_->hasBias`（cpp:333），来自输入 desc 校验（tiling.cpp:191）。注释注明"预留参数，当前不支持有 Bias 场景" |
| `mTailTile` / `nTailTile` | 默认 1（头文件 :34-35）。当 `totalBlockCnt % aicNum != 0`（存在不满一轮的尾窗）时由 `CalcTailBasicBlock()`（cpp:149-176）重算：从 1 开始交替递增 preSplit/secSplit，在 `mTile×nTile×tailWinBlockCnt ≤ aicNum` 约束下找最大合法拆分；`mTail ≥ nTail` 时 preSplit 作用于 M 方向、否则 N 方向。weight 为 NZ 格式且拆 N 时还要求 `baseN/splitCnt` 满足 32B 对齐（`IsValidWeighNzTailSplit`，cpp:178-187） |
| `l2CacheDisable` | = `SetDisableL2cache(baseM, stepKa*baseK, stepKb*baseK, baseN)`（cpp:337-338，实现 cpp:283-329）。前提：第 6 个 attr `enable_uncache` 非 0（`enableUncache_`，tiling.cpp:308-315），否则恒为 `L2_CACHE_DEFAULT`。数据总量 < L2 时只可能关 B；≥ L2 时按"A/B 是否全载 + 单滑窗块 + 内轴 128B 对齐 + L1 切分块对齐"分别决定关 A/B/ALL |
| `shiftValue` | = `shiftValue_`（cpp:336），来自第 7 个 attr（tiling.cpp:297-301），未设置或为 0 时用默认值 13（`ORI_SHIFT_VALUE`）。与 supportMmadS8S4 无关联 |
| `reserved1` | 从不赋值，恒 0 |

## matmulTiling（TCubeTiling）

TCubeTiling 来自 CANN 头文件 `kernel_tiling/kernel_tiling.h`。赋值集中在 `DoLibApiTiling()`（cpp:361-405）+ `CalL1Tiling` 系列函数：

| 字段 | 生成逻辑 |
|---|---|
| `M` / `N` / `Ka` / `Kb` | = mSize / nSize / kSize / kSize（输入 shape；batch 融轴场景 mSize 已合轴，见 `DoBatchFusion` tiling.cpp:128-141） |
| `usedCoreNum` | `CalUsedCoreNum()`（cpp:189-196）：`totalWinCnt > 1` 或无尾窗 → **aicNum**；否则 `tailWinBlockCnt × mTailTile × nTailTile`（尾窗重切后实际用核数） |
| `baseM` | `min(mSize, 128)` 再对齐：非转置按 16 对齐，转置按 32B/dtype 对齐（`CalcBasicBlock` cpp:99-103） |
| `baseN` | `min(nSize, 128)` 再对齐：transB 按 16，否则按 32B/dtype（cpp:104-108） |
| `baseK` | `min(128B 对齐的 a/b 最小内轴数, kSize)` 再按 32B reduce 块对齐（cpp:110-117）。对齐原则见 cpp:89-98 注释：L1 上 NZ 排布要求内轴 32B/外轴 16，L0 上要求 baseM/baseN 16 对齐、baseK 32B 对齐 |
| `singleCoreM` / `singleCoreN` | `min(mSize, baseM)` / `min(nSize, baseN)`（cpp:213-214） |
| `singleCoreK` | = kSize（cpp:215，不切 K） |
| `stepM` / `stepN` | 恒 1（cpp:211-212） |
| `depthA1` / `depthB1` | `(L1 − biasSize − scaleSize)/2 / (baseM×baseK 或 baseN×baseK 的字节数)`（`CalL1TilingDepth` cpp:244-249），随后被 `CalStepKs` 重写为 `stepK×2`（cpp:272-273）。cpp:237-243 注释证明了 depth 恒 ≥ 2 |
| `stepKa` / `stepKb` | `depth/2`，若 `stepK×baseK > kSize` 则截为 `⌈kSize/baseK⌉`，再取两者较小值对齐相等（`CalStepKs` cpp:253-270） |
| `isBias` | = hasBias（cpp:380） |
| `iterateOrder` | 恒 0（cpp:221） |
| `dbL0A` / `dbL0B` | 恒 2（cpp:382-383，写死开 db） |
| `dbL0C` | `baseM×baseN×4×2 ≤ L0C` 且 `baseN ≤ 256`（scale 约束 `CheckAntiQuantScale` cpp:276-281）→ 2，否则 1（cpp:222-226） |
| `BatchNum`、`A/B/CLayoutInfo*` | 仅 `iterBatch > 0` 时赋值（cpp:385-403）——ASW 本类从不设 iterBatch（恒 0，仅 iterbatch 子类赋值），**该分支在 ASW 路径不执行**，这些字段保持 0 |
| 其余字段（`transLength`、`shareMode`、`shareL1Size/L0CSize/UbSize`、`batchM/batchN/singleBatchM/singleBatchN`、`depthAL1CacheUB/depthBL1CacheUB`、`mxTypePara`） | **保持默认 0**，ASW 链路无代码赋值 |

## params（BatchParams，SetBatchParams，cpp:341-359）

纯拷贝 `matmulInfoPtr_` 的 batch 信息（由 `GetBatchInfo` tiling.cpp:143-171 填充；若 A 侧 batch 可融合则 `DoBatchFusion` 全部置 1）：

| 字段 | 来源 |
|---|---|
| `batchA1~A4` / `batchA` | batchX0~X3 / batchX |
| `batchB1~B4` / `batchB` | batchWeight0~3 / batchWeight |
| `batchC1~C4` / `batchC` | batchY0~3 / batchY |
| `biasWithBatch` | biasWithBatch |

## 滑窗中间量（不进 tilingData）

`AnalyseSlidingWinInfo`（cpp:72-85）计算的 `adaptiveWin_` 成员只用于推导 usedCoreNum 和尾窗重切，不写入 tilingData：

- `mBlockCnt / nBlockCnt` = `⌈mSize/baseM⌉` / `⌈nSize/baseN⌉`
- `totalBlockCnt` = mBlockCnt × nBlockCnt
- `mTail / nTail` = 尾块实际长度 = `size − (blockCnt−1)×base`
- `totalWinCnt` = `⌈totalBlockCnt/aicNum⌉`（滑窗轮数）
- `tailWinBlockCnt` = `totalBlockCnt % aicNum`（尾窗块数，0 表示整除无尾窗）

`useTailWinLogic` 恒为 true（头文件 :36 默认值，全仓库无任何代码置 false），尾窗逻辑总会尝试。

## CalcTailBasicBlock 逻辑梳理（cpp:149-176）

### 触发条件与目的

`AnalyseSlidingWinInfo` 中 `useTailWinLogic`（恒 true）且 `tailWinBlockCnt != 0`（totalBlockCnt 不能被 aicNum 整除，最后一轮滑窗不满）时触发。目的：把尾窗的每个 block 沿 M/N 重切成 `mTailTile × nTailTile` 份，让最后一轮的空闲核参与计算，约束为 `tailWinBlockCnt × mTailTile × nTailTile ≤ aicNum`。

### 方向分配（cpp:159-160）

通过两个引用把"主/次拆分方向"绑定到 M/N：

```cpp
auto& preSplitValid = mTail >= nTail ? mTile : nTile;  // 长边 = 主方向 preSplit
auto& secSplitValid = mTail >= nTail ? nTile : mTile;  // 短边 = 次方向 secSplit
```

尾块**长边**作为主方向（每轮循环必尝试 +1），**短边**作为次方向（仅核数预算允许时才 +1），体现"长边优先多拆"的策略。

### 循环流程（cpp:161-173）

```
while ((preSplit+1) × secSplit × tailWinBlockCnt ≤ aicNum:
    preSplit += 1                      # 主方向每轮必涨
    if IsValidWeighNzTailSplit(preSplit, isPreSplit=true):  记录到 preSplitValid
    if preSplit × (secSplit+1) × tailWinBlockCnt ≤ aicNum:
        secSplit += 1                  # 次方向预算允许才涨
        if IsValidWeighNzTailSplit(secSplit, isPreSplit=false): 记录到 secSplitValid
```

两个关键性质：

- **计数器与记录值分离**：`preSplit`/`secSplit` 是单调递增、永不回退的"尝试计数器"；`mTile`/`nTile` 只记录**合法**拆分（经引用写入）。某次拆分非法时计数器照样上涨，后续更大的拆分若合法仍会被记录（合法性随 splitCnt 非单调，如 baseN=64 时 splitCnt=2 → tailN=32 合法）
- **预算按尝试值消耗**：核数检查用的是计数器而非记录值。NZ 场景 N 方向拆分非法时，`secSplit` 仍上涨并虚耗预算，压缩主方向的拆分空间（见下文"注意点"）

### 合法性规则（IsValidWeighNzTailSplit，cpp:178-187）

跳过条件 `(isPreSplit && mTail>=nTail) || (!isPreSplit && mTail<nTail)` 结合方向绑定后等价于"**拆 M 方向**"，因此规则可简化为：

| 情形 | 结果 |
|---|---|
| weight 非 NZ（`bFormat != FRACTAL_NZ`） | 恒合法 |
| 拆 M 方向 | 恒合法 |
| 拆 N 方向且 weight 为 NZ | 要求 `baseN/splitCnt`（整除截断，记 tailN）满足 `tailN >= GetShapeWithDataType(32, bDtype)` 且 `% == 0`；INT8/FP8 为 32，INT4/FP4 为 64。下界约束同时挡掉 `splitCnt > baseN` 导致 `tailN=0` 的空拆分（`0 % 32 == 0` 会误判合法） |

即 NZ 权重的 N 轴拆分必须保证每份仍满足 L1 内轴 32B（4bit 时 64B）对齐。

### 结果与 kernel 侧消费

- 出口：`mTailTile = mTile`，`nTailTile = nTile`（cpp:174-175）
- `usedCoreNum`（`CalUsedCoreNum`，cpp:189-196）：`totalWinCnt > 1` 或无尾窗 → aicNum；否则 `tailWinBlockCnt × mTailTile × nTailTile`
- kernel 侧仅**最后一轮**生效（asw_block.h:122-152）：`singleCoreMSplit = ⌈singleCoreM/mTailTile⌉`，按 `blockIdx % totalTailTile` 分配 mSplitIdx/nSplitIdx，`mSplitAddrOffset = mSplitIdx × split`；子块偏移越界（≥ singleCoreM/N）→ singleCoreM/N 置 0 被 `continue` 跳过；最后一份截断。`UpdateBasicIndex` 最后一轮用 `blockIdx / totalTailTile` 定位 block（asw_block.h:104）

### 注意点

1. `tailWinBlockCnt > aicNum/2` 时 while 一次都进不去（`(1+1)×1×tailWinBlockCnt > aicNum`），尾窗不重切，`usedCoreNum = tailWinBlockCnt`，其余核空转
2. **NZ 拆 N 非法时的预算虚耗**：secSplit 计数器涨到 4 导致主方向止步于 6（`7×4=28 > 24`），最终仅用 6 核；若 secSplit 保持 1，M 方向本可拆到 24（`24×1 ≤ 24`）。即 NZ 权重 + 短边为 N 的场景，尾窗并行度可能明显低于 aicNum
3. 拆分份数只看核数预算、不看尾块实际大小，可能出现拆分后的子块越界——由 kernel 侧置 0 跳过兜底（如 ⌈35/6⌉=6，第 6 份仅 5 行走截断逻辑）
4. 重切只作用于尾窗 block 的内部细分与 usedCoreNum，不改变 baseM/baseN 本身

## 关键点

- ASW 是兜底模板：IsCapable 恒 true，完全靠注册表优先级让位给更高优先级的专用模板
- K 方向不切分：singleCoreK = kSize，stepK 只受 L1 容量与 shape 约束
- `shiftValue` 来自 attr（默认 13），与 batch_mat_mul_v3 中 mmadParam 的语义不同，勿混淆
- 尾窗重切（mTailTile/nTailTile）只作用于 tilingData 顶层字段与 usedCoreNum，不改变 baseM/baseN 本身

## 实例演算：A=(1,35,768) FP16，weight=(768,2) INT8 NZ，scale=(1,)，bias=(2,)

前提假设：x 非转置、weight 非转置且为 FRACTAL_NZ 格式（伪量化典型形态）；scale numel=1 → `antiQuantType=PER_TENSOR`；bias FP32；平台 DAV_3510（aicNum=24、L1=512KB、L0C=256KB）；假设更高优先级模板（Fixpipe/AdaptiveSplit 等）均未命中，落到兜底的 ASW（priority 11）。

由输入推出：`mSize=35, nSize=2, kSize=768, batchX=batchWeight=batchY=1, hasBias=true`。

### 1. CalcBasicBlock（cpp:87-118）

- `baseM = min(35,128)=35`，非转置按 16 对齐 → `CeilAlign(35,16) = `**48**
- `baseN = min(2,128)=2`，transB=false 按 32B/INT8=32 对齐 → `CeilAlign(2,32) = `**32**
- `minBaseK = min(min(128B/2B=64, 128B/1B=128), 768) = 64`；`maxAlignSize = max(32/2, 32/1) = 32`；`baseK = CeilAlign(64,32) = `**64**

### 2. AnalyseSlidingWinInfo（cpp:72-85）

- `mBlockCnt = ⌈35/48⌉ = 1`，`nBlockCnt = ⌈2/32⌉ = 1`，`totalBlockCnt = 1`
- `mTail = 35`，`nTail = 2`
- `totalWinCnt = ⌈1/24⌉ = 1`，`tailWinBlockCnt = 1 % 24 = 1`（仅 1 个 block，整轮填不满 24 核）
- 进入 `CalcTailBasicBlock`（cpp:149-176）尾窗重切：`mTail=35 ≥ nTail=2` → preSplit 作用于 M。循环在 `(pre+1)×sec ≤ 24` 约束下交替递增：
  - M 方向（preSplit）每次合法，涨到 6（`7×4=28 > 24` 停止）
  - N 方向（secSplit）虽能涨到 4，但 weight 为 NZ 且拆的是 N，要求 `baseN/splitCnt % 32 == 0`：`32/2=16`、`32/4=8` 均不满足 → 全部拒绝
  - 结果 **mTailTile=6, nTailTile=1**——唯一的 block 沿 M 重切 6 份

### 3. CalL1Tiling（cpp:203-233）

- `usedCoreNum`：totalWinCnt=1 且有尾窗 → `tailWinBlockCnt×mTailTile×nTailTile = 1×6×1 = `**6**（不重切则只有 1 核工作，这是 "adaptive" 的意义）
- `singleCoreM=35, singleCoreN=2, singleCoreK=768`，`stepM=stepN=1`，`iterateOrder=0`
- `dbL0c`：48×32×4×2=12KB ≤ L0C ✓ 且 baseN=32 ≤ 256（scale 约束）✓ → **2**
- bias 预留 `32×4=128B`；PER_TENSOR → scale 预留 0；`leftL1 = 512K−128`
- `depthA1 = leftL1/2/(48×64×2B=6KB) ≈ 42`；`depthB1 = leftL1/2/(32×64×1B=2KB) ≈ 127`
- CalStepKs：`stepKa=21, stepKb=63` → 均被 K 截断为 `⌈768/64⌉ = `**12**；两者相等无需对齐 → `depthA1=depthB1=24`。即 **kL1 = 12×64 = 768，K 全载**

### 4. SetTilingData（cpp:331-339）

- `hasBias=1`，`mTailTile=6`，`nTailTile=1`，`shiftValue=13`（attr 未设置，默认值）
- `l2CacheDisable`：`enable_uncache` 未设置 → **L2_CACHE_DEFAULT(0)**。即使设置也无效：总量 ~55KB < L2 时只检查 B，而 `innerB=nSize=2` 的字节数 `2 % 128 ≠ 0`，不满足 128B 对齐条件

### 5. SetBatchParams

所有 batch 字段 = 1，`biasWithBatch=0`。

### 6. DoLibApiTiling / PostTiling

iterBatch=0 → batch layout 分支跳过；`SetBlockDim(6)`；workspace 固定 16MB。

### 最终 tilingData

| 字段 | 值 | 字段 | 值 |
|---|---|---|---|
| hasBias | 1 | mTailTile / nTailTile | **6 / 1** |
| l2CacheDisable | 0 | shiftValue | 13（默认） |
| M / N / Ka / Kb | 35 / 2 / 768 / 768 | usedCoreNum | **6** |
| baseM / baseN / baseK | 48 / 32 / 64 | singleCoreM/N/K | 35 / 2 / 768 |
| depthA1 / depthB1 | 24 / 24 | stepKa / stepKb | 12 / 12 |
| stepM / stepN / iterateOrder | 1 / 1 / 0 | isBias | 1 |
| dbL0A / dbL0B / dbL0C | 2 / 2 / 2 | params.batch* | 全 1 |

tilingKey 关键位：algorithm=`FIXPIPE_ANTIQUANT`、subAlgorithm=`ASW(4)`、templateCustom=`MTE2_INNER_SIZE_512_BUF_NUM_2`、antiquantType=PER_TENSOR、transA/transB=false、hasBias=true。

### Kernel 侧执行

blockDim=6：唯一的 48×32 输出块（覆盖全部 35×2）作为尾窗沿 M 重切成 6 份，6 个核各算约 6~8 行。每核 K 方向 12 步循环（每步 baseK=64，L1 上 A 6KB/步、weight 2KB/步，depth=24 即 12 步 × 2 级双 buffer，正好 K 全载流水）；MMAD 累加到 L0C（开 db）；fixpipe 路径上做 PER_TENSOR 反量化（乘标量 scale）+ 加 bias，输出 FP16。

> 注意：若 weight 实际是 ND 格式而非 NZ，N 方向拆分无 32B 对齐限制，`nTailTile` 会取到 4，`usedCoreNum = 6×4×1 = 24` 打满全部核。

## Kernel 侧逐轮计算：UpdateBlockParams 返回结果（接上述实例）

相关文件：`op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`、`op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`

代入实例 tilingData（M=35, N=2, Ka=Kb=768，baseM=48, baseN=32, baseK=64，usedCoreNum=6，mTailTile=6, nTailTile=1，isBias=1，batch 全 1）。

### Init（每核一次，asw_block.h:81-100）

对全部 6 个核（blockIdx=0~5）结果相同：

- `mCnt = ⌈35/48⌉ = 1`，`nCnt = ⌈2/32⌉ = 1`，`totalCnt = 1`
- `mBaseTail = 35 − 0×48 = 35`，`nBaseTail = 2`
- `totalTailTile = 6×1 = 6`
- `round = ⌈1/6⌉ = 1`（每核只跑 1 轮）
- `mCoreNum = Min(WINDOW_LEN=4, 1) = 1`，`mainRow = 1/1 − 1 = 0`，`mTailCoreNum = 1`

### Process（adaptive_sliding_window.h:118-131）

`batchC == 1` → batch 偏移全 0 → `ComputeBasicOptiLoop()`，只执行 `roundIndex = 0` 一轮。

### 第 0 轮（唯一一轮）

**UpdateBasicIndex(0)**（asw_block.h:102-120）：

- `roundIdx == round−1` → `newBlockIdx = blockIdx / 6 = 0`（所有核）
- `index = 0`；`rowIdx = 0`，走 else 分支（rowIdx 不小于 mainRow=0）→ `mIndex=0, nIndex=0`（所有核相同）
- `rowIdx & 1 == 0`，N 方向不翻转
- 蛇形滑窗映射在本例退化——总共只有 1 个 block

**UpdateBlockParams(0)**（asw_block.h:122-152）：

- 初始：`singleCoreM = mBaseTail = 35`，`singleCoreN = nBaseTail = 2`
- `mTailTile=6 ≠ 1` 且为最后一轮 → 尾窗重切：
  - `singleCoreMSplit = (35+6−1)/6 = 6`，`singleCoreNSplit = 2`
  - `mSplitIdx = blockIdx`，`nSplitIdx = 0`，`mSplitAddrOffset = blockIdx × 6`

| core | mSplitAddrOffset | 越界检查 | singleCoreM | singleCoreN |
|---|---|---|---|---|
| 0 | 0 | 0+6 ≤ 35 | **6** | 2 |
| 1 | 6 | 6+6 ≤ 35 | **6** | 2 |
| 2 | 12 | 12+6 ≤ 35 | **6** | 2 |
| 3 | 18 | 18+6 ≤ 35 | **6** | 2 |
| 4 | 24 | 24+6 ≤ 35 | **6** | 2 |
| 5 | 30 | 30+6=36 > 35 → 截断 | **35−6×5 = 5** | 2 |

校验：6×5 + 5 = 35 ✓。若某核 `mSplitAddrOffset ≥ 35`（本例需 blockIdx ≥ 6，不存在）则 singleCoreM/N 置 0 被 `continue` 跳过（asw_block.h:136-140 与 adaptive_sliding_window.h:140-142）。

**CalcGMOffset\<false,false,ND\>**（asw_block.h:160-188）：

| core | mOffset | offsetA (=mOffset×768，元素) | offsetB | offsetC (=mOffset×2) | offsetScale / offsetBias |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 / 0 |
| 1 | 6 | 4608 | 0 | 12 | 0 / 0 |
| 2 | 12 | 9216 | 0 | 24 | 0 / 0 |
| 3 | 18 | 13824 | 0 | 36 | 0 / 0 |
| 4 | 24 | 18432 | 0 | 48 | 0 / 0 |
| 5 | 30 | 23040 | 0 | 60 | 0 / 0 |

**SetMMParaAndCompute**（adaptive_sliding_window.h:193-209）：PER_TENSOR → `SetQuantScalar(scaleScalar)`（标量在 `UpdateGlobalAddrHelper` 中预取）；`SetBias(bias[0])`；`SetFixShiftValue(13)`；`SetSingleShape(6或5, 2, 768)`；`SetTensorA/SetTensorB` → `Iterate()`（K=768，内部按 stepKa=12 × baseK=64 流水）→ `GetTensorC`。

### 结论

本例 `round=1`，UpdateBlockParams 每核只调用一次，效果是把 35×2 输出沿 M 切成 **6,6,6,6,6,5** 六片（每片 ×2 列）分给 core0~core5——tiling 侧 `mTailTile=6` 在 kernel 侧由此落地。滑窗/蛇形逻辑（WINDOW_LEN=4、rowIdx 奇偶翻转 N 方向）在 mCnt=nCnt=1 时全部退化，不参与实际效果。

## 附：custom mmad 中 fixpipeParams 的取值（接上述实例）

相关文件：`op_kernel/arch35/weight_quant_batch_matmul_v2_asw_custom_mmad.h`（手写指令版 matmul，替代 MatmulImpl；数据流：GM → L1(Nd2Nz) → L0(LoadData2D) → Mmad → L0C → Fixpipe(随路反量化) → GM）。

`fixpipeParams.nSize` 在 `FixpipeOut`（:386-428）中赋值：

```cpp
fixpipeParams.nSize = singleN_;   // :390
fixpipeParams.mSize = singleM_;   // :391
```

`singleN_`/`singleM_` 来自 `SetSingleShape`（:205-211），调用处在 `ComputeBasicOptiLoop`（adaptive_sliding_window.h:143），即 `UpdateBlockParams` 算出的 `singleCoreM/singleCoreN`。

代入实例（N 方向 nCnt=1、nTailTile=1 不拆分）：

| 参数 | core0~4 | core5 | 说明 |
|---|---|---|---|
| `fixpipeParams.nSize` | **2** | **2** | = singleCoreN = nBaseTail = 2 |
| `fixpipeParams.mSize` | 6 | 5 | = singleCoreM（M 尾窗重切结果） |
| `dstStride` | 2 | 2 | = tiling.N，GM 输出 (35,2) 的行宽 |
| `srcStride` | 16 | 16 | = CeilAlign(singleM, 16)，L0C 上 M 方向按 16 对齐 |
| `quantPre` | DEQF16 | DEQF16 | PER_TENSOR + yType=half 分支（:397-398） |
| `deqScalar` | quantScalar_ | quantScalar_ | PER_TENSOR 标量 scale（:404） |

PER_TENSOR 场景走 `Fixpipe(gm, cL0_, fixpipeParams)`（:424，不带 scale vector）；PER_CHANNEL/PER_GROUP 走 `Fixpipe(gm, cL0_, scaleL1_, fixpipeParams)`（:426）。

补充：custom mmad 的 K 向两层循环结构（`Iterate`，:432-481）——外层 L1 循环 `kL1Iter = ⌈singleK/kL1⌉ = ⌈768/768⌉ = 1` 次（K 全载），内层 L0 循环 `kL0Iter = ⌈768/64⌉ = 12` 次 Mmad 累加；bias 只在首个 kIter/k0Iter 经 `CopyInBiasL1`→`CopyInBiasBt` 注入（`cmatrixSource`），首轮 Mmad 用 bias 初始化 L0C，后续轮累加。
