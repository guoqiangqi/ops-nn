# DualLevelQuantBatchMatmul ASW 算法源码分析与参考

## 1. 文档目的

本文档分析 `dual_level_quant_batch_matmul` 的 Adaptive Sliding Window（ASW）Tiling 实现，重点记录 Host 与 Kernel 共同完成调度的代码链路、参数契约、坐标恢复公式和已发现的风险，作为 `MuonBmmScaleAdd` 后续调度优化的参考。

本文档不是 `MuonBmmScaleAdd` V1 的实现契约。当前 Muon ASW 已改为以 BatchMatMulV3 为主模板，正式契约见 [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md)。本文只保留量化 ASW 的源码分析、尾轮风险和测试不变式，不能用本文公式覆盖 Muon 的 BF16/ND/双非转置设计。

## 2. 源码范围

### 2.1 Host 侧

| 文件 | 职责 |
| --- | --- |
| `op_host/op_tiling/dual_level_quant_batch_matmul_tiling_registry.cpp` | 注册 ASW 模板，校验 DAV_3510 和 AIC:AIV=1:2 |
| `op_host/op_tiling/dual_level_quant_batch_matmul_tiling_base.cpp` | 读取 shape/attr/dtype/format 和平台资源 |
| `op_host/op_tiling/dual_level_quant_batch_matmul_adaptive_sliding_window_tiling.h` | `AdaptiveSlidingWindow` 中间状态和 ASW 类声明 |
| `op_host/op_tiling/dual_level_quant_batch_matmul_adaptive_sliding_window_tiling.cpp` | 主块、尾窗口和边缘负载均衡算法 |
| `op_kernel/dual_level_quant_batch_matmul_tiling_data.h` | Host/Kernel 共享字段契约 |

### 2.2 Kernel 侧

| 文件 | 职责 |
| --- | --- |
| `op_kernel/arch35/dual_level_quant_batch_matmul.cpp` | MIX 1:2 入口，构造 Controller |
| `op_kernel/arch35/dual_level_quant_batch_matmul_basic_block_controller.h` | 统一 AIC/AIV logical block id，执行 round 循环 |
| `op_kernel/arch35/dual_level_quant_batch_matmul_block.h` | 恢复 ASW 坐标、尾窗口子块、边缘块尺寸和 GM offset |
| `op_kernel/arch35/dual_level_quant_batch_matmul_basic_block.h` | 消费 Block 产生的当前块参数，执行 AIC/AIV 计算 |

## 3. 总体调用链

```text
TilingParse
  -> 读取 AIC/AIV/L0/L1/UB 资源
  -> 验证 DAV_3510 和 AIC:AIV=1:2

Host DoOpTiling
  -> InstantiateTilingData
  -> AnalyseSlidingWinInfo
       -> CalcBasicBlock
       -> [optional] AdjustBasicBlock
       -> 计算 mBlockCnt/nBlockCnt/totalBlockCnt/tailWinBlockCnt
       -> [optional] CalcTailBasicBlock
  -> LoadBalanceDataReset
  -> OptimizeEdgeBasicBlock
       -> [optional] GetOuterMAxisTailCnt
       -> [optional] GetOuterNAxisTailCnt
  -> SetTilingData
  -> PostTiling(blockDim = usedCoreNum)

Kernel Entry
  -> BasicBlockController.Init
       -> AIV blockIdx / taskRatio
       -> BaseBlock.Init(Host TilingData)
  -> BasicBlockController.Process
       -> for roundIdx in [0, round)
            Block.UpdateBasicIndex
            Block.UpdateBlockParams
            skip empty physical core
            Block.CalcGMOffset
            BasicBlock.ComputeBasicBlock
```

ASW 只有 Host 和 Kernel 两侧同时按同一契约运行才完整。Host 不下发每个 core/round 的最终坐标，而是下发主块尺寸和尾部参数；Kernel `Block` 在运行时恢复 `(mIndex,nIndex)`、有效尺寸和偏移。

## 4. 三层优化的区别

ASW 代码中存在三类相互独立的优化：

| 优化 | Host 主要输出 | Kernel 主要动作 | 目标 |
| --- | --- | --- | --- |
| 主基本块调整 | `mL1Size/nL1Size/kL1Size` | 重建 `mCnt/nCnt/round` | 满足资源并尽量铺核 |
| 最后窗口跨核展开 | `mTailTile/nTailTile` | 多个 core 分担同一原始块 | 减少最后一轮空核 |
| M/N 边缘块负载均衡 | `mBaseTailSplitCnt/nBaseTailSplitCnt` + `mTailMain/nTailMain` | 重建边缘块尺寸并修正 offset | 减少某些窗口被大块拖慢 |

`mTailTile` 是最后一轮的核间分担因子；`mBaseTailSplitCnt` 是不改变总块数的边缘尺寸重分配因子。两者不能互换。

## 5. Host 侧算法

### 5.1 参考实现前提

`dual_level_quant_batch_matmul` 的 checker 将通用形式的 ASW 代码收窄到：

```text
NPU arch = DAV_3510
AIC:AIV = 1:2
transA = false
transB = true
x1/x2 dtype = FLOAT4_E2M1
x1 format = ND
x2 format = FRACTAL_NZ
level0GroupSize = 512
level1GroupSize = 32
```

这是参考算子源码的真实前提，不是 Muon 的 transpose 配置。`MuonBmmScaleAdd` 当前固定 `transA=false`、`transB=false`，且 x1/x2 都是 ND；对参考公式的迁移限制见第 10 章。

`GetShapeWithDataType(bytes, dtype)` 将字节数转为元素数；对 4 bit 数据，结果为 `bytes*2`。因此 32 B 对应 64 个 FP4 元素，128 B 对应 256 个 FP4 元素。

### 5.2 初始基本块

`CalcBasicBlock()` 先构造上限为 `256x256x512` 的 L1 块：

```text
baseM = ceil_align(min(M, 256), elements_per_32B(x1))
baseN = ceil_align(min(N, 256), 16)
baseK = ceil_align(min(K, 512), 64)

oriBlock = ceil_div(M, baseM) * ceil_div(N, baseN)
```

在当前 FP4 约束下，`baseM` 按 64 元素对齐，`baseN` 按 16 元素对齐，`baseK` 按 MX 的 `32*2=64` 元素对齐。

### 5.3 小块铺核调整

当 `oriBlock < aicNum` 时，`AdjustBasicBlock()` 尝试缩小 `baseM/baseN`：

1. 根据 transpose 和 dtype 确定 M/N/K 对齐单位；
2. 根据 M/N 可切块数，优先沿可展开数更大的轴铺核；
3. 用 `AdjustMNCoreRatio()` 限制 M/N 块尺寸比，当一轴块宽至少是另一轴的 2 倍时，尝试将该轴 core 数翻倍；
4. 根据 L0A 双缓冲容量计算 `kValueMax`；
5. 容量闭合后更新 `baseM/baseN/baseK`，并设置 `useTailWinLogic=false`。

参考算子当前支持面下的 `AdjustBasicBlock()` 对齐值为：

```text
baseMAlign = 16
baseNAlign = 16
baseKAlign = 256 FP4 elements
```

该路径的目标是直接通过更多主块铺核，因此成功调整后不再启用最后窗口的二次切分。

### 5.4 窗口统计

主块确定后：

```text
mBlockCnt = ceil_div(M, baseM)
nBlockCnt = ceil_div(N, baseN)
totalBlockCnt = mBlockCnt * nBlockCnt

mTail = M - (mBlockCnt - 1) * baseM
nTail = N - (nBlockCnt - 1) * baseN

totalWinCnt = ceil_div(totalBlockCnt, aicNum)
tailWinBlockCnt = totalBlockCnt % aicNum
```

`totalWinCnt` 是按 AIC 数统计的硬件执行轮数，不等于 Kernel ASW 坐标公式中的 M 方向 `rowIdx`。

### 5.5 最后窗口二次切分

`CalcTailBasicBlock()` 仅在 `tailWinBlockCnt != 0` 且 `useTailWinLogic=true` 时运行。它不改变原始基本块数，而是为最后一轮的每个原始块分配多个 core。

```text
usedTailCores = tailWinBlockCnt * mTailTile * nTailTile
usedTailCores <= aicNum
```

贪心搜索流程：

1. 比较 `mTail` 和 `nTail`，尾块更大的轴作为 pre-split 轴；
2. 尝试将 pre-split 因子加 1；
3. 若仍不超过 AIC 数，再尝试将另一轴因子加 1；
4. 对 FRACTAL_NZ x2 的 N 分割，额外要求 `baseN/splitCnt` 满足 32 B 对齐；
5. 保存最后一个有效的 `mTailTile/nTailTile`。

BlockDim 选择：

```text
if totalWinCnt > 1 or tailWinBlockCnt == 0:
    usedCoreNum = aicNum
else:
    usedCoreNum = tailWinBlockCnt * mTailTile * nTailTile
```

只有一个不满窗口时，Host 会减少 launch blockDim；存在多轮时，前几轮需要全部 AIC，因此 blockDim 保持 `aicNum`。

### 5.6 M 边缘块负载均衡

`GetOuterMAxisTailCnt()` 不增加 `mBlockCnt`，而是将最后一个 M tail 与若干个相邻标准块合并后，重新分成相同数量的边缘块。

设 `mergeLen` 为并入 tail 的标准块数：

```text
splitCnt = mergeLen + 1
mergedSize = mergeLen * baseM + originalTailM
tailMain = ceil_align(ceil_div(mergedSize, splitCnt), 16)
tailLast = mergedSize - (splitCnt - 1) * tailMain
```

Host 用 `WINDOW_LEN=4` 构造窗口耗时代价，选择不高于当前代价的 `splitCnt/tailMain`。启用条件包括：M 有 tail、`transA=false`，且 K 内轴按 256 B 对齐，或 M 达到 1792 阈值且不是指定 MXFP4 场景。

### 5.7 N 边缘块负载均衡

N 方向使用相同的守恒关系：

```text
mergedSize = mergeLen * baseN + originalTailN
nTailMain = ceil_align(ceil_div(mergedSize, mergeLen + 1), 16)
nTailLast = mergedSize - mergeLen * nTailMain
```

`CalculateCurrentPerf()` 分别估计标准窗口、重分配主窗口和最后尾窗口的 N 方向工作量，只在代价严格下降时更新候选。当前启用条件比 M 方向更严：N 有 tail、`transB=true`、`K>=1024`，且内轴对齐或 N 达到 1792 阈值。

### 5.8 TilingData 提交

`SetTilingData()` 提交以下 ASW 核心字段：

| TilingData 字段 | Host 来源 | Kernel 用途 |
| --- | --- | --- |
| `usedCoreNum` | `CalBlockDim()` | inactive core 过滤、round 和线性 index |
| `mSize/nSize/kSize` | 输入 shape | 边缘尺寸、K 循环和 GM 上界 |
| `mL1Size/nL1Size` | `baseM/baseN` | `mCnt/nCnt`、主块尺寸和 GM offset |
| `kL1Size` | `baseK` | 设计上应约束 K 块；当前 Kernel 实际未读取，见第 9 章 |
| `mTailTile/nTailTile` | `CalcTailBasicBlock()` | 最后一轮中同一原始块的核间二次切分 |
| `mBaseTailSplitCnt/nBaseTailSplitCnt` | 边缘代价搜索 | 确定从哪个 M/N index 开始使用重分配块 |
| `mTailMain/nTailMain` | 边缘代价搜索 | 边缘主块尺寸和 GM offset 补偿 |

`PostTiling()` 将 `usedCoreNum` 同时写入 TilingData 和 `context->SetBlockDim()`。MIX 1:2 环境中，这个 blockDim 的语义是 logical AIC 数，对应的 AIV 数由 task ratio 展开。

## 6. Kernel 侧配合逻辑

### 6.1 AIC/AIV logical block 对齐

Controller 初始化时：

```cpp
uint64_t blockIdx = GetBlockIdx();
if ASCEND_IS_AIV {
    blockIdx = blockIdx / AscendC::GetTaskRation();
}
```

两个 AIV 通过 task ratio 归一到与 AIC 相同的 logical `blockIdx`。因此三个角色的 `round`、ASW 坐标和空块判定必须保持一致。

### 6.2 Block 初始化派生参数

```text
mCnt = ceil_div(M, mL1Size)
nCnt = ceil_div(N, nL1Size)
totalCnt = mCnt * nCnt
round = ceil_div(totalCnt, usedCoreNum)

mCoreNum = min(4, mCnt)
mainRow = floor(mCnt / mCoreNum) - 1
mTailCoreNum = mCnt - mCoreNum * mainRow
totalTailTile = mTailTile * nTailTile
```

对 `mCnt>=4`，主窗口固定含 4 个 M 块，最后一个 M 窗口吸收余数，因此 `mTailCoreNum` 范围是 4..7；对 `mCnt<4`，整个 M 方向都是尾窗口。

边缘均衡参数在 Kernel 中转为：

```text
mBaseNormCnt = mCnt - mBaseTailSplitCnt
mMergedTail = M - mBaseNormCnt * mL1Size
mBaseTailMain = splitCnt == 1 ? mMergedTail : mTailMain
mBaseTailLast = mMergedTail - (splitCnt - 1) * mBaseTailMain
```

N 方向完全同构。

### 6.3 4xN 滑窗与蛇形坐标

每个 `roundIdx/blockIdx` 先生成线性索引：

```text
newBlockIdx = lastRound ? blockIdx / totalTailTile : blockIdx
index = newBlockIdx + roundIdx * usedCoreNum
rowIdx = index / nCnt / mainMWindow
```

主窗口：

```text
mIndex = rowIdx * 4 + index % 4
nIndex = (index / 4) % nCnt
```

尾窗口使用 `mTailCoreNum` 替代 4，并先从 `index` 扣除所有主窗口块数。坐标完成后，奇数 M 窗口反转 N：

```text
if rowIdx is odd:
    nIndex = nCnt - 1 - nIndex
```

该走位使相邻 M 窗口的结束和起始都落在相同 N 侧，减少 x2 数据在 L2 中的跳变。代码里固定的是 M 窗口长度 4；“4:8”中常见的 8 来自 `nCnt=8` 的典型 shape，不是 Kernel 常量。

### 6.4 最后一轮原始块展开

只在最后一轮，`blockIdx/totalTailTile` 使连续 `totalTailTile` 个 logical core 映射到同一个原始块。然后用 blockIdx 在组内的余数恢复二维子块：

```text
mSplitIdx = (blockIdx % totalTailTile) % mTailTile
nSplitIdx = (blockIdx % totalTailTile) / mTailTile

mSplitSize = ceil_div(originalMSize, mTailTile)
nSplitSize = ceil_align(ceil_div(originalNSize, nTailTile), 16)

mSplitOffset = mSplitIdx * mSplitSize
nSplitOffset = nSplitIdx * nSplitSize
```

最后一个子块用剩余尺寸；偏移超出原始块、超出最后窗口有效 core 数的角色被设为 `singleCoreM=singleCoreN=0`，Controller 随后跳过计算。

### 6.5 边缘块尺寸和 GM offset

普通块使用 `mL1Size/nL1Size`。当 index 进入边缘重分配区域：

```text
size(index) = tailMain, index in [baseNormCnt, cnt-1)
size(index) = tailLast, index == cnt-1
```

初始偏移按标准块估算：

```text
mOffset = mIndex * mL1Size + mSplitOffset
```

对第二个及之后的重分配边缘块，扣除标准块与 `tailMain` 的累积差：

```text
if mIndex > mBaseNormCnt:
    mOffset -= (mIndex - mBaseNormCnt) * (mL1Size - mBaseTailMain)
```

该公式保证第一个边缘块仍从 `baseNormCnt*mL1Size` 开始，后续块按 `tailMain` 连续前进。N 方向公式相同。

### 6.6 Controller 执行顺序

```text
for each round:
  UpdateBasicIndex       // 原始块 ASW 坐标
  UpdateBlockParams      // 边缘尺寸 + 最后窗口子块
  if M==0 or N==0:
      continue
  CalcGMOffset           // 边缘 offset 补偿 + 子块 offset
  derive L0 M/N
  BasicBlock.ComputeBasicBlock
```

顺序不能交换：GM offset 依赖边缘块参数和最后窗口子块偏移。

## 7. 完整样例

### 7.1 对齐 4x8 双轮样例

使用现有 Host UT 的主要 shape：

```text
M=N=2048, K=1024, AIC=32
baseM=baseN=256, baseK=512
mCnt=nCnt=8, totalCnt=64
usedCoreNum=32, round=2
mTailTile=nTailTile=1
```

Kernel 派生：

```text
mCoreNum=4
mainRow=1
mTailCoreNum=4
```

- round 0 覆盖 M block 0..3、N block 0..7，N 正向；
- round 1 覆盖 M block 4..7、N block 7..0，N 反向；
- 64 个块每个恰好出现一次。

### 7.2 尾窗口完整铺核样例

```text
M=1024, N=2304, baseM=baseN=256, AIC=32
mCnt=4, nCnt=9, totalCnt=36
tailWinBlockCnt=4
```

当 M/N tail 对应尺寸相同时，贪心顺序先分 M，可得：

```text
mTailTile=4
nTailTile=2
totalTailTile=8
tailWinBlockCnt * totalTailTile = 4 * 8 = 32
```

round 0 处理前 32 个原始块；round 1 的 32 个 core 每 8 个一组，分担最后 4 个原始块。对 `256x256` 原始块，子块为 `64x128`。

### 7.3 最后一轮多余 core 复现样例

```text
M=1024, N=3328, baseM=baseN=256, AIC=32
mCnt=4, nCnt=13, totalCnt=52
tailWinBlockCnt=20
```

因为 `20*2 > 32`，Host 无法将任一尾窗口分割因子从 1 增加到 2：

```text
mTailTile=nTailTile=1
usedCoreNum=32
round=2
```

最后一轮只有 20 个有效原始块，但当前 Kernel 在 `mTailTile==1 && nTailTile==1` 时会提前从 `UpdateBlockParams()` 返回，没有执行后面的多余 core 判定。按源码公式建模得到：

```text
executed logical tasks = 64
unique (mIndex,nIndex) = 52
duplicated coordinates = 12
```

多余 core 把线性 index 52..63 通过 N 取模映射回了 `(M block 0..3, N block 0..2)`。该问题见第 9.2 节。

## 8. Host/Kernel 必须共同满足的不变式

1. `usedCoreNum > 0`，且 Host `blockDim` 与 TilingData 字段相同；
2. AIC/AIV0/AIV1 归一后的 logical `blockIdx` 相同；
3. `mCnt*nCnt` 不溢出，`round=ceil_div(totalCnt,usedCoreNum)`；
4. 非最后轮不使用 `mTailTile/nTailTile`；
5. 最后一轮每个原始块最多展开为 `mTailTile*nTailTile` 个子块；
6. 所有多余 core 在进入 BasicBlock 和同步循环前得到一致空块结果；
7. 子块在原始块内不重叠、不遗漏，不访问逻辑边界外 GM；
8. 边缘块守恒：`(splitCnt-1)*tailMain+tailLast=mergedSize`；
9. 边缘块偏移严格单调，最后一块结束位置等于 M/N；
10. AIC/AIV 对每个有效块使用同一组 shape/offset，不能一侧 skip、另一侧进入同步。

## 9. 源码级逻辑校验

### 9.1 已闭合的逻辑

- TilingParse 明确限定 DAV_3510 和 AIC:AIV=1:2；
- Host `SetTilingData()` 与 Kernel `BaseBlock::Init()` 的 M/N 主块及两组 tail 字段能逐项对应；
- AIV block index 归一保证 MIX 1:2 三角色使用相同 ASW 坐标；
- 4xN 坐标对对齐 `2048x2048` 用例形成完整双射；
- 尾窗口展开在 split 因子大于 1 时能过滤超出子块和多余 core；
- M/N 边缘重分配的尺寸和 offset 公式满足连续性与总长度守恒。

### 9.2 P0：无二次切分时最后一轮多余 core 未置空

对应代码：

```text
dual_level_quant_batch_matmul_block.h
  UpdateBlockParams()
    if mTailTile == 1 && nTailTile == 1:
        return
    ...
    if blockIdx >= totalTailTile * (totalCnt % usedCoreNum):
        mark empty
```

置空判定位于提前返回之后。当 `totalCnt > usedCoreNum`、`totalCnt % usedCoreNum > usedCoreNum/2` 时，Host 无法将 split 因子增加到 2，即可触发第 7.3 节的重复映射。

修正方向应是将“最后一轮 logical task 是否存在”的判定与“是否二次切分”解耦，且保证 AIC/AIV 在进入 BasicBlock/同步前做出一致决策。本文档只记录问题，不修改参考算子源码。

### 9.3 P1：Host `kL1Size` 与 Kernel K 分块契约未闭合

Host `AdjustBasicBlock()` 会动态计算 `baseK`，并写入 TilingData `kL1Size`。但 Kernel `BaseBlock::Init()` 将 `l0BaseK` 固定为 512，`BasicBlock` 的 K 循环也按 512 步进；全 Kernel 没有读取 `tilingData->kL1Size`。

现有对齐 UT 的 `kL1Size=512`，因此无法暴露该契约差异。后续应明确二选一：Kernel 真正消费动态 `kL1Size`，或 Host 不再将其作为生效调度字段。

### 9.4 P1：尺寸窄化和乘法溢出缺少闭环

Host 内部 M/N/K 和 block 计数使用 `uint64_t`，但 TilingData 对 `mSize/nSize/kSize/base/tail` 使用 `uint32_t`。`SetTilingData()` 直接赋值或 `static_cast<uint32_t>`，checker 只校验非 0，没有明确上界。`mBlockCnt*nBlockCnt` 也没有 checked multiply。

这是输入契约缺口，应在 Host 窄化前拒绝超界 shape，并对块数、字节数和 GM offset 上界使用 checked arithmetic。

### 9.5 P1：现有 UT 未覆盖 ASW 关键分支

现有 Host CSV 的正常用例都是 `M=N=2048`，预期值均为：

```text
mTailTile=nTailTile=1
mBaseTailSplitCnt=nBaseTailSplitCnt=1
mTailMain=nTailMain=0
```

因此未覆盖：

- 小 block 的 `AdjustBasicBlock()`；
- 最后窗口 `mTailTile/nTailTile > 1`；
- 尾窗口剩余 core 置空；
- M/N 边缘负载均衡；
- FRACTAL_NZ 的 N split 对齐过滤；
- Host 生成参数与 Kernel 坐标恢复的端到端双射。

Kernel UT 当前只用空指针调用 wrapper，也没有验证 ASW 坐标和数据覆盖。

## 10. 对 MuonBmmScaleAdd 的逻辑校验

### 10.1 双非转置前提与迁移差异

`MuonBmmScaleAdd` 当前矩阵语义固定为：

```text
transA = false
transB = false

x1: [Batch, M, K], ND
x2: [Batch, K, N], ND
```

因此连续 ND 的基础偏移为：

```text
x1Offset = (batchIdx * M + mOffset) * K + kOffset
x2Offset = (batchIdx * K + kOffset) * N + nOffset
```

将参考 ASW 迁移到该前提时，必须重新闭合以下差异：

- 参考 checker 固定 `transB=true`，Muon 不能为复用分支而将 x2 伪装成转置；
- 参考 `AdjustBasicBlock()` 在 `transB=false` 时会改变 N 轴对齐公式；对 BF16，若按其 128 B 规则则对应 64 元素，但该值仍须由 Muon 的 L1/Fixpipe 微型验证确认；
- 参考 N 边缘负载均衡显式以 `transB=true` 为启用条件，在 Muon 中会被关闭，不能直接宣称已复用 N 边缘优化；
- 参考 x2 为 FRACTAL_NZ，Muon x2 为 ND，因此 `baseN/splitCnt` 的 NZ 32 B 过滤不适用，需要改为 ND 搬运和 Fixpipe 的实际对齐约束；
- CubeCompute 和 VecCompute 必须消费 Block 按连续 ND 生成的非转置 x2 offset，不得再根据参考算子的 `transB=true` 重新解码，也不得在 Kernel 内引入 view stride 分支。

### 10.2 当前 V1 ASW 逻辑

当前 Muon V1 使用 BatchMatMulV3 风格的 Batch-aware ASW：

```text
Host:
  taskNum = Batch * mBlockNum * nBlockNum
  activeCoreNum = min(coreNum, taskNum)
  choose mTile + aswWindowLen
  roundNum = ceil_div(taskNum, activeCoreNum)

Kernel Controller:
  taskId = logicalCoreId + roundIdx * activeCoreNum
  valid = taskId < taskNum

Kernel Block:
  decode Batch + M-window/N-snake ASW

BasicBlock/Sync:
  AIC/AIV0/AIV1 对每个 logical core 使用相同 task 序列和 T
```

该模型在坐标解码和同步前独立执行 `taskId<taskNum`，因此第 9.2 节的参考实现问题不存在于当前 Muon V1 设计中。

Host 负责 `mTile/task/core/round/window`，Controller 负责 round/valid，Block 负责坐标和 offset，BasicBlock 只消费有效 task。完整公式以 `08` 为准。

### 10.3 当前 V1 有意不包含的量化 ASW 能力

现有 `MuonBmmScaleAddTilingData` 设计不包含：

```text
mTailTile/nTailTile
mBaseTailSplitCnt/nBaseTailSplitCnt
mTailMain/nTailMain
tail expanded-task parameters
```

当前 V1 已包含 ASW round/window，但不宣称具有尾窗口跨核展开或边缘块重分配能力。这两项必须在 MIX 1:2 同步、AIV 分片和 BF16 ND 对齐完成独立验证后再加入。

### 10.4 Muon 适配闭环

1. `transA=false/transB=false` 和连续 ND 地址已经固定；
2. Batch 位于 ASW 外层，不复制参考算子的纯二维 totalCnt；
3. TilingData 使用 `roundNum/aswWindowLen`，不保留 SWAT 字段；
4. Controller 独立过滤最后一轮 invalid logical task；
5. Block 专职实现 ASW 坐标、尺寸和 GM offset，CubeCompute/VecCompute 不重复解码；
6. AIC/AIV 使用相同 valid 判定，Sync 计数只统计有效 task；
7. Host/Kernel 共享模型必须覆盖 Batch/M/N 双射和 `taskNum=52,coreNum=32`；
8. 尾轮跨核再切分和边缘重分配留作后续独立优化。

## 11. 建议补充测试

### 11.1 Host 算法 UT

- `oriBlock < aicNum`：覆盖 `AdjustBasicBlock()` 成功和资源不足两条路径；
- `tailWinBlockCnt=0/1/(aicNum/2)/(aicNum/2+1)/(aicNum-1)`；
- M tail 大于、等于、小于 N tail 的贪心顺序；
- FRACTAL_NZ 的 N split 对齐候选被接受/拒绝；
- M/N 边缘负载均衡的触发阈值和代价 tie；
- 所有字段窄化和乘法溢出负向用例。

### 11.2 Host/Kernel 共享坐标模型

对小规模 `mCnt/nCnt/coreNum` 穷举：

```text
for every round and logical core:
  model Host tail factors
  model Kernel UpdateBasicIndex/UpdateBlockParams/CalcGMOffset
  collect valid rectangles

assert every logical output element is covered exactly once
assert rectangles do not overlap
assert every rectangle stays within MxN
assert AIC/AIV0/AIV1 valid decisions are identical
```

必须将 `mCnt=4,nCnt=13,aicNum=32` 作为固定回归用例。

### 11.3 Kernel 集成用例

- 两轮对齐 4x8 蛇形走位；
- 单轮不满 core 并缩小 blockDim；
- 多轮且最后一轮完整铺核；
- 多轮且最后一轮存在多余 core；
- M/N 同时 tail + 子块 N 16 对齐；
- M/N 边缘重分配后 GM guard/canary；
- AIC/AIV 不同延迟下的空块 skip 和同步配平。

## 12. 结论

`dual_level_quant_batch_matmul` 的 ASW 核心不是单一 swizzle，而是“Host 选块与下发压缩参数 + Kernel 按 round/core 恢复坐标”的联合协议。可复用的主要价值是 Host/Block 的职责分工、4xN 蛇形窗口和两类 tail 优化的分层方式。

当前参考实现存在最后一轮多余 core 判定、`kL1Size` 消费、窄化溢出和测试覆盖方面的缺口。后续参考时应复用分层和不变式，不直接复制未闭合的分支。
