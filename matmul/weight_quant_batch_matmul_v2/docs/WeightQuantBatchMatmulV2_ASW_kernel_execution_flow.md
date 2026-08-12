# WeightQuantBatchMatmulV2 ASW Kernel 执行流程总结

本文档总结 `weight_quant_batch_matmul_v2_adaptive_sliding_window.h`（arch35）的完整执行流程。

## 0. 本次改动说明

`adaptive_sliding_window.h:29` 的 include 从 `weight_quant_batch_matmul_v2_asw_custom_mmad_nodb.h`（无双缓冲版）切换为 `weight_quant_batch_matmul_v2_asw_custom_mmad.h`（**L1/L0 双缓冲 pingpong 版**）。

ASW kernel 主体（`WeightQuantBatchMatmulV2ASWKernel`）和 ASW 调度器（`WeightQuantBmmAswBlock`）均未改动，唯一变化是底层 matmul 计算单元从"单 buffer 串行"升级为"L1/L0 双 buffer pingpong 流水"。

### 双缓冲版 vs 无双缓冲版差异对照

| 维度 | `_asw_custom_mmad_nodb.h`（旧） | `_asw_custom_mmad.h`（新，当前） |
|------|------|------|
| L1 buffer | A/B 各单 buffer | A/B 各 **乒乓双 buffer**（`DOUBLE_BUFFER_NUM=2`） |
| L0 buffer | L0A/L0B 全量单 buffer | L0A/L0B 各**半量双 buffer**（`HALF_L0A/B_ELEMS`） |
| L0C | 单块累加 | 单块累加（不变） |
| L1 布局 | `A单\|B单\|scale\|bias` | `A乒乓\|B乒乓\|scale\|bias` |
| flag id | L1=0, bias=1, L0=0, L0C=0, scale=0 | L1=**0/1**, bias=2, L0=**2/3**, L0C=0, scale=0 |
| 构造预设 flag | 每资源 1 个 | L1/L0 各 2 个（ping+pong） |
| CopyInA1 签名 | `(kGmOffset, curK)` | `(kGmOffset, curK, l1BufId)` |
| CopyInA2 签名 | `(kL1Offset, curK, curK0)` | `(kL1Offset, curK, curK0, l0BufId)` |
| MmadCompute 签名 | `(curK0, needBias)` | `(curK0, l0BufId, needBias)` |
| 循环计数器 | `l0LoopCnt_` | `l1LoopCnt_` + `l0LoopCnt_` |
| int4 处理 | 无 | `W_ELEMS_PER_BYTE=2` 处理 int4 字节对齐 |
| 构造/析构 | 无 AIC 守卫 | `if ASCEND_IS_AIC` 守卫 |

## 1. 整体定位

`WeightQuantBatchMatmulV2ASWKernel` 是权重量化批 matmul 的**自适应滑动窗口（ASW）kernel**。在 AscendCube 上将 GM 上的量化权重（int4/int8）与激活 x 做分块 matmul，并在 Fixpipe 阶段完成随路反量化输出。arch35 上 ASW tiling 路径的 AIC-only kernel。

## 2. 三个核心协作组件

| 组件 | 文件 | 职责 |
|------|------|------|
| `WeightQuantBatchMatmulV2ASWKernel` | `..._adaptive_sliding_window.h` | kernel 主体：Init/Process、batch 循环、把 scale/bias/A/B offset 设进 mmad |
| `WeightQuantBmmAswBlock` | `..._asw_block.h` | ASW 任务调度：计算每个 core 每个 round 处理哪个 M/N tile、tail 拆分、GM 偏移 |
| `WeightQuantBatchMatmulV2CustomMmad` | `..._asw_custom_mmad.h`（**双缓冲版**） | 手写 matmul：GM->L1(Nd2Nz)->L0(LoadData2D)->Mmad->L0C->Fixpipe(随路反量化)->GM |

## 3. Init 阶段（`adaptive_sliding_window.h:88-100`）

- AIV 直接 return（纯 cube kernel）。
- `tiling_` 指向 `WeightQuantBatchMatmulV2ASWTilingDataParams`；`blockIdx_ = GetBlockIdx()`。
- `UpdateGlobalAddr` -> 调 `UpdateGlobalAddrHelper`（`kernel_util.h`）：
  - `block_.Init(tiling, blockIdx)` 初始化 ASW 调度参数（mCnt/nCnt/round/window 等）。
  - per-tensor：从 GM 读 scale 标量到 `offset_.scaleScalar`；per-channel：`scaleGlobal_.SetGlobalBuffer`。
  - 绑定 `aGlobal_/bGlobal_/cGlobal_/biasGlobal_`，按 `l2CacheDisable` 设置 L2 hint。
- `mm_.Init(&tiling_->matmulTiling, tPipe)`：配置 baseM/baseN/baseK、**L1 双 buffer 布局（A乒乓|B乒乓|scale|bias）**、L0/L0C tensor。

## 4. ASW 任务调度逻辑（`asw_block.h`）

### 4.1 Init（`:81-100`）—— 静态划分
- `mCnt = CeilDiv(M, baseM)`、`nCnt = CeilDiv(N, baseN)`，`totalCnt = mCnt * nCnt`。
- `mBaseTail/nBaseTail`：最后一行/列的实际尺寸。
- `round = CeilDiv(totalCnt, usedCoreNum)`：每个 core 要跑的轮数。
- **滑动窗口**：`WINDOW_LEN=4`，`mCoreNum = Min(4, mCnt)`，`mainRow = mCnt / mCoreNum - 1`，`mTailCoreNum` = 最后一行不满 4 个 core 的数量。

### 4.2 UpdateBasicIndex（`:102-120`）—— 每个 round 算 tile 坐标
- `index = blockIdx + round * usedCoreNum`（全局 tile 序号）。
- `rowIdx = index / nCnt / mCoreNum`：当前处于第几个"窗口行"。
- `rowIdx < mainRow`（满窗口行）：`mIndex = rowIdx*mCoreNum + index%mCoreNum`，`nIndex = (index/mCoreNum) % nCnt`。
- `rowIdx >= mainRow`（尾部行）：用 `mTailCoreNum` 替代 `mCoreNum` 重算。
- **奇偶行 N 方向反转**（`rowIdx & 1` -> `nIndex = nCnt-1-nIndex`）：zigzag 模式，让相邻 core 处理相邻 N tile，提升 B 矩阵 L2 cache 命中率。

### 4.3 UpdateBlockParams（`:122-152`）—— tail 拆分
- 普通 round：`singleCoreM/N = baseM/baseN`（最后一个 tile 取 tail）。
- **最后一 round**（`mTailTile/nTailTile > 1`）：把每个 core 的 tile 再拆成 `mTailTile x nTailTile` 份，让剩余 core 也参与计算，`mSplitAddrOffset/nSplitAddrOffset` 记录子块偏移；越界则 `singleCoreM/N=0` 跳过。

### 4.4 CalcGMOffset（`:160-188`）—— 计算 A/B/C/scale/bias 的 GM 偏移
- `mOffset = mIndex*baseM + mSplitAddrOffset`，`nOffset` 同理。
- A 偏移按 transA 决定 `(mOffset)` 或 `(mOffset*Ka)`，再加 `batchAOffset * M * Ka`。
- B/C/scale/bias 同理，bias 按是否 `biasWithBatch` 决定是否加 batch 偏移。

## 5. Process 主流程（`adaptive_sliding_window.h:119-132`）

```
batchC == 1 -> ComputeBasicOptiLoop()
batchC > 1  -> ComputeBmmOptiLoop()
```

### 5.1 ComputeBasicOptiLoop（`:135-150`）—— 单 batch
```
for round in [0, round):
    block_.UpdateBasicIndex(round)      // 算 mIndex/nIndex（zigzag）
    block_.UpdateBlockParams(round)     // 算 singleCoreM/N + tail 拆分
    if singleCoreM==0 || singleCoreN==0: continue
    mm_.SetSingleShape(singleCoreM, singleCoreN, Ka)
    block_.CalcGMOffset<aTrans,bTrans,ND>()   // 算 A/B/C/scale/bias GM 偏移
    SetMMParaAndCompute()               // 设参 + 执行 matmul
```

### 5.2 ComputeBmmOptiLoop（`:153-191`）—— 多 batch 四层嵌套
- 输出 batch 拆成 `C1 x C2 x C3 x C4` 四级；A/B batch 按 `multiAxCx = batchAx / batchCx` 广播。
- 四层循环遍历 `batchC1..C4`，每层累加 A/B/C 的 batch 偏移，内层调 `ComputeBasicOptiLoop()` 复用单 batch 逻辑。
- `ResetAddressOffsets()` 在每个 batch 重置 tail 拆分偏移。

### 5.3 SetMMParaAndCompute（`:194-210`）—— 设参并计算
```cpp
if per-tensor:  mm_.SetQuantScalar(scaleScalar)
else:           mm_.SetQuantVector(scaleGlobal_[offsetScale])
if isBias:      mm_.SetBias(biasGlobal_[offsetBias])
mm_.SetFixShiftValue(shiftValue)
mm_.SetTensorA(aGlobal_[offsetA], aTrans)
mm_.SetTensorB(bGlobal_[offsetB], bTrans)
mm_.Iterate()                       // K 循环 + Mmad（双缓冲 pingpong）
mm_.GetTensorC(cGlobal_[offsetC])   // Fixpipe 随路反量化输出
```

## 6. CustomMmad 双缓冲数据流（`asw_custom_mmad.h`）

### 6.1 类结构与 buffer 布局（`:38-169`）

**常量**：
```cpp
W_ELEMS_PER_BYTE = (wType == int4b_t) ? 2 : 1;   // int4 每 Byte 存 2 元素
HALF_L0A_ELEMS = 64*1024 / 2 / sizeof(xType);     // L0A 半量（双缓冲）
HALF_L0B_ELEMS = 64*1024 / 2 * W_ELEMS_PER_BYTE / sizeof(wType);  // L0B 半量
```

**flag id 分配**：
| flag | id | 用途 |
|------|----|------|
| `MTE1_MTE2` | 0/1 | L1 A/B 乒乓两个 buffer |
| `MTE1_MTE2` | 2 | bias buffer |
| `M_MTE1` | 2/3 | L0 A/B 乒乓两个 buffer |
| `FIX_M` | 0 | L0C 单块 |
| `FIX_MTE2` | 0 | scale L1 空间 |

**构造/析构**（`:63-88`）：`if ASCEND_IS_AIC` 守卫；构造时预设 L1 两个 pingpong flag（0/1）+ bias flag（2）+ L0 两个 pingpong flag（2/3）+ L0C flag + scale flag；析构时 WaitFlag 回收。

### 6.2 Init（`:172-213`）—— buffer 布局
```cpp
kL1_ = min(stepKa, stepKb) * baseK_;    // L1 K 向切分（A/B 统一）
aL1BufElems_ = baseM_ * kL1_;
bL1BufElems_ = baseN_ * kL1_;
// L1 布局：A乒乓 | B乒乓 | scale | bias
aL1Bytes = DOUBLE_BUFFER_NUM * aL1BufElems_ * sizeof(xType);
bL1Bytes = DOUBLE_BUFFER_NUM * bL1BufElems_ * sizeof(wType) / W_ELEMS_PER_BYTE;
bL1ByteOffset_ = aL1Bytes;
scaleL1ByteOffset_ = aL1Bytes + bL1Bytes;
biasL1ByteOffset_ = scaleL1ByteOffset_ + scaleL1Bytes;
```

### 6.3 数据搬运原语

| 函数 | 阶段 | 要点 |
|------|------|------|
| `CopyInA1(gmOff, curK, l1BufId)` | GM->L1A | `DataCopy`+`Nd2Nz`，写入 `aL1_[l1BufId * aL1BufElems_]` |
| `CopyInB1(gmOff, curK, l1BufId)` | GM->L1B | `DataCopy`+`Nd2Nz`，写入 `bL1_[l1BufId * bL1BufElems_]` |
| `CopyInBiasL1()` | GM->L1 bias | `DataCopyPad`，先 `Wait<MTE1_MTE2>(2)` |
| `CopyInA2(kL1Off, curK, curK0, l0BufId)` | L1A->L0A | `LoadData2D`，源 `aL1_[l1BufId*aL1BufElems_ + ...]`，目的 `aL0_[l0BufId*HALF_L0A_ELEMS]` |
| `CopyInB2(kL1Off, curK, curK0, l0BufId)` | L1B->L0B | `LoadData2D`，目的 `bL0_[l0BufId*HALF_L0B_ELEMS]` |
| `CopyInBiasBt()` | L1 bias->C2 | `DataCopy`，完成后 `Set<MTE1_MTE2>(2)` 释放 bias L1 |
| `CopyScaleL1()` | GM->L1 scale | `DataCopyPad`，`Wait<FIX_MTE2>` / `Set<MTE2_FIX>` / `Wait<MTE2_FIX>` |
| `FixpipeOut(gm)` | L0C->GM | `Fixpipe` 随路反量化（见 6.6） |

### 6.4 Iterate（`:424-474`）—— K 方向双层循环 + 双缓冲 pingpong

```
WaitFlag<FIX_M>(L0C)                              // 等上一轮 L0C 释放
for kIter in CeilDiv(singleK, kL1_):              // L1 维 K 切块
    l1BufId = l1LoopCnt_ & 1                       // L1 pingpong 选 buffer
    Wait<MTE1_MTE2>(L1_FLAG + l1BufId)            // 等该 L1 buffer 空闲
    CopyInA1(GM->L1A[l1BufId], Nd2Nz)
    CopyInB1(GM->L1B[l1BufId], Nd2Nz)
    if needBias: CopyInBiasL1()
    Set/Wait<MTE2_MTE1>(L1_FLAG + l1BufId)        // 等 MTE2->MTE1 完成
    for k0Iter in CeilDiv(curK, baseK_):          // L0 维 K 切块
        l0BufId = l0LoopCnt_ & 1                   // L0 pingpong 选 buffer
        Wait<M_MTE1>(L0_FLAG + l0BufId)           // 等该 L0 buffer 空闲
        CopyInA2(L1A->L0A[l0BufId], LoadData2D)
        CopyInB2(L1B->L0B[l0BufId], LoadData2D)
        if firstK0 && needBias: CopyInBiasBt()
        Set/Wait<MTE1_M>(L0_FLAG + l0BufId)
        MmadCompute(curK0, l0BufId, needBias && firstK0)   // L0A[l0BufId]·L0B[l0BufId] -> L0C
        Set<M_MTE1>(L0_FLAG + l0BufId)            // 释放 L0 buffer
        l0LoopCnt_++
    Set<MTE1_MTE2>(L1_FLAG + l1BufId)             // L1 buffer 读完释放
    l1LoopCnt_++
Set/Wait<M_FIX>(L0C)                               // 等全部 Mmad 完成
```

**双缓冲流水效果**：当 `l1BufId=0` 的 L1 数据在 `MTE1->M` 阶段被读入 L0 时，`l1BufId=1` 的 L1 buffer 可同时被 `MTE2` 从 GM 搬入新数据；L0 同理，`l0BufId=0` 在 M（Mmad）阶段时 `l0BufId=1` 可被 MTE1 装载。通过 `HardEvent` flag 0/1（L1）和 2/3（L0）实现两路并行。

### 6.5 MmadCompute（`:346-366`）
```cpp
mmadParams.m/n/k = singleM_/singleN_/curK0
mmadParams.unitFlag = 0                    // 不用 unitflag，M_FIX 显式同步
mmadParams.cmatrixInitVal = (l0LoopCnt_==0 && !needBias)  // 首次且无 bias 初始化 L0C=0
if (needBias):
    Mmad(cL0_, aL0_[l0BufId*HALF_L0A], bL0_[l0BufId*HALF_L0B], biasBt_, mmadParams)  // 带 bias
else:
    Mmad(cL0_, aL0_[l0BufId*HALF_L0A], bL0_[l0BufId*HALF_L0B], mmadParams)           // 不带 bias
```

### 6.6 GetTensorC（`:478-493`）—— Fixpipe 随路反量化
```
if per-channel: CopyScaleL1(GM->L1 scale)
FixpipeOut(gm):
    per-tensor:  quantPre=DEQF16/REQ8/QS322BF16_PRE, deqScalar=quantScalar_
    per-channel: quantPre=VDEQF16/VREQ8/VQS322BF16_PRE, scale=scaleL1_
    Fixpipe(gm, cL0_, [scaleL1_,] fixpipeParams)   // L0C(int32) -> GM(yType) + 反量化
if per-channel: Set<FIX_MTE2>(scale)      // 释放 scale L1 空间
Set<FIX_M>(L0C)                           // 释放 L0C，供下一轮 Iterate
```

## 7. 整体执行流程图

```
Init
  ├─ UpdateGlobalAddrHelper: block_.Init + 绑定 GM + L2 hint
  └─ mm_.Init: 配置 baseM/N/K + L1 双 buffer 布局(A乒乓|B乒乓|scale|bias) + L0 双 buffer tensor

Process
  ├─ batchC==1 -> ComputeBasicOptiLoop
  └─ batchC>1  -> ComputeBmmOptiLoop (4层 batch 嵌套 -> 每个内层调 ComputeBasicOptiLoop)

ComputeBasicOptiLoop (for round)
  ├─ UpdateBasicIndex:   zigzag 算 mIndex/nIndex (window=4, 奇偶行 N 反转)
  ├─ UpdateBlockParams:  singleCoreM/N + 最后一 round tail 拆分(mTailTile x nTailTile)
  ├─ CalcGMOffset:       A/B/C/scale/bias 的 GM 偏移 (+ batch 偏移)
  └─ SetMMParaAndCompute:
       ├─ SetQuantScalar/Vector, SetBias, SetTensorA/B
       ├─ mm_.Iterate:  for kL1 (l1BufId pingpong):
       │                 GM->L1(Nd2Nz, 双buffer) 
       │                 for kL0 (l0BufId pingpong):
       │                     L1->L0(LoadData2D, 双buffer) -> Mmad -> L0C(int32)
       └─ mm_.GetTensorC: Fixpipe(L0C->GM) 随路反量化 (per-tensor deqScalar / per-channel scaleL1)
```

## 8. 关键设计要点

- **ASW 滑动窗口**：window=4 个 core 沿 M 方向滑动，`mainRow` 为满窗口行数，尾部行用 `mTailCoreNum`；zigzag（奇偶行 N 反转）提升 B 的 L2 命中。
- **tail 再拆分**：最后一 round 把 tile 拆成 `mTailTile x nTailTile`，让所有 `usedCoreNum` 都有活干，避免尾块负载不均。
- **手写 CustomMmad（L1/L0 双缓冲）**：替代 `matmul::MatmulImpl`，L1 A/B 各乒乓双 buffer，L0A/L0B 各乒乓双 buffer，L0C 单块累加；通过 `HardEvent` flag 0/1（L1）和 2/3（L0）实现 GM->L1 与 L1->L0 两级流水并行。
- **随路反量化**：Fixpipe 阶段按 `quantType`（per-tensor/per-channel）和 `yType`（int8/half/bf16）选 `quantPre` 模式，per-tensor 用 `deqScalar`，per-channel 用 `scaleL1_`，避免额外反量化 pass。
- **int4 支持**：`W_ELEMS_PER_BYTE=2`，L1B 字节大小除以 2，正确处理 int4 的 1Byte 存 2 元素布局。
- **batch 广播**：A/B batch 通过 `multiAxCx = batchAx/batchCx` 广播因子映射到 C 的 batch 索引，支持最多 4 维 batch。
- **AIC-only**：`if ASCEND_IS_AIV { return; }` 保证仅在 cube 核执行；构造/析构 `if ASCEND_IS_AIC` 守卫 flag 操作。
