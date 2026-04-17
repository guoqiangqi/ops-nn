# Conv3D_v2 UB Bias反量化实现详解

> **文档用途**: 详细解读Conv3D_v2算子中将bias搬运到UB、L0c结果搬运到UB、在UB上升维相加、再搬出到GM的完整数据流。
> 
> **适用场景**: int8量化卷积的反量化输出，支持half/float输出类型。
> 
> **文件路径**: 
> - `conv/conv3d_v2/op_kernel/arch35/conv3d_v2_dequant_impl.h`
> - `conv/conv3d_v2/op_kernel/arch35/conv3d_v2_instr_dequant_impl.h`

---

## 目录

- [1. 整体流程概述](#1-整体流程概述)
- [2. 数据格式说明](#2-数据格式说明)
- [3. UB内存分配详情](#3-ub内存分配详情)
- [4. 数据搬运流程详解](#4-数据搬运流程详解)
  - [4.1 Bias搬运到UB](#41-bias搬运到ub)
  - [4.2 L0C搬运到UB](#42-l0c搬运到ub)
  - [4.3 UB搬运到GM](#43-ub搬运到gm)
- [5. UB计算流程详解](#5-ub计算流程详解)
- [6. 同步机制](#6-同步机制)
- [7. 迭代策略](#7-迭代策略)
- [8. 关键参数汇总表](#8-关键参数汇总表)

---

## 1. 整体流程概述

### 1.1 反量化目标

将int8输入的卷积int32结果转换为half/float输出，包含：
- **L0C结果**: int32格式（MMAD输出）
- **Scale参数**: half格式，用于反量化
- **Bias参数**: half/float格式，用于偏置校正
- **输出**: half/float格式

### 1.2 数据流图

```
┌─────────────────────────────────────────────────────────────────┐
│                       GM (全局内存)                              │
│  Bias GM (half/float)  Scale GM (half)  Output GM (half/float) │
│       ↓ MTE2              ↓ MTE2           ↑ MTE3              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                       UB (统一缓冲区)                            │
│  biasB32UbBuf (float)  scaleUbBuf (half)  mmadResUbBuf (复用)  │
│       ↓ Cast            ↓ Mul           ↓ Fixpipe              │
│  [Add输入]            [Mul输入]       [L0C输入]                │
│                                                   ↓ Cast        │
│                                            ubCalcTensor (float) │
│                                                   ↓ Mul+Add     │
│                                                   ↓ Cast        │
│                                           outputResUbTensor     │
└─────────────────────────────────────────────────────────────────┘
                              ↑
┌─────────────────────────────────────────────────────────────────┐
│                       L0C (Cube输出)                             │
│           cl0 (int32 Fractal格式)                               │
└─────────────────────────────────────────────────────────────────┘
```

### 1.3 核心步骤

| 步骤 | 操作 | API | 源→目标 | 说明 |
|------|------|-----|---------|------|
| 1 | Bias搬运 | DataCopyPad | GM→UB | 按Co维度搬运 |
| 2 | Bias Cast | Cast | half→float | 类型转换(如需要) |
| 3 | Scale搬运 | DataCopyPad | GM→UB | 按Co维度搬运 |
| 4 | L0C搬运 | Fixpipe | L0C→UB | Fractal→RowMajor |
| 5 | Cast升维 | Cast | int32→float | 升维到float计算 |
| 6 | Scale乘法 | Mul | float*scale | 反量化乘法 |
| 7 | Bias加法 | Add | float+bias | 偏置校正 |
| 8 | Cast降维 | Cast | float→half | 降维到输出类型 |
| 9 | 结果搬出 | DataCopyPad | UB→GM | NDHWC布局输出 |

---

## 2. 数据格式说明

### 2.1 L0C格式：Fractal布局

**Fractal格式**: Cube单元的矩阵乘法输出格式，按照16x16 block排列。

```
数据排列: [M/16, N/16, 16, 16]
         外层M块   外层N块  内层M  内层N

示例: M=32, N=32
      [2, 2, 16, 16]
      共4个16x16的block
      Block(0,0) Block(0,1)
      Block(1,0) Block(1,1)
```

**关键参数**:
- `BLOCK_L0_N = 16`: L0C的N方向block大小（固定）
- `mStride = mUB * BLOCK_L0_N`: UB上M方向的stride

### 2.2 UB格式：RowMajor布局

**RowMajor格式**: Vector单元的计算格式，按行排列。

```
数据排列: [M, N]
         行方向   列方向

示例: mUB=16, nUB=16
      共16行，每行16个元素
      Row0: [elem0, elem1, ..., elem15]
      Row1: [elem16, elem17, ..., elem31]
      ...
```

**关键参数**:
- `nUB`: UB上N方向大小（对齐到16）
- `mUB`: UB上M方向分块大小

### 2.3 GM格式：NDHWC布局

**NDHWC格式**: 输出全局内存的标准格式。

```
数据排列: [N, C, D, H, W] 或 [Batch, Channel, Depth, Height, Width]
         批次    通道   深度   高度   宽度

地址偏移公式:
offset = batchIter * (orgCo * orgHo * orgWo * orgDo)
       + dOutIter * (orgHo * orgWo * orgCo)
       + hIter * (orgWo * orgCo)
       + wIter * orgCo
       + coIter
```

**关键参数**:
- `orgCo`: 输出通道数
- `orgHo`: 输出高度
- `orgWo`: 输出宽度
- `orgDo`: 输出深度

---

## 3. UB内存分配详情

### 3.1 Buffer分配实现

**代码位置**: `conv3d_v2_dequant_impl.h:57-76`

```cpp
template <class Intf>
__aicore__ inline void DeQuantInitBuf(Intf *self)
{
    // Buffer 1: mmadResUbBuf - L0C结果缓冲区（内存复用）
    self->ctx.pipe.InitBuffer(
        self->ctx.mmadResUbBuf, 
        self->ctx.convTiling->mUB * self->ctx.convTiling->nUB * Intf::sizeOfL0c);
    self->ctx.mmadResUbTensor = self->ctx.mmadResUbBuf.template Get<typename Intf::L0cT>();
    self->ctx.outputResUbTensor = self->ctx.mmadResUbBuf.template Get<typename Intf::OutputT>();

    // Buffer 2: scaleUbBuf - Scale参数缓冲区
    self->ctx.pipe.InitBuffer(self->ctx.scaleUbBuf, 
        self->ctx.convTiling->nUB * Intf::sizeOfScale);
    self->ctx.scaleTensor = self->ctx.scaleUbBuf.template Get<typename Intf::ScaleT>();

    // Buffer 3/4: bias缓冲区 - 根据BiasT类型动态分配
    if constexpr (AscendC::IsSameType<typename Intf::BiasT, float>::value) {
        // Bias已经是float，只需一个缓冲区
        self->ctx.pipe.InitBuffer(self->ctx.biasB32UbBuf, 
            self->ctx.convTiling->nUB * Intf::sizeOfBias);
    } else {
        // Bias是half/bfloat16，需要两个缓冲区
        self->ctx.pipe.InitBuffer(self->ctx.biasB16UbBuf, 
            self->ctx.convTiling->nUB * Intf::sizeOfBias);
        self->ctx.biasB16Tensor = self->ctx.biasB16UbBuf.template Get<typename Intf::BiasT>();
        
        self->ctx.pipe.InitBuffer(self->ctx.biasB32UbBuf, 
            self->ctx.convTiling->nUB * DTYPE_SIZE_B32);
    }
    self->ctx.biasB32Tensor = self->ctx.biasB32UbBuf.template Get<float>();
    
    // Buffer 5: ubCalcTensor - 计算缓冲区（复用mmadResUbBuf）
    // 在DeQuantCalcTools::SetParams中设置:
    ubCalcTensor = self_->ctx.mmadResUbBuf.template Get<float>();
}
```

### 3.2 Buffer列表与用途

| Buffer名称 | 类型 | 数据类型 | 大小计算公式 | 用途 |
|------------|------|----------|-------------|------|
| `mmadResUbBuf` | TBuf<VECIN> | L0cT (int32) | mUB * nUB * 4 | L0C输入、计算、输出复用 |
| `scaleUbBuf` | TBuf<VECIN> | ScaleT (half) | nUB * 2 | Scale参数存储 |
| `biasB16UbBuf` | TBuf<VECIN> | BiasT (half) | nUB * 2 | Bias原始数据(half时) |
| `biasB32UbBuf` | TBuf<VECIN> | float | nUB * 4 | Bias float格式(计算用) |
| `ubCalcTensor` | LocalTensor | float | (复用mmadResUbBuf) | float计算缓冲区 |

### 3.3 典型场景内存占用计算

**参数假设**:
- mUB = 16
- nUB = 16
- sizeOfL0c = 4 (int32)
- sizeOfScale = 2 (half)
- sizeOfBias = 2 (half) 或 4 (float)

**内存占用**:

| 场景 | Buffer | 字节大小 | 说明 |
|------|--------|----------|------|
| **int8→half** | mmadResUbBuf | 16*16*4 = 1024 | L0C+计算+输出复用 |
| | scaleUbBuf | 16*2 = 32 | Scale参数 |
| | biasB16UbBuf | 16*2 = 32 | Bias原始(half) |
| | biasB32UbBuf | 16*4 = 64 | Bias计算(float) |
| | **总计** | **1152 bytes** | |
| **int8→float** | mmadResUbBuf | 16*16*4 = 1024 | L0C+计算+输出复用 |
| | scaleUbBuf | 16*2 = 32 | Scale参数 |
| | biasB32UbBuf | 16*4 = 64 | Bias(float直用) |
| | **总计** | **1120 bytes** | |

---

## 4. 数据搬运流程详解

### 4.1 Bias搬运到UB

**代码位置**: `conv3d_v2_instr_dequant_impl.h:124-147`

#### 4.1.1 完整搬运流程

```cpp
__aicore__ inline void LoadParams()
{
    // Step 1: V->MTE2同步，等待V流水线完成上一轮计算
    event_t eventId = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);

    // Step 2: Scale搬运 (GM -> UB)
    copyParams.blockLen = self_->ctx.currentNUb * Intf::sizeOfScale;
    uint64_t srcOffset = self_->ctx.nBL1Iter * self_->ctx.convTiling->nBL1 +
                         self_->ctx.nL0Iter * self_->ctx.convTiling->nL0;
    DataCopyPad<typename Intf::ScaleT>(
        self_->ctx.scaleTensor,           // 目标：UB
        self_->ctx.scalegm[srcOffset],    // 源：GM
        copyParams, padParams);

    // Step 3: Bias搬运 (GM -> UB)
    copyParams.blockLen = self_->ctx.currentNUb * Intf::sizeOfBias;
    
    if constexpr (AscendC::IsSameType<typename Intf::BiasT, float>::value) {
        // Case A: Bias已经是float，直接搬运
        DataCopyPad<typename Intf::BiasT>(
            self_->ctx.biasB32Tensor, 
            self_->ctx.biasgm[srcOffset], 
            copyParams, padParams);
    } else {
        // Case B: Bias是half/bfloat16，需要搬运+Cast
        DataCopyPad<typename Intf::BiasT>(
            self_->ctx.biasB16Tensor, 
            self_->ctx.biasgm[srcOffset], 
            copyParams, padParams);

        // MTE2->V同步
        eventId = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        
        // Cast: half -> float
        Cast<float, typename Intf::BiasT>(
            self_->ctx.biasB32Tensor,
            self_->ctx.biasB16Tensor,
            RoundMode::CAST_NONE,
            self_->ctx.currentNUb);
    }
}
```

#### 4.1.2 DataCopyPad参数详解

| 参数 | 初始值 | 动态值 | 含义 |
|------|--------|--------|------|
| `blockCount` | 1 | 1 | 数据块数量 |
| `blockLen` | - | currentNUb * sizeOfScale/Bias | 每块数据长度(字节) |
| `srcStride` | 0 | 0 | GM源数据stride(连续存储) |
| `dstStride` | 0 | 0 | UB目标stride(连续存储) |

**参数解读**:
- `blockCount=1`: Bias/Scale是1D向量，单块搬运
- `blockLen`: 按当前处理的Co数量计算，动态变化
- `srcStride=0`: GM上连续存储，无需stride
- `dstStride=0`: UB上连续存储，无需stride

#### 4.1.3 偏移计算公式

```cpp
srcOffset = nBL1Iter * nBL1 + nL0Iter * nL0
```

**解读**:
- `nBL1Iter`: L1上N方向大块迭代索引
- `nBL1`: L1上N方向大块大小
- `nL0Iter`: L0上N方向小块迭代索引
- `nL0`: L0上N方向小块大小
- **总偏移**: 当前处理的Co通道起始位置

#### 4.1.4 Bias类型转换处理

| Bias类型 | 处理流程 | Buffer使用 | Cast参数 |
|----------|---------|------------|----------|
| float | GM→biasB32UbBuf | 1个buffer | 无需Cast |
| half | GM→biasB16UbBuf→Cast→biasB32UbBuf | 2个buffer | CAST_NONE |
| bfloat16 | GM→biasB16UbBuf→Cast→biasB32UbBuf | 2个buffer | CAST_NONE |

**Cast参数说明**:
- `RoundMode::CAST_NONE`: 不做舍入，直接转换
- `currentNUb`: 转换元素数量

---

### 4.2 L0C搬运到UB

**代码位置**: `conv3d_v2_instr_dequant_impl.h:50-90`

#### 4.2.1 完整搬运流程

```cpp
__aicore__ inline void CopyOut()
{
    // Step 1: 设置Fixpipe基础参数
    fixpipeParams.srcStride = self_->ctx.currentML0Align;
    fixpipeParams.nSize = self_->ctx.currentNL0Align;
    fixpipeParams.dstStride = self_->ctx.convTiling->nUB;
    fixpipeParams.ndNum = 1;
    fixpipeParams.quantPre = QuantMode_t::NoQuant;

    // Step 2: 计算M方向分块迭代参数
    if constexpr (Intf::outputOrder == M_MODE) {
        maxMIter = CeilDiv(currentML0, mUB) - 1;
        mUbTail = currentML0 % mUB;
    } else {  // HW_MODE
        maxWoUbLoopTimes = CeilDiv(currentWoL0, mUB);
        maxMIter = maxWoUbLoopTimes * currentHoL0 - 1;
        mUbTail = currentWoL0 % mUB;
    }
    mUbTail = mUbTail == 0 ? mUB : mUbTail;

    // Step 3: 分块搬运循环
    uint32_t srcOffset = 0;
    for (uint32_t mIter = 0; mIter <= maxMIter; ++mIter) {
        if constexpr (Intf::outputOrder == M_MODE) {
            self_->ctx.currentMUb = mIter == maxMIter ? mUbTail : mUB;
        } else {
            woUbIter = mIter % maxWoUbLoopTimes;
            self_->ctx.currentMUb = woUbIter == maxWoUbIter ? mUbTail : mUB;
            srcOffset = woUbIter * mStride + 
                       (mIter / maxWoUbLoopTimes) * currentWoL0 * BLOCK_L0_N;
        }
        
        fixpipeParams.mSize = self_->ctx.currentMUb;
        fixpipeParams.subBlockId = subBlockId;

        // Step 4: 同步等待 + Fixpipe执行 + 同步设置
        CrossCoreWaitFlag<CV_ENHANCE_MODE, PIPE_FIX>(
            subBlockId * VEC_ID_MAX + CV_SYNC_ID_MTE3_FIXP);
        
        Fixpipe<typename Intf::L0cT, typename Intf::L0cT, CFG_ROW_MAJOR_UB>(
            self_->ctx.mmadResUbTensor,
            self_->ctx.cl0[srcOffset],
            fixpipeParams);
        
        CrossCoreSetFlag<CV_ENHANCE_MODE, PIPE_FIX>(
            subBlockId * VEC_ID_MAX + CV_SYNC_ID_FIXP_V);

        subBlockId ^= 1;  // ping-pong切换
        
        if constexpr (Intf::outputOrder == M_MODE) {
            srcOffset += mStride;
        }
    }
}
```

#### 4.2.2 Fixpipe参数详解

| 参数 | 计算公式 | 含义 |
|------|----------|------|
| `srcStride` | currentML0Align | L0C源数据M方向stride（对齐后） |
| `dstStride` | nUB | UB目标N方向stride（buffer大小） |
| `mSize` | currentMUb | 当前M维度大小（动态更新） |
| `nSize` | currentNL0Align | N维度大小（对齐到16） |
| `ndNum` | 1 | ND数据块数量（单块） |
| `quantPre` | NoQuant | 量化模式（无量化） |
| `subBlockId` | 0/1交替 | 子块ID（双核ping-pong） |

**参数深度解读**:

**srcStride (L0C stride)**:
- 表示L0C上M方向相邻数据的stride
- `currentML0Align`: 当前L0上M维度大小，对齐到16
- Fractal格式下，stride以block为单位

**dstStride (UB stride)**:
- 表示UB上相邻行之间的stride
- `nUB`: UB上N方向buffer大小
- RowMajor格式下，stride为每行元素数

**mSize (M维度)**:
- 每次搬运的M维度大小
- 动态变化：常规块=mUB，尾块=mUbTail
- 分块搬运，避免一次性搬运过大数据

**nSize (N维度)**:
- 每次搬运的N维度大小
- 固定为`currentNL0Align`，对齐到BLOCK_L0_N=16
- 与Co维度对应

#### 4.2.3 L0C内存布局与偏移计算

**Fractal格式示例**:
```
L0C布局: [M/16, N/16, 16, 16]
         外层M块  外层N块  内层M 内层N

假设: M=32, N=32, mUB=16
      [2, 2, 16, 16]
      
      Block排列:
      ┌──────────┬──────────┐
      │ Block0   │ Block1   │  外层M=0
      │ (0,0)    │ (0,1)    │
      ├──────────┼──────────┤
      │ Block2   │ Block3   │  外层M=1
      │ (1,0)    │ (1,1)    │
      └──────────┴──────────┘
      
      mStride = mUB * 16 = 16 * 16 = 256 (跳过16个block)
```

**偏移计算**:

**M_MODE**:
```cpp
srcOffset = mIter * mStride
// mIter: M方向迭代索引
// mStride: 跳过mUB个block
```

**HW_MODE**:
```cpp
srcOffset = woUbIter * mStride + hoUbIter * currentWoL0 * BLOCK_L0_N
// woUbIter: W方向UB迭代索引 (mIter % maxWoUbLoopTimes)
// hoUbIter: H方向迭代索引 (mIter / maxWoUbLoopTimes)
// currentWoL0: 当前L0上W维度大小
// BLOCK_L0_N = 16
```

**关键理解**:
- M_MODE: L0C按M方向线性排列，偏移简单累加
- HW_MODE: L0C按H*W排列，需分解为H和W两个维度的偏移

#### 4.2.4 分块搬运策略

| 模式 | 迭代次数计算 | 尾块处理 |
|------|-------------|----------|
| M_MODE | maxMIter = CeilDiv(currentML0, mUB) - 1 | mUbTail = currentML0 % mUB |
| HW_MODE | maxMIter = CeilDiv(currentWoL0, mUB) * currentHoL0 - 1 | mUbTail = currentWoL0 % mUB |

**搬运逻辑**:
```
for mIter in [0, maxMIter]:
    currentMUb = (mIter == maxMIter) ? mUbTail : mUB
    Fixpipe搬运currentMUb * currentNL0数据
```

---

### 4.3 UB搬运到GM

**代码位置**: `conv3d_v2_instr_dequant_impl.h:243-284`

#### 4.3.1 完整搬运流程

```cpp
__aicore__ inline void CopyUB2GM()
{
    // Step 1: 设置DataCopy参数
    copyParams.blockCount = self_->ctx.currentMUb;
    copyParams.blockLen = self_->ctx.currentNUb * Intf::sizeOfOutput;
    copyParams.srcStride = (nUB - currentNL0Align) / blockSize;
    copyParams.dstStride = (orgCo - currentNUb) * Intf::sizeOfOutput;

    // Step 2: 计算GM目标地址偏移
    uint64_t dstOffset = 
        batchIter * outputOneBatchSize +
        dOutIter * doStride +
        nBL1Iter * nBL1 + nL0Iter * nL0;

    // Step 3: 根据模式添加H/W偏移
    if constexpr (Intf::outputOrder == M_MODE) {
        dstOffset += 
            mUbIter * mUB * orgCo +
            (mAL1Iter * mAL1 + mL0Iter * mL0) * orgCo;
    } else {
        uint64_t offsetH = hoAL1Iter * hoL1 + hoL0Iter * hoL0;
        uint64_t offsetW = woAL1Iter * woL1 + woL0Iter * woL0;
        dstOffset += offsetH * orgWo * orgCo + offsetW * orgCo;
        
        uint32_t woUbIter = mUbIter % l0C2UbLoopWo;
        uint32_t hoUbIter = mUbIter / l0C2UbLoopWo;
        dstOffset += hoUbIter * orgWo * orgCo + woUbIter * mUB * orgCo;
    }

    // Step 4: V->MTE3同步 + DataCopy执行
    event_t eventId = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    
    DataCopyPad<typename Intf::OutputT>(
        outputGm[dstOffset],
        self_->ctx.outputResUbTensor,
        copyParams);
}
```

#### 4.3.2 DataCopyPad参数详解

| 参数 | 计算公式 | 含义 |
|------|----------|------|
| `blockCount` | currentMUb | M方向数据块数量（行数） |
| `blockLen` | currentNUb * sizeOfOutput | 每块数据长度（字节） |
| `srcStride` | (nUB - currentNL0Align) / blockSize | UB源stride（跳过padding） |
| `dstStride` | (orgCo - currentNUb) * sizeOfOutput | GM目标stride（跳过padding） |

**参数深度解读**:

**blockCount (行数)**:
- 表示搬运的行数（M方向）
- `currentMUb`: 当前UB上的M维度大小
- 每行对应一个数据块

**blockLen (每行长度)**:
- 表示每行的数据长度（字节）
- `currentNUb`: 当前处理的Co数量
- `sizeOfOutput`: 输出元素大小（2 for half, 4 for float）

**srcStride (UB stride)**:
- 表示UB上跳过的padding数据
- `nUB`: UB buffer总大小（对齐到16）
- `currentNL0Align`: 实际数据大小（对齐）
- `blockSize = C0_SIZE / sizeOfOutput = 32/2 = 16` (half输出)
- **stride单位**: block数量（DataCopy特性）

**dstStride (GM stride)**:
- 表示GM上跳过的padding通道
- `orgCo`: 输出总通道数
- `currentNUb`: 当前处理的通道数
- **stride单位**: 字节数

**stride计算示例**:
```
假设: nUB=16, currentNL0Align=16, orgCo=64, currentNUb=16, sizeOfOutput=2

srcStride = (16 - 16) / 16 = 0  (无padding，stride=0)
dstStride = (64 - 16) * 2 = 96 bytes (跳过48个通道)
```

#### 4.3.3 GM地址偏移计算公式

**基础偏移**:
```cpp
dstOffset = batchIter * outputOneBatchSize  // Batch维度
          + dOutIter * doStride              // D维度
          + nBL1Iter * nBL1                  // Co大块偏移
          + nL0Iter * nL0                    // Co小块偏移
```

**参数说明**:
- `outputOneBatchSize = orgCo * orgHo * orgWo * orgDo`: 单batch数据量
- `doStride = orgHo * orgWo * orgCo`: D方向stride

**M_MODE额外偏移**:
```cpp
dstOffset += mUbIter * mUB * orgCo              // UB分块偏移
          + (mAL1Iter * mAL1 + mL0Iter * mL0) * orgCo  // L1/L0分块偏移
```

**HW_MODE额外偏移**:
```cpp
offsetH = hoAL1Iter * hoL1 + hoL0Iter * hoL0
offsetW = woAL1Iter * woL1 + woL0Iter * woL0
dstOffset += offsetH * orgWo * orgCo + offsetW * orgCo
          + hoUbIter * orgWo * orgCo + woUbIter * mUB * orgCo
```

**参数说明**:
- `hoAL1Iter`: L1上H迭代索引
- `hoL1`: L1上H块大小
- `hoL0Iter`: L0上H迭代索引
- `hoL0`: L0上H块大小
- `woAL1Iter/woAL1/woL0Iter/woL0`: W方向对应参数
- `hoUbIter = mUbIter / l0C2UbLoopWo`: UB上H迭代
- `woUbIter = mUbIter % l0C2UbLoopWo`: UB上W迭代

---

## 5. UB计算流程详解

**代码位置**: `conv3d_v2_instr_dequant_impl.h:179-214`

### 5.1 完整计算流程

```cpp
__aicore__ inline void DeQuantCalc()
{
    // ========== Phase 1: Cast升维 (int32 -> float) ==========
    Cast<float, typename Intf::L0cT>(
        ubCalcTensor,
        self_->ctx.mmadResUbTensor,
        RoundMode::CAST_RINT,
        calcCount);

    event_t eventId = static_cast<event_t>(self_->ctx.pipe.FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
    PipeBarrier<PIPE_V>();

    // ========== Phase 2: 分块计算准备 ==========
    uint32_t maxMIter = CeilDiv(currentMUb, UB_MAX_REPEAT_TIMES) - 1;
    uint32_t maxNIter = CeilDiv(currentNUb, UB_CALC_ONE_REPEAT) - 1;
    
    uint32_t repeatTimeTail = currentMUb % UB_MAX_REPEAT_TIMES;
    repeatTimeTail = repeatTimeTail == 0 ? UB_MAX_REPEAT_TIMES : repeatTimeTail;
    uint32_t calcCountTail = currentNUb % UB_CALC_ONE_REPEAT;
    calcCountTail = calcCountTail == 0 ? UB_CALC_ONE_REPEAT : calcCountTail;

    // ========== Phase 3: 分块计算循环 (Mul + Add) ==========
    for (uint32_t mIter = 0; mIter <= maxMIter; ++mIter) {
        uint32_t repeatTime = mIter == maxMIter ? repeatTimeTail : UB_MAX_REPEAT_TIMES;
        uint32_t mOffset = mIter * UB_MAX_REPEAT_TIMES * nUB;
        
        for (uint32_t nIter = 0; nIter <= maxNIter; ++nIter) {
            uint32_t calcCount = nIter == maxNIter ? calcCountTail : UB_CALC_ONE_REPEAT;
            uint32_t nOffset = nIter * UB_CALC_ONE_REPEAT;
            uint32_t offset = mOffset + nOffset;

            Mul<float>(
                ubCalcTensor[offset],
                ubCalcTensor[offset],
                self_->ctx.scaleTensor[nOffset],
                calcCount, repeatTime, repeatParams);
            PipeBarrier<PIPE_V>();

            Add<float>(
                ubCalcTensor[offset],
                ubCalcTensor[offset],
                self_->ctx.biasB32Tensor[nOffset],
                calcCount, repeatTime, repeatParams);
        }
    }

    // ========== Phase 4: Cast降维 (float -> half) ==========
    PipeBarrier<PIPE_V>();
    Cast<typename Intf::OutputT, float>(
        self_->ctx.outputResUbTensor,
        ubCalcTensor,
        RoundMode::CAST_RINT,
        calcCount);
}
```

### 5.2 计算步骤详解

| 步骤 | 操作 | API | 参数 | 说明 |
|------|------|-----|------|------|
| 1 | Cast升维 | Cast<float, int32> | CAST_RINT, calcCount | int32转float，四舍五入 |
| 2 | Scale乘法 | Mul<float> | 分块，广播 | 反量化乘法 |
| 3 | Bias加法 | Add<float> | 分块，广播 | 偏置校正 |
| 4 | Cast降维 | Cast<half, float> | CAST_RINT, calcCount | float转half，四舍五入 |

**Cast参数说明**:
- `RoundMode::CAST_RINT`: 四舍五入舍入模式
- `calcCount`: 总元素数 = mUB * nUB

### 5.3 Repeat参数详解

**参数设置** (SetParams):
```cpp
uint32_t repStride = nUB / COUNT_ONE_BLK_B32;  // nUB / 8

repeatParams.dstBlkStride = 1;
repeatParams.src0BlkStride = 1;
repeatParams.src1BlkStride = 1;
repeatParams.dstRepStride = repStride;
repeatParams.src0RepStride = repStride;
repeatParams.src1RepStride = 0;  // Scale/Bias广播
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `dstBlkStride` | 1 | 目标block stride（连续） |
| `src0BlkStride` | 1 | 源0 block stride（连续） |
| `src1BlkStride` | 1 | 源1 block stride（连续） |
| `dstRepStride` | nUB/8 | 目标Repeat stride（跳过nUB/8个block） |
| `src0RepStride` | nUB/8 | 源0 Repeat stride（跳过nUB/8个block） |
| `src1RepStride` | 0 | 源1 Repeat stride（广播，无stride） |

**关键理解**:

**BlockStride**:
- 表示相邻block之间的stride
- 1表示连续访问，无间隔

**RepStride**:
- 表示相邻Repeat之间的stride
- `nUB/8`: 跳过nUB/8个block（每个block=8个float元素）
- 对应跳过一整行数据

**src1RepStride=0 (广播机制)**:
- Scale和Bias是1D向量（长度=nUB）
- 通过src1RepStride=0实现N方向广播
- 每次Repeat使用相同的Scale/Bias值
- 所有行共享相同的Scale/Bias参数

### 5.4 分块计算策略

**分块参数**:
```cpp
UB_MAX_REPEAT_TIMES = 255      // API限制，每次最多255次repeat
UB_CALC_ONE_REPEAT = 64        // 每次repeat最多处理64元素
COUNT_ONE_BLK_B32 = 8          // 每个block包含8个float元素
```

**分块逻辑**:
```
M方向分块: maxMIter = CeilDiv(currentMUb, 255) - 1
N方向分块: maxNIter = CeilDiv(currentNUb, 64) - 1

双层循环:
for mIter in [0, maxMIter]:
    repeatTime = (mIter == maxMIter) ? repeatTimeTail : 255
    for nIter in [0, maxNIter]:
        calcCount = (nIter == maxNIter) ? calcCountTail : 64
        Mul(calcCount, repeatTime)
        Add(calcCount, repeatTime)
```

**分块示例**:
```
假设: currentMUb=300, currentNUb=100

M方向: maxMIter = CeilDiv(300, 255) - 1 = 1
       repeatTimeTail = 300 % 255 = 45
       
N方向: maxNIter = CeilDiv(100, 64) - 1 = 1
       calcCountTail = 100 % 64 = 36

循环:
  mIter=0: repeatTime=255
    nIter=0: calcCount=64, Mul+Add 255次，每次64元素
    nIter=1: calcCount=36, Mul+Add 255次，每次36元素
  mIter=1: repeatTime=45
    nIter=0: calcCount=64, Mul+Add 45次，每次64元素
    nIter=1: calcCount=36, Mul+Add 45次，每次36元素

总计: 300行 * 100列 = 30000元素
```

---

## 6. 同步机制

### 6.1 CrossCore同步流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    DeQuantVecImpl 主循环                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  [vecId=0, isFirstIterate]                                   │
│    CrossCoreSetFlag<PIPE_MTE3>(CV_SYNC_ID_MTE3_FIXP)         │
│         ↓ (通知AIC侧Fixpipe可以开始)                           │
│                                                               │
│  [AIC侧 - Fixpipe线程]                                        │
│    CopyOut():                                                 │
│      CrossCoreWaitFlag<PIPE_FIX>(CV_SYNC_ID_MTE3_FIXP)       │
│         ↓ (等待MTE3信号)                                       │
│      Fixpipe执行 L0C→UB                                        │
│      CrossCoreSetFlag<PIPE_FIX>(CV_SYNC_ID_FIXP_V)           │
│         ↓ (通知AIV侧Vector可以开始)                            │
│                                                               │
│  [AIV侧 - Vector线程]                                         │
│    DeQuantCalc():                                             │
│      CrossCoreWaitFlag<PIPE_V>(CV_SYNC_ID_FIXP_V)            │
│         ↓ (等待Fixpipe完成)                                    │
│      Cast/Mul/Add计算                                          │
│                                                               │
│    CopyUB2GM():                                               │
│      DataCopyPad UB→GM                                         │
│                                                               │
│    if (fixpTimes < fixpTimesTotal):                          │
│      CrossCoreSetFlag<PIPE_MTE3>(CV_SYNC_ID_MTE3_FIXP)       │
│         ↓ (准备下一次Fixpipe)                                  │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 6.2 同步ID定义

```cpp
const static uint8_t CV_SYNC_ID_MTE3_FIXP = 0;  // MTE3 -> Fixpipe同步
const static uint8_t CV_SYNC_ID_FIXP_V = 1;     // Fixpipe -> V同步
const static uint8_t VEC_ID_MAX = 16;           // Vector ID最大值
```

### 6.3 HardEvent同步

| 事件 | 使用位置 | 含义 |
|------|---------|------|
| `V_MTE2` | LoadParams | V完成后MTE2可搬运Scale/Bias |
| `MTE2_V` | LoadParams | MTE2搬运完成后V可Cast |
| `V_MTE3` | CopyUB2GM | V计算完成后MTE3可搬出 |

### 6.4 PipeBarrier同步点

| 位置 | 代码行 | 作用 |
|------|--------|------|
| Cast升维后 | 186 | 等待Cast完成，确保数据可用 |
| Mul后 | 205 | 确保乘法完成再执行加法 |
| Cast降维前 | 211 | 确保所有计算完成 |

---

## 7. 迭代策略

### 7.1 ping-pong双缓冲机制

**实现代码**:
```cpp
self->ctx.pingPongFlag ^= 1;  // 每次迭代切换

if (self->ctx.pingPongFlag != self->ctx.vecId) {
    continue;  // 根据vecId过滤，实现双核交替处理
}
```

**机制说明**:
- `pingPongFlag`: 每迭代切换一次(0→1→0→...)
- `vecId`: 由GetSubBlockIdx()获取(0或1)
- **双核交替**: 只有pingPongFlag==vecId时才执行计算
- **目的**: 提高吞吐，两个Vector核交替处理不同数据块

### 7.2 M_MODE迭代

**迭代顺序** (iterateMFirst):
```
mL0Iter → nL0Iter → mAL1Iter → dOutIter → batchIter → nBL1Iter
```

**UB参数更新**:
```cpp
currentML0 = (mAL1Iter==maxMAL1Iter && mL0Iter==maxML0Iter) ? mAL0Tail : mL0;
l0C2UbLoopM = CeilDiv(currentML0, mUB);
maxMUbIter = l0C2UbLoopM - 1;
mUbTail = currentML0 % mUB;
currentMUb = (mUbIter==maxMUbIter) ? mUbTail : mUB;
```

### 7.3 HW_MODE迭代

**迭代顺序** (iterateMFirst):
```
woL0Iter → hoL0Iter → nL0Iter → woAL1Iter → hoAL1Iter → dOutIter → batchIter → nBL1Iter
```

**UB参数更新**:
```cpp
currentHoL0 = (hoL0Iter==maxHoL0Iter) ? hoL0Tail : hoL0;
currentWoL0 = (woL0Iter==maxWoL0Iter) ? woL0Tail : woL0;
l0C2UbLoopWo = CeilDiv(currentWoL0, mUB);
l0C2UbLoopM = l0C2UbLoopWo * currentHoL0;
maxMUbIter = l0C2UbLoopM - 1;
mUbTail = currentWoL0 % mUB;

woUbIter = mUbIter % l0C2UbLoopWo;
hoUbIter = mUbIter / l0C2UbLoopWo;
currentMUb = (woUbIter==maxWoUbIter) ? mUbTail : mUB;
```

### 7.4 loadParamsFlag更新条件

| 模式 | 条件 | 说明 |
|------|------|------|
| M_FIRST + M_MODE | `isFirstIterate || (mUbIter==0 && mL0Iter==0)` | 首次或N方向切换 |
| M_FIRST + HW_MODE | `isFirstIterate || (mUbIter==0 && hoL0Iter==0 && woL0Iter==0)` | 首次或L0切换 |
| N_FIRST | `isFirstIterate || mUbIter==0` | 首次或新L0块 |

**目的**: Scale/Bias只在需要时重新加载，避免重复搬运。

---

## 8. 关键参数汇总表

### 8.1 Buffer参数

| 参数 | 类型 | 典型值 | 说明 |
|------|------|--------|------|
| `mUB` | uint32_t | 16 | UB上M方向分块大小 |
| `nUB` | uint32_t | 16 | UB上N方向分块大小（对齐到16） |
| `sizeOfL0c` | uint32_t | 4 | L0C元素大小（int32=4字节） |
| `sizeOfScale` | uint32_t | 2 | Scale元素大小（half=2字节） |
| `sizeOfBias` | uint32_t | 2/4 | Bias元素大小（half/float） |
| `sizeOfOutput` | uint32_t | 2/4 | 输出元素大小（half/float） |

### 8.2 搬运参数

#### DataCopyPad参数

| 参数 | Bias搬运 | Scale搬运 | UB→GM搬运 |
|------|----------|-----------|----------|
| `blockCount` | 1 | 1 | currentMUb |
| `blockLen` | currentNUb * sizeOfBias | currentNUb * sizeOfScale | currentNUb * sizeOfOutput |
| `srcStride` | 0 | 0 | (nUB - currentNL0Align) / blockSize |
| `dstStride` | 0 | 0 | (orgCo - currentNUb) * sizeOfOutput |

#### Fixpipe参数

| 参数 | 值/公式 | 说明 |
|------|----------|------|
| `srcStride` | currentML0Align | L0C M方向stride |
| `dstStride` | nUB | UB N方向stride |
| `mSize` | currentMUb | 当前M大小（动态） |
| `nSize` | currentNL0Align | N大小（对齐到16） |
| `ndNum` | 1 | ND块数量 |
| `quantPre` | NoQuant | 无量化 |

### 8.3 计算参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `UB_MAX_REPEAT_TIMES` | 255 | API限制，每次最多255次repeat |
| `UB_CALC_ONE_REPEAT` | 64 | 每次repeat最多64元素 |
| `COUNT_ONE_BLK_B32` | 8 | 每个block包含8个float元素 |
| `C0_SIZE` | 32 | C0大小（32字节） |
| `BLOCK_L0_N` | 16 | L0C N方向block大小 |

### 8.4 Repeat参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `dstBlkStride` | 1 | 目标block stride |
| `src0BlkStride` | 1 | 源0 block stride |
| `src1BlkStride` | 1 | 源1 block stride |
| `dstRepStride` | nUB/8 | 目标Repeat stride |
| `src0RepStride` | nUB/8 | 源0 Repeat stride |
| `src1RepStride` | 0 | 源1 Repeat stride（广播） |

---

## 附录：关键代码位置索引

| 功能 | 文件 | 函数/类 | 行号 |
|------|------|---------|------|
| Buffer初始化 | conv3d_v2_dequant_impl.h | DeQuantInitBuf | 57-76 |
| 主循环 | conv3d_v2_dequant_impl.h | DeQuantVecImpl | 211-255 |
| Bias搬运 | conv3d_v2_instr_dequant_impl.h | DeQuantLoadParamsTools::LoadParams | 124-147 |
| L0C搬运 | conv3d_v2_instr_dequant_impl.h | DeQuantL0C2UBTools::CopyOut | 50-90 |
| UB计算 | conv3d_v2_instr_dequant_impl.h | DeQuantCalcTools::DeQuantCalc | 179-214 |
| UB→GM搬运 | conv3d_v2_instr_dequant_impl.h | DeQuantUB2GMTools::CopyUB2GM | 243-284 |

---

**文档版本**: v1.0  
**最后更新**: 2025-01  
**适用芯片**: Ascend arch35 (A3)  
**CANN版本**: 8.5.0