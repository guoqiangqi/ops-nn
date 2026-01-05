# GroupNormGrad LargeCG 设计文档

## 目录
1. [概述](#1-概述)
2. [整体设计思路](#2-整体设计思路)
3. [三阶段流水线架构](#3-三阶段流水线架构)
4. [UB分配设计](#4-ub分配设计)
5. [Workspace布局](#5-workspace布局)
6. [关键实现细节](#6-关键实现细节)
7. [输入输出张量形状](#7-输入输出张量形状)
8. [设计亮点](#8-设计亮点)
9. [代码实现](#9-代码实现)

---

## 1. 概述

### 1.1 背景
GroupNormGrad算子用于计算Group Normalization的反向梯度。当每个group的channel数（CPerG）超过8000时，无法一次性加载到Unified Buffer（UB），需要采用分块策略处理。

### 1.2 核心约束
- **CPerG > 8000**: 每个group的channel数超过8000
- **三阶段流水线**: Stage 1 → Stage 2 → Stage 3
- **分块处理**: 每次处理K个channel，需要循环遍历

### 1.3 目标
- 高效处理大channel场景（CPerG > 8000）
- 充分利用UB容量
- 优化内存访问模式
- 支持多核并行计算

---

## 2. 整体设计思路

### 2.1 计算公式回顾

GroupNormGrad的核心计算公式：

```
dbeta = reduceSum(dy)                    # 在H*W维度
ds = reduceSum(x * dy)                   # 在H*W维度
dgamma = (ds - dbeta * mean) * rstd     # 每个channel

sum1 = reduceSum(ds * gamma)             # 在C维度
sum2 = reduceSum(dbeta * gamma)          # 在C维度

C2 = (sum2 * mean - sum1) * rstd³ / (C_G * H*W)
C3 = -C2 * mean - sum2 * rstd / (C_G * H*W)

dx = dy * rstd * gamma + x * C2 + C3
```

### 2.2 分块策略

由于CPerG > 8000，无法一次性加载到UB，采用以下分块策略：

```
C_G = C / G  # 每个group的channel数
K = UB一次能处理的channel数
BlockIter = ceil(C_G / K)  # 需要的块迭代次数
```

**分块示例**（C_G = 24000, K = 8000）:
```
Block 0: channels [0, 7999]
Block 1: channels [8000, 15999]
Block 2: channels [16000, 23999]
```

### 2.3 三阶段设计

```
Stage 1: 计算dbeta、ds、dgamma和sum1/sum2
  ↓
Stage 2: 在N维度归约（仅N>2时）
  ↓
Stage 3: 计算dx（如果需要）
```

---

## 3. 三阶段流水线架构

### 3.1 Stage 1: 计算中间结果

**目标**: 计算每个group的dbeta、ds、dgamma和sum1/sum2

**流程**:
```
外层循环: 遍历分配给该core的task（每个task对应一个group）
  ├─ 初始化sum1=0, sum2=0
  ├─ 加载mean, rstd（标量）
  ├─ 内层循环: 遍历C_G的每个块（每块K个channel）
  │   ├─ 加载x, dy [K * HxW]
  │   ├─ 计算dbeta = reduceSum(dy, HxW) → [K]
  │   ├─ 计算ds = reduceSum(x * dy, HxW) → [K]
  │   ├─ 计算dgamma = (ds - dbeta * mean) * rstd → [K]
  │   ├─ 加载gamma [K]
  │   ├─ 计算sum1 += reduceSum(ds * gamma, K) → scalar
  │   ├─ 计算sum2 += reduceSum(dbeta * gamma, K) → scalar
  │   ├─ 存储dgamma, dbeta到workspace
  │   └─ 重复直到处理完C_G的所有块
  ├─ 存储sum1, sum2到workspace（标量，注意对齐）
  └─ 重复直到处理完所有task
```

**关键点**:
- sum1和sum2在内层循环中**持续累加**
- 在**所有块处理完成后**存储最终的sum1和sum2
- 每个块的结果立即存储到workspace

### 3.2 Stage 2: N维度归约

**目标**: 将多个N的结果归约到最终的dgamma和dbeta

**触发条件**: N > 2

**流程**:
```
从workspace读取dgammaWorkSpace [N/SPLIT_COUNT, C]
从workspace读取dbetaWorkSpace [N/SPLIT_COUNT, C]

在N维度归约:
  dgamma[c] = sum(dgammaWorkSpace[:, c])
  dbeta[c] = sum(dbetaWorkSpace[:, c])

存储到GM
```

**关键点**:
- 采用[N/SPLIT_COUNT, C]布局，优化内存访问
- 支持多核并行处理不同的split
- 使用原子加（AtomicAdd）避免竞争

### 3.3 Stage 3: 计算dx

**目标**: 计算输入梯度dx

**触发条件**: dxIsRequire = true

**流程**:
```
外层循环: 遍历分配给该core的task（每个task对应一个group）
  ├─ 从workspace加载sum1, sum2（标量）
  ├─ 计算C2 = (sum2 * mean - sum1) * rstd³ / (C_G * HxW)
  ├─ 计算C3 = -C2 * mean - sum2 * rstd / (C_G * HxW)
  ├─ 内层循环: 遍历C_G的每个块（每块T个channel）
  │   ├─ 加载x, dy [T * HxW]
  │   ├─ 加载gamma [T]
  │   ├─ 计算dx = dy * rstd * gamma + x * C2 + C3
  │   ├─ 存储dx到GM
  │   └─ 重复直到处理完C_G的所有块
  └─ 重复直到处理完所有task
```

**关键点**:
- 每个阶段开始时调用`pipe->Reset()`，独立分配UB
- 外层循环遍历task，内层循环分块处理
- 直接存储到GM，不需要workspace

---

## 4. UB分配设计

### 4.1 Stage 1 UB分配

```
┌─────────────────────────────────────────────────────────────┐
│ 临时缓冲区（mean, rstd转换）                               │
│   tempMeanBuf_:  BLOCK_BYTES (32 bytes)                     │
│   tempRstdBuf_:  BLOCK_BYTES (32 bytes)                     │
├─────────────────────────────────────────────────────────────┤
│ 输入队列                                                   │
│   inQueDy_:     DB, K * HxW * sizeof(T)                   │
│   inQueX_:      DB, K * HxW * sizeof(T)                   │
│   inQueGamma_:  1,  K * sizeof(U)                         │
├─────────────────────────────────────────────────────────────┤
│ 输出队列                                                   │
│   outQueDbeta_:   1,  K * sizeof(float)                   │
│   outQueDs_:      1,  K * sizeof(float)                   │
│   outQueDgamma_:  1,  K * sizeof(float)                   │
├─────────────────────────────────────────────────────────────┤
│ 类型转换缓冲区（U为half/bfloat16时）                        │
│   tBufGamma_:   K * sizeof(U)                             │
│   tBufDbeta_:   K * sizeof(U)                             │
└─────────────────────────────────────────────────────────────┘

DB = DOUBLE_BUFFER = 2
```

### 4.2 Stage 1 K值计算

**UB可用空间**:
```cpp
reserveSpace = 2 * BLOCK_BYTES + 4 * K * sizeof(float) + 2 * K * sizeof(U) (U为half/bfloat16)
            = 2 * BLOCK_BYTES + 4 * K * sizeof(float) (U为float)

canUseUbSize = (ubSize - reserveSpace) / DOUBLE_BUFFER
```

**每K的内存需求**:
```cpp
// T=U=float32
memPerK_float32 = 2 * sizeof(float) * 3 + 2 * sizeof(float)  // x,dy,dx + dbeta,ds,dgamma
                 = 24 + 8 = 32 bytes

// T=half, U=float32
memPerK_half_float32 = 2 * sizeof(half) * 2 + 4 * sizeof(float)
                     = 4 + 16 = 20 bytes

// T=U=half/bfloat16
memPerK_half = 2 * sizeof(half) * 2 + 2 * sizeof(float) + 2 * sizeof(half)
              = 4 + 8 + 4 = 16 bytes
```

**K值计算**:
```cpp
// T=U=float32
K_float32 = canUseUbSize / 32

// T=half, U=float32
K_half_float32 = canUseUbSize / 20

// T=U=half/bfloat16
K_half = canUseUbSize / 16

// 最终K需要32字节对齐（BLOCK_BYTES）
K = AlignDown(K, 8)  // 8个float32 = 32 bytes
```

### 4.3 Stage 3 UB分配

```
┌─────────────────────────────────────────────────────────────┐
│ 临时缓冲区（sum1, sum2读取）                            │
│   tempSum1Buf_:  BLOCK_BYTES (32 bytes)                  │
│   tempSum2Buf_:  BLOCK_BYTES (32 bytes)                  │
├─────────────────────────────────────────────────────────────┤
│ 输入队列                                                   │
│   inQueX_:      DB, T * HxW * sizeof(T)                   │
│   inQueDy_:     DB, T * HxW * sizeof(T)                   │
│   inQueGamma_:  1,  T * sizeof(U)                         │
├─────────────────────────────────────────────────────────────┤
│ 输出队列                                                   │
│   outQueDx_:    DB, T * HxW * sizeof(T)                   │
└─────────────────────────────────────────────────────────────┘

T = Stage 3每次处理的channel数
```

### 4.4 Stage 3 T值计算

**UB可用空间**:
```cpp
reserveSpace = 2 * BLOCK_BYTES
canUseUbSize = (ubSize - reserveSpace) / DOUBLE_BUFFER
```

**每T的内存需求**:
```cpp
// T=U=float32
memPerT_float32 = 2 * sizeof(float) * 3  // x,dy,dx
                 = 24 bytes

// T=half, U=float32
memPerT_half_float32 = 2 * sizeof(half) * 2 + 1 * sizeof(float)
                     = 8 + 4 = 12 bytes

// T=U=half/bfloat16
memPerT_half = 2 * sizeof(half) * 3
              = 6 bytes
```

**T值计算**:
```cpp
// T=U=float32
T_float32 = canUseUbSize / 24

// T=half, U=float32
T_half_float32 = canUseUbSize / 12

// T=U=half/bfloat16
T_half = canUseUbSize / 6

// 最终T需要32字节对齐
T = AlignDown(T, 8)  // 8个float32 = 32 bytes
```

---

## 5. Workspace布局

### 5.1 整体布局

```
Workspace布局（Stage 1写入，Stage 2/3读取）:
┌─────────────────────────────────────────────────────────────┐
│ dgammaWorkSpace [N/SPLIT_COUNT, C]                      │
│   每个group的dgamma部分结果                             │
│   offset = (taskIdx / G / SPLIT_COUNT * G + taskIdx % G) * C_G + blockOffset │
├─────────────────────────────────────────────────────────────┤
│ dbetaWorkSpace [N/SPLIT_COUNT, C]                       │
│   每个group的dbeta部分结果                              │
│   offset = dgammaWorkSpaceSize + (taskIdx / G / SPLIT_COUNT * G + taskIdx % G) * C_G + blockOffset │
├─────────────────────────────────────────────────────────────┤
│ sum1WorkSpace [N*G]                                    │
│   每个group的sum1标量（ds * gamma的reduce结果）         │
│   offset = dgammaWorkSpaceSize * 2 + taskIdx              │
├─────────────────────────────────────────────────────────────┤
│ sum2WorkSpace [N*G]                                    │
│   每个group的sum2标量（dbeta * gamma的reduce结果）      │
│   offset = dgammaWorkSpaceSize * 2 + N*G + taskIdx        │
└─────────────────────────────────────────────────────────────┘

totalWorkspaceSize = 2 * (N/SPLIT_COUNT * C * sizeof(float)) + 2 * N*G * sizeof(float)
```

### 5.2 为什么是[N/SPLIT_COUNT, C]？

**SPLIT_COUNT = 2**，这是一个分片策略，用于优化Stage 2的并行计算。

#### 5.2.1 如果是[N, C]布局

```
workspace [N=4, C=8]:
Row 0 (N=0): Group 0 [0-3], Group 1 [4-7]
Row 1 (N=1): Group 0 [0-3], Group 1 [4-7]
Row 2 (N=2): Group 0 [0-3], Group 1 [4-7]
Row 3 (N=3): Group 0 [0-3], Group 1 [4-7]
```

**Stage 2 reduce时**:
```cpp
for (int c = 0; c < C; c++) {
    dgamma[c] = workspace[0][c] + workspace[1][c] + workspace[2][c] + workspace[3][c];
}
```

**问题**:
- ❌ 内存访问不连续（跨行访问）
- ❌ 无法并行处理
- ❌ 访问效率低

#### 5.2.2 [N/SPLIT_COUNT, C]布局的优势

```
workspace [N/SPLIT_COUNT=2, C=8]:
Split 0 (taskIdx/G < 2):
  Group 0: channels [0-3]  ← taskIdx 0, 2
  Group 1: channels [4-7]  ← taskIdx 1, 3

Split 1 (taskIdx/G >= 2):
  Group 0: channels [0-3]  ← taskIdx 4, 6
  Group 1: channels [4-7]  ← taskIdx 5, 7
```

**优势**:
- ✅ **内存访问连续**: 每个split的数据在内存中连续存储
- ✅ **并行优化**: Split 0和Split 1可以并行处理
- ✅ **减少reduce次数**: 从N次reduce减少到N/SPLIT_COUNT次
- ✅ **符合硬件特性**: 充分利用AscendC的并行计算能力

### 5.3 Workspace写入示例

**示例**（N=4, G=2, C=8, C_G=4, SPLIT_COUNT=2）:

| taskIdx | taskIdx/G | (taskIdx/G)/SPLIT_COUNT | taskIdx%G | cIdx计算 | cIdx值 |
|---------|-----------|------------------------|-----------|----------|---------|
| 0 | 0 | 0 | 0 | (0*2+0)*4+0 | 0 |
| 1 | 0 | 0 | 1 | (0*2+1)*4+0 | 4 |
| 2 | 1 | 0 | 0 | (0*2+0)*4+0 | 0 |
| 3 | 1 | 0 | 1 | (0*2+1)*4+0 | 4 |
| 4 | 2 | 1 | 0 | (1*2+0)*4+0 | 8 |
| 5 | 2 | 1 | 1 | (1*2+1)*4+0 | 12 |
| 6 | 3 | 1 | 0 | (1*2+0)*4+0 | 8 |
| 7 | 3 | 1 | 1 | (1*2+1)*4+0 | 12 |

**Stage 1写入**:
```
dgammaWorkSpace [2, 8]:
  Split 0: [0-3] ← task 0,2; [4-7] ← task 1,3
  Split 1: [0-3] ← task 4,6; [4-7] ← task 5,7
```

**Stage 2 reduce**:
```
dgamma[0] = dgammaWorkSpace[0][0] + dgammaWorkSpace[1][0]
dgamma[1] = dgammaWorkSpace[0][1] + dgammaWorkSpace[1][1]
...
```

---

## 6. 关键实现细节

### 6.1 sum1和sum2的累加与存储

#### 6.1.1 问题分析

**错误实现**:
```cpp
for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
    // ... 计算并累加sum1, sum2 ...
    if (blockOffset == 0) {
        StoreSum1Sum2(taskIdx, sum1, sum2);  // 只在第一个块存储
    }
}
```

**问题**:
- ❌ 只有第一个块的sum1和sum2被存储
- ❌ 后续块的累加结果全部丢失
- ❌ Stage 3读取到不完整的结果

#### 6.1.2 正确实现

**方案2（采用）**:
```cpp
float sum1 = 0.0f;
float sum2 = 0.0f;

for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
    // ... 计算并累加sum1, sum2 ...
    sum1 += reduceSum(ds * gamma);
    sum2 += reduceSum(dbeta * gamma);
}

// 在所有块处理完成后，存储最终的sum1和sum2
StoreSum1Sum2(taskIdx, sum1, sum2);
```

**优势**:
- ✅ sum1和sum2包含所有块的贡献
- ✅ Stage 3读取到完整的结果
- ✅ 逻辑清晰，易于维护

### 6.2 每个阶段独立UB分配

**原则**: 每个阶段开始时调用`pipe->Reset()`，独立设计tiling

**实现**:
```cpp
void Process() {
    Stage1Process();  // Stage 1使用InitStage1Buffer分配UB

    SyncAll();  // 等待所有core完成Stage 1

    if (N_ > 2) {
        Stage2Process();  // Stage 2独立分配UB
    }

    if (dxIsRequire_) {
        pipe->Reset();  // 重置UB
        SyncAll();
        InitStage3Buffer();  // Stage 3独立分配UB
        Stage3Process();
    }
}
```

**优势**:
- ✅ 避免UB冲突
- ✅ 每个阶段可以独立优化
- ✅ 提高内存利用率

### 6.3 字节对齐

**要求**: 所有内存分配都需要32字节对齐（BLOCK_BYTES）

**实现**:
```cpp
// K值对齐
K = AlignDown(K, 8);  // 8个float32 = 32 bytes

// 标量存储对齐
LocalTensor<float> sum1Tensor = tempMeanBuf_.Get<float>();  // BLOCK_BYTES
sum1Tensor.SetValue(0, sum1);
DataCopyPad(sum1WorkSpace_[taskIdx], sum1Tensor, copyParams);
```

**重要性**:
- ✅ 避免访问错误
- ✅ 提高内存访问效率
- ✅ 符合硬件要求

### 6.4 向量化计算

**使用`__VEC_SCOPE__`和向量寄存器**:
```cpp
__VEC_SCOPE__
{
    RegTensor<float> vregSum1;
    RegTensor<float> vregSum2;
    MaskReg preg;
    uint32_t sreg = curK;
    uint32_t sregvl = VecLen_;
    uint16_t repeatTimes = CeilDiv(curK, sregvl);

    Duplicate(vregSum1, 0.0f, CreateMask<float, MaskPattern::ALL>());
    Duplicate(vregSum2, 0.0f, CreateMask<float, MaskPattern::ALL>());

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        preg = UpdateMask<float>(sreg);
        DataCopy(vregDs, ubDs + i * sregvl);
        DataCopy(vregDbeta, ubDbeta + i * sregvl);
        DataCopy(vregGamma, ubGamma + i * sregvl);

        RegTensor<float> temp1;
        RegTensor<float> temp2;
        Mul(temp1, vregDs, vregGamma, preg);
        Mul(temp2, vregDbeta, vregGamma, preg);
        Add(vregSum1, vregSum1, temp1, preg);
        Add(vregSum2, vregSum2, temp2, preg);
    }

    ReduceSum(vregSum1, vregSum1, CreateMask<float, MaskPattern::ALL>());
    ReduceSum(vregSum2, vregSum2, CreateMask<float, MaskPattern::ALL>());
}
```

**优势**:
- ✅ 提高计算效率
- ✅ 充分利用向量单元
- ✅ 减少循环次数

### 6.5 原子操作

**Stage 1写入workspace时使用原子加**:
```cpp
SetAtomicAdd<float>();
DataCopyPad(dgammaWorkSpace_[cIdx], dgammaTensor, copyParams);
DataCopyPad(dbetaWorkspace_[cIdx], dbetaTensor, copyParams);
SetAtomicNone();
```

**重要性**:
- ✅ 避免多核竞争
- ✅ 保证数据一致性
- ✅ 支持并行写入

---

## 7. 输入输出张量形状

### 7.1 张量形状表

| 张量 | 形状 | 说明 |
|------|------|------|
| dy | [N, C, H, W] | 输入梯度 |
| x | [N, C, H, W] | 前向输入 |
| mean | [N*G] | 前向计算的均值 |
| rstd | [N*G] | 前向计算的逆标准差 |
| gamma | [C] | 缩放参数 |
| dx | [N, C, H, W] | 输出梯度 |
| dgamma | [C] | gamma梯度 |
| dbeta | [C] | beta梯度 |

### 7.2 关键参数

| 参数 | 计算公式 | 说明 |
|------|----------|------|
| C_G_ | C_ / G_ | 每个group的channel数 |
| eleNumPerG_ | C_G_ * HxW_ | 每个group的元素数 |
| eleNumPerC_ | HxW_ | 每个channel的元素数 |
| mode1UbCapCNum | K | UB一次能处理的channel数 |
| stage1BlockIter | (C_G_ + K - 1) / K | Stage 1的块迭代次数 |
| stage3BlockIter | (C_G_ + T - 1) / T | Stage 3的块迭代次数 |

### 7.3 数据布局

**输入张量布局**（NCHW格式）:
```
dy [N, C, H, W]:
  N=0: C=0 [H*W], C=1 [H*W], ..., C=C-1 [H*W]
  N=1: C=0 [H*W], C=1 [H*W], ..., C=C-1 [H*W]
  ...
  N=N-1: C=0 [H*W], C=1 [H*W], ..., C=C-1 [H*W]
```

**输出张量布局**（NCHW格式）:
```
dx [N, C, H, W]:
  N=0: C=0 [H*W], C=1 [H*W], ..., C=C-1 [H*W]
  N=1: C=0 [H*W], C=1 [H*W], ..., C=C-1 [H*W]
  ...
  N=N-1: C=0 [H*W], C=1 [H*W], ..., C=C-1 [H*W]
```

---

## 8. 设计亮点

### 8.1 自适应分块策略

**根据UB容量和数据类型自动计算最优的K值**:
```cpp
// T=U=float32
memPerK_float32 = 32 bytes
K_float32 = AlignDown(canUseUbSize / 32, 8)

// T=half, U=float32
memPerK_half_float32 = 20 bytes
K_half_float32 = AlignDown(canUseUbSize / 20, 8)

// T=U=half/bfloat16
memPerK_half = 16 bytes
K_half = AlignDown(canUseUbSize / 16, 8)
```

**优势**:
- ✅ 充分利用UB容量
- ✅ 适应不同数据类型
- ✅ 自动优化性能

### 8.2 三阶段流水线

**Stage 1、Stage 2、Stage 3分离**:
```
Stage 1: 所有core并行计算中间结果
  ↓
SyncAll: 等待所有core完成
  ↓
Stage 2: 部分core进行归约（N>2时）
  ↓
Stage 3: 所有core计算dx（如果需要）
```

**优势**:
- ✅ 支持多核并行
- ✅ 减少同步开销
- ✅ 提高整体吞吐量

### 8.3 内存复用

**复用base类中的通用函数**:
```cpp
class GroupNormGradLargeCG : public GroupNormGradBase<T, U> {
    // 复用base类中的函数
    this->LoadMeanRstd(taskIdx);
    this->CopyInDyAndX(dyTensor, xTensor, offset, burstLen);
    this->LoadDataToUb(inQueGamma_, tBufGamma_, gammaGm_, channelIdx, curK);
    this->Fp32DgammaDbeta2GM(cIdx, dgammaGm_, dsTensor, dbetaGm_, dbetaTensor, meanScalar_, rstdScalar_);
    this->NonFp32DgammaDbeta2GM(cIdx, dsTensor, dbetaTensor, meanScalar_, rstdScalar_);
    this->StoreDxToGm(outQueDx_, offset, burstLen);
};
```

**优势**:
- ✅ 减少代码重复
- ✅ 提高可维护性
- ✅ 统一接口风格

### 8.4 类型转换优化

**对half/bfloat16类型使用专门的转换缓冲区**:
```cpp
if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
    pipe->InitBuffer(tBufGamma_, kAllocSpaceNum * sizeof(U));
    pipe->InitBuffer(tBufDbeta_, kAllocSpaceNum * sizeof(U));
}

// 类型转换
VFCastT2Float<U>((__ubuf__ float*)localIn.GetPhyAddr(), (__ubuf__ U*)temp.GetPhyAddr(), count, VecLen_);
VFCastFloat2T<U>((__ubuf__ U*)dgammaTemp.GetPhyAddr(), (__ubuf__ float*)dgammaTensor.GetPhyAddr(), count, VecLen_);
```

**优势**:
- ✅ 优化类型转换性能
- ✅ 避免频繁转换
- ✅ 提高计算效率

### 8.5 字节对齐

**严格遵循API的字节对齐要求**:
```cpp
// K值对齐
K = AlignDown(K, 8);  // 8个float32 = 32 bytes

// 标量存储对齐
LocalTensor<float> sum1Tensor = tempMeanBuf_.Get<float>();  // BLOCK_BYTES
DataCopyPad(sum1WorkSpace_[taskIdx], sum1Tensor, copyParams);
```

**重要性**:
- ✅ 避免访问错误
- ✅ 提高内存访问效率
- ✅ 符合硬件要求

### 8.6 Workspace优化

**采用[N/SPLIT_COUNT, C]布局**:
```
优势1: 内存访问连续
优势2: 支持并行处理
优势3: 减少reduce次数
优势4: 符合硬件特性
```

**对比**:
| 布局 | 优势 | 劣势 |
|------|------|------|
| [N, C] | 直观 | 内存访问不连续，Stage 2效率低 |
| [N/SPLIT_COUNT, C] | 内存访问连续，支持并行，减少reduce次数 | 逻辑稍复杂 |

---

## 9. 代码实现

### 9.1 文件结构

```
group_norm_grad_large_cg.h
├── Init()                    // 初始化函数
├── Process()                 // 主处理函数
├── InitStage1Buffer()         // Stage 1 UB分配
├── InitStage3Buffer()         // Stage 3 UB分配
├── Stage1Process()           // Stage 1处理
├── Stage2Process()           // Stage 2处理（复用base类）
├── Stage3Process()           // Stage 3处理
├── Stage1Compute()          // Stage 1核心计算
├── Stage3Compute()          // Stage 3核心计算
├── VFComputeDbetaDsDgamma() // 向量化计算dbeta, ds, dgamma
├── VFComputeDx()           // 向量化计算dx
├── StoreStage1Results()     // 存储Stage 1结果
├── LoadSum1Sum2()         // 加载sum1, sum2
└── StoreSum1Sum2()        // 存储sum1, sum2
```

### 9.2 关键代码片段

#### 9.2.1 Stage 1核心计算

```cpp
void Stage1Compute(int32_t taskIdx) {
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    LoadMeanRstd(taskIdx);

    uint32_t ubLoopCnt = (C_G_ + mode1UbCapCNum_ - 1) / mode1UbCapCNum_;

    for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
        // 加载x, dy
        CopyInDyAndX(dyTensor, xTensor, offset, eleNumPerC_ * curK);

        // 计算dbeta, ds, dgamma
        VFComputeDbetaDsDgamma(xTensor, dyTensor, dbetaTensor, dsTensor, dgammaTensor,
                              meanScalar_, rstdScalar_, curK);

        // 累加sum1, sum2
        sum1 += reduceSum(ds * gamma);
        sum2 += reduceSum(dbeta * gamma);

        // 存储到workspace
        StoreStage1Results(taskIdx, dbetaTensor, dsTensor, dgammaTensor, sum1, sum2, blockOffset);
    }

    // 存储最终的sum1, sum2
    StoreSum1Sum2(taskIdx, sum1, sum2);
}
```

#### 9.2.2 Stage 3核心计算

```cpp
void Stage3Compute(int32_t taskIdx) {
    // 加载sum1, sum2
    LoadSum1Sum2(taskIdx, sum1, sum2);

    // 计算C2, C3
    float s = 1.0f / eleNumPerG_;
    float C2 = (sum2 * meanScalar_ - sum1) * rstdScalar_ * rstdScalar_ * rstdScalar_ * s;
    float C3 = -C2 * meanScalar_ - sum2 * rstdScalar_ * s;

    uint32_t ubLoopCnt = (C_G_ + mode1UbCapCNum_ - 1) / mode1UbCapCNum_;

    for (uint32_t loopIdx = 0; loopIdx < ubLoopCnt; loopIdx++) {
        // 加载x, dy, gamma
        CopyInDyAndX(dyTensor, xTensor, offset, eleNumPerC_ * curT);
        LoadDataToUb(inQueGamma_, tBufGamma_, gammaGm_, channelIdx, curT);

        // 计算dx
        VFComputeDx(dxTensor, xTensor, dyTensor, gammaTensor, C2, C3, curT);

        // 存储到GM
        StoreDxToGm(outQueDx_, offset, eleNumPerC_ * curT);
    }
}
```

### 9.3 Tiling实现

#### 9.3.1 模式选择

```cpp
ge::graphStatus UbTiling() {
    // ... 计算mode0UbCapGNum, mode1UbCapCNum ...

    if (mode0UbCapGNum > 0) {
        modeKey_ = MODE_0;  // g_full_load
    } else if (mode1UbCapCNum > 0) {
        modeKey_ = MODE_1;  // c_full_load
    } else if (CPerG_ > UPPER_CARRYING_LIMIT) {
        modeKey_ = MODE_4;  // large_cg
        return LargeCGUbTiling();
    } else {
        modeKey_ = MODE_2;  // recompute
        return Mode2UbTiling();
    }
}
```

#### 9.3.2 LargeCGUbTiling

```cpp
ge::graphStatus LargeCGUbTiling() {
    // 计算reserveSpace
    uint32_t reserveSpaceForLargeCG = 2 * blockSize_ + 4 * kAllocSpace;
    if (uTypeStr_ == ge::DT_FLOAT16 || uTypeStr_ == ge::DT_BF16) {
        reserveSpaceForLargeCG = 2 * blockSize_ + 4 * kAllocSpace + 2 * kAllocSpace;
    }

    auto canUseUbSize = (ubSize_ - reserveSpaceForLargeCG) / DOUBLE_BUFFER;

    // 计算每K的内存需求
    uint32_t memPerK = 0;
    if (tTypeStr_ == ge::DT_FLOAT && uTypeStr_ == ge::DT_FLOAT) {
        memPerK = 8 * sizeof(float);
    } else if ((tTypeStr_ == ge::DT_FLOAT16 || tTypeStr_ == ge::DT_BF16) && uTypeStr_ == ge::DT_FLOAT) {
        memPerK = 2 * sizeof(float16) + 4 * sizeof(float);
    } else if ((tTypeStr_ == ge::DT_FLOAT16 || tTypeStr_ == ge::DT_BF16) &&
               (uTypeStr_ == ge::DT_FLOAT16 || uTypeStr_ == ge::DT_BF16)) {
        memPerK = 2 * sizeof(float16) + 2 * sizeof(float) + 2 * sizeof(float16);
    }

    // 计算K值
    uint32_t kValue = canUseUbSize / memPerK;
    kValue = (kValue / 8) * 8;  // 32字节对齐

    if (kValue == 0) {
        OP_LOGE(context_->GetNodeName(), "Error:[LargeCGUbTiling] kValue is zero");
        return ge::GRAPH_FAILED;
    }

    mode1UbCapCNum = kValue;
    return ge::GRAPH_SUCCESS;
}
```

#### 9.3.3 Workspace大小计算

```cpp
ge::graphStatus GetWorkspaceSize() {
    if (modeKey_ == MODE_4) {
        // large_cg模式: 需要额外的sum1和sum2空间
        workSpaceSize_ = Ops::Base::CeilDiv(N_, static_cast<int64_t>(SPLIT_COUNT)) * C_;
    } else {
        workSpaceSize_ = Ops::Base::CeilDiv(N_, static_cast<int64_t>(SPLIT_COUNT)) * C_;
    }

    auto workspaces = context_->GetWorkspaceSizes(1);
    auto usrWorkspaceSize = WORKSPACE_COPIES * workSpaceSize_ * FLOAT_DTYPE_BYTES;

    // large_cg模式需要额外的sum1和sum2空间
    if (modeKey_ == MODE_4) {
        usrWorkspaceSize += 2 * N_ * G_ * FLOAT_DTYPE_BYTES;
    }

    workspaces[0] = sysWorkspaceSize_ + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
```

### 9.4 Kernel分支

```cpp
// apt.cpp中的kernel分支
else if (TILING_KEY_IS(LARGE_CG_FLOAT_FLOAT)) {
    GroupNormGradLargeCG<float, float> opFP32Det;
    opFP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
    opFP32Det.Process();
} else if (TILING_KEY_IS(LARGE_CG_HALF_HALF)) {
    GroupNormGradLargeCG<half, half> opFP16Det;
    opFP16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
    opFP16Det.Process();
} else if (TILING_KEY_IS(LARGE_CG_BF16_BF16)) {
    GroupNormGradLargeCG<bfloat16_t, bfloat16_t> opBF16Det;
    opBF16Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
    opBF16Det.Process();
} else if (TILING_KEY_IS(LARGE_CG_HALF_FLOAT)) {
    GroupNormGradLargeCG<half, float> opF16FP32Det;
    opF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
    opF16FP32Det.Process();
} else if (TILING_KEY_IS(LARGE_CG_BF16_FLOAT)) {
    GroupNormGradLargeCG<bfloat16_t, float> opBF16FP32Det;
    opBF16FP32Det.Init(dy, mean, rstd, x, gamma, dx, dgamma, dbeta, usrWorkspace, tiling_data, &pipe);
    opBF16FP32Det.Process();
}
```

---

## 10. 总结

### 10.1 设计要点

1. **自适应分块**: 根据UB容量和数据类型自动计算最优的K值
2. **三阶段流水线**: Stage 1、Stage 2、Stage 3分离，支持多核并行
3. **内存复用**: 复用base类中的通用函数，减少代码重复
4. **类型转换优化**: 对half/bfloat16类型使用专门的转换缓冲区
5. **字节对齐**: 严格遵循API的字节对齐要求，避免访问错误
6. **Workspace优化**: 采用[N/SPLIT_COUNT, C]布局，优化内存访问和并行计算

### 10.2 性能优化

1. **向量化计算**: 使用`__VEC_SCOPE__`和向量寄存器提高计算效率
2. **Double Buffer**: 输入输出队列使用双缓冲提高数据传输效率
3. **并行计算**: 多核并行处理不同的task和split
4. **原子操作**: 使用原子加避免多核竞争
5. **内存访问连续**: 优化workspace布局，提高内存访问效率

### 10.3 适用场景

- ✅ CPerG > 8000的大channel场景
- ✅ 需要高效处理大batch size
- ✅ 需要充分利用多核并行能力
- ✅ 需要优化内存访问模式

### 10.4 扩展性

该设计具有良好的扩展性：
- 可以调整SPLIT_COUNT来优化并行度
- 可以调整K值来适应不同的UB容量
- 可以添加更多的数据类型支持
- 可以进一步优化Stage 2的归约策略

---

## 附录

### A. 参考文档

- AscendC API参考手册
- GroupNormGrad算子规范
- CANN开发指南

### B. 关键常量

```cpp
const uint32_t BLOCK_BYTES = 32;
const uint32_t DOUBLE_BUFFER = 2;
const uint32_t SPLIT_COUNT = 2;
const uint32_t VecLen_ = 256 / sizeof(float);
const int32_t MODE_4 = 500;  // large_cg模式
const int64_t UPPER_CARRYING_LIMIT = 8000;
```

### C. 数据类型支持

| T类型 | U类型 | Tiling Key |
|--------|--------|-------------|
| float | float | LARGE_CG_FLOAT_FLOAT (501) |
| half | half | LARGE_CG_HALF_HALF (502) |
| bfloat16_t | bfloat16_t | LARGE_CG_BF16_BF16 (503) |
| half | float | LARGE_CG_HALF_FLOAT (504) |
| bfloat16_t | float | LARGE_CG_BF16_FLOAT (505) |

---

**文档版本**: 1.0
**最后更新**: 2025-01-03
**作者**: AI Assistant
