

### 3.2.3 TilingKey设计
1. dx模版：
    - DxFullLoad 0
    - DxSplitD 1
2. dgamma模版
    - DgammaFullLoad 0
    - DgammaBigM 1
    - DgammaWithLargeRows 2
3. 量化可选参数
    - WithScalesX 0/1
    - WithZeroPorintX 0/1
    - DivMode 0/1
4. 空Tensor模版

### 3.2.4 模版列表

| 规格 | 应用场景                     | 模版                       | 核间切分                   | 核内切分                              | 备注                        |
| ---- | ---------------------------- | -------------------------- | -------------------------- | ------------------------------------- | --------------------------- |
|      | 整行数据可一次放入UB         | dx 全载模版                | 按行切分为blockFactor      | 根据UB大小将blockFactor切分为ubFactor |                             |
|      | 整行数据不可一次放入UB       | dx split d 模版            | 按行切分为blockFactor      | 逐行处理，沿列切分ubFactorD个元素     |                             |
|      | 整列数据可一次放入UB         | dgamma 全载模版            | 按64列为一块均分到每个核上 | 按64列为一个基本块循环                |                             |
|      | 整列数据无法全载，且row>>col | dgamma big M 模版          | 按行切分为blockFactor      | 先沿M轴按64行切分，再沿N轴切分        |                             |
|      | 整列数据无法全载             | dgamma with large row 模版 | 按64列为一块均分到每个核上 | 根据UB大小沿着M切分为基本块进行循环   |                             |
|      | rows = 0, cols > 0           | 空Tensor模版               | 沿N轴按列分核              | 按colsPerUBDG分块循环填充NaN          | dx无需计算，dgamma填充为NaN |

### 3.2.5 代码结构设计

| 目录                                                                        | 内容                    | 变化点 |
| --------------------------------------------------------------------------- | ----------------------- | ------ |
|                                                                             | aclnn接口               | 新增   |
| norm\rms_norm_grad_quant\op_host\rms_norm_grad_quant_def.cpp                | 算子定义                | 新增   |
| norm\rms_norm_grad_quant\op_host\rms_norm_grad_quant_infershape.cpp         | infershape              | 新增   |
| norm\rms_norm_grad_quant\op_host\rms_norm_grad_quant_tiling.cpp             | Tiling逻辑              | 新增   |
| norm\rms_norm_grad_quant\op_kernel\arch35\rms_norm_grad_quant_tiling_data.h | TilingData结构体        | 新增   |
| norm\rms_norm_grad_quant\op_kernel\arch35\rms_norm_grad_quant_tiling_key.h  | Tilingkey注册           | 新增   |
| norm\rms_norm_grad_quant\op_kernel\rms_norm_grad_quant_apt.cpp              | Kernel入口              | 新增   |
| norm\rms_norm_grad_quant\op_kernel\arch35\rms_norm_grad_quant_dx*.h         | dx quant kernel 实现    | 新增   |
| norm\rms_norm_grad_quant\op_kernel\arch35\rms_norm_grad_quant_dgamma*.h     | dgamma quant kernel实现 | 新增   |

## 3.3 模版设计
### 3.3.1 dx全载模版

#### 3.3.1.1 计算流程图

TO DO

#### 3.3.1.2 Tiling实现设计

##### 3.3.1.2.1 TilingData设计

```cpp
struct RmsNormGradRegbaseDxTilingData {
    uint64_t rows;
    uint64_t cols;
    uint64_t blockFactorDx;
    uint64_t bodyPart;
    uint64_t usedCoreNumDx;
};
```

| 字段          | 类型     | 功能描述             |
| ------------- | -------- | -------------------- |
| rows          | uint64_t | 行方向长度           |
| cols          | uint64_t | 列方向度             |
| blockFactorDx | uint64_t | 每个核处理的行数     |
| bodyPart      | uint64_t | 小于cols的最大二次幂 |
| usedCoreNumDx | uint64_t | 计算dx使用的核数     |

##### 3.3.1.2.2 核间tiling策略和数据地址偏移计算
核间切分：按行均分到每个核上
##### 3.3.1.2.3 核间tiling策略和数据地址偏移计算
核内切分：ub一次最大处理UB_FACTOR_DX_FULL_LOAD个数据，则一次最大处理的行数为ubFactorN = UB_FACTOR_DX_FULL_LOAD/cols,核内按照ubFactorN循环。

#### 3.3.1.3 buffer设计

##### 3.3.1.3.1 UB空间的分配

| UB               | Postion | 块大小                   | BUF_NUM | 数据类型 | 总大小                                   | 备注 |
| ---------------- | ------- | ------------------------ | ------- | -------- | ---------------------------------------- | ---- |
| inQueueDy        | VecIn   | ubFactor                 | 2       | float    | ubFactor * sizeof(float) * 2             |      |
| inQueueX         | VecIn   | ubFactor                 | 2       | float    | ubFactor * sizeof(float) * 2             |      |
| inQueueRstd      | VecIn   | ubFactorN                | 2       | float    | ubFactorN * sizeof(float) * 2            |      |
| inQueueScale     | VecIn   | 1                        | 1       | float    | sizeof(float)                            |      |
| inQueueZeroPoint | VecIn   | 1                        | 1       | float    | sizeof(float)                            |      |
| outQueueDx       | VecOut  | ubFactor                 | 2       | float    | ubFactor * sizeof(float) * 2             |      |
| gammaBuf         | VECCALC | ubFactor                 | 1       | float    | ubFactor * sizeof(float)                 |      |
| reduceBuf        | VECCALC | ubFactorN * colsAlign2VL | 1       | float    | ubFactorN * colsAlign2VL * sizeof(float) |      |
| tmpSumBuf        | VECCALC | ubFactorN                | 1       | float    | ubFactorN * sizeof(float)                |      |

##### 3.3.1.3.2 workspace的分配
数据不经过workspace
| Workspace | 块大小 | BUF_NUM | 数据类型 | 大小 | 备注 |
| --------- | ------ | ------- | -------- | ---- | ---- |
| xxxRes    |        |         |          |      |      |

#### 3.3.1.4 kernel设计
```cpp
    Process()
    {   // 每次循环处理ubFactorN行
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx += ubFactorN_) {
            int64_t calcRowNumSub = Min(ubFactorN_, calcRowNumRemain);
            SubProcess(rowIdx, calcRowNumSub);
            calcRowNumRemain -= ubFactorN_;
        }
    }

    SubProcess()
    {
        // 搬入
        CopyIn(rowIdx, calcRowNumSub);
        // 计算均值
        CalDiV();
        CalMean();
        // 计算dx和Quant
        CalDxQuant();
        // 搬出
        CopyOutDx();
    }
```

#### 3.3.1.5 异常场景设计

#### 3.3.1.6 支持确定性计算
默认支持确定性计算
#### 3.3.1.7 精度分析及设计

#### 3.3.1.8 性能分析及设计


### 3.3.2 dx split d 模版
#### 3.3.2.1 计算流程图

TO DO
#### 3.3.2.2 Tiling实现设计
##### 3.3.2.2.1 TilingData设计
共用dx全载模版的TilingData
##### 3.3.2.2.2 核间tiling策略和数据地址偏移计算
核间切分：按行均分到每个核上
##### 3.3.2.2.3 核内tiling策略和数据地址偏移计算
逐行处理，沿col分块，每块ubFactorD个元素

#### 3.3.2.3 buffer设计

##### 3.3.2.3.1 UB空间的分配
| UB               | Postion | 块大小           | BUF_NUM | 数据类型 | 总大小                           | 备注 |
| ---------------- | ------- | ---------------- | ------- | -------- | -------------------------------- | ---- |
| inQueueDy        | VecIn   | ubFactorD        | 2       | float    | ubFactorD * sizeof(float) * 2    |      |
| inQueueX         | VecIn   | ubFactorD        | 2       | float    | ubFactorD * sizeof(float) * 2    |      |
| inQueueRstd      | VecIn   | V_LENGTH         | 2       | float    | V_LENGTH * sizeof(float) * 2     |      |
| inQueueGamma     | VecIn   | ubFactorD        | 2       | float    | ubFactorD * sizeof(float) * 2    |      |
| inQueueScale     | VecIn   | 1                | 1       | float    | sizeof(float)                    |      |
| inQueueZeroPoint | VecIn   | 1                | 1       | float    | sizeof(float)                    |      |
| outQueueDx       | VecOut  | ubFactorD        | 2       | float    | ubFactorD * sizeof(float) * 2    |      |
| reduceBuf        | VECCALC | ubFactorD        | 1       | float    | ubFactorD * sizeof(float) * 2    |      |
| level0Buf        | VECCALC | ONCE_VECTOR_SIZE | 1       | float    | ONCE_VECTOR_SIZE * sizeof(float) |      |
| level1Buf        | VECCALC | ONCE_VECTOR_SIZE | 1       | float    | ONCE_VECTOR_SIZE * sizeof(float) |      |
| level2Buf        | VECCALC | ONCE_VECTOR_SIZE | 1       | float    | ONCE_VECTOR_SIZE * sizeof(float) |      |
| tmpSumBuf        | VECCALC | V_LENGTH         | 1       | float    | V_LENGTH * sizeof(float)         |      |
| workBuf          | VECCALC | ONCE_VECTOR_SIZE | 1       | float    | ONCE_VECTOR_SIZE * sizeof(float) |      |

##### 3.3.2.3.2 workspace的分配


| Workspace | 块大小 | BUF_NUM | 数据类型 | 大小 | 备注 |
| --------- | ------ | ------- | -------- | ---- | ---- |
| xxxRes    |        |         |          |      |      |

#### 3.3.2.4 kernel设计
```cpp
    Process()
    {
        // 外层逐行循环循环
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx++) {
            SubProcess(rowIdx);
        }
    }

    SubProcess(rowIdx)
    {
        // 二分累加求均值
        FormerProcess(rstdLocal,rowIdx)
        {
            // 按照ubFactorD循环
            for (int64_t colIdx = 0; colIdx < bodyPart_; colIdx += ubFactorD_) {
                // 计算主块
                CopyInGamma(colIdx, ubFactorD_);
                CopyInDy(rowIdx, colIdx, ubFactorD_);
                CopyInX(rowIdx, colIdx, ubFactorD_);
                ComputeMul<true>(rstdLocal, ubFactorD_);
                int64_t tailCount = 0;
                if (bodyPart_ + colIdx < cols_) {
                    // 计算尾块
                    int64_t remainCount = cols_ - bodyPart_ - colIdx; // must > 0
                    tailCount = Min(remainCount, ubFactorD_);
                    CopyInGamma(bodyPart_ + colIdx, tailCount);
                    CopyInDy(rowIdx, bodyPart_ + colIdx, tailCount);
                    CopyInX(rowIdx, bodyPart_ + colIdx, tailCount);
                    ComputeMul<false>(rstdLocal, tailCount);
                }
            }
            // 累加求和
        FinalLevelReduce(level0Offset, level1Offset);
        }

        // 计算dx
        LatterProcess(rstdLocal, rowIdx)
        {
            for (int64_t colIdx = 0; colIdx < cols_; colIdx += ubFactorD_) {
                int64_t remainCount = cols_ - colIdx;
                int64_t calcCount = Min(remainCount, ubFactorD_);
                CopyInGamma(colIdx, calcCount);
                CopyInDy(rowIdx, colIdx, calcCount);
                CopyInX(rowIdx, colIdx, calcCount);
                ComputeDxQuant(rstdLocal, calcCount);
                CopyOutDx(rowIdx, colIdx, calcCount);
            }
        }
    }
```

#### 3.3.2.5 异常场景设计

#### 3.3.2.6 支持确定性计算

#### 3.3.2.7 精度分析及设计

#### 3.3.2.8 性能分析及设计

### 3.3.3 dgamma全载模版

#### 3.3.3.1 计算流程图

TO DO

#### 3.3.3.2 触发条件

Tiling逻辑判断UB容量是否足够一次性容纳**全部行**的输入（dy、x、rstd）和输出（dgamma）：

```cpp
int64_t inputUbSizeForOneColSet = GetSizeOfBlockAlign(rows_ * FLOATBYTESIZE) * vlFp32_;
int64_t outputUbSizeForOneColSet = GetSizeOfBlockAlign((rows_ + 1) * FLOATBYTESIZE) * vlFp32_;
if (static_cast<int64_t>(ubSize_) >= TWO * (inputUbSizeForOneColSet + outputUbSizeForOneColSet)) {
    isFullLoadDG_ = true;
    rowsPerUBDG_ = rows_;
}
```

当条件满足时，`rowsPerUBDG_ = rows_`，不需要跨UB分块。

#### 3.3.3.3 Tiling实现设计

##### 3.3.3.3.1 TilingData设计

共用 `RmsNormGradRegbaseDgammaTilingData` 结构体：

```cpp
struct RmsNormGradRegbaseDgammaTilingData {
    uint64_t tailCoreNumDG;
    uint64_t colsPerCoreDG;
    uint64_t colsLastCoreDG;
    uint64_t colsPerTailCoreDG;
    uint64_t rowsPerUBDG;
    uint64_t powerofTwoValueDG;
    uint64_t rowsTailDG;
    uint64_t totalBlockCountDG;
    uint64_t mainBlockCountDG;
    uint64_t tailBlockCountwithPadDG;
    uint64_t powerOfTwoBlockCountDG;
    uint64_t tailBlockCountWithoutPadDG;
    uint64_t binaryAddKDG;
    uint64_t usedCoreNumDG;
    uint64_t blockSize;
    uint64_t vlFp32;
    uint64_t isFullLoad;
    uint64_t isMultiColset;
};
```

| 字段                        | 类型     | 功能描述                                   |
| --------------------------- | -------- | ------------------------------------------ |
| tailCoreNumDG               | uint64_t | 尾核数量                                   |
| colsPerCoreDG               | uint64_t | 每个核处理的列数                           |
| colsLastCoreDG              | uint64_t | 最后一个核处理的列数                       |
| colsPerTailCoreDG           | uint64_t | 尾核处理的列数                             |
| rowsPerUBDG                 | uint64_t | UB一次可处理的行数（全载时等于rows）       |
| powerofTwoValueDG           | uint64_t | 小于等于rows的最大2的幂                    |
| rowsTailDG                  | uint64_t | 非2的幂的尾行数                            |
| usedCoreNumDG               | uint64_t | dgamma使用的核数                           |
| vlFp32                      | uint64_t | 向量长度（float32下为64）                  |
| isFullLoad                  | uint64_t | 是否全载模式（1=全载）                     |

##### 3.3.3.3.2 核间tiling策略和数据地址偏移计算

按列分核（N轴分核）：将cols按vlFp32（64）划分为col_sets，每个核处理一个或多个col_set（64列）。

##### 3.3.3.3.3 核内tiling策略

全载模式下，一次性将所有行数据搬入UB，无需核内行方向分块。核内按colsPerUB（即vlFp32）循环处理列。

#### 3.3.3.4 buffer设计

##### 3.3.3.4.1 UB空间的分配

| UB              | Position | 块大小                    | BUF_NUM | 数据类型 | 总大小                                    | 备注           |
| --------------- | -------- | ------------------------- | ------- | -------- | ----------------------------------------- | -------------- |
| inQueueDy       | VecIn    | rows * vlFp32             | 2       | float    | rows * vlFp32 * sizeof(float) * 2         |                |
| inQueueX        | VecIn    | rows * vlFp32             | 2       | float    | rows * vlFp32 * sizeof(float) * 2         |                |
| inQueueRstd     | VecIn    | rows                      | 2       | float    | rows * sizeof(float) * 2                  |                |
| dgammaOutBuf    | VecOut   | (rows + 1) * vlFp32       | 2       | float    | (rows + 1) * vlFp32 * sizeof(float) * 2   | 含累加中间结果 |

##### 3.3.3.4.2 workspace的分配

数据不经过workspace。

| Workspace | 块大小 | BUF_NUM | 数据类型 | 大小 | 备注 |
| --------- | ------ | ------- | -------- | ---- | ---- |
| 无        |        |         |          |      |      |

#### 3.3.3.5 kernel设计

```cpp
CalcDgamma()
{
    // 1. 将dy、x、rstd从GM拷贝到UB（一次性拷贝全部rows）
    CopyInputsToUB();

    // 2. 对每行计算 dy * x * rstd，结果展开存到dgammaOutAddr
    VFCalcPreDgamma();

    // 3. 二分累加归约
    if (rowsTailDG_ > 0) {
        // 尾行处理：将尾行区域填充为0
        VFDuplicateRows();
        // 将尾行计算结果累加到主结果
        VFHandleTailRows();
        // 对主行数（对齐到2的幂）做二分累加
        VFBinaryReduceSumWithoutTail();
    } else {
        // 无尾行：直接对全部rows做二分累加
        VFBinaryReduceSumWithoutTail();
    }

    // 4. 将累加结果（1 x cols）拷贝回GM
    CopyDgammaToGm();
}
```

**二分累加核心（VFBinaryReduceSumWithoutTail）**：
- Level2：rows/16组，每组16个元素通过reduceSumCompressedBy8压缩为1个
- Level1：若Level2结果仍大于16，继续按16分组压缩
- Level0：最终剩余16/8/4/2个元素时，调用对应的reduceSumCompressedBy{8,4,2,1}压缩为最终结果

本质上是基于寄存器的二叉树归约，通过DataCopy + Add在向量寄存器中完成，避免使用ReduceSum API。

**尾行处理（VFHandleTailRows）**：
当rows不是2的幂时，先对主块（rows - rowsTailDG_，已为2的幂）做二分累加，尾行通过按8组一组的reduceSumCompressedBy8WithOutPad/WithPad累加到主结果中。

#### 3.3.3.6 异常场景设计

#### 3.3.3.7 支持确定性计算
默认支持确定性计算

#### 3.3.3.8 精度分析及设计

#### 3.3.3.9 性能分析及设计

### 3.3.4 dgamma big M 模版

#### 3.3.4.1 计算流程图

TO DO

#### 3.3.4.2 触发条件

Tiling逻辑在 `op_host/rms_norm_grad_quant_big_m_tiling.cpp` 的 `IsCapable` 中判断：

```cpp
// 条件1: 按N轴分核数不超过总核数一半（否则N轴分核更优）
if (cols_ > static_cast<int64_t>(vlFp32_ * aivCoreNum_ / 2)) return false;

// 条件2: M >= 2*N 且 M >= MFACTOR_DEFAULT * aivCoreNum_ / 2（M足够大）
if (rows_ < cols_ * 2 || rows_ < static_cast<int64_t>(64 * aivCoreNum_ / 2)) return false;
```

**核心判断**：当M（行数）远大于N（列数），且按N轴分核无法充分利用核资源时，改用**M轴分核**策略。

#### 3.3.4.3 Tiling实现设计

##### 3.3.4.3.1 TilingData设计

```cpp
struct RmsNormGradRegbaseDgammaBigMTilingData {
    uint64_t dgammaUsedCoreNum;
    uint64_t dgammaMPerBlock;
    uint64_t dgammaMReminder;
    uint64_t dgammaNloop;
    uint64_t dgammaNtail;
    uint64_t dgammaMfactorBlockAligned;
    uint64_t dgammaNfactorBlockAligned;
    // MainBlock核的参数（前dgammaMReminder个核，每核处理mPerBlock+1行）
    uint64_t dgammaMToProcessMainBlock;
    uint64_t dgammaMLoopMainBlock;
    uint64_t dgammaMTotalLoopMainBlock;
    uint64_t dgammaMTailMainBlock;
    uint64_t dgammaBasicBlockLoopMainBlock;
    uint64_t dgammaMainFoldCountMainBlock;
    uint64_t dgammaCacheBufferCountMainBlock;
    uint64_t dgammaResultCacheIDMainBlock;
    // TailBlock核的参数（其余核，每核处理mPerBlock行）
    uint64_t dgammaMToProcessTailBlock;
    uint64_t dgammaMLoopTailBlock;
    uint64_t dgammaMTotalLoopTailBlock;
    uint64_t dgammaMTailTailBlock;
    uint64_t dgammaBasicBlockLoopTailBlock;
    uint64_t dgammaMainFoldCountTailBlock;
    uint64_t dgammaCacheBufferCountTailBlock;
    uint64_t dgammaResultCacheIDTailBlock;
    // Stage1参数
    uint64_t dgammaAInnerAlignedStg1;
    uint64_t dgammaAOuterStg1;
    uint64_t dgammaATailStg1;
};
```

**全局参数：**

| 字段                        | 类型     | 功能描述                                           |
| --------------------------- | -------- | -------------------------------------------------- |
| dgammaUsedCoreNum           | uint64_t | dgamma使用的核数                                   |
| dgammaMPerBlock             | uint64_t | 每个核处理的基本行数                               |
| dgammaMReminder             | uint64_t | 多处理1行的核数（前dgammaMReminder个核多处理1行）   |
| dgammaNloop                 | uint64_t | N轴完整块循环次数                                  |
| dgammaNtail                 | uint64_t | N轴尾块列数（0表示无尾块）                         |
| dgammaMfactorBlockAligned   | uint64_t | M轴基本块大小（默认64）                            |
| dgammaNfactorBlockAligned   | uint64_t | N轴基本块大小                                      |

**MainBlock核参数（前dgammaMReminder个核，每核处理mPerBlock+1行）：**

| 字段                              | 类型     | 功能描述                                                   |
| --------------------------------- | -------- | ---------------------------------------------------------- |
| dgammaMToProcessMainBlock         | uint64_t | 该组核每核处理的总行数 = mPerBlock + 1                     |
| dgammaMLoopMainBlock              | uint64_t | 完整块数 = mToProcess / mFactorBlockAligned                |
| dgammaMTotalLoopMainBlock         | uint64_t | 含尾块的总块数 = CeilDiv(mToProcess, mFactorBlockAligned)  |
| dgammaMTailMainBlock              | uint64_t | 尾行数 = mToProcess - mLoop * mFactorBlockAligned          |
| dgammaBasicBlockLoopMainBlock     | uint64_t | 小于等于mTotalLoop的最大2的幂                              |
| dgammaMainFoldCountMainBlock      | uint64_t | 超出2的幂的完整块数 = mLoop - basicBlockLoop               |
| dgammaCacheBufferCountMainBlock   | uint64_t | 二叉树缓存层数 = log2(basicBlockLoop) + 1                  |
| dgammaResultCacheIDMainBlock      | uint64_t | 最终结果所在缓存层 = GetCacheID(basicBlockLoop - 1)        |

**TailBlock核参数（其余核，每核处理mPerBlock行）：**

| 字段                              | 类型     | 功能描述                                                   |
| --------------------------------- | -------- | ---------------------------------------------------------- |
| dgammaMToProcessTailBlock         | uint64_t | 该组核每核处理的总行数 = mPerBlock                         |
| dgammaMLoopTailBlock              | uint64_t | 完整块数                                                   |
| dgammaMTotalLoopTailBlock         | uint64_t | 含尾块的总块数                                             |
| dgammaMTailTailBlock              | uint64_t | 尾行数                                                     |
| dgammaBasicBlockLoopTailBlock     | uint64_t | 小于等于mTotalLoop的最大2的幂                              |
| dgammaMainFoldCountTailBlock      | uint64_t | 超出2的幂的完整块数                                        |
| dgammaCacheBufferCountTailBlock   | uint64_t | 二叉树缓存层数                                             |
| dgammaResultCacheIDTailBlock      | uint64_t | 最终结果所在缓存层                                         |

**Stage1参数（0核执行核间累加时使用）：**

| 字段                      | 类型     | 功能描述                                           |
| ------------------------- | -------- | -------------------------------------------------- |
| dgammaAInnerAlignedStg1   | uint64_t | Stage1每次处理的N轴对齐长度                        |
| dgammaAOuterStg1          | uint64_t | Stage1 N轴循环次数                                 |
| dgammaATailStg1           | uint64_t | Stage1最后一次循环的实际列数                       |

##### 3.3.4.3.2 核间tiling策略和数据地址偏移计算

按行分核（M轴分核）：将rows均分为dgammaUsedCoreNum份，每份dgammaMPerBlock行。前dgammaMReminder个核多处理1行（mToProcessMainBlock = mPerBlock + 1），其余核处理mToProcessTailBlock = mPerBlock行。

每个核根据自身blockIdx判断属于MainBlock组还是TailBlock组，选择对应的参数集：
```cpp
if (blockIdx < dgammaMReminder) {
    // 使用MainBlock参数集
    M = dgammaMToProcessMainBlock;
    Mloop = dgammaMLoopMainBlock;
    ...
} else {
    // 使用TailBlock参数集
    M = dgammaMToProcessTailBlock;
    Mloop = dgammaMLoopTailBlock;
    ...
}
```

GM偏移计算：
```cpp
startM = blockIdx * dgammaMPerBlock + min(blockIdx, dgammaMReminder);
dyOffset = startM * cols;
rstdOffset = startM;
```

##### 3.3.4.3.3 核内tiling策略

每核内根据mFactorBlockAligned（默认64）将行分成基本块，再沿N轴按nFactorBlockAligned分块循环处理。N轴循环次数为dgammaNloop + (dgammaNtail > 0 ? 1 : 0)。

#### 3.3.4.4 buffer设计

##### 3.3.4.4.1 UB空间的分配

| UB                  | Position | 块大小                                        | BUF_NUM | 数据类型 | 总大小                                                       | 备注                 |
| ------------------- | -------- | --------------------------------------------- | ------- | -------- | ------------------------------------------------------------ | -------------------- |
| inQueueDy           | VecIn    | mFactorBlockAligned * nFactorBlockAligned      | 3       | T        | mFactorBlockAligned * nFactorBlockAligned * sizeof(T) * 3    |                      |
| inQueueX            | VecIn    | mFactorBlockAligned * nFactorBlockAligned      | 3       | T        | mFactorBlockAligned * nFactorBlockAligned * sizeof(T) * 3    |                      |
| inQueueRstd         | VecIn    | mFactorBlockAligned                            | 3       | float    | mFactorBlockAligned * sizeof(float) * 3                      |                      |
| dgammaCalcBuf       | VECCALC  | mFactorBlockAligned * nFactorBlockAligned      | 1       | float    | mFactorBlockAligned * nFactorBlockAligned * sizeof(float)    | 中间计算结果         |
| reduceOutTmpBuffer  | VECCALC  | nFactorBlockAligned                            | 1       | float    | nFactorBlockAligned * sizeof(float)                          | ReduceSum输出        |
| reduceCacheBuffer   | VECCALC  | CacheBufferCount * nFactorBlockAligned         | 1       | float    | CacheBufferCount * nFactorBlockAligned * sizeof(float)       | 二叉树缓存           |
| dgammaTmpOutQueue   | VecOut   | nFactorBlockAligned                            | 2       | float    | nFactorBlockAligned * sizeof(float) * 2                      | Stage0输出到workspace|

Stage1阶段（0核pipe.Reset后重新分配）：

| UB                  | Position | 块大小                                        | BUF_NUM | 数据类型 | 总大小                                                       | 备注                 |
| ------------------- | -------- | --------------------------------------------- | ------- | -------- | ------------------------------------------------------------ | -------------------- |
| dgammaTmpInQue      | VecIn    | dgammaAInnerAlignedStg1 * dgammaUsedCoreNum   | 2       | float    | dgammaAInnerAlignedStg1 * dgammaUsedCoreNum * sizeof(float) * 2 | 读取所有核的局部结果 |
| dgammaOutQue        | VecOut   | dgammaAInnerAlignedStg1                        | 2       | float    | dgammaAInnerAlignedStg1 * sizeof(float) * 2                  | 最终dgamma输出       |

##### 3.3.4.4.2 workspace的分配

| Workspace    | 块大小                          | BUF_NUM | 数据类型 | 大小                                          | 备注                       |
| ------------ | ------------------------------- | ------- | -------- | --------------------------------------------- | -------------------------- |
| dgammaTmpGm  | usedCoreNumDgamma * cols        | 1       | float    | usedCoreNumDgamma * cols * sizeof(float)      | 各核Stage0局部结果暂存     |

#### 3.3.4.5 kernel设计

**整体架构：两阶段计算（Stage0 + Stage1）**

```cpp
Process()
{
    // ========== Stage 0: 核内计算 ==========
    // 每个核独立处理一部分行，计算局部dgamma，写入workspace
    if (blockIdx < dgammaUsedCoreNum) {
        ProcessStg0();
    }

    // ========== 核间同步 ==========
    SyncAll();

    // ========== Stage 1: 核间累加（仅0核执行） ==========
    if (blockIdx == 0) {
        InitBufferStg1();  // pipe.Reset()后重新分配Stage1 buffer
        ProcessStg1();
    }
}

ProcessStg0()
{
    int64_t totalRounds = dgammaNloop + (dgammaNtail > 0 ? 1 : 0);
    // 根据当前核属于MainBlock组还是TailBlock组，确定循环参数
    int64_t mfactor = BasicBlockLoop ?
                          mFactorBlockAligned :
                          (M == mFactorBlockAligned ? mFactorBlockAligned : Mtail);
    int64_t loopCnt = BasicBlockLoop ? BasicBlockLoop : 1;

    // 外层循环：沿N轴按nFactorBlockAligned分块
    for (int64_t round = 0; round < totalRounds; ++round) {
        int64_t nfactor = (round < dgammaNloop) ? dgammaNfactorBlockAligned : dgammaNtail;

        // 内层循环：沿M轴按BasicBlockLoop次循环（注意：不是mTotalLoop）
        for (int64_t i = 0; i < loopCnt; ++i) {
            // 1. 处理主块
            ProcessMainBlock(round, i, mfactor, nfactor);
            // CopyIn dy、x（mfactor x nfactor）和 rstd（mfactor）
            // ComputeDgammaTmpMain: 计算 dy * x * rstd

            // 2. 处理Fold块（超出BasicBlockLoop的块 或 尾行）
            if (BasicBlockLoop != 0 && ((i < MainFoldCount) || (i == MainFoldCount && Mtail > 0))) {
                int64_t foldMfactor = (i < MainFoldCount) ? mFactorBlockAligned : Mtail;
                ProcessFoldBlock(round, i, foldMfactor, nfactor);
                // ComputeDgammaTmpFold: 结果累加到dgammaCalcTensor（非覆盖）
            }

            // 3. ReduceSum + UpdateCache
            ProcessSummation(round, i, mfactor, nFactorBlockAligned);
            // ReduceSum<RA, true>(reduceOutTmpTensor_, dgammaCalcTensor_, srcShape)
            // UpdateCache: 将结果按层级累加到reduceCacheTensor_
        }

        // 将reduceCacheTensor_[ResultCacheID]拷贝到dgammaTmpOutQueue
        CopyOutDgammaTmpStg0(offset, nfactor);  // 输出到workspace（dgammaTmpGm_）
    }
}

ProcessStg1()
{
    // 仅0核执行：从workspace读取所有核的局部结果，累加得到最终dgamma
    for (int64_t i = 0; i < dgammaAOuterStg1; i++) {
        int64_t curAInnerLen = (i != dgammaAOuterStg1 - 1) ?
                                   dgammaAInnerAlignedStg1 : dgammaATailStg1;

        // 1. 从workspace读取所有核的局部结果
        CopyInDgammaTmp(offset, curAInnerLen);
        // blockCount = dgammaUsedCoreNum, blockLen = curAInnerLen * sizeof(float)

        // 2. 对所有核的局部结果按核维度做ReduceSum
        ReduceSum<RA, true>(dgammaOut, dgammaTmpIn,
                            srcShape={dgammaUsedCoreNum, dgammaAInnerAlignedStg1});

        // 3. 将最终结果写回GM
        CopyOutDgamma(offset, curAInnerLen);
    }
}
```

**ComputeDgammaTmpMain / ComputeDgammaTmpFold**：

使用MicroAPI / RegTensor实现高精度向量化计算：
```cpp
for each row i:
    DataCopy(rstdReg, rstd[i]);           // 广播加载rstd
    for each vector j:
        LoadOneTensor(xReg, x, mask, offset);   // 加载x（支持fp16/bf16->fp32转换）
        Mul(xReg, xReg, rstdReg, mask);         // x * rstd
        LoadOneTensor(dyReg, dy, mask, offset);  // 加载dy
        Mul(xReg, xReg, dyReg, mask);           // dy * x * rstd
        DataCopy(dst + offset, xReg, mask);     // 存到dgammaCalcTensor_
```

ComputeDgammaTmpFold与Main的区别：结果需要**累加**到已有buffer（而非覆盖），用于处理尾块。

**UpdateCache机制**：

利用`GetCacheID(idx) = popcount(idx ^ (idx+1)) - 1`计算当前块在二叉树中的层级深度cacheID。将当前ReduceSum结果与缓存中**所有低层级（0到cacheID-1）**的历史结果逐层累加，最终存入cacheID层：
```cpp
UpdateCache(reduceCacheTensor_, reduceOutTmpTensor_, cacheID, stride, count)
{
    for (j = 0; j < cacheID; ++j) {
        aReg += reduceCacheTensor_[j * stride];  // 累加第j层缓存
    }
    reduceCacheTensor_[cacheID * stride] = aReg;  // 存入cacheID层
}
```
相当于在UB内模拟了一个二叉树累加器，最终结果收敛到ResultCacheID层。

#### 3.3.4.6 异常场景设计

#### 3.3.4.7 支持确定性计算
默认支持确定性计算

#### 3.3.4.8 精度分析及设计

#### 3.3.4.9 性能分析及设计

### 3.3.5 dgamma with large row 模版

#### 3.3.5.1 计算流程图

TO DO

#### 3.3.5.2 触发条件

当UB无法一次性装下所有行时（`isFullLoadDG_ = false`），Tiling会反算UB能容纳的最大行数：

```cpp
maxRowsNumDG_ = ubSize_ / BUFFER_NUM / ((vlFp32_ * 4 + TWO) * FLOATBYTESIZE);
rowsPerUBDG_ = std::pow(TWO, NearestLowerPowerOfTwo(maxRowsNumDG_));
```

`rowsPerUBDG_`取小于等于最大容纳行数的**最大2的幂**。

#### 3.3.5.3 Tiling实现设计

##### 3.3.5.3.1 TilingData设计

共用 `RmsNormGradRegbaseDgammaTilingData` 结构体（与3.3.3相同），关键字段在WithLargeRows模式下的含义：

| 字段                          | 类型     | 功能描述                                                   |
| ----------------------------- | -------- | ---------------------------------------------------------- |
| rowsPerUBDG                   | uint64_t | UB一次可处理的行数（2的幂，小于rows）                      |
| totalBlockCountDG             | uint64_t | 总行数对应的UB块总数 = ceil(rows / rowsPerUBDG)            |
| mainBlockCountDG              | uint64_t | 主块数（不含尾块）= totalBlockCountDG - 1（若存在尾块）    |
| tailBlockCountwithPadDG       | uint64_t | 尾块数（rows不对齐rowsPerUBDG），0或1                      |
| binaryAddKDG                  | uint64_t | 小于等于mainBlockCountDG的最大2的幂的指数                  |
| powerOfTwoBlockCountDG        | uint64_t | 2^binaryAddKDG                                             |
| tailBlockCountWithoutPadDG    | uint64_t | 非2的幂的剩余块数 = mainBlockCountDG - powerOfTwoBlockCountDG |

##### 3.3.5.3.2 核间tiling策略和数据地址偏移计算

按列分核（N轴分核）：将cols按vlFp32（64）划分为col_sets，每个核处理一个或多个col_set（64列）。与dgamma全载模版相同。

##### 3.3.5.3.3 核内tiling策略

将rows切分为多个大小为rowsPerUBDG的UB块，每个块独立计算局部dgamma，然后通过**跨UB块的层级累加（二叉树缓存）**得到最终结果。

#### 3.3.5.4 buffer设计

##### 3.3.5.4.1 UB空间的分配

| UB                    | Position | 块大小                       | BUF_NUM | 数据类型 | 总大小                                         | 备注               |
| --------------------- | -------- | ---------------------------- | ------- | -------- | ---------------------------------------------- | ------------------ |
| inQueueDy             | VecIn    | rowsPerUBDG * vlFp32         | 2       | float    | rowsPerUBDG * vlFp32 * sizeof(float) * 2       |                    |
| inQueueX              | VecIn    | rowsPerUBDG * vlFp32         | 2       | float    | rowsPerUBDG * vlFp32 * sizeof(float) * 2       |                    |
| inQueueRstd           | VecIn    | rowsPerUBDG                  | 2       | float    | rowsPerUBDG * sizeof(float) * 2                |                    |
| dgammaOutBuf          | VecOut   | (rowsPerUBDG + 1) * vlFp32   | 2       | float    | (rowsPerUBDG + 1) * vlFp32 * sizeof(float) * 2 | 含累加中间结果     |
| binaryAddCacheQueue   | VECCALC  | binaryAddKDG * vlFp32        | 1       | float    | binaryAddKDG * vlFp32 * sizeof(float)          | 二叉树层级缓存     |

##### 3.3.5.4.2 workspace的分配

数据不经过workspace。

| Workspace | 块大小 | BUF_NUM | 数据类型 | 大小 | 备注 |
| --------- | ------ | ------- | -------- | ---- | ---- |
| 无        |        |         |          |      |      |

#### 3.3.5.5 kernel设计

根据总行数是否为2的幂，分为两个场景：

**场景A：总行数是2的幂（isPowerofTwoRows = true）**

```cpp
HandlingLargeRows2KAlign()
{
    // 对每个UB块循环
    for (int64_t i = 0; i < mainBlockCountDG; i++) {
        // 1. 计算当前块的局部dgamma
        CalcLargeRowsDgamma(i);
        // - 拷贝该块的dy、x、rstd到UB
        // - VFCalcPreDgamma: 计算 dy * x * rstd
        // - VFBinaryReduceSumWithoutTail: 对该块内rowsPerUBDG行做二分累加

        // 2. 按二叉树层级写入缓存
        cacheID = GetCacheID(i);
        UpdateCache(cacheID);
    }

    // 从binaryAddCacheQueue_取出最终缓存结果，拷贝到GM
    CopyDgammaToGm();
}
```

**场景B：总行数不是2的幂（isPowerofTwoRows = false）**

```cpp
HandlingLargeRows2KUnAlign()
{
    // Step 1: 处理"row对齐尾块"（tailBlockCountWithoutPadDG个）
    for (int64_t i = 0; i < tailBlockCountWithoutPadDG; i++) {
        CalcLargeRowsDgammaWithPad(i);
        // - 正常块：CalcLargeRowsDgamma相同流程
        // - 尾块：拷贝尾行dy、x、rstd，计算后通过VFHandleTailRowsWithTwoBuffer
        //   将尾块结果累加到正常块结果中
        // - 对合并后的结果做VFBinaryReduceSumWithoutTail
        // - UpdateCache写入缓存
    }

    // Step 2: 处理"row不对齐尾块"（tailBlockCountwithPadDG个，通常为1）
    // 逻辑同Step 1，但尾块使用固定的偏移（所有剩余行）
    if (tailBlockCountwithPadDG > 0) {
        CalcLargeRowsDgammaWithPad(tailBlockIdx);
    }

    // Step 3: 处理"正常主块"（powerOfTwoBlockCountDG个）
    for (int64_t i = 0; i < powerOfTwoBlockCountDG; i++) {
        CalcLargeRowsDgamma(i);
        // 直接调用CalcLargeRowsDgamma，无尾行处理
        UpdateCache(GetCacheID(i));
    }

    // 从binaryAddCacheQueue_取出最终缓存结果，拷贝到GM
    CopyDgammaToGm();
}
```

**GetCacheID原理**：

```cpp
__aicore__ inline int64_t GetCacheID(const int64_t idx) {
    return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}
```

利用`idx ^ (idx + 1)`的结果中1的个数（popcount）减1，得到当前索引在二叉树中的**层级深度**。确保相邻块的结果在正确的层级合并，最终收敛到根节点（完整累加结果）。

**CalcLargeRowsDgamma单块计算流程**：
1. CopyInputsToUB：拷贝该块的dy、x、rstd到UB（rowsPerUBDG行）
2. VFCalcPreDgamma：对每行计算 dy * x * rstd，结果展开存到dgammaOutAddr
3. VFBinaryReduceSumWithoutTail：对rowsPerUBDG行做二分累加（行数已为2的幂）

**VFHandleTailRowsWithTwoBuffer**：
当块内存在尾行时，将尾行数据按8组一组，通过reduceSumCompressedBy8WithOutPad/WithPad累加到主结果中，使用双buffer避免读写冲突。

#### 3.3.5.6 异常场景设计

#### 3.3.5.7 支持确定性计算
默认支持确定性计算

#### 3.3.5.8 精度分析及设计

#### 3.3.5.9 性能分析及设计

### 3.3.6 空Tensor模版

#### 3.3.6.1 计算流程图

TO DO

#### 3.3.6.2 触发条件

当输入tensor的行数为0（`rows = 0`）且列数大于0（`cols > 0`）时触发。此时dx无需计算，dgamma输出初始化为NaN。

Tiling注册优先级最低（300），仅当其他模版均不满足条件时才会匹配。`IsCapable`始终返回`true`，作为兜底模版。

```cpp
bool RmsNormGradEmptyTiling::IsCapable()
{
    return true;
}
```

Tiling Key为`8000`。

#### 3.3.6.3 Tiling实现设计

##### 3.3.6.3.1 TilingData设计

```cpp
BEGIN_TILING_DATA_DEF(RmsNormGradEmptyTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNumDG);
TILING_DATA_FIELD_DEF(uint64_t, colsPerCoreDG);
TILING_DATA_FIELD_DEF(uint64_t, cols);
TILING_DATA_FIELD_DEF(uint32_t, ubSize);
TILING_DATA_FIELD_DEF(uint64_t, colsPerUBDG);
TILING_DATA_FIELD_DEF(uint64_t, coreUbBlockCount);
TILING_DATA_FIELD_DEF(uint64_t, tailUbCols);
TILING_DATA_FIELD_DEF(uint64_t, lastCoreBlockCount);
TILING_DATA_FIELD_DEF(uint64_t, lastCoreTailUbCols);
TILING_DATA_FIELD_DEF(uint64_t, colsLastCoreDG);
END_TILING_DATA_DEF;
```

| 字段               | 类型     | 功能描述                                   |
| ------------------ | -------- | ------------------------------------------ |
| usedCoreNumDG      | uint32_t | dgamma使用的核数                           |
| colsPerCoreDG      | uint64_t | 每个核处理的列数                           |
| cols               | uint64_t | 总列数                                     |
| ubSize             | uint32_t | UB大小                                     |
| colsPerUBDG        | uint64_t | UB一次可处理的列数                         |
| coreUbBlockCount   | uint64_t | 非尾核的UB循环次数（不含尾块）             |
| tailUbCols         | uint64_t | 非尾核最后一次UB处理的列数                 |
| lastCoreBlockCount | uint64_t | 尾核的UB循环次数（不含尾块）               |
| lastCoreTailUbCols | uint64_t | 尾核最后一次UB处理的列数                   |
| colsLastCoreDG     | uint64_t | 最后一个核处理的列数                       |

##### 3.3.6.3.2 核间tiling策略和数据地址偏移计算

按列分核（N轴分核）：
- 当`cols <= MAX_CORE_COLS(8192)`时，单核处理全部列
- 当`cols > MAX_CORE_COLS`时，使用全部AIV核，将cols均分到每个核上，每核处理colsPerCoreDG列

##### 3.3.6.3.3 核内tiling策略

当UB可一次容纳全部列时（`ubSize >= BUFFER_NUM * colsPerCoreDG * sizeof(float)`），一次性处理。否则按colsPerUBDG（取小于等于UB最大容纳列数的最大2的幂）分块循环处理。

#### 3.3.6.4 buffer设计

##### 3.3.6.4.1 UB空间的分配

| UB           | Position | 块大小      | BUF_NUM | 数据类型 | 总大小                        | 备注         |
| ------------ | -------- | ----------- | ------- | -------- | ----------------------------- | ------------ |
| dgammaQueue  | VecOut   | colsPerUBDG | 2       | float    | colsPerUBDG * sizeof(float) * 2 | 输出NaN数据  |

##### 3.3.6.4.2 workspace的分配

| Workspace | 块大小 | BUF_NUM | 数据类型 | 大小    | 备注             |
| --------- | ------ | ------- | -------- | ------- | ---------------- |
| 预留      |        |         |          | 16 MB   | 最小workspace预留 |

#### 3.3.6.5 kernel设计

```cpp
Process()
{
    if (coreIdx_ >= usedCoreNumDG_) {
        return;  // 超出使用核数的核直接返回
    }

    if (coreIdx_ < usedCoreNumDG_ - 1) {
        // 非尾核：按colsPerUB循环处理
        for (uint32_t curLoop = 0; curLoop < ubLoopCount_; curLoop++) {
            outputOffset = curLoop * colsPerUB_ + gmOffset_;
            CalcDgamma(outputOffset, colsPerUB_);
        }
        // 处理尾块
        outputOffset = ubLoopCount_ * colsPerUB_ + gmOffset_;
        CalcDgamma(outputOffset, tailUbCols_);
    } else {
        // 尾核：使用lastUbLoopCount和lastCoreTailUbCols
        for (uint32_t curLoop = 0; curLoop < lastUbLoopCount_; curLoop++) {
            outputOffset = curLoop * colsPerUB_ + gmOffset_;
            CalcDgamma(outputOffset, colsPerUB_);
        }
        outputOffset = lastUbLoopCount_ * colsPerUB_ + gmOffset_;
        CalcDgamma(outputOffset, lastCoreTailUbCols_);
    }
}

CalcDgamma(gmOffset, currentCols)
{
    // 1. 分配输出buffer
    LocalTensor<float> dgammaOutLocal = dgammaQueue_.AllocTensor<float>();

    // 2. 将输出填充为NaN（QuietNaN）
    NumericLimits<float>::QuietNaN(dgammaOutLocal, currentCols);

    // 3. EnQue/DeQue同步
    dgammaQueue_.EnQue(dgammaOutLocal);
    dgammaOutLocal = dgammaQueue_.DeQue<float>();

    // 4. 将NaN数据拷贝到GM
    CopyDgammaToGm(gmOffset, dgammaOutLocal, currentCols, 0);

    // 5. 释放buffer
    dgammaQueue_.FreeTensor(dgammaOutLocal);
}
```

**核心逻辑说明**：
- 由于`rows = 0`，不存在有效的输入数据，dx无需计算
- dgamma输出使用`NumericLimits<float>::QuietNaN`填充为NaN值，表示无有效梯度
- 使用`DataCopyPad`将结果拷贝回GM，支持非对齐列数

#### 3.3.6.6 异常场景设计

#### 3.3.6.7 支持确定性计算
默认支持确定性计算（输出固定为NaN，无计算顺序依赖）

#### 3.3.6.8 精度分析及设计

#### 3.3.6.9 性能分析及设计