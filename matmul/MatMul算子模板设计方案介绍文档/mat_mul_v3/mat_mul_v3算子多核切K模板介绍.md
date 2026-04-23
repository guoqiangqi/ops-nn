# mat_mul_v3算子多核切K模板介绍

本文介绍**Atlas A2 训练系列产品/Atlas A2 推理系列产品**的mat_mul_v3算子的多核切K模板设计实现。

## 涉及模板头文件

- [MatMulMultiCoreSplitK](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_multi_core_splitk_kernel.h)
- [MatMulKernelDeterministicSplitK](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_deterministic_splitk_kernel.h)

| 入口函数                        | 特征                                                         |
| ------------------------------- | ------------------------------------------------------------ |
| MatMulMultiCoreSplitK           | 各核独立计算 K 分片，通过硬件原子加（AtomicAdd）或预清零+同步写入完成 K 归约 |
| MatMulKernelDeterministicSplitK | 各核将中间结果写入 Workspace，再由 Vector 核执行确定性 Reduce归约（Add + Cast），保证浮点计算确定性 |

## 计算流程图

<img src="https://raw.gitcode.com/user-images/assets/7665709/ae1c1e0a-39f4-4544-afe6-3bef2fea75ba/image_719635667420277.png" alt="image_719635667420277.png" title="image_719635667420277.png" style="zoom:80%;" />

## 概述

为了实现算子在多核上并行执行，提升计算效率，需要将矩阵数据进行切分，切分后的数据块被分配到不同的核上处理。通常情况下，切分矩阵数据时仅切分M、N轴，不切分K轴。若M和N较小、K轴较大，那么计算效率会很低，因为计算量大，但只有一个核心参与了计算，造成了严重的算力带宽的浪费和较低的搬运指令效率。

此时，需要采取多核切K策略，新增K轴方向上的切分维度baseK，将K轴方向的计算任务分布到多个核心上，再通过 Reduce 归约得到最终结果。多核切K策略能够更有效地平衡输出带宽和输入带宽，特别适用于M和N较小且K较大的场景，此时相比普通的模板会有很大性能优势。

例如，M=32，N=32，K=5120的Matmul，m1=16，n1=16，k1=128，此时如果只对M和N切分，那么只能有4个任务块，但是K方向有40个任务块，假设核心数量为4，那么可以将K方向分为4份，每个核心计算其中一份，最后再用Vector Core对部分和进行累加，从而利用上所有的算力资源。

|         | 读取数据量                    | 写出数据量      |
| ------- | ----------------------------- | --------------- |
| base    | (1/baseN+1/baseM) * M * N * K | M * N           |
| 多核切K | (1/baseN+1/baseM) * M * N * K | M * N * K/baseK |

相较base模板，多核切K模板的读取数据量不变，写出数据量增加，并会产生后处理ReduceAdd的开销，但切分基本块更多、更易负载均衡。

多核切K 相关模板的计算流程伪代码如下：

```c++
// MultiCoreSplitK
if (!enAtomic) { ClearOutput(cGlobal, tiling, pipe); }  // 非原子模式需预清零
if (GetBlockIdx() < usedCoreNum) {
    mm.Init(&tiling, &pipe);
    mm.SetOrgShape(M, N, Ka, Kb, N);
    // 计算核坐标与实际形状
    mIndex = blockIdx % mCnt; nIndex = (blockIdx / mCnt) % nCnt; kIndex = blockIdx / (mCnt * nCnt);
    mm.SetSingleShape(mCoreUse, nCoreUse, kCoreUse);
    mm.SetTensorA(aGlobal[offsetA], isTransA);
    mm.SetTensorB(bGlobal[offsetB], isTransB);
    mm.Iterate();
    CrossCoreSetFlag/CrossCoreWaitFlag;  // 同步所有核
    mm.GetTensorC(cGlobal[offsetC], 1);  // 原子加写入
}

// DeterministicSplitK - AIC 部分
mm.Init(&tiling, que);
for (outIndex = 0; outIndex < OutCnt; outIndex++) {
    WaitAIVSync();  // 等待 AIV 完成上一轮归约
    for (kIndex = index; kIndex < index + realRound; kIndex++) {
        mm.SetSingleShape(mCoreUse, nCoreUse, kCoreUse);
        mm.SetTensorA/SetTensorB();
        mm.Iterate();
        mm.GetTensorC(cGlobal[offsetC], kIndex != index);  // 首片写入，后续累加
    }
    NotifyAIVSync();  // 通知 AIV 当前轮次完成
}

// DeterministicSplitK - AIV 部分
for (index = 0; index < cnt; index++) {
    WaitAICSync();
    SplitKVectorProcess();  // Add 归约 + Cast 类型转换
    NotifyAICSync();
}
```

此处分析对M/N同时切分的情况，如图所示，矩阵被切成singleCoreM * singleCoreN大小的小块。计算逻辑是每次从gm搬一小块到ub，在ub上完成切K累加，之后再搬回gm。

<img src="https://raw.gitcode.com/user-images/assets/7665709/6a2ff563-6a1a-4a22-9ba0-6c92fce581cb/c922566c-38e3-47f1-8a0c-8da2e3f2e2c9.png" alt="c922566c-38e3-47f1-8a0c-8da2e3f2e2c9.png" title="c922566c-38e3-47f1-8a0c-8da2e3f2e2c9.png" style="zoom:80%;" />

在代码中，一共会有三个循环

```c++
for (uint64_t outIndex = 0; outIndex < outCnt; ++outIndex)
    for (uint64_t inIndex = 0; inIndex < inCnt; ++inIndex)
        for (uint64_t processIdx = vIndex; processIdx < colBlockNum; processIdx += totalVecCoreNum)
```

其中最外两层循环分别代表遍历M轴或N轴。最内层循环表示不同核的处理。

- 对于每一块单个核只处理一次的情况（即最内层循环每次只执行一次）：

<img src="https://raw.gitcode.com/user-images/assets/7665709/051ca838-625a-4e40-b868-bd4e62a5a751/90b14520-51be-48f9-97a9-d189a903c32a.png" alt="90b14520-51be-48f9-97a9-d189a903c32a.png" title="90b14520-51be-48f9-97a9-d189a903c32a.png" style="zoom:80%;" />

此处列举第一个core和第二个core的工作情况。橙色和绿色分别表示不同的core处理的数据，根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM(在代码中表示为copysize)的数据。

- 对于每一块单个核需要处理多次的情况（即最内层循环每次执行多次）：

<img src="https://raw.gitcode.com/user-images/assets/7665709/ff268ff3-b0e3-4c23-8fd9-a4c3573ef607/46b6772f-3369-4296-aeb0-17d0e0379339.png" alt="46b6772f-3369-4296-aeb0-17d0e0379339.png" title="46b6772f-3369-4296-aeb0-17d0e0379339.png" style="zoom:80%;" />

此处列举一个core的工作情况。根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM(copysize)的数据。

每一块copysize大小数据会送入函数SplitKVectorNZProcess。

在函数SplitKVectorNZProcess中，copysize会被切分为ub的maxsize大小。

## Tiling设计

多核切K的 Tiling 与base模板类似，也采用了多级分块策略，其差异在于：SplitK 模板在第三级单核任务块中，将 K 方向也切分为 `singleCoreK` 大小的分片，多个核分别处理不同的 K 分片后归约。

| 层级       | 尺寸                                    | 数量参数                     | 含义                                  |
| ---------- | --------------------------------------- | ---------------------------- | ------------------------------------- |
| 问题矩阵   | M × N × K                               | 1                            | 完整矩阵乘计算尺寸                    |
| L2 缓存块  | mL2Split × nL2Split                     | mTileCntL2 × nTileCntL2      | L2 缓存驻留单元                       |
| 单核任务块 | singleCoreM × singleCoreN × singleCoreK | mTotalCnt × nTotalCnt × kCnt | 多核任务分配的最小单元，K方向切分     |
| L0C 基本块 | baseM × baseN                           | —                            | Cube Core 一次 Iterate 的硬件计算单元 |

Tiling 数据由 Host 侧计算并传递到 Device 侧，其核心结构为  [MatmulTilingData](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h)：

```mermaid
classDiagram
    class MatmulTilingData {
        +TCubeTiling matmulTiling
        +L2cacheTilePara tileL2cacheTiling
        +MatMulRunInfo matmulRunInfo
        +L2cacheUseInfo l2cacheUseInfo
        +uint32_t baseAN
        +uint32_t baseAD
        +uint32_t baseBN
        +uint32_t baseBD
    }

    class TCubeTiling {
        +uint32_t M
        +uint32_t N
        +uint32_t Ka
        +uint32_t Kb
        +uint32_t singleCoreM
        +uint32_t singleCoreN
        +uint32_t singleCoreK
        +uint32_t baseM
        +uint32_t baseN
        +uint32_t usedCoreNum
        +uint32_t isBias
        +...
    }

    class L2cacheTilePara {
        +uint32_t mTileCntL2
        +uint32_t nTileCntL2
        +uint32_t mTileBlock
        +uint32_t nTileBlock
        +uint32_t calOrder
    }

    class MatMulRunInfo {
        +uint32_t transA
        +uint32_t transB
        +uint32_t nd2nzA
        +uint32_t nd2nzB
        +uint32_t isNzA
        +uint32_t isNzB
        +uint32_t isHf32
    }

    class L2cacheUseInfo {
        +uint32_t l2CacheFlag
    }

    MatmulTilingData *-- TCubeTiling
    MatmulTilingData *-- L2cacheTilePara
    MatmulTilingData *-- MatMulRunInfo
    MatmulTilingData *-- L2cacheUseInfo
```

### L2 Cache 分块

当 `isL2cacheSplit = true` 时，表示 M 或 N 方向需要进一步切分以利用 L2 Cache 局部性：

- `orderNMFlag = true`（iterateOrder=1）：N 方向需要切分，外循环 N、内循环 M
- `orderNMFlag = false`（iterateOrder=0）：M 方向需要切分，外循环 M、内循环 N

L2 Cache 分块下，AIC 核按 `(outIndex, inIndex)` 二维循环遍历 M-N 分块，每个分块内再遍历 K 分片。

## 片上内存资源设计

### L2 缓存驻留优化

与 base 模板类似，DeterministicSplitK 模板通过 L2 分块策略使得 A/B 矩阵数据在 L2 块遍历周期内常驻 L2 缓存：

```mermaid
sequenceDiagram
    participant AIC as AIC 核
    participant L2 as L2 Cache
    participant HBM as Global Memory
    participant WS as Workspace

    Note over AIC,L2: 处理 L2 Tile - outIndex,inIndex
    AIC->>HBM: 加载 A[mOffset:mOffset+singleCoreM, kOffset:kOffset+singleCoreK]
    HBM-->>L2: A 数据驻留 L2
    AIC->>HBM: 加载 B[kOffset:kOffset+singleCoreK, nOffset:nOffset+singleCoreN]
    HBM-->>L2: B 数据驻留 L2

    Note over AIC,L2: K 分片循环
    loop 每个 kIndex
        AIC->>L2: 读取 A/B - L2 命中
        AIC->>AIC: Cube Compute
        AIC->>WS: 写入 Workspace Ping/Pong
    end

    Note over AIC,WS: AIV 归约
    AIC->>AIC: 通知 AIV
    AIC->>WS: AIV 读取并 Add 归约
    WS->>HBM: 写回 C 块 
```

## 核函数设计

### 模板接口

#### MultiCoreSplitK 接口

```mermaid
classDiagram
    class MatMulMultiCoreSplitK~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, FIXPIPE_OPT~ {
        +MatMulMultiCoreSplitK(aGM, bGM, cGM, biasGM, matmulTilingData, workspaceGM, enAtomic)
    }

    class ClearOutput~C_T~ {
        +ClearOutput(cGlobal, tiling, pipe)
    }

    class MatMulBlockMultiCoreSplitK~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE~ {
        +MatMulBlockMultiCoreSplitK(aGM, bGM, cGM, biasGM, tiling, enAtomic)
    }

    MatMulMultiCoreSplitK --> MatMulBlockMultiCoreSplitK : AIC调用
    MatMulBlockMultiCoreSplitK --> ClearOutput : 非原子模式
```

#### KernelDeterministicSplitK 接口

```mermaid
classDiagram
    
    class MatMulKernelDeterministicSplitK~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, FIXPIPE_OPT~ {
        +MatMulKernelDeterministicSplitK(aGM, bGM, cGM, biasGM, matmulTilingData, workspaceGM, enAtomic)
    }

    class MatMulMultiCoreSplitKDivide~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE~ {
        +MatmulImpl mmnk
        +MatmulImpl mmmk_33
        +MatmulImpl mmmk
        +MatMulMultiCoreSplitKDivide(aGM, bGM, biasGM, mmOffsetGM, singleSize, isHf32, que, tiling, isBias)
    }

    class MatMulMultiCoreSplitKDivideL2cache~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE~ {
        +MatmulImpl mmNM
        +MatmulImpl mmMN
        +MatMulMultiCoreSplitKDivideL2cache(aGM, bGM, biasGM, mmOffsetGM, singleSize, isHf32, que, tiling, isBias)
    }

    class ReduceKInUb~C_TYPE~ {
        +ReduceKInUb(cGM, mmGM, coreSize, singleSize, totalSize, outSize, cnt, singleCoreN, n, tmpBuf, orderFlag, tiling)
    }

    class ReduceKInUbL2cache~C_TYPE~ {
        +ReduceKInUbL2cache(cGM, mmGM, coreSize, singleSize, totalSize, outSize, mCnt, nCnt, singleCoreN, n, tmpBuf, orderNMFlag, tiling)
    }

    class ReduceKNzInUb~C_TYPE~ {
        +ReduceKNzInUb(cGM, mmGM, coreSize, singleSize, totalSize, outSize, cnt, singleCoreN, n, tmpBuf, orderFlag, tiling, mCnt, nCnt, originM)
    }

    class ReduceKInUbNzL2cache~C_TYPE~ {
        +ReduceKInUbNzL2cache(cGM, mmGM, coreSize, singleSize, totalSize, outSize, mCnt, nCnt, singleCoreN, n, tmpBuf, orderNMFlag, tiling, originM)
    }

    class SplitKVectorProcess~T~ {
        +SplitKVectorProcess(ubSrc1, ubSrc2, gmSrc, ubDst, gmDst, vIndex, index, currentLoop, dataSizeToMove, dataSize, coreSize, singleSize, singleCoreNum, singleCoreN, n, cnt, orderFlag)
    }

    class SplitKVectorNZProcess~T~ {
        +SplitKVectorNZProcess(gmSrc, gmDst, copyElemNum, currSplitN, singleCoreNum, singleSize, oriN, ubSrc1, ubSrc2, ubDst)
    }

    MatMulKernelDeterministicSplitK --> MatMulMultiCoreSplitKDivide : AIC非L2cache
    MatMulKernelDeterministicSplitK --> MatMulMultiCoreSplitKDivideL2cache : AIC L2cache
    MatMulKernelDeterministicSplitK --> ReduceKInUb : AIV非L2cache ND
    MatMulKernelDeterministicSplitK --> ReduceKInUbL2cache : AIV L2cache ND
    MatMulKernelDeterministicSplitK --> ReduceKNzInUb : AIV非L2cache NZ
    MatMulKernelDeterministicSplitK --> ReduceKInUbNzL2cache : AIV L2cache NZ
    ReduceKInUb --> SplitKVectorProcess
    ReduceKInUbL2cache --> SplitKVectorProcess
    ReduceKNzInUb --> SplitKVectorNZProcess
    ReduceKInUbNzL2cache --> SplitKVectorNZProcess
```

### 模板参数设计

#### MultiCoreSplitK 模板参数

| 参数          | 类型               | 默认值 | 含义                                        |
| ------------- | ------------------ | ------ | ------------------------------------------- |
| `A_TYPE`      | MatmulType         | —      | A 矩阵类型描述 - 位置、格式、数据类型、转置 |
| `B_TYPE`      | MatmulType         | —      | B 矩阵类型描述                              |
| `C_TYPE`      | MatmulType         | —      | C 矩阵类型描述                              |
| `BIAS_TYPE`   | MatmulType         | —      | 偏置类型描述                                |
| `FIXPIPE_OPT` | FIXPIPE_OPT_SELECT | `BASE` | 输出优化模式选择                            |

#### KernelDeterministicSplitK 模板参数

| 参数          | 类型               | 默认值 | 含义                                        |
| ------------- | ------------------ | ------ | ------------------------------------------- |
| `A_TYPE`      | MatmulType         | —      | A 矩阵类型描述 - 位置、格式、数据类型、转置 |
| `B_TYPE`      | MatmulType         | —      | B 矩阵类型描述                              |
| `C_TYPE`      | MatmulType         | —      | C 矩阵类型描述                              |
| `BIAS_TYPE`   | MatmulType         | —      | 偏置类型描述                                |
| `FIXPIPE_OPT` | FIXPIPE_OPT_SELECT | `BASE` | 输出优化模式选择                            |

**FIXPIPE_OPT_SELECT 枚举**：

| 值                     | 含义                    |
| ---------------------- | ----------------------- |
| `BASE`                 | 基础模式                |
| `BASE_ENABLE_ALIGNOUT` | 启用对齐输出            |
| `VEC_NZ2ND_UNALIGNOUT` | Vector NZ到ND非对齐输出 |

**MatmulConfig 配置常量**（[mat_mul_v3_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h)）：

| 配置名              | 含义                      | 使用场景                   |
| ------------------- | ------------------------- | -------------------------- |
| `MM_CFG_NO_PRELOAD` | 禁用预加载，启用 UnitFlag | MultiCoreSplitK            |
| `MM_CFG_PRELOAD_MK` | M-K 方向预加载            | DeterministicSplitK MK方向 |
| `MM_CFG_PRELOAD_NK` | N-K 方向预加载            | DeterministicSplitK NK方向 |

**关键常量**：

| 常量                      | 值      | 说明                                          |
| ------------------------- | ------- | --------------------------------------------- |
| `NUM_AIV_TO_AIC_RATIO`    | 2       | AIV 与 AIC 核数配比                           |
| `SYNC_AIC_FLAG`           | 1       | MultiCoreSplitK 同步标记 - NPU_ARCH 3003/3113 |
| `AIC_SYNC_AIV_FLAG`       | 6       | AIC到AIV 通知标记                             |
| `AIV_SYNC_AIC_FLAG`       | 4       | AIV到AIC 通知标记                             |
| `ND2NZ_AIV_SYNC_AIC_FLAG` | 8       | ND2NZ 场景同步标记                            |
| `ALIGN_BYTE`              | 256     | 对齐字节数                                    |
| `MAX_NUM`                 | 12*1024 | UB 单次最大处理元素数                         |



### 初始化流程

#### MultiCoreSplitK 初始化

```mermaid
sequenceDiagram
    participant Host as Host
    participant Entry as MatMulMultiCoreSplitK
    participant Block as MatMulBlockMultiCoreSplitK
    participant Clear as ClearOutput
    participant MM as MatmulImpl

    Host->>Entry: MatMulMultiCoreSplitK(aGM, bGM, cGM, biasGM, tilingData, workspaceGM, enAtomic)

    alt AIV 核
        Entry->>Entry: 直接返回
    end

    alt AIC 核
        Entry->>Block: MatMulBlockMultiCoreSplitK(aGM, bGM, cGM, biasGM, tiling, enAtomic)
        Block->>Block: SetGlobalBuffer for A/B/C
        alt enAtomic == 0
            Block->>Clear: ClearOutput(cGlobal, tiling, pipe)
            Note over Clear: 多核并行清零 C GM
        end
        Block->>Block: SetAtomicNone
        alt GetBlockIdx >= usedCoreNum
            Block->>Block: CrossCoreSetFlag/CrossCoreWaitFlag 后返回
        end
        Block->>MM: SetSubBlockIdx(0)
        Block->>MM: Init(&tiling, &pipe)
        Block->>MM: SetOrgShape(M, N, Ka, Kb, N)
        Note over Block,MM: 计算核坐标 mIndex/nIndex/kIndex
        Note over Block,MM: 计算尾块 mCoreUse/nCoreUse/kCoreUse
        Block->>MM: SetSingleShape(mCoreUse, nCoreUse, kCoreUse)
    end
```

#### DeterministicSplitK 初始化

```mermaid
sequenceDiagram
    participant Host as Host
    participant Entry as MatMulKernelDeterministicSplitK
    participant AIC as AIC 核路径
    participant AIV as AIV 核路径
    participant MM as MatmulImpl

    Host->>Entry: MatMulKernelDeterministicSplitK(aGM, bGM, cGM, biasGM, tilingData, workspaceGM, enAtomic)

    alt AIV 核
        AIV->>AIV: 核数检查 >= usedCoreNum*2 则返回
        AIV->>AIV: InitBuffer(tmpBuf, TOTAL_UB_SIZE)
        alt enAtomic
            AIV->>AIV: SetAtomicAdd float
        end
        Note over AIV: 根据 isL2cacheSplit 和 NZ 格式选择归约函数
    end

    alt AIC 核
        AIC->>AIC: 核数检查 >= usedCoreNum 则同步后返回
        AIC->>AIC: 计算 Workspace 偏移 mmOffsetGM
        AIC->>AIC: 构造 float 类型的 C 类型 cType
        Note over AIC: 根据 NZ 格式组合选择模板参数
        alt isL2cacheSplit
            AIC->>MM: MatMulMultiCoreSplitKDivideL2cache 初始化
        else 非L2cache
            AIC->>MM: MatMulMultiCoreSplitKDivide 初始化
        end
        Note over AIC,MM: 根据 iterateOrder 选择 mmnk/mmmk/mmmk_33
        AIC->>MM: SetSubBlockIdx(0)
        AIC->>MM: Init(&tiling, que)
        AIC->>MM: SetOrgShape(...)
        alt isHf32
            AIC->>MM: SetHF32(true, 1)
        end
    end
```

### Iterate 数据流

#### MultiCoreSplitK Iterate 数据流

```mermaid
sequenceDiagram
    participant GM as Global Memory
    participant L1 as L1 Buffer
    participant L0 as L0A/L0B Buffer
    participant L0C as L0C Buffer
    participant Cube as Cube Core

    Note over GM,L0C: 单次 Iterate 数据流 - MultiCoreSplitK

    GM->>L1: A 矩阵块 - mIndex*singleCoreM*Ka + kIndex*singleCoreK
    GM->>L1: B 矩阵块 - kIndex*singleCoreK + nIndex*singleCoreN*Kb
    L1->>L0: MTE1 搬运
    L0->>Cube: Cube Core 计算
    Cube->>L0C: 写入结果 - mCoreUse * nCoreUse

    Note over GM,L0C: 跨核同步
    Cube->>Cube: CrossCoreSetFlag SYNC_AIC_FLAG
    Cube->>Cube: CrossCoreWaitFlag SYNC_AIC_FLAG

    Note over GM,L0C: 原子加写入 C GM
    L0C->>GM: GetTensorC(cGlobal[offsetC], 1) - AtomicAdd
```

#### DeterministicSplitK Iterate 数据流

```mermaid
sequenceDiagram
    participant GM as Global Memory
    participant L1 as L1 Buffer
    participant L0 as L0A/L0B Buffer
    participant L0C as L0C Buffer
    participant Cube as Cube Core
    participant WS as Workspace - GM
    participant UB as UB - VECCALC
    participant Vec as Vector Core

    Note over GM,Vec: AIC 阶段 - Cube 计算

    GM->>L1: A/B 矩阵块
    L1->>L0: MTE1 搬运
    L0->>Cube: Cube Core 计算
    Cube->>L0C: 写入结果 float

    Note over GM,Vec: K 分片循环内累加
    L0C->>WS: GetTensorC(cGlobal[offsetC], kIndex!=index)
    Note over WS: 首片直接写入, 后续分片累加

    Note over GM,Vec: AIC到AIV 同步
    Cube->>Vec: AIC_SYNC_AIV_FLAG 通知

    Note over GM,Vec: AIV 阶段 - Vector 归约

    WS->>UB: CopyGmToUbufAlign 读取第0个核中间结果
    loop j = 1..singleCoreNum-1
        WS->>UB: 读取第j个核中间结果
        UB->>UB: Add 归约
    end
    UB->>UB: Cast 类型转换 - half场景
    UB->>GM: CopyUbufToGmAlign 写入 C GM

    Note over GM,Vec: AIV到AIC 同步
    Vec->>Cube: AIV_SYNC_AIC_FLAG 通知
```



## 走入条件

多核切K模板的走入场景包括：

- **MultiCoreSplitK：**
    - LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 MULTI_CORE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI **且** MixNd2Nz 为 MIXND2NZ_FALSE
- **DeterministicSplitK**：
    - LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 DETERMINISTIC_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI
    - LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 DETERMINISTIC_SPLIT_K **且** FixOpti 为 VEC_NZ2ND_UNALIGNOUT

## 附录 A：关键代码文件索引

| 文件                                                         | 功能                             |
| ------------------------------------------------------------ | -------------------------------- |
| [mat_mul_multi_core_splitk_kernel.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_multi_core_splitk_kernel.h) | MultiCoreSplitK 核函数主逻辑     |
| [mat_mul_deterministic_splitk_kernel.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_deterministic_splitk_kernel.h) | DeterministicSplitK 核函数主逻辑 |
| [mat_mul_v3_tiling_data.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h) | Tiling 数据结构定义              |
| [mat_mul_v3_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h) | 公共常量与工具函数               |
| [matmul_v3_base_tiling.cpp](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp) | Host 侧 Tiling 计算逻辑          |

## 附录 B：函数调用关系

```mermaid
graph TD
    MCSK["MatMulMultiCoreSplitK<br/>入口函数"]
    DSK["MatMulKernelDeterministicSplitK<br/>入口函数"]

    MCSK -->|"AIC"| BMCSK["MatMulBlockMultiCoreSplitK"]
    BMCSK --> CO["ClearOutput"]
    BMCSK --> MM1["MatmulImpl<br/>MM_CFG_NO_PRELOAD"]

    DSK -->|"AIC"| DIV["MatMulMultiCoreSplitKDivide<br/>非L2cache"]
    DSK -->|"AIC"| DIVL2["MatMulMultiCoreSplitKDivideL2cache<br/>L2cache"]
    DIV --> MM2["MatmulImpl<br/>PRELOAD_MK/NK"]
    DIVL2 --> MM3["MatmulImpl<br/>PRELOAD_MK/NK"]

    DSK -->|"AIV 非L2cache ND"| RNU["ReduceKInUb"]
    DSK -->|"AIV L2cache ND"| RL2["ReduceKInUbL2cache"]
    DSK -->|"AIV 非L2cache NZ"| RNZ["ReduceKNzInUb"]
    DSK -->|"AIV L2cache NZ"| RNZL2["ReduceKInUbNzL2cache"]

    RNU --> SVP["SplitKVectorProcess"]
    RL2 --> SVPL2["SplitKVectorProcessL2cache"]
    RNZ --> SVNZNZ["SplitKVectorNZProcess"]
    RNZL2 --> SVNZNZ
```

