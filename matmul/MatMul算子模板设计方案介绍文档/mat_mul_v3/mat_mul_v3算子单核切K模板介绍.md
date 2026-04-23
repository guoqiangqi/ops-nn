# mat_mul_v3算子单核切K模板介绍

本文介绍**Atlas A2 训练系列产品/Atlas A2 推理系列产品**的mat_mul_v3算子的单核切K模板设计实现。

## 涉及模板头文件

- [MatMulSingleCoreSplitKKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_kernel.h)
- [MatMulSingleCoreSplitKKernelGmToL1](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_kernel_gm_to_l1.h)
- [MatMulUnAlignedSingleCoreSplitKKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_unaligned_sc_splitk_kernel.h)
- [MatMulUnAlignedSingleCoreSplitKKernelGmToL1](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_unaligned_sc_splitk_kernel_gm_to_l1.h)

## 计算流程图

<img src="https://raw.gitcode.com/user-images/assets/7665709/ae1c1e0a-39f4-4544-afe6-3bef2fea75ba/image_719635667420277.png" alt="image_719635667420277.png" title="image_719635667420277.png" style="zoom:80%;" />

## 概述

相比base模板，为了减少读取数据量，进一步增大baseM, baseN，考虑将baseM * baseK的tile块直接与对应的所有baseK * baseN的tile块完成计算，此时输出L0baseM * L0baseN的基本块无法在L0C常驻累加，需要进行单核切K，将部分和及时搬出暂存到GM上，通过原子加（atomicAdd）累加部分和。

将传统的(m, n, k)的循环顺序转变为(m, k, n)的循环遍历顺序，从而将矩阵A的搬运提取到无关轴n外部，减少矩阵A的重复搬运。但由于L0C大小限制，遍历n轴过程中需要输出搬至DDR中，同时为了保证精度需要按照FP32搬出，并在DDR上做FP32累加，因此增加了数据搬出量。

|         | 读取数据量                    | 写出数据量      |
| ------- | ----------------------------- | --------------- |
| base    | (1/baseN+1/baseM) * M * N * K | M * N           |
| 单核切K | (1/N+1/baseM) * M * N * K     | M * N * K/baseK |

相比基础模板，单核切K模板的收益来源于baseM增大，搬入数据量减少；但是每次产生的部分和不能在L0C上完成累加，带来了额外的搬出量开销。单核切K策略适用于K方向较大的矩阵计算场景，此时搬入量和总体计算量大，单核切K通过将搬入置换成搬出，尽量让搬出与搬入均衡，从而达到提升性能的目的。

<img src="https://raw.gitcode.com/user-images/assets/7665709/afd0a387-6bda-4279-b1a1-ea4bda9c5c88/image_371908511164640.png" alt="image_371908511164640.png" title="image_371908511164640.png" style="zoom:80%;" />

<img src="https://raw.gitcode.com/user-images/assets/7665709/7ca2b12c-1220-461e-8d15-dbe88576ddce/image_809221972609227.png" alt="image_809221972609227.png" title="image_809221972609227.png" style="zoom:80%;" />

切K模板存在两个逻辑：M/K/N循环（`ProcessBlockMKN`）和N/K/M循环（`ProcessBlockNKM`）。M方向维度较大时，使能N/K/M遍历；N方向维度较大时，使能M/K/N遍历。以M/K/N循环为例，其代码逻辑如下图所示

```python
for N/singleCoreN:      # 33算法中AL1的m轴载入128*3的大小
    for M/384: # 33算法中AL1的m轴载入128*3的大小
        for K/384: # 33算法中AL1/BL1的k轴载入128*3的大小
            copy_gm_to_l1(AL1) # (384, 384)切块大小
            for singleCoreN/128: # 33算法中BL1的n轴单词载入128*3的大小
                copy_gm_to_l1(BL1)  # (384, 128)切块大小
```



## Tiling 设计

SingleCoreSplitK 模板的 Tiling 采用三级分块策略，从全局矩阵到 Cube 计算单元逐级细化：

```mermaid
flowchart TB
    subgraph Level1["多核分块 (M×N 网格)"]
        direction TB
        subgraph L1_R0[" "]
            L1_00["Block(0,0)"] --- L1_01["Block(0,1)"] --- L1_02["..."]
        end
        subgraph L1_R1[" "]
            L1_10["Block(1,0)"] --- L1_11["Block(1,1)"] --- L1_12["..."]
        end
        subgraph L1_R2[" "]
            L1_20["..."] --- L1_21["..."] --- L1_22["..."]
        end
    end

    subgraph Level2["单核内块 (innerBlockM × innerBlockN)"]
        direction TB
        subgraph L2_R0[" "]
            L2_00["Inner(0,0)"] --- L2_01["Inner(0,1)"] --- L2_02["..."]
        end
        subgraph L2_R1[" "]
            L2_10["Inner(1,0)"] --- L2_11["Inner(1,1)"] --- L2_12["..."]
        end
    end

    subgraph Level3["Cube 基本块 (baseM × baseN)"]
        direction TB
        L3_00["Cube(0)"] --- L3_01["Cube(1)"] --- L3_02["..."]
    end

    Level1 --> Level2 --> Level3
```

| 层级        | 尺寸                      | 数量参数                | 含义                                  |
| ----------- | ------------------------- | ----------------------- | ------------------------------------- |
| 多核分块    | singleCoreM × singleCoreN | mCnt × nCnt             | 多核任务分配单元                      |
| 单核内块    | innerBlockM × innerBlockN | innerLoopM × innerLoopN | 单核内迭代单元                        |
| Cube 基本块 | baseM × baseN             | stepM × stepN           | Cube Core 一次 Iterate 的硬件计算单元 |
| K 切片      | singleCoreK               | loopK                   | Split-K 维度切分                      |

Tiling 数据由 Host 侧计算并传递到 Device 侧，其核心结构为 `MatmulTilingData`：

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
        +uint32_t stepM
        +uint32_t stepN
        +uint32_t usedCoreNum
        +uint32_t isBias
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

    MatmulTilingData *-- TCubeTiling
    MatmulTilingData *-- L2cacheTilePara
    MatmulTilingData *-- MatMulRunInfo
```



## 片上内存资源设计

### 标准路径内存分配

标准路径使用 `MatmulImpl` 内部管理 L0A/L0B/L0C 缓冲区，核函数无需手动分配 L1 缓冲区。内存使用如下：

| 缓冲区      | 位置    | 用途                | 管理方式                                   |
| ----------- | ------- | ------------------- | ------------------------------------------ |
| aGlobal_    | GM      | A 矩阵全局张量      | SetGlobalBuffer                            |
| bGlobal_    | GM      | B 矩阵全局张量      | SetGlobalBuffer                            |
| cGlobal_    | GM      | C 矩阵全局张量      | SetGlobalBuffer                            |
| biasGlobal_ | GM      | Bias 全局张量       | SetGlobalBuffer                            |
| L0A/L0B/L0C | 片上    | MatmulImpl 内部管理 | mm_.Init 自动分配                          |
| ubBuf_      | VECCALC | V 核 Cast 工作空间  | pipe\_->InitBuffer(ubBuf\_, TOTAL_UB_SIZE) |

### GmToL1 路径内存分配

GmToL1 路径手动管理 L1 缓冲区，采用 Ping/Pong/Peng 三缓冲策略实现计算与搬运重叠：

```mermaid
graph LR
    subgraph "L1 Buffer 分配 (512KB / 511KB)"
        direction TB
        B_PING["bL1Ping 64KB (stepM≤2)，48KB (stepM=3)"]
        B_PONG["bL1Pong 64KB / 48KB"]
        A_PING["aL1Ping 64KB / 48KB"]
        A_PONG["aL1Pong 64KB / 48KB"]
        A_PENG["aL1Peng 48KB (仅 stepM=3)"]
    end

    subgraph "L0C Buffer 分配 (128KB)"
        direction TB
        L0C_PING["L0cPing_ 64KB"]
        L0C_PONG["L0cPong_ 64KB"]
    end
```

具体分配逻辑：

| stepM  | L1 总大小                          | B 矩阵分块 | A 矩阵分块 | 每块大小 |
| ------ | ---------------------------------- | ---------- | ---------- | -------- |
| 1 或 2 | 512KB（无 Bias）/ 511KB（有 Bias） | 2 × 64KB   | 2 × 64KB   | 64KB     |
| 3      | 512KB / 511KB                      | 2 × 48KB   | 3 × 48KB   | 48KB     |

L0C 缓冲区固定分配 128KB，Ping/Pong 各 64KB：

```cpp
pipe_->InitBuffer(C01Ping_, 1, LOC_MAX_SIZE_910B / 2);  // 64KB
pipe_->InitBuffer(C01Pong_, 1, LOC_MAX_SIZE_910B / 2);  // 64KB
L0cPing_ = C01Ping_.template AllocTensor<float>();
L0cPong_ = C01Pong_.template AllocTensor<float>();
```

### 数据搬运与事件同步机制

GmToL1 路径使用硬件事件实现 L1 缓冲区的 Ping/Pong 切换和计算-搬运重叠：

```mermaid
sequenceDiagram
    participant MTE2 as MTE2 (GM→L1)
    participant MTE1 as MTE1 (L1→L0A/L0B)
    participant CUBE as Cube (计算)
    participant FIX as FIX (L0C→GM)

    Note over MTE2,FIX: A 矩阵 Ping/Pong 搬运与计算重叠
    MTE2->>MTE1: CopyInAl1(Ping) → SetFlag(MTE2_MTE1)
    MTE2->>MTE1: CopyInAl1(Pong) → SetFlag(MTE2_MTE1)
    MTE1->>CUBE: WaitFlag(MTE2_MTE1) → SetTensorA(aL1Ping)
    CUBE->>FIX: Iterate → Fixpipe → SetFlag(FIX_M)
    FIX->>MTE2: WaitFlag(MTE1_MTE2) → 释放 L1 Ping 缓冲区
    MTE2->>MTE1: CopyInAl1(Ping, nextK) → 预取下一 K 块
```

### L2 缓存优化

在 Process 入口处，根据遍历模式设置 L2 缓存策略：

- **MKN 模式**：若 M 方向仅一块（stepM×baseM == M），则 B 矩阵只搬运一次，禁用 B 的 L2 缓存
- **NKM 模式**：若 N 方向仅一块（stepN×baseN == N），则 A 矩阵只搬运一次，禁用 A 的 L2 缓存

```cpp
if (IS_NKM && stepN * baseN == N) {
    aGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
} else if (!IS_NKM && stepM * baseM == M) {
    bGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
}
```



## 核函数设计



### 模板接口

```mermaid
classDiagram
    class MatmulSingleCoreSplitKBaseBlock {
        +SingleCoreSplitKBaseBlockArgs params_
        +BlockOffset offset_
        +MatmulTilingData* matmulTilingData_
        +Init(matmulTilingData)
        +UpdateBlockCnt()
        +InitBlockIndex()
        +UpdateBlockParamsMk(innerMIndex, kIndex)
        +UpdateBlockParamsNk(innerNIndex, kIndex)
        +UpdateBlockIndex()
        +CalcGMOffset(innerMIndex, kIndex, innerNIndex, isNKM)
    }

    class MatMulBaseKernelSingleCoreSplitK~A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, IS_NKM~ {
        +BLOCK_TYPE block_
        +MatmulImpl mm_
        +GlobalTensor aGlobal_, bGlobal_, cGlobal_, biasGlobal_
        +TPipe* pipe_
        +Init(aGM, bGM, cGM, biasGM, offsetWGM, workspaceGM, tiling, pipe)
        +UnAlignedInit(...)
        +ProcessBlockMKN(cGM, srcAddr, ubBuf)
        +ProcessBlockNKM(cGM, srcAddr, ubBuf)
        +Process(cGM, srcAddr, ubBuf)
        +UnAlignedProcess(enAtomic)
        +SetParamAndExec(kIndex, enAtomic)
        +Exector(enAtomic)
        +End()
    }

    class MatMulSingleCoreSplitKKernel~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, IS_NKM~ {
        +MatMulBaseKernelSingleCoreSplitK mmcBaseKernel_
        +SingleCoreSplitKParams innerParams_
        +TPipe* pipe_
        +TBuf ubBuf_
        +GlobalTensor cTmpGlobal_, matmulOutput_, castCGm_
        +Init(...)
        +Process(enAtomic)
        +NNot128AlignProcess(enAtomic)
        +ProcessRemovePaddingImpl()
        +End()
    }

    class MatMulBaseKernelSingleCoreSplitKGmToL1~A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG~ {
        +BLOCK_TYPE block_
        +MatmulImpl mm_
        +LocalTensor aL1Ping, aL1Pong, aL1Peng
        +LocalTensor bL1Ping, bL1Pong
        +LocalTensor L0cPing_, L0cPong_
        +TBuf l1TBuf_
        +TQue C01Ping_, C01Pong_
        +Init(...)
        +Process(cGM, srcAddr, ubBuf)
        +UnAlignedProcess(enAtomic)
        +CopyInAl1(mloop, realK, kLoop, k0)
        +CopyInBl1(bpingflag, realK, kLoop, realN, nLoop)
        +AMatMulB(bpingflag, nloop, k_real, n_real, kIndex, aL1, event, mloop)
        +ProcessBaseMNK(lastK, realK, nextRealK, kIndex)
        +End()
    }

    class MatMulSingleCoreSplitKKernelGmToL1~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG~ {
        +MatMulBaseKernelSingleCoreSplitKGmToL1 mmcBaseKernel_
        +SingleCoreSplitKParams innerParams_
        +Init(...)
        +Process(enAtomic)
        +NNot128AlignProcess(enAtomic)
        +End()
    }

    class SingleCoreSplitKBaseBlockArgs {
        +bool isTransposeA / isTransposeB
        +uint32_t isHf32
        +uint64_t mCnt / nCnt / kCnt
        +uint64_t mCoreTail / nCoreTail / kCoreTail
        +uint64_t loopK
        +uint64_t innerBlockM / innerBlockN
        +uint64_t innerLoopM / innerLoopN
        +bool atomicAddFlag
        +uint64_t index / totalCnt / round / realRound / preCoreNum
        +uint64_t mCoreUse / nCoreUse / kCoreUse
        +uint64_t mIndex / nIndex
        +uint64_t innerSingleCoreM / innerSingleCoreN
        +uint64_t outNAlign / c0Size
        +uint64_t alignedOriM / alignedOriN / alignedKaSize / alignedKbSize
        +uint32_t rowOrder
    }

    class BlockOffset {
        +uint64_t offsetA
        +uint64_t offsetB
        +uint64_t offsetC
        +uint64_t offsetBias
    }

    MatMulBaseKernelSingleCoreSplitK *-- MatmulSingleCoreSplitKBaseBlock
    MatmulSingleCoreSplitKBaseBlock *-- SingleCoreSplitKBaseBlockArgs
    MatmulSingleCoreSplitKBaseBlock *-- BlockOffset
    MatMulSingleCoreSplitKKernel *-- MatMulBaseKernelSingleCoreSplitK
    MatMulBaseKernelSingleCoreSplitKGmToL1 *-- MatmulSingleCoreSplitKBaseBlock
    MatMulSingleCoreSplitKKernelGmToL1 *-- MatMulBaseKernelSingleCoreSplitKGmToL1
```

#### MatMulBaseKernelSingleCoreSplitK 模板参数

| 参数          | 类型         | 默认值                            | 含义                                         |
| ------------- | ------------ | --------------------------------- | -------------------------------------------- |
| `A_TYPE`      | MatmulType   | —                                 | A 矩阵类型描述（位置、格式、数据类型、转置） |
| `B_TYPE`      | MatmulType   | —                                 | B 矩阵类型描述                               |
| `L0C_TYPE`    | MatmulType   | —                                 | L0C 输出类型描述（通常为 FP32）              |
| `OUTPUT_TYPE` | MatmulType   | —                                 | 最终输出类型描述                             |
| `BIAS_TYPE`   | MatmulType   | —                                 | 偏置类型描述                                 |
| `BLOCK_TYPE`  | class        | `MatmulSingleCoreSplitKBaseBlock` | 分块管理策略类                               |
| `MM_CFG`      | MatmulConfig | `MM_CFG_PRELOAD_MK`               | Matmul 配置                                  |
| `IS_NKM`      | bool         | `false`                           | 是否使用 NKM 遍历模式                        |

#### MatmulConfig 配置常量

| 配置名              | 含义                             |
| ------------------- | -------------------------------- |
| `MM_CFG_MDL`        | MDL 模式，GmToL1 路径默认配置    |
| `MM_CFG_NO_PRELOAD` | 禁用预加载，启用 UnitFlag        |
| `MM_CFG_PRELOAD_MK` | M-K 方向预加载，标准路径默认配置 |
| `MM_CFG_PRELOAD_NK` | N-K 方向预加载                   |

### 初始化流程

```mermaid
sequenceDiagram
    participant Host as Host
    participant Kernel as MatMulSingleCoreSplitKKernel
    participant BaseKernel as MatMulBaseKernelSingleCoreSplitK
    participant Block as MatmulSingleCoreSplitKBaseBlock
    participant MM as MatmulImpl

    Host->>Kernel: Init(aGM, bGM, cGM, biasGM, offsetWGM, workspaceGM, tilingData, pipe)

    Kernel->>BaseKernel: Init(...)
    
    BaseKernel->>Block: Init<A_TYPE, B_TYPE, L0C_TYPE, BIAS_TYPE>(tilingData)
    Note over Block: 解析 TCubeTiling
    Note over Block: 计算 mCnt, nCnt, kCnt, totalCnt
    Note over Block: 计算 innerBlockM, innerBlockN, loopK
    Note over Block: 计算 NZ 对齐参数
    Note over Block: 设置 isTransposeA/B, isHf32

    BaseKernel->>BaseKernel: InitInputs(aGM, bGM, cGM, biasGM)
    Note over BaseKernel: SetGlobalBuffer for A/B/C/Bias

    BaseKernel->>MM: SetSubBlockIdx(0)
    BaseKernel->>MM: Init(&matmulTiling, pipe)
    Note over MM: 初始化 Cube 计算引擎

    BaseKernel->>BaseKernel: SetOrgShape()
    Note over BaseKernel: 根据 NZ 格式设置原始形状

    Kernel->>Kernel: InitInputs(...)
    Note over Kernel: 设置 workspace 地址
    Note over Kernel: 初始化 V 核 UB 缓冲区

    alt N 不对齐 128 字节
        Kernel->>BaseKernel: UnAlignedInit(...)
    else N 对齐
        Kernel->>BaseKernel: Init(...)
    end
```

### GmToL1 路径的 ProcessBaseMNK 流程

GmToL1 路径的核心计算循环 `ProcessBaseMNK` 实现了三重循环（N 内块 × M 内块 × K 切片），并通过事件机制实现搬运与计算的最大重叠：

```mermaid
sequenceDiagram
    participant DMA as MTE2 (DMA搬运)
    participant L1 as L1 Buffer
    participant CUBE as Cube (计算)
    participant FIX as Fixpipe (写回)

    Note over DMA: 预取 A(Ping), A(Pong), B(Ping)
    DMA->>L1: CopyInAl1(M0, k0, K0)
    DMA->>L1: CopyInAl1(M1, k0, K0)
    DMA->>L1: CopyInBl1(Ping, k0, K0, N0)

    loop nloop = 0 to nnloop-1
        Note over CUBE: A(Ping) × B(Ping/Pong)
        CUBE->>FIX: AMatMulB(Ping, nloop, ...)
        FIX->>FIX: Fixpipe → GM

        alt nmloop >= 2
            Note over CUBE: A(Pong) × B(Ping/Pong)
            CUBE->>FIX: AMatMulB(Pong, nloop, ...)
            FIX->>FIX: Fixpipe → GM
        end

        alt nmloop == 3
            Note over CUBE: A(Peng) × B(Ping/Pong)
            CUBE->>FIX: AMatMulB(Peng, nloop, ...)
            FIX->>FIX: Fixpipe → GM
        end

        Note over DMA: 释放 B 缓冲区，预取下一 N 块
        DMA->>L1: SetFlag(MTE1_MTE2) → CopyInBl1(pong, ...)

        alt lastN && !lastK
            DMA->>L1: CopyInBl1(nextK) → 预取下一 K 块
        end

        alt lastN
            DMA->>L1: CopyInAl1(nextK) → 预取下一 K 的 A 块
        end
    end
```



### Iterate 数据流

```mermaid
sequenceDiagram
    participant GM as Global Memory
    participant L2 as L2 Cache
    participant L1 as L1 Buffer
    participant L0 as L0A/L0B Buffer
    participant L0C as L0C Buffer
    participant Cube as Cube Core

    Note over GM,L0C: 单次 Iterate 数据流 (Split-K 单次迭代)

    GM->>L2: A 矩阵块 (innerSingleCoreM × singleCoreK)
    GM->>L2: B 矩阵块 (singleCoreK × innerSingleCoreN)
    L2->>L1: MTE2 搬运
    L1->>L0: MTE1 搬运
    L0->>Cube: Cube Core 计算
    Cube->>L0C: 写入结果 (baseM × baseN)
    
    alt kIndex == 0
        L0C->>GM: IterateAll 直接写回
    else kIndex > 0
        L0C->>GM: IterateAll + AtomicAdd 累加
    end

    opt 有偏置且 kIndex == 0
        GM->>L1: Bias (singleCoreN)
        L1->>Cube: 叠加偏置
    end
```



## 走入条件

当前mat_mul_v3的TilingKey使用模板编程的方式实现，并根据5个模板参数控制走入的kernel：

- LoadMode: 全载方式，可选值包括`BASE_FULLLOAD`、`AL1_FULLLOAD`、`BL1_FULLLOAD`
- SplitCoreMode：分核方式，可选值包括`BASE_SPLIT_K`、`SINGLE_CORE_SPLIT_K`、`DETERMINISTIC_SPLIT_K`、`MULTI_CORE_SPLIT_K`、`SINGLE_CORE_NKM_SPLIT_K`、`SINGLE_CORE_SPLIT_K_GM_TO_L1`
- FixOpti：对齐方式，可选值包括`BASE_FIXOPTI`、`BASE_ENABLE_ALIGNOUT`、`VEC_NZ2ND_UNALIGNOUT`
- MixNd2Nz：nd2nz方式，可选值包括`MIXND2NZ_TRUE`、`MIXND2NZ_FALSE`、`MIXND2NZ_TRUE_PARALLEL`
- SpecialOpt：特定优化方式，可选值包括`K_NOT_SHIFT`、`K_SHIFT`

单核切K模板的走入场景包括：

- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 SINGLE_CORE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 SINGLE_CORE_SPLIT_K_GM_TO_L1 **且** FixOpti 为 BASE_FIXOPTI
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 SINGLE_CORE_NKM_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI **且** MixNd2Nz 为 MIXND2NZ_FALSE



## 附录 A：SingleCoreSplitKBaseBlockArgs 结构体字段含义

| 字段名             | 类型     | 含义                             |
| ------------------ | -------- | -------------------------------- |
| `isTransposeA`     | bool     | A 矩阵是否转置                   |
| `isTransposeB`     | bool     | B 矩阵是否转置                   |
| `isHf32`           | uint32_t | 是否启用 HF32 精度模式           |
| `mCnt`             | uint64_t | M 方向大块数                     |
| `nCnt`             | uint64_t | N 方向大块数                     |
| `kCnt`             | uint64_t | K 方向切分数                     |
| `mCoreTail`        | uint64_t | M 方向尾块大小                   |
| `nCoreTail`        | uint64_t | N 方向尾块大小                   |
| `kCoreTail`        | uint64_t | K 方向尾块大小                   |
| `loopK`            | uint64_t | K 维度循环次数                   |
| `innerBlockM`      | uint64_t | M 方向内块大小                   |
| `innerBlockN`      | uint64_t | N 方向内块大小                   |
| `innerLoopM`       | uint64_t | M 方向内块循环次数               |
| `innerLoopN`       | uint64_t | N 方向内块循环次数               |
| `atomicAddFlag`    | bool     | 当前是否使用 AtomicAdd           |
| `index`            | uint64_t | 当前处理的大块索引               |
| `totalCnt`         | uint64_t | 大块总数                         |
| `round`            | uint64_t | 每核基础处理轮数                 |
| `realRound`        | uint64_t | 当前核实际处理轮数               |
| `preCoreNum`       | uint64_t | 处理完整轮数的前 preCoreNum 个核 |
| `mCoreUse`         | uint64_t | 当前大块实际 M 维度              |
| `nCoreUse`         | uint64_t | 当前大块实际 N 维度              |
| `kCoreUse`         | uint64_t | 当前 K 切片实际大小              |
| `mIndex`           | uint64_t | 当前大块的 M 方向索引            |
| `nIndex`           | uint64_t | 当前大块的 N 方向索引            |
| `innerSingleCoreM` | uint64_t | 当前内块实际 M 维度              |
| `innerSingleCoreN` | uint64_t | 当前内块实际 N 维度              |
| `outNAlign`        | uint64_t | 输出 N 方向对齐大小              |
| `c0Size`           | uint64_t | Cube 基本块 C0 大小              |
| `alignedOriM`      | uint64_t | M 方向对齐后原始大小             |
| `alignedOriN`      | uint64_t | N 方向对齐后原始大小             |
| `alignedKaSize`    | uint64_t | Ka 方向对齐后大小                |
| `alignedKbSize`    | uint64_t | Kb 方向对齐后大小                |
| `rowOrder`         | uint32_t | 遍历顺序控制                     |

## 附录 B：关键代码文件索引

| 文件                                                         | 功能                    |
| ------------------------------------------------------------ | ----------------------- |
| [mat_mul_sc_splitk_kernel.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_kernel.h) | 标准路径核函数主逻辑    |
| [mat_mul_sc_splitk_kernel_gm_to_l1.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_kernel_gm_to_l1.h) | GmToL1 路径核函数主逻辑 |
| [mat_mul_sc_splitk_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_block.h) | 分块管理与索引计算      |
| [mat_mul_v3_tiling_data.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h) | Tiling 数据结构定义     |
| [mat_mul_v3_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h) | 公共常量与工具函数      |

