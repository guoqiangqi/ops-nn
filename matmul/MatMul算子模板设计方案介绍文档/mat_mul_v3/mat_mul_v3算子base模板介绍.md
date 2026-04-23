# mat_mul_v3算子base模板介绍

本文介绍**Atlas A2 训练系列产品/Atlas A2 推理系列产品**的mat_mul_v3算子的base模板设计实现。

## 涉及模板头文件

- [MatmulBaseKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_kernel.h)
- [MatmulBaseUnAlignedKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_unaligned_base_kernel.h)
- [MatmulBaseKernelAL1FullLoad](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_l1_full_load.h)
- [MatmulBaseKernelBL1FullLoad](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_l1_full_load.h)
- [MatmulBaseUnAlignedKernelBL1FullLoad](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_l1_full_load.h)
- [MatmulCvpBaseKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_cvp_base_kernel.h)
- [MatmulBaseAToNZWithBL1FixpipeKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_optimized_fixpipe_algorithm.h)
- [MatmulBaseUnalignedNKernel](https://gitcode.com/cann/ops-nn/blob/master/matmul/mat_mul_v3/op_kernel/mat_mul_optimized_fixpipe_algorithm.h)

## 计算流程图

<img src="https://raw.gitcode.com/user-images/assets/7665709/e1d03951-7ca4-4d47-b0da-3b4509ddf8b1/image_229148952170824.png" alt="image_229148952170824.png" title="image_229148952170824.png" style="zoom:80%;" />

## 概述

下面介绍数据类型采用fp16、L0C上以fp32累加的矩阵运算场景。采用M、N方向分核，将输出矩阵 M*N，根据tiling分成多个基本块（尺寸为baseM * baseN），M/N方向可能非整除，为快用mTail和nTail表示。搬入L0A/L0B、搬出L0C时的tiling数据块尺寸为L0baseM * L0baseN。

m方向基本块个数：`mCnt = ceil(M, baseM)`

n方向基本块个数：`nCnt = ceil(N, baseN)`

根据实际使用的coreNum，计算每个core需要处理多少个基本块，将所有的基本块均匀分布到不同的core上进行计算。

每个基本任务块需要搬运$baseM * K+K * baseN $的数据、计算得到$baseM * baseN$的结果并搬出，由此产生约束：

- $baseM * K+K * baseN <= L1Size $
- $L0baseM * K <= L0ASize $
- $L0baseN * K <= L0BSize $
- $L0baseM * L0baseN <= L0CSize $
- $baseM = L0baseM $
- $baseN = L0baseN$

根据mCnt和nCnt与coreNum的关系选择遍历方式，当前有2种遍历方式：行优先和列优先，分别表示每个核按C矩阵的行、列方向计算完所有基本块，如下图所示。

<img src="https://raw.gitcode.com/user-images/assets/7665709/c4c91ec9-19f2-4677-a628-24af90571577/image_184781455197661.png" alt="image_184781455197661.png" title="image_184781455197661.png" style="zoom: 80%;" />

<img src="https://raw.gitcode.com/user-images/assets/7665709/a965306c-5059-4f5c-86df-56f7f48bae77/image_502604176282422.png" alt="image_502604176282422.png" title="image_502604176282422.png" style="zoom:80%;" />

每个block内，for循环遍历各个基本块，根据输出基本块的大小和位置，计算出对应输入的数据量和位置，送入matmul的api，计算出输出结果。base模板计算流程伪代码如下：

```C++
// 计算基本块大小、尾块大小、每个core处理的基本块数量等必要数据
params.updateinfo();

// 每个core遍历基本块，计算输出结果
for (uint64_t mTileIndex = 0; mTileIndex < mTileCntL2; mTileIndex++) {
	for (uint64_t nTileIndex = 0; nTileIndex < nTileCntL2; nTileIndex++) {
		block_.UpdateBlockCnt(mTileIndex, nTileIndex);
		block_.InitBlockIndex(index);
		for (uint64_t j = 0; j < block_.params_.realRound; j++) {
			// 计算左矩阵输入、右矩阵输入、bias、矩阵输出的GM偏移
			block_.template CalcGMOffset<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mTileIndex, nTileIndex); 
			// 设置Matmul单核计算的形状（singleCoreM、singleCoreN、singleCoreK）                    
			mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN,
			block_.matmulTilingData_->matmulTiling.singleCoreK); 
			SetTensorA();
			SetTensorB();
			mm_.Iterate(); 
			mm_.GetTensorC(); 
			block_.UpdateBlockIndex(); 
		}
	}
}
```

## Tiling 设计

mat_mul_v3算子base模板的Tiling 设计采用四级分块策略，如下图所示：

```mermaid
graph TD
    subgraph "第一级: 全局矩阵 M×N"
        G["全局矩阵 C (M × N)"]
    end

    subgraph "第二级: L2 缓存块"
        L2_0["L2 Tile #0 mL2Split × nL2Split"]
        L2_1["L2 Tile #1 mL2Split × nL2Split"]
        L2_N["L2 Tile #... mL2Split × nL2Split"]
    end

    subgraph "第三级: 单核任务块"
        SC_0["单核任务块 singleCoreM × singleCoreN"]
        SC_1["单核任务块 singleCoreM × singleCoreN"]
    end

    subgraph "第四级: L0C 基本块"
        BASE_0["L0C 基本块 #0 baseM × baseN"]
        BASE_1["L0C 基本块 #1 baseM × baseN"]
    end

    G --> L2_0
    G --> L2_1
    G --> L2_N
    L2_0 --> SC_0
    L2_0 --> SC_1
    SC_0 --> BASE_0
    SC_0 --> BASE_1
```

| 层级       | 尺寸                      | 数量参数                | 含义                                  |
| ---------- | ------------------------- | ----------------------- | ------------------------------------- |
| 问题矩阵   | M × N                     | 1                       | 完整矩阵乘计算尺寸                    |
| L2 缓存块  | mL2Split × nL2Split       | mTileCntL2 × nTileCntL2 | L2 缓存驻留单元                       |
| 单核任务块 | singleCoreM × singleCoreN | mTotalCnt × nTotalCnt   | 多核任务分配的最小单元                |
| L0C 基本块 | baseM × baseN             | —                       | Cube Core 一次 Iterate 的硬件计算单元 |

Tiling 数据由 Host 侧计算并传递到 Device 侧，其核心结构为 [MatmulTilingData](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h)：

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

## 片上内存资源设计

### L2 缓存驻留优化

通过 L2 分块策略，使得在一个 L2 块的遍历周期内，A/B 矩阵的数据可以常驻 L2 缓存，避免重复从 HBM 搬运：

```mermaid
sequenceDiagram
    participant Core as AI Core
    participant L2 as L2 Cache
    participant HBM as Global Memory

    Note over Core,L2: 处理 L2 Tile (0,0)
    Core->>HBM: 加载 A[0:mL2Split, :]
    HBM-->>L2: A 数据驻留 L2
    Core->>HBM: 加载 B[:, 0:nL2Split]
    HBM-->>L2: B 数据驻留 L2

    Note over Core,L2: 处理 L2 Tile (0,0) 内所有任务块
    loop 每个 singleCoreM × singleCoreN 块
        Core->>L2: 读取 A/B（L2 命中）
        Core->>Core: Cube Compute
        Core->>HBM: 写回 C 块
    end

    Note over Core,L2: 处理 L2 Tile (0,1)
    Core->>L2: 读取 A（L2 命中，同 M 行）
    Core->>HBM: 加载 B[:, nL2Split:2*nL2Split]
    HBM-->>L2: B 新数据驻留 L2
```

L2切分的算法流程为：

1. 进行单核计算循环时，L2按Z行走位遍历核计算
2. 根据行列优先，计算单核计算基本块参数、每个核计算的基本块起始index和单核循环的次数
3. 执行单核循环遍历

```c++
for j in range(round): 
	// 多核N方向错位读取基本块计算
	UpdateBasicIndex(j);
	// 计算A/B/C矩阵偏移
	CalcGMOffset();
	// 调用高阶API
	Iterate();
```

## 核函数设计

### 模板接口

```mermaid
classDiagram
    class MatmulBaseKernel~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB~ {
        +MatmulBaseBlock block_
        +MatmulImpl mm_
        +GlobalTensor~A_T~ aGlobal_
        +GlobalTensor~B_T~ bGlobal_
        +GlobalTensor~C_T~ cGlobal_
        +GlobalTensor~BiasT~ biasGlobal_
        +TPipe* pipe_
        +TBuf~ ubBuf_
        +Init(aGM, bGM, cGM, biasGM, offsetWGM, workspaceGM, tilingData, pipe)
        +InitInputs(aGM, bGM, cGM, biasGM)
        +SetOrgShape()
        +Process(index, enAtomic)
        +UpdateGlobalTensor(aGM, bGM, cGM, biasGM, offsetWGM, workspaceGM)
        +End()
        +GetBlock() BLOCK_TYPE
    }

    class MatmulBaseBlock {
        +BlockOffset offset_
        +BaseBlockArgs params_
        +MatmulTilingData* matmulTilingData_
        +bool indexInit_
        +Init~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE~(tilingData)
        +UpdateBlockCnt(mTileIndex, nTileIndex)
        +InitBlockIndex(index)
        +UpdateBlockParams(mTileIndex, nTileIndex)
        +UpdateBlockIndex()
        +UpdateBasicIndex(roundIdx)
        +CalcGMOffset~A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE~(mTileIndex, nTileIndex)
    }

    class BaseBlockArgs {
        +uint64_t index
        +uint64_t mCnt / nCnt
        +uint64_t totalTileCnt
        +uint64_t singleCoreM / singleCoreN
        +uint64_t mBaseTail / nBaseTail
        +uint64_t mTileCntL2 / nTileCntL2
        +uint64_t mCntTail / nCntTail
        +uint64_t mTotalCnt / nTotalCnt
        +uint64_t round / realRound
        +uint64_t preCoreNum
        +uint64_t mCntUse / nCntUse
        +uint32_t rowOrder
        +uint64_t blockIdxStart / blockIdxEnd
        +uint64_t mTileAddrOffset / nTileAddrOffset
        +uint64_t c0Size
        +uint64_t alignedOriM / alignedOriN
        +uint64_t alignedKaSize / alignedKbSize
        +bool isTransposeA / isTransposeB
        +uint32_t isHf32
    }

    class BlockOffset {
        +uint64_t offsetA
        +uint64_t offsetB
        +uint64_t offsetC
        +uint64_t offsetBias
    }

    MatmulBaseKernel *-- MatmulBaseBlock
    MatmulBaseBlock *-- BaseBlockArgs
    MatmulBaseBlock *-- BlockOffset
```

### 模板参数设计

| 参数         | 类型               | 默认值                      | 含义                                         |
| ------------ | ------------------ | --------------------------- | -------------------------------------------- |
| `A_TYPE`     | MatmulType         | —                           | A 矩阵类型描述（位置、格式、数据类型、转置） |
| `B_TYPE`     | MatmulType         | —                           | B 矩阵类型描述                               |
| `C_TYPE`     | MatmulType         | —                           | C 矩阵类型描述                               |
| `BIAS_TYPE`  | MatmulType         | —                           | 偏置类型描述                                 |
| `BLOCK_TYPE` | class              | `MatmulBaseBlock`           | 分块管理策略类，可替换为自定义实现           |
| `MM_CFG`     | MatmulConfig       | `MM_CFG_NO_PRELOAD`         | Matmul 配置，控制预加载、K Shift 等行为      |
| `MM_CB`      | MatmulCallBackFunc | `nullptr, nullptr, nullptr` | 回调函数，用于自定义数据搬运                 |

**MatmulConfig 配置常量**（[mat_mul_v3_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h)）：

| 配置名              | 含义                                          |
| ------------------- | --------------------------------------------- |
| `MM_CFG_MDL`        | MDL 模式，默认配置                            |
| `MM_CFG_NO_PRELOAD` | 禁用预加载，启用 UnitFlag（Base Kernel 默认） |
| `MM_CFG_K_SHIFT`    | 启用 K Shift，支持非对齐 K 维度               |
| `MM_CFG_PRELOAD_MK` | M-K 方向预加载                                |
| `MM_CFG_PRELOAD_NK` | N-K 方向预加载                                |

### 初始化流程

```mermaid
sequenceDiagram
    participant Host as Host
    participant Kernel as MatmulBaseKernel
    participant Block as MatmulBaseBlock
    participant MM as MatmulImpl

    Host->>Kernel: Init(aGM, bGM, cGM, biasGM, offsetWGM, workspaceGM, tilingData, pipe)

    Kernel->>Block: Init<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(tilingData)
    Note over Block: 解析 TCubeTiling
    Note over Block: 计算 mTotalCnt, nTotalCnt
    Note over Block: 计算 mCnt, nCnt, totalTileCnt
    Note over Block: 计算 NZ 对齐参数
    Note over Block: 设置 isTransposeA/B, isHf32

    Kernel->>Kernel: InitInputs(aGM, bGM, cGM, biasGM)
    Note over Kernel: SetGlobalBuffer for A/B/C/Bias
    Note over Kernel: SetL2CacheEnable

    Kernel->>MM: SetSubBlockIdx(0)
    Kernel->>MM: Init(&matmulTiling, pipe)
    Note over MM: 初始化 Cube 计算引擎

    alt __CCE_AICORE__ < 220
        Kernel->>Kernel: InitBuffer(ubBuf_, TOTAL_UB_SIZE)
        Kernel->>MM: SetLocalWorkspace(buf)
    end

    alt NPU_ARCH == 3003/3113
        Kernel->>Kernel: InitBuffer(cLocalHalfQue, UB/2)
        Kernel->>Kernel: InitBuffer(cLocalFloatQue, UB/2)
    end

    Kernel->>Kernel: SetOrgShape()
    Note over Kernel: 根据 NZ 格式设置原始形状
```

### Iterate数据流

```mermaid
sequenceDiagram
    participant GM as Global Memory
    participant L2 as L2 Cache
    participant L1 as L1 Buffer
    participant L0 as L0A/L0B Buffer
    participant L0C as L0C Buffer
    participant Cube as Cube Core

    Note over GM,L0C: 单次 Iterate 数据流

    GM->>L2: A 矩阵块 (singleCoreM × K)
    GM->>L2: B 矩阵块 (K × singleCoreN)
    L2->>L1: MTE2 搬运
    L1->>L0: MTE1 搬运
    L0->>Cube: Cube Core 计算
    Cube->>L0C: 写入结果 (baseM × baseN)
    L0C->>GM: GetTensorC (MTE3)

    opt 有偏置
        GM->>L1: Bias (singleCoreN)
        L1->>Cube: 叠加偏置
    end
```



## 走入条件

base模板是mat_mul_v3算子在非特殊场景下走入的默认模板，走入场景包括：

- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 BASE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI



## 附录 A：BaseBlockArgs 结构体字段含义

| 字段名            | 类型     | 含义                                |
| ----------------- | -------- | ----------------------------------- |
| `index`           | uint64_t | 当前核处理的单核任务块索引          |
| `mCnt`            | uint64_t | 每个 L2 块 M 方向包含的任务块数     |
| `nCnt`            | uint64_t | 每个 L2 块 N 方向包含的任务块数     |
| `totalTileCnt`    | uint64_t | 当前 L2 块内的任务块总数            |
| `blockBaseM`      | uint64_t | L0C 基本块 M 方向大小               |
| `blockBaseN`      | uint64_t | L0C 基本块 N 方向大小               |
| `singleCoreM`     | uint64_t | 单核任务块 M 方向大小（运行时更新） |
| `singleCoreN`     | uint64_t | 单核任务块 N 方向大小（运行时更新） |
| `nBaseTail`       | uint64_t | N 方向最后一个任务块的实际大小      |
| `mBaseTail`       | uint64_t | M 方向最后一个任务块的实际大小      |
| `mTileCntL2`      | uint64_t | M 方向 L2 块数量                    |
| `nTileCntL2`      | uint64_t | N 方向 L2 块数量                    |
| `mCntTail`        | uint64_t | 最后一个 L2 块 M 方向任务块数       |
| `nCntTail`        | uint64_t | 最后一个 L2 块 N 方向任务块数       |
| `mTotalCnt`       | uint64_t | M 方向任务块总数                    |
| `nTotalCnt`       | uint64_t | N 方向任务块总数                    |
| `round`           | uint64_t | 每个 L2 块内每核需处理的轮数        |
| `realRound`       | uint64_t | 当前核实际处理的轮数                |
| `preCoreNum`      | uint64_t | 需多处理一轮的前置核数              |
| `mCntUse`         | uint64_t | 当前 L2 块实际 M 方向任务块数       |
| `nCntUse`         | uint64_t | 当前 L2 块实际 N 方向任务块数       |
| `rowOrder`        | uint32_t | 遍历顺序（1=行优先，2=列优先）      |
| `blockIdxStart`   | uint64_t | 块索引起始值                        |
| `blockIdxEnd`     | uint64_t | 块索引结束值                        |
| `mTileAddrOffset` | uint64_t | 当前 L2 块 M 方向地址偏移           |
| `nTileAddrOffset` | uint64_t | 当前 L2 块 N 方向地址偏移           |
| `c0Size`          | uint64_t | NZ 格式 C0 维度大小                 |
| `alignedOriM`     | uint64_t | M 维度 NZ 对齐后大小                |
| `alignedOriN`     | uint64_t | N 维度 NZ 对齐后大小                |
| `alignedKaSize`   | uint64_t | Ka 维度 NZ 对齐后大小               |
| `alignedKbSize`   | uint64_t | Kb 维度 NZ 对齐后大小               |
| `isTransposeA`    | bool     | A 矩阵是否转置                      |
| `isTransposeB`    | bool     | B 矩阵是否转置                      |
| `isHf32`          | uint32_t | 是否使用 HF32 格式                  |

## 附录 B：关键代码文件索引

| 文件                                                         | 功能                    |
| ------------------------------------------------------------ | ----------------------- |
| [mat_mul_base_kernel.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_kernel.h) | 核函数主逻辑            |
| [mat_mul_base_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h) | 分块管理与索引计算      |
| [mat_mul_v3_tiling_data.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_data.h) | Tiling 数据结构定义     |
| [mat_mul_v3_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h) | 公共常量与工具函数      |
| [matmul_v3_base_tiling.cpp](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp) | Host 侧 Tiling 计算逻辑 |

