# arch35 L2 Cache 详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对 **L2 Cache（二级缓存）** 的使用方式，包括 L2 硬件参数、`weightL2Cacheable` 开关的判定与传递、Kernel 侧 `SetL2CacheHint` 的调用、Host 侧 L2 带宽建模、Cache Line 对齐剪枝、A 矩阵预加载策略、Workspace 与 L2 的关系，以及端到端的 L2 数据流。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：Kernel 入口，定义 `ENABLE_L2_CACHE` 宏
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：TilingData 中 `weightL2Cacheable` 字段定义
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：Kernel 侧 `SetL2CacheHint` 调用
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：`weightL2Cacheable` 透传
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 `weightL2Cacheable` 透传
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：控制器从 TilingData 读取 `weightL2Cacheable`，核间 cyclic N 分布
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：AIC 侧 `PreloadA`（A 预加载执行点）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`weightL2Cacheable` 判定与 `aPreloadSize` 计算
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h`：`L2_BW_V100` 常量与编译期 BW 模型
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`PlatformParam.l2BW`、`BASE_K_LIST`、cache line 对齐剪枝、`UpdateMte2DataSize`、`iterateOrder` 选择
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`PlatformParam` 填充（`L2_BW_V100`、`CACHE_LINE_V100`、`MIN_CACHE_LINE_V100`）、`WORKSPACE_SIZE`
> - `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_custom_nz_splitk.cpp`：`L2_SIZE` workspace 下限
> - `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp`：`L2_DFX_PHASE_1/2` 调度埋点（V2/V3/Nz）

---

## 1. 概述

### 1.1 L2 Cache 在 arch35 中的角色

arch35（V100）的内存层级如下：

```
GM (HBM) ──MTE2──▶ L2 Cache ──MTE2──▶ L1 (TSCM, 512KB/核) ──MTE1──▶ L0A/L0B ──MMAD──▶ L0C
                     ▲                                                       │
                     │                                                       ▼
                  共享于                                                    FIXP
                  所有核                                                      │
                                                                            GM (C)
```

L2 Cache 是**所有核共享**的片上缓存，位于 HBM 与核内 L1 之间。在 `WeightQuantBatchMatmulV2` 这类 VCV（Vector-Cube-Vector）流水线算子中：

- **Weight（B 矩阵）**：低比特 weight 经矢量核反量化后送入 L1 供立方体消费。当多个核沿 M 轴切分（`cubeNumBlocksM > 1`）时，同一列 weight 会被多个核重复读取——此时 L2 Cache 能显著降低 HBM 带宽压力。
- **A 矩阵**：FP16/BF16 的 A 矩阵从 GM 经 MTE2 进入 L1。当 A 较小（`mSize < 512`）时，可通过预加载（`aPreloadSize`）让 A 常驻 L1，减少重复 MTE2；L2 在此场景下作为 A 的二级缓存。
- **Scale/Offset/Bias**：体积小、访问频繁，天然受益于 L2 Cache。

### 1.2 L2 Cache 控制的两个层面

arch35 上 L2 Cache 的使用由**两个独立层面**控制：

| 层面 | 机制 | 控制对象 | 默认行为 |
|---|---|---|---|
| **编译期** | `#define ENABLE_L2_CACHE`（`weight_quant_batch_matmul_v2.cpp:18`） | 整个 Kernel 是否启用 L2 Cache 能力 | arch35 路径默认启用 |
| **运行期** | `weightL2Cacheable` TilingData 字段 | **Weight 的 GlobalTensor** 是否走 L2 Cache | 由 Host 侧 Tiling 按场景判定 |

> 注意：`ENABLE_L2_CACHE` 是框架级宏，在 `weight_quant_batch_matmul_v2.cpp` 入口处定义，会影响后续 `weight_quant_batch_matmul_v2_constant.h` 及 matmul 库的编译行为。`weightL2Cacheable` 是更细粒度的、针对 weight 张量的运行期开关。

### 1.3 L2 DFX 调度埋点

`op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp` 中，三个 aclnn 接口（V2/V3/Nz）的 `GetWorkspaceSize` 与执行入口分别包裹了 `L2_DFX_PHASE_1` / `L2_DFX_PHASE_2`：

```cpp
aclnnStatus aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(...) {
    L2_DFX_PHASE_1(aclnnWeightQuantBatchMatmulV2,
                   DFX_IN(x, weight, antiquantScale, antiquantOffsetOptional,
                          quantScaleOptional, quantOffsetOptional, biasOptional),
                   DFX_OUT(y));
    // ... workspace 计算与 executor 构建 ...
}

aclnnStatus aclnnWeightQuantBatchMatmulV2(void* workspace, uint64_t workspaceSize,
                                          aclOpExecutor* executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnWeightQuantBatchMatmulV2)
    // ... 实际下发 ...
}
```

这两个宏用于 L2 Cache 调度框架的**性能数据采集与缓存策略联动**（DFX = Debug/Feature eXperience）。`PHASE_1` 标记 workspace 计算阶段（此时可读取张量信息供 L2 调度器决策），`PHASE_2` 标记实际下发阶段。这是上层框架（ACLNN）层面的 L2 介入点，与算子内部的 `weightL2Cacheable` 是互补关系。

---

## 2. L2 硬件参数

arch35 上与 L2 相关的硬件建模参数分散于 Host 侧 Tiling 代码中，汇总如下：

| 参数 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `L2_BW_V100` | 5.4 | TB/s | `basic_block_table.h:61`、`reg_base_tiling.cpp:44` | L2 Cache 建模带宽（用于 MTE2 带宽估算） |
| `HBM_BW_V100` | 1.6 | TB/s | `basic_block_table.h:60`、`reg_base_tiling.cpp:43` | HBM 建模带宽 |
| `CACHE_LINE_V100` | 256 | Byte | `reg_base_tiling.cpp:39` | L2 Cache line 大小（主对齐粒度） |
| `MIN_CACHE_LINE_V100` | 128 | Byte | `reg_base_tiling.cpp:38` | 最小 cache line（剪枝用对齐粒度） |
| `L2_SIZE` | 67108864（64 MB） | Byte | `weight_quant_batch_matmul_v2_tiling_custom_nz_splitk.cpp:36` | SplitK 路径 workspace 下限（对齐 L2 容量） |
| `FREQUENCY_v100` | 1.6（运行期）/ 0.0016（编译期表） | GHz | `reg_base_tiling.cpp:42`、`basic_block_table.h:59` | 核频率建模值 |

> **关于 `L2_BW_V100` 与 `HBM_BW_V100` 的量纲**：这两个值在 `reg_base_tiling.cpp` 与 `basic_block_table.h` 中数值一致（5.4 / 1.6），仅作为带宽比例参与 `GetMte2BW` 的分母计算，最终比值无量纲。`FREQUENCY_v100` 在两处相差 1000 倍：`reg_base_tiling.cpp` 的 1.6 用于运行期 `GetMinMte2BW`（含 `*0.001` 缩放），`basic_block_table.h` 的 0.0016 用于编译期 `constexpr` 表生成（已预乘缩放因子）。

### 2.1 平台参数结构（`PlatformParam`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:42-56` 定义了基本块求解器的平台参数：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;
    int64_t ubSize;
    int64_t l1Size;
    int64_t l0aSize;
    int64_t l0bSize;
    int64_t l0cSize;
    int64_t cacheLine;       // L2 cache line（256B）
    int64_t minCacheLine;    // 最小 cache line（128B）
    double frequency;
    double hbmBW;            // HBM 带宽
    double l2BW;             // L2 带宽
};
```

RegBase 路径在 `DoOpTiling` 中填充（`reg_base_tiling.cpp:98-101`）：

```cpp
PlatformParam platformParam = {
    compileInfoPtr_->aicNum, compileInfoPtr_->aicNum, UB_SIZE_V100,
    static_cast<int64_t>(compileInfoPtr_->l1Size),
    L0A_SIZE_V100, L0A_SIZE_V100, L0C_SIZE_V100, CACHE_LINE_V100,
    MIN_CACHE_LINE_V100, FREQUENCY_v100, HBM_BW_V100, L2_BW_V100};
tilingSolver_.SetPlatformParam(platformParam);
```

这些参数随后驱动基本块求解器中的 MTE2 带宽估算与 cache line 对齐剪枝（见 §5、§6）。

---

## 3. `weightL2Cacheable` TilingData 字段

### 3.1 字段定义

`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h:45-62` 中的 `WeightQuantBatchMatmulV2ASTilingDataParams`（Adaptive Split / N-first / CMCT 路径使用）定义了该字段：

```cpp
struct WeightQuantBatchMatmulV2ASTilingDataParams {
    uint32_t cubeNumBlocksM = 0;
    uint32_t cubeNumBlocksN = 0;
    uint32_t hasBias = 0;
    uint32_t firstTailBlockCount = 0;
    uint32_t secondTailBlockCount = 0;
    uint32_t weightL2Cacheable = 0;       // ← L2 Cache 开关
    uint32_t mainBlockL1Size = 0;
    uint32_t firstTailBlockL1Size = 0;
    uint32_t secondTailBlockL1Size = 0;
    uint32_t aPreloadSize = 0;            // ← A 预加载（与 L2 协作）
    uint64_t groupSize = 0;
    uint64_t mainBlockCount = 0;
    uint64_t mSize = 0;
    uint64_t kSize = 0;
    uint64_t nSize = 0;
    AscendC::tiling::TCubeTiling matmulTiling;
};
```

> **注意**：`weightL2Cacheable` 仅存在于 `ASTilingDataParams`（Adaptive Split 路径）。RegBase 路径使用 `RegBaseTilingDataParams`（无此字段），ASW/IterBatch 路径使用 `ASWTilingDataParams`（也无此字段）——这两条路径的 L2 行为由框架默认策略与 `ENABLE_L2_CACHE` 宏决定，不做运行期细粒度控制。

### 3.2 字段语义

| 取值 | 含义 | Kernel 行为 |
|---|---|---|
| `1`（默认/true） | Weight 可缓存于 L2 | `wGlobal_` 不调用 `SetL2CacheHint`，沿用默认 L2 Cache 策略 |
| `0`（false） | Weight 不缓存于 L2 | `wGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE)` 显式关闭 L2 Cache |

---

## 4. Host 侧 L2 缓存判定逻辑

### 4.1 Adaptive Split 路径的判定

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:248-262` 中的 `ComputeCubeSplit` 函数根据场景设置 `weightL2Cacheable`：

```cpp
void WeightQuantBatchMatmulV2TilingAS::ComputeCubeSplit(bool highPerfFlag)
{
    tilingData_->aPreloadSize = 0;
    if (highPerfFlag) {
        ComputeHighPerfSceneCubeSplit();
        // m方向有切分场景或非cacheline对齐，启用缓存
        int32_t minCacheLine = 128; // 缓存大小128B，对应4bit为128个元素
        if (weightMxFp4Flag_ || weightInt4Flag_) {
            minCacheLine = 256;     // 缓存大小128B，对应4bit为256个元素
        }
        tilingData_->weightL2Cacheable =
            tilingData_->cubeNumBlocksM > 1 || tilingData_->kSize % minCacheLine != 0;
        return;
    }

    tilingData_->weightL2Cacheable = 1; // 默认开启l2缓存功能
    // ... 非高性能场景的核数切分 ...
}
```

#### 4.1.1 高性能场景（`highPerfFlag = true`）

`weightL2Cacheable` 按**两个条件**的或运算结果设置：

**条件 A：`cubeNumBlocksM > 1`（M 方向有核间切分）**

当 M 方向被切分到多个立方体核时，每个核都需要完整的 weight 列（N×K），但只计算 M 的一段。这意味着同一份 weight 会被 `cubeNumBlocksM` 个核重复读取。此时开启 L2 Cache 可让首个核把 weight 拉入 L2，后续核直接从 L2 命中，避免多次穿透到 HBM。

**条件 B：`kSize % minCacheLine != 0`（K 未按 cache line 对齐）**

当 K 不是 cache line 的整数倍时，最后一个 cache line 会包含无效数据。若关闭 L2 Cache，每次 MTE2 都需从 HBM 重新搬运含无效数据的完整 cache line；开启 L2 Cache 后，L2 会缓存对齐后的有效数据，减少 HBM 访问。

`minCacheLine` 按 weight dtype 设置：
- INT8 / FP8 / HiFloat8：`128B`（= 128 个 INT8 元素）
- INT4 / FP4：`256B`（= 256 个 4-bit 元素，因 4-bit 打包存储，128B 对应 256 个元素）

> **注释解读**：源码注释"缓存大小128B，对应4bit为128个元素"在 4-bit 分支略显矛盾（实际 128B 对应 256 个 4-bit 元素），故 4-bit 分支 `minCacheLine` 取 256（元素数）。这里 `minCacheLine` 是**以元素数**而非字节衡量的，与 `kSize`（元素数）取模。

#### 4.1.2 非高性能场景（`highPerfFlag = false`）

直接置 `weightL2Cacheable = 1`，无条件开启 L2 Cache。非高性能场景通常 N 较大、核数利用充分，weight 复用度低，但开启 L2 不会有负面影响（最坏情况是 L2 不命中，退化为 HBM 访问），故默认开启。

### 4.2 判定逻辑总结

```
highPerfFlag == true:
    weightL2Cacheable = (cubeNumBlocksM > 1) || (kSize % minCacheLine != 0)
    → M 多核切分 或 K 非 cache line 对齐 时开启

highPerfFlag == false:
    weightL2Cacheable = 1
    → 无条件开启
```

> **设计意图**：高性能场景下，若 M 单核处理且 K 已对齐（即 `cubeNumBlocksM == 1 && kSize % minCacheLine == 0`），weight 仅被读取一次且无对齐损耗，此时关闭 L2 Cache 可避免 L2 替换开销，让 L2 空间留给 A 矩阵或 scale/offset。这是性能调优的精细权衡。

---

## 5. Kernel 侧 L2 缓存应用

### 5.1 `SetL2CacheHint` 调用

`op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h:184-202` 中的 `UpdateGlobalAddr` 函数是 L2 Cache 控制的实际执行点：

```cpp
__aicore__ inline void
BasicBlockLibVectorAntiQuantCompute<...>::UpdateGlobalAddr(
    __gm__ wType* weight, __gm__ antiQuantScaleType* antiQuantScale,
    __gm__ xType* antiQuantOffset, __gm__ float* perTokenScale,
    __gm__ float* perChannelScale, __gm__ float* bias, const bool weightL2Cacheable)
{
    wGlobal_.SetGlobalBuffer(weight);
    antiQuantScaleGlobal_.SetGlobalBuffer(antiQuantScale);

    if constexpr (IsSameType<xType, int8_t>::value) {
        antiQuantYPerTokenScaleGlobal_.SetGlobalBuffer(perTokenScale);
        antiQuantYPerChannelScaleGlobal_.SetGlobalBuffer(perChannelScale);
        antiQuantYBiasGlobal_.SetGlobalBuffer(bias);
    } else {
        antiQuantOffsetGlobal_.SetGlobalBuffer(antiQuantOffset);
    }

    if (!weightL2Cacheable) {
        wGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
}
```

**关键点**：
1. **仅对 `wGlobal_`（weight）设置 L2 hint**：A 矩阵、scale、offset、bias 的 `GlobalTensor` 均未显式设置 `SetL2CacheHint`，沿用框架默认策略（通常为开启）。
2. **仅在 `weightL2Cacheable == false` 时主动关闭**：`true` 时不调用 `SetL2CacheHint`，保持默认（开启）。这是一种"默认开启、按需关闭"的设计。
3. **`CacheMode::CACHE_MODE_DISABLE`**：来自 `AscendC::CacheMode` 枚举（`vec_compute.h:30` 的 `using AscendC::CacheMode`），表示该 GlobalTensor 的 MTE2 搬运绕过 L2 Cache，直接从 HBM 读取。

### 5.2 透传链路

`weightL2Cacheable` 从 TilingData 到 `SetL2CacheHint` 的完整透传链路：

```
TilingData (Host)
   │  weightL2Cacheable = 0/1
   ▼
weight_quant_batch_matmul_v2.cpp (Kernel 入口)
   │  GET_TILING_DATA_WITH_STRUCT → tilingDataIn.weightL2Cacheable
   ▼
WeightQuantBatchMatmulV2BasicBlockController::Init (basic_block_controller.h:55-59)
   │  wqmmBasicBlock_.UpdateGlobalAddr(..., tilingData->weightL2Cacheable)
   ▼
WeightQuantMatmulBasicBlock::UpdateGlobalAddr (basic_block.h:99-110)
   │  if ASCEND_IS_AIV:  vectorCompute_.UpdateGlobalAddr(..., weightL2Cacheable)
   ▼
BasicBlockLibVectorAntiQuantCompute::UpdateGlobalAddr (vec_compute.h:184-202)
   │  if (!weightL2Cacheable) wGlobal_.SetL2CacheHint(CACHE_MODE_DISABLE)
   ▼
硬件：wGlobal_ 的 MTE2 搬运是否经过 L2
```

**VCV 路径**（`vcv_basic_block.h:128-137`）同样透传，但走 `vecCompute_.UpdateGlobalAddr`：

```cpp
__aicore__ inline void
WeightQuantVcvMatmulBasicBlock<...>::UpdateGlobalAddr(
    __gm__ xType* x, __gm__ wType* weight, __gm__ half* antiquantScale,
    __gm__ float* scale, __gm__ float* perTokenScale, __gm__ biasType* bias,
    const bool hasBias, const bool weightL2Cacheable)
{
    if ASCEND_IS_AIC {
        cubeCompute_.UpdateGlobalAddr(x, nullptr, nullptr, nullptr, hasBias);
    } else {
        vecCompute_.UpdateGlobalAddr(weight, antiquantScale, nullptr,
                                     perTokenScale, scale, bias, weightL2Cacheable);
    }
}
```

> **注意**：L2 Cache hint 仅在 **AIV（矢量核）** 侧设置。因为 weight 的 MTE2（GM→UB）由矢量核发起（矢量核负责反量化），立方体核只从 L1 读取已反量化的 weight。因此 L2 Cache 的命中率由矢量核的 MTE2 模式决定。

### 5.3 仅 AIV 侧设置的原因

arch35 的 VCV 数据流：

```
AIV: GM(低比特 weight) ──MTE2──▶ UB ──V(反量化)──▶ UB ──MTE3──▶ L1(BL1)
                                                              │
                                                              ▼
AIC:                                                     L1(BL1) ──MTE1──▶ L0B ──MMAD──▶ L0C
```

- weight 的 GM→UB 搬运由 AIV 的 MTE2 管道发起，这是 L2 Cache 介入的唯一时机。
- AIC 不直接访问 GM 上的低比特 weight（它只看 L1 中已反量化的 FP16/BF16 weight），因此无需在 AIC 侧设置 L2 hint。

### 5.4 核间遍历顺序与 L2 复用

除了 `weightL2Cacheable` 这一显式开关，**核间任务划分方式与核内 K 循环遍历顺序**也会间接影响 L2 命中率。这部分没有专门的 L2 字段，而是隐含在 `cubeNumBlocksM/cubeNumBlocksN` 与 `iterateOrder` 中。

#### 5.4.1 核间 N 方向的循环分布（cyclic）

`op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h:92-96` 中，每个核（`nDimIdx_`）按步长 `cubeNumBlocksN` 遍历 N 方向块：

```cpp
for (uint64_t mainBasicBlockIdx = nDimIdx_; mainBasicBlockIdx < tiling_->mainBlockCount;
     mainBasicBlockIdx += tiling_->cubeNumBlocksN) {
    basicBlockOffsetParam_.nOffset = mainBasicBlockIdx * tiling_->mainBlockL1Size;
    wqmmBasicBlock_.ComputeBasicBlock(basicBlockOffsetParam_);
}
```

这是一种 **cyclic（循环）分布**：核 0 处理块 0, N, 2N…；核 1 处理块 1, N+1, 2N+1…。在 `cubeNumBlocksM > 1`（M 方向多核切分）时，**同一列的多个 M 核共享同一 N 段的 weight**。cyclic 分布让同一"波"内的核访问相邻 N 段，weight 在 L2 中保持热度的窗口更大，从而提升 L2 命中率——这正是 §4.1.1 中"`cubeNumBlocksM > 1` 时开启 L2 Cache"能够生效的硬件前提。

> 说明：此处是 cyclic 分布而非"蛇形遍历"。蛇形遍历需要相邻两次迭代反向，本算子未采用；cyclic 分布已足以让 weight 在 M 多核场景下被 L2 有效复用。

#### 5.4.2 核内 K 循环的 `iterateOrder` 选择

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:287-295` 的 `UpdateMte2DataSize` 在 A、B 均 K 全载（`A1KFullLoadFlag && B1KFullLoadFlag`）时，比较两种遍历顺序的 MTE2 总量，取较小者：

```cpp
if (A1KFullLoadFlag && B1KFullLoadFlag) {
    int64_t mte2DataSizeOrderM = singleM * singleK * aByteSize_ +            // 外层 M：A 只搬一次
                                 singleMLoop * singleN * singleK * bByteSize_; // B 每个M块重复搬
    int64_t mte2DataSizeOrderN = singleN * singleK * bByteSize_ +            // 外层 N：B 只搬一次
                                 singleNLoop * singleM * singleK * aByteSize_; // A 每个N块重复搬
    basicBlockParam_.mte2DataSize = std::min(mte2DataSizeOrderN, mte2DataSizeOrderM);
    basicBlockParam_.l1Param.iterateOrder = mte2DataSizeOrderM < mte2DataSizeOrderN ? 0 : 1;
}
```

`iterateOrder` 语义（`basic_block_tiling.h:67`）：

| 取值 | 外层轴 | 复用对象 | L2 受益方 |
|---|---|---|---|
| `0`（orderM） | M 外、N 内 | A 全载只搬一次，B 按 N 块重复 | B（weight）受益于 L2 |
| `1`（orderN） | N 外、M 内 | B 全载只搬一次，A 按 M 块重复 | A 受益于 L2（若未 preload） |

选择搬运量更小的顺序，本质是**让被复用的张量（A 或 B）只从 HBM 读一次，后续命中 L2**。这与 `weightL2Cacheable` 的显式控制互补：显式开关决定 weight 是否进 L2，`iterateOrder` 决定谁是被复用方。

---

## 6. L2 带宽建模

### 6.1 编译期 BW 模型（`basic_block_table.h`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h:83-94` 中的 `CalcMte2Bw` 是编译期 `constexpr` 函数，用于预计算基本块候选表的 MTE2 带宽估算值：

```cpp
template <int64_t BitsA, int64_t BitsB>
static constexpr double CalcMte2Bw(int64_t baseM, int64_t baseN, int64_t mDim, int64_t nDim)
{
    double denom = static_cast<double>(mDim * baseM * BitsA + nDim * baseN * BitsB) / HBM_BW_V100 +
                   static_cast<double>((mDim * nDim - mDim) * baseM * BitsA +
                                       baseN * (mDim * nDim - nDim) * BitsB) / L2_BW_V100;
    if (denom == 0) {
        return 0.0;
    }
    return (static_cast<double>(mDim * nDim) * (baseM * BitsA + BitsB * baseN)) / denom *
           (static_cast<double>(mDim * nDim) / static_cast<double>(BLOCK_NUM));
}
```

**模型语义**：

分母 `denom` 由两部分组成：
- **HBM 项**：`(mDim·baseM·BitsA + nDim·baseN·BitsB) / HBM_BW_V100`
  - 首次加载 A（`mDim·baseM` 行）和 B（`nDim·baseN` 列）的数据量除以 HBM 带宽。
- **L2 项**：`((mDim·nDim - mDim)·baseM·BitsA + baseN·(mDim·nDim - nDim)·BitsB) / L2_BW_V100`
  - 复用部分：A 被其他核复用的量 `(mDim·nDim - mDim)·baseM`（即 A 在 N 方向被 nDim 个核复用，减去自身一次）+ B 被其他核复用的量 `baseN·(mDim·nDim - nDim)`（B 在 M 方向被 mDim 个核复用）。
  - 这部分以 L2 带宽（更快）传输，而非 HBM 带宽。

分子是总数据量乘以核数比例，最终得到归一化的有效 MTE2 带宽。

**关键洞察**：L2 Cache 的存在使得**复用数据以 5.4 TB/s（L2）而非 1.6 TB/s（HBM）传输**，带宽提升 3.375 倍。这正是 MTE2 带宽模型把 HBM 项与 L2 项分开计算的原因。

### 6.2 运行期 BW 模型（`basic_block_tiling.cpp`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:224-251` 中的 `GetMte2BW` 是运行期版本，逻辑与编译期版本一致，但使用 `platformParam_.hbmBW` / `platformParam_.l2BW`：

```cpp
double WeightQuantBatchMatmulV2BasicBlockTiling::GetMte2BW(int64_t baseM, int64_t baseN,
                                                           int64_t mDim, int64_t nDim) const
{
    if (platformParam_.hbmBW <= 0.0 || platformParam_.l2BW <= 0.0 || platformParam_.blockNum <= 0L) {
        OP_LOGE(opName_, "Invalid platformParam_, hbmBW/l2BW/blockNum must be greater than 0, ...");
        return 0;
    }
    double denominator = (static_cast<double>(mDim * baseM) * aByteSize_ +
                          static_cast<double>(nDim * baseN) * bByteSize_) /
                             platformParam_.hbmBW +
                         (static_cast<double>(mDim * nDim - mDim) * static_cast<double>(baseM) * aByteSize_ +
                          static_cast<double>(baseN) * static_cast<double>(mDim * nDim - nDim) * bByteSize_) /
                             platformParam_.l2BW;
    double res = (static_cast<double>(mDim * nDim) *
                  (static_cast<double>(baseM) * aByteSize_ + bByteSize_ * static_cast<double>(baseN))) /
                 denominator * (static_cast<double>(mDim * nDim) / static_cast<double>(platformParam_.blockNum));
    return res;
}
```

**校验**：函数开头检查 `hbmBW > 0` 且 `l2BW > 0`，若 L2 带宽未配置则直接返回 0（会导致该候选块被丢弃）。

### 6.3 BW 比例与候选块筛选

`GetMte2BWRatio`（`basic_block_tiling.cpp:253-260`）计算 `mte2Bw / minMte2Bw`：

```cpp
double WeightQuantBatchMatmulV2BasicBlockTiling::GetMte2BWRatio(int64_t baseM, int64_t baseN,
                                                                int64_t mDim, int64_t nDim) const
{
    if (GetMinMte2BW(baseM, baseN, mDim, nDim) > 0) {
        return GetMte2BW(baseM, baseN, mDim, nDim) / GetMinMte2BW(baseM, baseN, mDim, nDim);
    }
    return 0;
}
```

`GetMinMte2BW`（立方体饱和所需的最小 MTE2 带宽）：

```cpp
double WeightQuantBatchMatmulV2BasicBlockTiling::GetMinMte2BW(int64_t baseM, int64_t baseN,
                                                              int64_t mDim, int64_t nDim) const
{
    if (baseM == 0 || baseN == 0) { return 0.0; }
    return BLOCK_CUBE * BLOCK_CUBE * BLOCK_CUBE * platformParam_.frequency *
           static_cast<double>(mDim * nDim) *
           (aByteSize_ / static_cast<double>(baseN) + bByteSize_ / static_cast<double>(baseM));
}
```

编译期表生成时（`basic_block_table.h:122-124`）只保留 `bwRatio > 1.0` 的块，即理论上方能打满立方体的候选。L2 带宽的存在提高了 `mte2Bw`，使更多候选块满足 `bwRatio > 1.0`，从而扩大解空间。

### 6.4 BW 模型数值示例

以 A16W8（`BitsA=16, BitsB=8`）、`baseM=128, baseN=128, mDim=2, nDim=16`（即 `BLOCK_NUM=32`，2×16 分核）为例，量化 L2 对 MTE2 带宽的贡献。

**HBM 项**（首次加载，每个核自己那一份）：

```
mDim·baseM·BitsA + nDim·baseN·BitsB
= 2·128·16 + 16·128·8 = 4096 + 16384 = 20480  (bit·单元)
÷ HBM_BW_V100(1.6) → 12800
```

**L2 项**（被其他核复用部分）：

```
(mDim·nDim - mDim)·baseM·BitsA + baseN·(mDim·nDim - nDim)·BitsB
= (32-2)·128·16 + 128·(32-16)·8 = 61440 + 16384 = 77824
÷ L2_BW_V100(5.4) → 14412
```

**denom = 12800 + 14412 = 27212**

**分子**（总数据量·核数比例）：

```
mDim·nDim·(baseM·BitsA + BitsB·baseN) · (mDim·nDim / BLOCK_NUM)
= 32·(128·16 + 8·128) · (32/32)
= 32·(2048 + 1024) · 1 = 98304
```

**mte2Bw = 98304 / 27212 ≈ 3.61**

对比"假设无 L2"（L2 项也按 HBM 带宽计）：

```
denom' = (20480 + 77824) / 1.6 = 61440
mte2Bw' = 98304 / 61440 ≈ 1.60
```

**结论**：L2 使建模 MTE2 带宽从 ~1.60 提升到 ~3.61（约 2.26 倍）。这正是 L2 复用对带宽建模的量化收益，也是基本块求解器把 HBM 项与 L2 项分开计算的原因。

### 6.5 MTE2 搬运量估算与全载判定（`UpdateMte2DataSize`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:275-310` 的 `UpdateMte2DataSize` 在给定 L1/L0 切分条件下估算单核 MTE2 总搬运量，并据此选择 `iterateOrder`（见 §5.4.2）。它通过两个全载标志判定 A/B 在 K 方向是否一次性载入：

```cpp
bool A1KFullLoadFlag = baseK * stepKa >= singleK;   // A 的 kAL1 一次载满 singleK
bool B1KFullLoadFlag = baseK * stepKb >= singleK;   // B 的 kBL1 一次载满 singleK
```

| 全载情况 | mte2DataSize 公式 | 含义 |
|---|---|---|
| A、B 均 K 全载 | `min(orderM, orderN)`，并据此设 `iterateOrder` | A/B 各只搬一次，外层轴决定谁被复用 |
| 仅 A 全载 | `singleM·singleK·aByte + singleMLoop·singleN·singleK·bByte` | A 搬一次，B 按 M 块重复（orderM 隐含） |
| 仅 B 全载 | `singleN·singleK·bByte + singleNLoop·singleM·singleK·aByte` | B 搬一次，A 按 N 块重复（orderN 隐含） |
| 均非全载 | `singleMLoop·singleN·singleK·bByte + singleNLoop·singleM·singleK·aByte` | A、B 都按各自外层循环重复，无复用 |

最终 `mte2DataSize *= mDim * nDim`（乘以分核数）得到全核 MTE2 总量。该值用于 `GetMte2BWRatio` 的成本比较与候选排序——**全载的矩阵只产生一次 HBM/L2 流量，非全载的矩阵每次 K 步都产生流量**，这与 §6.1 的 HBM 项/L2 项建模相互呼应：全载相当于 HBM 项（只读一次），复用部分相当于 L2 项（命中 L2）。

---

## 7. Cache Line 对齐剪枝

### 7.1 Cache Line 对齐判定（`GetCachelineAlignFlag`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:262-273`：

```cpp
bool WeightQuantBatchMatmulV2BasicBlockTiling::GetCachelineAlignFlag(int64_t dtypeBits, int64_t cacheline) const
{
    // 具备cachline对齐的条件：
    // 1）singleK大于cachline；
    // 2）非group场景；
    // 3）group场景，由于要满足kBL1与groupSize的对齐关系，因此需满足groupSize是cacheline的倍数或因子；
    bool cachelineAlignFlag = (basicBlockParam_.singleK * dtypeBits > cacheline * BITS_8) &&
                              (basicBlockParam_.groupSize == 0 ||
                               (basicBlockParam_.groupSize * dtypeBits % (cacheline * BITS_8) == 0 ||
                                cacheline * BITS_8 % (basicBlockParam_.groupSize * dtypeBits) == 0));
    return cachelineAlignFlag;
}
```

**语义**：判断给定 dtype 与 cacheline 下，K 轴数据是否具备 cache line 对齐条件。三个前提：
1. `singleK * dtypeBits > cacheline * 8`：单核 K 的数据量大于一个 cache line（否则对齐无意义）。
2. 非 group 场景：直接认为可对齐。
3. group 场景：`groupSize * dtypeBits` 必须是 `cacheline * 8` 的倍数或因子（因 kBL1 需同时满足 groupSize 对齐与 cache line 对齐）。

### 7.2 剪枝逻辑（`GetInvalidFlag*`）

`basic_block_tiling.cpp:397-431`（A16W4 ND per-group transB 分支）展示了 cache line 对齐剪枝：

```cpp
if (basicBlockParam_.transB) {
    // 当singleK大于minCacheline且groupSize为minCacheline的倍数或因子时，kBL1具备minCacheline对齐的条件，
    // 此时剪枝掉非全载并且非对齐情况
    invalidFlag = invalidFlag ||
                  (GetCachelineAlignFlag(basicBlockParam_.bDtypeBits, platformParam_.minCacheLine) &&
                   (basicBlockParam_.l1Param.stepKb * basicBlockParam_.basicBlock.baseK *
                    basicBlockParam_.bDtypeBits) %
                           (platformParam_.minCacheLine * BITS_8) >
                       0 &&
                   basicBlockParam_.l1Param.stepKb * basicBlockParam_.basicBlock.baseK <
                       basicBlockParam_.singleK);
}
```

**剪枝规则**：当具备 cache line 对齐条件时，若 `kBL1 = stepKb * baseK` 既非 cache line 对齐又非全载（`< singleK`），则剪枝。因为：
- 非对齐的 kBL1 会导致 MTE2 搬运时 cache line 跨界，引入额外 HBM 读取。
- 全载（`kBL1 >= singleK`）时只搬一次，不对齐的影响可忽略。
- 非全载且非对齐时，每个 K 步都会产生 cache line 浪费，严重拖累性能。

### 7.3 L1 切分中的 cache line 步长（`DoL1Tiling`）

`basic_block_tiling.cpp:557-604` 中的 `DoL1Tiling` 在枚举 `(stepKa, stepKb)` 时，以 cache line 为最小步长：

```cpp
void WeightQuantBatchMatmulV2BasicBlockTiling::DoL1Tiling(bool isCubeBoundSolution)
{
    int64_t stepKMax = CeilDiv(basicBlockParam_.singleK, basicBlockParam_.basicBlock.baseK);
    // A非转置且非group场景，kAL1以cachline为粒度遍历
    int64_t stepKaMin = !basicBlockParam_.transA &&
                                GetCachelineAlignFlag(basicBlockParam_.aDtypeBits, platformParam_.cacheLine) ?
                            std::min(CeilDiv(platformParam_.cacheLine,
                                             static_cast<int64_t>(basicBlockParam_.basicBlock.baseK * aByteSize_)),
                                     stepKaMax) :
                            1;
    int64_t stepKbMinPruneLimit = std::min(
        CeilDiv(isCubeBoundSolution ? platformParam_.minCacheLine : platformParam_.cacheLine,
                static_cast<int64_t>(basicBlockParam_.basicBlock.baseK * bByteSize_)),
        stepKMax);
    // ...
    for (int64_t stepKaTmp = stepKaMin; stepKaTmp <= stepKaMax; stepKaTmp += stepKaMin) {
        for (int64_t stepKbTmp = stepKbMin; stepKbTmp <= stepKbMax; stepKbTmp += stepKbMin) {
            // 枚举 (stepKa, stepKb) 候选
        }
    }
}
```

**关键点**：
- `stepKaMin`：A 的 K 步长最小值，当 A 可对齐时以 `cacheLine`（256B）为粒度，否则为 1。
- `stepKbMinPruneLimit`：B 的 K 步长最小值，cube-bound 解用 `minCacheLine`（128B），mte2-bound 解用 `cacheLine`（256B）。cube-bound 要求更松（因立方体不是瓶颈），mte2-bound 要求更严（因 MTE2 是瓶颈，需严格对齐）。
- 这两个 `min` 保证了枚举出的每个 `(stepKa, stepKb)` 候选都至少是 cache line 对齐的，避免浪费枚举空间。

### 7.4 Cache Line 与 L2 的关系

Cache line 是 L2 Cache 的最小寻址单元（arch35 上为 256B，最小 128B）。数据是否按 cache line 对齐直接影响 L2 的有效带宽：
- **对齐**：一次 MTE2 搬运 `N` 个 cache line，每个 cache line 100% 有效利用。
- **非对齐**：首尾 cache line 可能只含部分有效数据，但仍需整 line 搬运，有效带宽下降。

因此，Host 侧 Tiling 通过 cache line 对齐剪枝，确保选出的基本块在 L2 Cache 层面高效利用。

### 7.5 baseK 的 cache line 对齐选取（`GetBaseK`）

除了在 L1 切分阶段以 cache line 为步长枚举（§7.3），基本块的 `baseK` 本身也要满足 cache line 对齐。`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:606-646` 的 `GetBaseK` 与 `BASE_K_LIST`（`basic_block_tiling.h:40`）共同决定：

```cpp
const std::vector<int64_t> BASE_K_LIST = {256, 128, 64, 32, 16};

int64_t GetBaseK(int64_t baseM, int64_t baseN) {
    // baseK 选取能开启 L0 DB 的最大值（baseM/baseN 最大 512，故 baseK 最小 32）
    // baseK 满足 32 对齐，方便 MTE2 cache line 对齐
    int64_t baseK = std::max(FloorAlign(BASE_MK_LIMIT / std::max(baseM, baseN), UB_ALIGN_SIZE), UB_ALIGN_SIZE);
    if (groupSize > 0) {
        // per-group：baseK 为 groupSize 的倍数或因子
        ...
    } else {
        // 非 per-group：要求 baseK 为 256 的因子，便于 kL1 cacheline 对齐
        if (baseK >= BASE_K_LIST[0]) { baseK = FloorAlign(baseK, BASE_K_LIST[0]); }
        else if (baseK > 0 && BASE_K_LIST[0] % baseK > 0) {
            for (const auto& tmpBaseK : BASE_K_LIST) { if (baseK >= tmpBaseK) { baseK = tmpBaseK; break; } }
        }
    }
    return std::min(CeilAlign(kSize, BLOCK_CUBE), baseK);
}
```

**与 L2 的关系**：

- `BASE_K_LIST = {256, 128, 64, 32, 16}` 的首元素 **256** 恰为 `CACHE_LINE_V100`（256B）对应的元素数（FP16 下 256B = 128 元素；INT8 下 256B = 256 元素）。非 per-group 场景优先把 `baseK` 对齐到 256（cache line），再退而求其次取其因子（128/64/32/16），保证 `kBL1 = baseK·stepKb` 易于 cache line 对齐。
- per-group 场景则要求 `baseK` 为 `groupSize` 的倍数或因子，同时 `groupSize` 与 cache line 的关系由 `GetCachelineAlignFlag`（§7.1）兜底判定。
- `UB_ALIGN_SIZE = 32`（`basic_block_tiling.h:31`）是 UB 搬运的最小对齐粒度，注释明确指出"32 对齐，方便 MTE2 cache line 对齐"——32B 是 256B cache line 的 1/8，保证 baseK 即便取最小值 16 也至少是 UB 对齐的。

因此 `GetBaseK` 从源头保证每个基本块的 K 粒度都是 cache line 友好的，与 §7.3 的 L1 步长枚举、§7.2 的剪枝共同构成"cache line 对齐"的三道关卡。

---

## 8. A 矩阵预加载（`aPreloadSize`）

### 8.1 预加载机制

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:779-795`：

```cpp
void WeightQuantBatchMatmulV2TilingAS::SetPreLoad()
{
    uint64_t aSize = matmulInfoPtr_->mSize * matmulInfoPtr_->kSize * GetSizeByDataType(matmulInfoPtr_->aDtype);
    uint64_t aL1MaxSize = (matmulInfoPtr_->hasBias || matmulInfoPtr_->cDtype == ge::DT_INT8) ?
                              A_L1_MAX_SIZE_WITH_BIAS_QUANT :   // 240 KB
                              A_L1_MAX_SIZE;                     // 256 KB
    /*
     * 准入条件：
     * m < 512 && a矩阵size < cubeDimM * cubeDimN * aL1MaxSize
     */
    if (matmulInfoPtr_->mSize < 512 && aSize < tilingData_->cubeNumBlocksM * tilingData_->cubeNumBlocksN * aL1MaxSize) {
        tilingData_->aPreloadSize = ops::CeilAlign(
            ops::CeilDiv(static_cast<uint64_t>(matmulInfoPtr_->mSize * matmulInfoPtr_->kSize),
                         static_cast<uint64_t>(tilingData_->cubeNumBlocksN * tilingData_->cubeNumBlocksBlocksM)),
            static_cast<uint64_t>(64)); // 64 表示128B的cacheline对齐
    }
}
```

**机制**：当 A 矩阵较小时（`mSize < 512` 且总大小小于所有核的 L1 总容量），把 A 预加载到每个核的 L1，之后所有 K 步复用 L1 中的 A，无需重复 MTE2。

**与 L2 的协作**：
- `aPreloadSize` 以 64 元素为对齐粒度（注释"128B的cacheline对齐"，FP16 下 128B = 64 元素），确保预加载的 A 块按 cache line 对齐。
- 预加载后 A 常驻 L1，L2 不再参与 A 的缓存，可腾出 L2 空间给 weight 或 scale/offset。
- 这与 `weightL2Cacheable` 形成互补：A 用 L1 缓存，weight 用 L2 缓存，各取所需。

### 8.2 预加载的 Kernel 侧应用

`aPreloadSize` 通过 `ASTilingDataParams` 传递到 Kernel，在 `WeightQuantMatmulBasicBlock::Init`（`basic_block.h:75-94`）中传给 `cubeCompute_.Init`：

```cpp
__aicore__ inline void WeightQuantMatmulBasicBlock<...>::Init(
    uint64_t aPreloadSize, const TCubeTiling* __restrict matmulTiling, TPipe* tPipe)
{
    // ...
    if ASCEND_IS_AIC {
        cubeCompute_.Init(totalSize, weightL1Space, aPreloadSize, matmulTiling, tPipe);
    } else {
        vectorCompute_.Init(tPipe);
    }
}
```

立方体核在初始化时根据 `aPreloadSize` 预先 MTE2 加载 A 到 L1，后续 Iterate 时直接复用。

---

## 9. Workspace 与 L2

### 9.1 Workspace 下限与 L2 容量

`op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_custom_nz_splitk.cpp:36,198-210`：

```cpp
constexpr uint64_t L2_SIZE = 67108864;  // 64 MB

ge::graphStatus WeightQuantBatchMatmulV2CustomNzSplitK::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    // ...
    uint64_t workspaceSize = CACHE_NUM * CUBE_BASE_N * SINGLE_K * compileInfoPtr_->aicNum *
                                 GetSizeByDataType(matmulInfoPtr_->aDtype) +
                             sizeof(float) * matmulInfoPtr_->mSize * matmulInfoPtr_->nSize +
                             compileInfoPtr_->workspaceNum;
    workspaces[0] = std::max(workspaceSize, L2_SIZE);
    return ge::GRAPH_SUCCESS;
}
```

**SplitK 路径**：workspace 大小至少为 `L2_SIZE`（64 MB），确保 workspace 能放入 L2。SplitK 路径需要把中间结果（部分和）写入 workspace 再归约，让 workspace 常驻 L2 可避免归约阶段的 HBM 往返。

### 9.2 其他路径的 Workspace

| 路径 | Workspace 大小 | L2 考量 |
|---|---|---|
| RegBase | 16 MB + `cubeNumBlocksN * cubeNumBlocksM * sizeof(uintptr_t)` | ASC 最小值 16 MB（`WORKSPACE_SIZE`，`reg_base_tiling.cpp:28`），不强制对齐 L2 |
| Adaptive Split | 16 MB | ASC 最小值 |
| ASW / IterBatch | 16 MB | ASC 最小值 |
| SplitK | `max(计算值, 64 MB)` | **强制对齐 L2 容量**（`L2_SIZE`） |

> RegBase 路径额外分配 `cubeNumBlocksN * cubeNumBlocksM * sizeof(uintptr_t)` 用于每核指针存储（`reg_base_tiling.cpp:155-156`），这部分通常远小于 64 MB，不专门为 L2 对齐。
>
> **为何仅 SplitK 强制对齐 L2**：SplitK 把 K 维切到多个核，每核产生一份部分和（`float·M·N`），最后归约。归约阶段需要反复读取这些部分和——若它们在 HBM 中，归约带宽成为瓶颈；若常驻 L2（64 MB），归约以 L2 带宽（5.4 TB/s）进行。其他路径的 workspace 仅用于指针/临时量，访问稀疏，不强制 L2 驻留。

---

## 10. L2 数据流总结

### 10.1 矢量反量化路径（Adaptive Split / RegBase）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  GM (HBM)                                                                    │
│    │                                                                         │
│    │ weight (低比特, INT4/INT8/FP4/FP8)                                       │
│    ▼                                                                         │
│  L2 Cache ◄── weightL2Cacheable 控制                                         │
│    │  (命中: 5.4 TB/s; 未命中: 穿透到 HBM 1.6 TB/s)                          │
│    ▼                                                                         │
│  AIV MTE2: GM/L2 ──▶ UB (低比特 weight)                                      │
│    │                                                                         │
│    ▼                                                                         │
│  AIV V: UB ──Cast+Add+Mul──▶ UB (FP16/BF16 weight)                          │
│    │                                                                         │
│    ▼                                                                         │
│  AIV MTE3: UB ──▶ L1 (BL1, FP16/BF16 weight)                                │
│    │                                                                         │
│    ▼                                                                         │
│  AIC MTE1: L1(BL1) ──▶ L0B                                                   │
│    │                                                                         │
│    ▼                                                                         │
│  AIC MMAD: L0A(A) × L0B(weight) ──▶ L0C                                     │
│    │                                                                         │
│    ▼                                                                         │
│  AIC FIXP: L0C ──▶ GM (y)                                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 10.2 L2 命中场景分析

| 场景 | weightL2Cacheable | L2 行为 | 原因 |
|---|---|---|---|
| `cubeNumBlocksM > 1`（M 多核切分） | 1（开启） | L2 命中 | 多个核沿 M 切分，复用同一列 weight |
| `cubeNumBlocksM == 1` 且 K 对齐 | 0（关闭） | 绕过 L2 | weight 仅读一次，L2 不命中反而增加开销 |
| `cubeNumBlocksM == 1` 且 K 非对齐 | 1（开启） | L2 命中 | 非对齐导致 cache line 浪费，L2 缓存有效部分 |
| 非高性能场景 | 1（开启） | L2 命中 | 默认开启，最坏退化为 HBM |
| VCV（int8 立方体 + Y 反量化） | 透传 | L2 命中 | weight 仍由 AIV 反量化，L2 行为一致 |

### 10.3 FixPipe 反量化路径（ASW / IterBatch）

ASW / IterBatch 路径使用 FixPipe 硬件反量化（`mm_.SetQuantScalar/SetQuantVector`），weight 直接以低比特形式送入立方体核，由 FixPipe 在 L0C→GM 阶段完成反量化。此路径：
- TilingData 中**无 `weightL2Cacheable` 字段**（`ASWTilingDataParams` 不含该字段）。
- L2 行为由 `ENABLE_L2_CACHE` 宏与框架默认策略决定。
- weight 的 MTE2 由立方体核的 MTE1 管道发起（直接 GM→L1），L2 介入方式与矢量路径不同。

---

## 11. 关键代码索引

### 11.1 Host 侧

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 254-262 | `weightL2Cacheable` 判定逻辑 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 779-795 | `aPreloadSize` 计算（A 预加载） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 59-61 | `FREQUENCY_v100`、`HBM_BW_V100`、`L2_BW_V100` 常量 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 83-94 | `CalcMte2Bw`（编译期 L2 带宽模型） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 42-56 | `PlatformParam`（含 `cacheLine`、`minCacheLine`、`l2BW`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 224-251 | `GetMte2BW`（运行期 L2 带宽模型） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 262-273 | `GetCachelineAlignFlag`（cache line 对齐判定） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 397-460 | `GetInvalidFlag*`（cache line 对齐剪枝） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 557-604 | `DoL1Tiling`（cache line 步长枚举） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 275-310 | `UpdateMte2DataSize`（MTE2 搬运量估算与 `iterateOrder` 选择） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 606-646 | `GetBaseK`（baseK 的 cache line 对齐选取） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 40 | `BASE_K_LIST = {256, 128, 64, 32, 16}` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 28 | `WORKSPACE_SIZE = 16 MB`（RegBase workspace 下限） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 38-44 | `MIN_CACHE_LINE_V100`、`CACHE_LINE_V100`、`L2_BW_V100` 常量 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 98-101 | `PlatformParam` 填充 |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_custom_nz_splitk.cpp` | 36, 208 | `L2_SIZE` workspace 下限 |
| `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp` | 1725, 1775, 1826 | `L2_DFX_PHASE_1` 调度埋点（V2/V3/Nz 三个接口的 `GetWorkspaceSize` 入口） |
| `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp` | 1873, 1880, 1887 | `L2_DFX_PHASE_2` 调度埋点（V2/V3/Nz 三个接口的执行入口） |

### 11.2 Kernel 侧

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | 18 | `#define ENABLE_L2_CACHE` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | 51 | `weightL2Cacheable` 字段定义 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | 59 | 从 TilingData 读取 `weightL2Cacheable` |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | 92-96 | 核间 cyclic N 分布遍历（间接影响 L2 复用） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 326-343, 389 | `PreloadA`：AIC 侧 A 预加载执行点 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 46, 99-110 | `weightL2Cacheable` 透传给矢量核 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 45, 128-137 | VCV 路径 `weightL2Cacheable` 透传 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 30 | `using AscendC::CacheMode` |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 184-202 | `UpdateGlobalAddr`：`SetL2CacheHint(CACHE_MODE_DISABLE)` |

---

## 12. 设计要点总结

1. **两级控制**：`ENABLE_L2_CACHE` 宏（编译期，整算子）+ `weightL2Cacheable` 字段（运行期，仅 weight）。
2. **默认开启、按需关闭**：`weightL2Cacheable = true` 时不调用 `SetL2CacheHint`（沿用默认开启）；仅 `false` 时主动 `CACHE_MODE_DISABLE`。
3. **判定依据**：高性能场景下 `weightL2Cacheable = (cubeNumBlocksM > 1) || (kSize % minCacheLine != 0)`——M 多核复用或 K 非对齐时开启；非高性能场景无条件开启。
4. **仅作用于 weight**：A、scale、offset、bias 的 GlobalTensor 均不显式设置 L2 hint，由框架默认策略处理。
5. **仅 AIV 侧设置**：weight 的 GM→UB 搬运由矢量核 MTE2 发起，L2 介入时机在 AIV；AIC 不直接访问 GM 上的低比特 weight。
6. **L2 带宽建模**：`L2_BW_V100 = 5.4 TB/s`（HBM 的 3.375 倍），在 `GetMte2BW` 中把 HBM 项与 L2 项分开计算，复用数据以 L2 带宽传输。
7. **Cache line 对齐剪枝**：`CACHE_LINE_V100 = 256B`、`MIN_CACHE_LINE_V100 = 128B`，基本块求解器以 cache line 为最小步长枚举 `(stepKa, stepKb)`，并剪枝非对齐且非全载的候选。
8. **A 预加载与 L2 互补**：`aPreloadSize` 让小 A 常驻 L1（cache line 对齐），weight 用 L2 缓存，各取所需。
9. **SplitK workspace 对齐 L2**：SplitK 路径 workspace 下限 64 MB（`L2_SIZE`），确保中间结果常驻 L2。
10. **L2 DFX 埋点**：aclnn 接口的 `L2_DFX_PHASE_1/2` 与上层 L2 调度框架联动，是算子外部的 L2 介入点。
11. **路径差异**：`weightL2Cacheable` 仅 Adaptive Split 路径有；RegBase / ASW / IterBatch 路径无运行期 L2 控制，依赖 `ENABLE_L2_CACHE` 宏与框架默认策略。
12. **间接 L2 优化**：cache line 对齐剪枝、A 预加载、核间 cyclic N 分布（`cubeNumBlocksM > 1` 时让同一列 M 核共享 weight，§5.4.1）、`iterateOrder` 选择（让被复用张量只读一次，§5.4.2）、`baseK` 的 cache line 对齐选取（§7.5）等都是间接优化 L2 利用率的手段。

---

## 13. 调优建议

针对 arch35 上 L2 Cache 的使用，以下是从源码行为推导出的实践建议：

### 13.1 让 `weightL2Cacheable` 自动判定（默认即可）

- Adaptive Split 路径的 `weightL2Cacheable` 由 Host 侧 `ComputeCubeSplit` 按场景自动设置（§4），无需手工干预。
- **不要**试图通过修改 `cubeNumBlocksM` 来强行开启 L2——分核策略受 `ComputeHighPerfSceneCubeSplit` 的轮询求解约束（`adaptive_split_tiling.cpp:290-340`），强行改分核会破坏整体均衡。

### 13.2 保证 K 方向 cache line 对齐

- INT8/FP8：`K % 128 == 0`（128B = 128 个 INT8 元素）可使高性能场景下 `weightL2Cacheable` 走"仅 M 多核判定"分支，减少非对齐开销。
- INT4/FP4：`K % 256 == 0`（128B = 256 个 4-bit 元素）同理。
- 若 K 天然不对齐，算子会自动开启 L2 Cache 缓存对齐后的有效部分（§4.1.1 条件 B），性能损失可通过 L2 部分弥补。

### 13.3 小 M 场景启用 A 预加载

- 当 `mSize < 512` 且 A 总大小可放入所有核 L1 时，`SetPreLoad`（§8）自动把 A 预加载到 L1。这会腾出 L2 空间给 weight，与 `weightL2Cacheable` 形成互补。
- 若 M 略大于 512 但 A 仍较小，可考虑上层图优化把 M 维拆分到 512 以下以触发预加载（需评估拆分引入的额外开销）。

### 13.4 SplitK 场景信任 workspace 对齐

- SplitK 路径的 workspace 强制 ≥ 64 MB（`L2_SIZE`，§9.1），中间部分和常驻 L2。无需手工调整 workspace 大小——增大不会带来额外收益（L2 容量固定 64 MB），减小会破坏 L2 驻留。

### 13.5 关注 `iterateOrder` 的选择

- 当 A、B 均 K 全载时，`UpdateMte2DataSize` 自动选择 MTE2 总量更小的遍历顺序（§5.4.2）。若 profiling 发现 MTE2 成为瓶颈，可检查 `singleM/singleN` 比例——当 `singleM ≪ singleN` 时 orderN（B 全载、A 复用）通常更优，反之 orderM 更优。这间接决定 L2 复用的是 A 还是 B。

---

## 14. 常见问题（FAQ）

**Q1：为什么 `weightL2Cacheable` 只在 Adaptive Split 路径有，RegBase/ASW/IterBatch 没有？**

A：Adaptive Split 是 N-first 基本块路径，weight 由矢量核反量化后送 L1，M 多核切分时 weight 复用度最高，需要细粒度控制。RegBase 走 per-group 反量化、ASW/IterBatch 走 FixPipe 硬件反量化，weight 的 MTE2 模式不同（§10.3），L2 行为由 `ENABLE_L2_CACHE` 宏与框架默认策略统一管理，不做运行期开关。

**Q2：`weightL2Cacheable = 1` 时 Kernel 侧为什么"什么都不做"？**

A：arch35 的 `GlobalTensor` 默认 L2 行为是"可缓存"。`weightL2Cacheable = 1` 表示沿用默认（开启），故不调用 `SetL2CacheHint`；仅在 `= 0` 时显式 `CACHE_MODE_DISABLE`。这是"默认开启、按需关闭"的设计，减少 Kernel 分支（§5.1）。

**Q3：L2 带宽建模值（5.4 TB/s）是实测还是理论？**

A：是用于 Tiling 求解的**建模值**（`basic_block_table.h:61`、`reg_base_tiling.cpp:44`），不代表纯理论峰值。它参与 `GetMte2BW` 的分母比例计算，最终只影响候选块的相对排序（`bwRatio`），不直接用于绝对性能预测。HBM_BW_V100(1.6) 与 L2_BW_V100(5.4) 的比值 3.375 是关键——它量化了 L2 相对 HBM 的带宽优势。

**Q4：`L2_DFX_PHASE_1/2` 和算子内的 `weightL2Cacheable` 是什么关系？**

A：两者互补但不同层。`L2_DFX_PHASE_1/2` 是 ACLNN 框架层的埋点（§1.3），供上层 L2 调度框架采集性能数据、做缓存策略联动；`weightL2Cacheable` 是算子内 TilingData 字段，控制 weight 的 `SetL2CacheHint`。前者是"算子外部介入点"，后者是"算子内部开关"。

**Q5：`aPreloadSize` 与 L2 是竞争还是协作？**

A：协作。A 预加载把小 A 常驻 L1（不占 L2），weight 用 L2 缓存，scale/offset/bias 体积小天然命中 L2。三者各占其位，不冲突。预加载的 A 以 64 元素（FP16 下 128B = 1 个 cache line）对齐，保证 L1→L0A 搬运也 cache line 友好（§8）。

**Q6：为什么 `SetL2CacheHint` 只在 AIV 侧调用？**

A：weight 的 GM→UB 搬运由矢量核（AIV）的 MTE2 管道发起，这是 L2 介入的唯一时机。立方体核（AIC）只从 L1 读取已反量化的 FP16/BF16 weight，不直接访问 GM 上的低比特 weight，故无需在 AIC 侧设置 L2 hint（§5.3）。
