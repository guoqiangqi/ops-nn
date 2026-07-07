# arch35 L0（L0A/L0B/L0C）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对 **L0 缓存（L0A / L0B / L0C，Cube 核最接近 MMAD 计算单元的一级存储）** 的使用方式，包括 L0 硬件参数、`TCubeTiling` 中的 L0 字段、四条 Tiling 路径下的 L0 驱动方式、L0C 双缓冲（`dbL0C`）决策、L0C→GM 直出（`SUPPORT_L0C_TO_OUT`）与 L0C→UB 中转（VCV int8 路径）、CMCT 库托管路径的 `TileShapeL0`、Host 侧 L0 切分求解（`baseK`/`dbL0C`/`shareL0CSize` 推导与容量校验），以及端到端的 L0 数据流。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`L1_SIZE = 512`（KB）、`C0_SIZE_B8 = 32` 等公共常量
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径 L0 驱动（`SetTensorA`、`SetTensorB`、`SetOrgShape`、`SetTail`、`Iterate`、`GetTensorC`、`IterMatmulOut`、`InitTilingData` 中 `mIter_/nIter_/tailM_/tailN_`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase 主循环 `Process`（K 内层 `IterateMatmul` + K 外层 `IterMatmulOut` + `GetTensorC`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：BasicBlock 路径立方体侧 L0 驱动（`LaunchMatmul`：`SetTensorA/B/Bias`、`SetQuantScalar/Vector`、`Iterate`、`GetTensorC`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIV/AIC 协调层，`ComputeBasicBlockAic`（MTE1→MMAD→FIXP 流水）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 INT32 L0C→UB 中转（`cubeCompute_.GetTensorC(ubOutputS32Buffer_)`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：Y 反量化（`AntiQuantYWithKc`、`CopyYUbToGm`）、`C0_SIZE`、`ComputeWeightHighBitL1Offset`
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：`AntiQuantYB32`（INT32→FP32→FP16 的寄存器级 Y 反量化）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW 路径 L0 库托管（`mm_.SetTensorA/B`、`Iterate`、`GetTensorC`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` / `_iterbatch_block.h`：IterBatch 路径 L0 库托管（`IterateBatch`、`L0C_SIZE_256K`、`nBatchOutNum`）
> - `op_kernel/arch35/cmct_convertor.h`：CMCT 库 `TileShapeL0`、`BlockMmad`、`MmadAPrefetchBAntiquantScmc`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`TCubeTiling matmulTiling`（含 L0 全部字段）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：`WQBMMV2_SOC_SUPPORT_L0C_TO_OUT`、`__FIXED_POINT_ONLY_CUBE_TO_L0C__`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`L0A_SIZE_V100 = 64KB`、`L0C_SIZE_V100 = 256KB`、`SetMatmulTiling`（`dbL0A/dbL0B/dbL0C`、`baseM/N/K`、`stepM/N/Ka/Kb`、`depthA1/B1`、`iterateOrder`、`shareL0CSize`）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h`：`BASE_MN_LIMIT = 256×256`、`BASE_MK_LIMIT = 256×64`、`BASE_BLOCK_MAX = 512`、`BLOCK_CUBE = 16`（L0 容量元素级上限常量）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`PlatformParam.l0aSize/l0bSize/l0cSize`、`BASE_K_LIST`、`ValidateTilingResult`（L0A/L0B 容量校验）、`GetBaseK`、`GetL1LoadSize`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`SetDefaultMatmulTiling`、`OptimizeMatmulTiling`、`EnlargeBaseK`、`EnlargeBaseKInFullloadA`、`CheckL0CSizeAfterExtending`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`：`CalL1Tiling`、`CalL1TilingDepth`、`CalStepKs`、`dbL0c` 求解
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp`：`DATA_SIZE_L0C = 4`、`dbL0c` 求解、`CalcIterBatch`

---

## 1. 概述

### 1.1 L0 在 arch35 内存层级中的位置

arch35（V100）立方体核（AIC）的内存层级如下：

```
GM (HBM) ──MTE2──▶ L2 Cache ──MTE2──▶ L1 (TSCM, 512KB/核) ──MTE1──▶ L0A/L0B ──MMAD──▶ L0C
                       ▲                                                       │
                       │                                                       ▼
                    共享于                                                    FIXP
                    所有核                                                      │
                                                                              GM (C) / UB (C)
```

L0 是**立方体核内私有**的最末级存储，紧邻 MMAD（Matrix Multiply-Accumulate）计算单元，分为三个独立分区：

- **L0A**：存放 A 矩阵（x）的 L0 级 tile，供 MMAD 读取作为左操作数。
- **L0B**：存放 B 矩阵（weight，反量化后）的 L0 级 tile，供 MMAD 读取作为右操作数。
- **L0C**：存放 MMAD 的累加结果（C = A × B + bias），由 FIXP（FixPipe）管道写回 GM 或 UB。

> **关键特征**：与 L1（软件通过 `LocalTensor<TPosition::TSCM>` 显式分配）不同，L0A/L0B/L0C **不能由开发者直接 `LocalTensor` 分配**，而是由 `matmul::MatmulImpl` 库（或 CMCT `BlockMmad`）内部托管。开发者通过 `mmObj_.SetTensorA / SetTensorB / SetBias / SetTail / Iterate / GetTensorC` 等 API 间接驱动 L0，库内部完成 `L1→L0A/L0B`（MTE1 管道）与 `L0A×L0B→L0C`（MMAD）和 `L0C→GM/UB`（FIXP）的调度。
>
> **L0 容量约束的体现**：L0A/L0B/L0C 的容量限制并非通过显式分配体现，而是通过 Host 侧 Tiling 求解时对 `baseM × baseK`（L0A 单 tile）、`baseN × baseK`（L0B 单 tile）、`baseM × baseN × sizeof(C dtype)`（L0C 单 tile）的容量校验来保证（见 §7）。

### 1.2 L0A / L0B / L0C 的分工

| 层级 | 容量 | 存放内容 | 访问管道 | 单 tile 形状 | 管理方式 |
|---|---|---|---|---|---|
| **L0A** | 64 KB/核 | A 矩阵 L0 tile（FP16/BF16） | MTE1（L1→L0A）、MMAD 读取 | `(baseM, baseK)` | `mmObj_.SetTensorA` |
| **L0B** | 64 KB/核 | B 矩阵 L0 tile（反量化后 FP16/BF16，或 INT8） | MTE1（L1→L0B）、MMAD 读取 | `(baseN, baseK)` | `mmObj_.SetTensorB` |
| **L0C** | 256 KB/核 | MMAD 累加结果（FP32 或 INT32） | MMAD（L0A×L0B→L0C）、FIXP（L0C→GM/UB） | `(baseM, baseN)` | `mmObj_.GetTensorC` |

**L0 双缓冲（Double Buffer, DB）**：L0A/L0B/L0C 均支持双缓冲（`dbL0A / dbL0B / dbL0C ∈ {1, 2}`），即在 L0 中保留两份 tile，一份供 MMAD 当前计算，另一份供 MTE1（L0A/L0B）或 FIXP（L0C）并行搬运，掩盖搬运延迟。`baseM × baseK × sizeof(xType) × dbL0A ≤ L0A_SIZE`（64KB）是双缓冲开启的前提（见 §7.2）。

### 1.3 L0 在五条 Tiling 路径中的角色

| 路径 | 反量化方式 | L0 驱动方式 | L0C 输出目标 | 关键 API |
|---|---|---|---|---|
| **RegBase**（ANTI_REG_SCSC） | 矢量核 UB 内反量化 → MTE3 → L1 → MTE1 → L0B | `mmObj_` 显式驱动 | GM（FP16/BF16） | `SetTensorA/B`、`Iterate`、`GetTensorC` |
| **Adaptive Split / N-first**（CMCT） | 矢量核 UB 内反量化 → MTE3 → L1 → MTE1 → L0B | `CubeCompute::LaunchMatmul` 显式驱动 | GM（FP16/BF16/INT8） | `SetTensorA/B`、`SetQuantScalar/Vector`、`Iterate` |
| **ASW**（FixPipe 硬件反量化） | FixPipe 硬件反量化（L0C→GM 阶段） | `mm_` 库托管 | GM（FP16/BF16） | `SetTensorA/B`、`Iterate`、`GetTensorC` |
| **IterBatch**（FixPipe 硬件反量化） | FixPipe 硬件反量化（L0C→GM 阶段） | `mm_` 库托管，`IterateBatch` | GM（FP16/BF16） | `SetTensorA/B`、`SetBatchNum`、`IterateBatch` |
| **VCV**（int8 cube + Y 反量化） | 矢量核 UB 内反量化 INT8→L1→L0B | `CubeCompute::LaunchMatmul` 显式驱动 | **UB（INT32）** | `GetTensorC(yUb)` → `AntiQuantYWithKc` |

> **核心差异**：
> - **RegBase / N-first / VCV**：反量化在矢量核完成，B 矩阵以 FP16/BF16（或 INT8）进入 L0B，MMAD 输出 FP32（或 INT32）到 L0C。
> - **ASW / IterBatch**：反量化由 FixPipe 硬件在 L0C→GM 阶段完成（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`），B 矩阵以低比特进入 L0B，MMAD 内部完成反量化与累加。
> - **VCV**：L0C 输出 INT32 到 UB（`GetTensorC(yUb, 0, true)`），再由矢量核做 Y 反量化（`AntiQuantYWithKc`），是唯一不直接写 GM 的路径。

---

## 2. L0 硬件参数

arch35 上与 L0 相关的硬件建模参数：

| 参数 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `L0A_SIZE_V100` | 64 | KB | `reg_base_tiling.cpp:34` | L0A 容量（RegBase 路径用） |
| `L0C_SIZE_V100` | 256 | KB | `reg_base_tiling.cpp:35` | L0C 容量（RegBase 路径用） |
| `L0C_SIZE_256K` | 256 × 1024 | Byte | `iterbatch_block.h:28` | IterBatch 路径 L0C 容量（独立常量，同 256KB） |
| `compileInfoPtr_->l0aSize` | 64 | KB | compileInfo | 平台下发 L0A 容量（Adaptive Split 路径用） |
| `compileInfoPtr_->l0bSize` | 64 | KB | compileInfo | 平台下发 L0B 容量（Adaptive Split 路径用） |
| `compileInfoPtr_->l0cSize` | 256 | KB | compileInfo | 平台下发 L0C 容量（IterBatch / ASW 路径用） |
| `DB_BUFFER` / `DB_SIZE` / `DOUBLE_BUFFER_NUM` | 2 | 个 | `reg_base_tiling.cpp:29`、`iterbatch_tiling.cpp:29`、`adaptive_sliding_window_tiling.cpp` | 双缓冲常量 |
| `DATA_SIZE_L0C` | 4 | Byte | `iterbatch_tiling.cpp:30`、`adaptive_sliding_window_tiling.cpp:35` | L0C 单元素大小（FP32/INT32 = 4B） |
| `BASIC_BLOCK_SIZE_128` | 128 | 元素 | `iterbatch_tiling.cpp:28`、`adaptive_sliding_window_tiling.cpp:30` | ASW/IterBatch 路径 baseM/N 上限 |
| `BASIC_BLOCK_SIZE_256` | 256 | 元素 | `adaptive_sliding_window_tiling.cpp:31` | ASW 路径 `dbL0c == 2` 时 per-channel scale 的 baseN 上限 |
| `BASIC_BLOCK_SIZE_512` | 512 | 元素 | `adaptive_sliding_window_tiling.cpp:32` | ASW 路径 `dbL0c == 1` 时 per-channel scale 的 baseN 上限 |
| `BASE_MN_LIMIT` / `BASE_MK_LIMIT` / `BASE_BLOCK_MAX` / `BASE_K_LIST` | 见 §2.1 | — | `basic_block_table.h:28-33`、`basic_block_tiling.h:40` | L0 容量元素级上限与 baseK 档位（详见 §2.1） |
| `BLOCK_CUBE` | 16 | 元素 | 公共头 | NZ 格式 C0（FP16/BF16/INT8） |
| `C0_SIZE_B8` | 32 | 元素 | `tool_arch35.h:51` | int8 立方体路径（S8S4/KCG）的 C0 |
| `C0_SIZE` | 16 或 32 | 元素 | `vec_compute.h:154` | `IsSameType<xType,int8_t> ? C0_SIZE_B8 : BLOCK_CUBE`，用于 L1 NZ 偏移计算 |

> **关于 L0B 容量**：arch35 上 L0A 与 L0B 容量相同（均 64KB），RegBase 路径中 `L0A_SIZE_V100` 同时用于 L0A 与 L0B 校验（`reg_base_tiling.cpp:100` 的 `PlatformParam` 中 `l0bSize` 复用 `L0A_SIZE_V100`），无独立 `L0B_SIZE_V100` 常量。

### 2.1 L0 容量上限推导常量（`basic_block_table.h`）

BasicBlock 求解器（RegBase / BasicBlock 路径共用）并不在每次尝试时直接调用 `L0A_SIZE_V100 / L0C_SIZE_V100`，而是预先将 L0 容量换算为 **元素级上限常量**，便于在 baseM/baseN/baseK 三元组枚举时快速过滤：

| 常量 | 值 | 定义位置 | 物理含义 |
|---|---|---|---|
| `BASE_MN_LIMIT` | `256 × 256 = 65536` | `basic_block_table.h:28` | L0C 单 tile 的 MN 元素上限。对应 `256KB / sizeof(float) = 65536` 元素，即 L0C 单 buffer 容量。`baseM × baseN ≤ BASE_MN_LIMIT` 是 L0C 单 buffer 约束。 |
| `BASE_MK_LIMIT` | `256 × 64 = 16384` | `basic_block_table.h:29` | L0A/L0B 单 tile 的 MK/NK 元素上限。对应 `64KB / 2B(FP16) = 32768` 元素的一半，即 **双缓冲下单 buffer 的 FP16 元素数**（`64KB / 2 / 2 = 16384`）。`baseM × baseK × sizeof(xType) × 2 ≤ 64KB` 等价于 `max(baseM,baseN) × baseK ≤ BASE_MK_LIMIT`（FP16 下）。 |
| `BASE_BLOCK_MAX` | `512` | `basic_block_table.h:32` | baseM / baseN 的最大取值（元素数）。受 L1 容量与 L0C 容量双重约束。 |
| `BASE_BLOCK_MIN` | `96` | `basic_block_table.h:31` | 基本块查表起始下限。 |
| `BLOCK_CUBE` | `16` | `basic_block_table.h:33` | Cube 基本块粒度（NZ 格式的 C0，FP16/BF16/INT8 路径）。所有 baseM/baseN/baseK 均须为其倍数。 |
| `BASE_K_LIST` | `{256, 128, 64, 32, 16}` | `basic_block_tiling.h:40` | 非 per-group 场景下 baseK 的可选档位（优先选大值，提升 MMAD 效率）。 |

**容量换算关系**（以 FP16 为例）：

```
L0A 双缓冲:  baseM × baseK × 2B × 2 ≤ 64KB  ⟺  baseM × baseK ≤ 16384 = BASE_MK_LIMIT
L0B 双缓冲:  baseN × baseK × 2B × 2 ≤ 64KB  ⟺  baseN × baseK ≤ 16384 = BASE_MK_LIMIT
L0C 单缓冲:  baseM × baseN × 4B     ≤ 256KB ⟺  baseM × baseN ≤ 65536 = BASE_MN_LIMIT
L0C 双缓冲:  baseM × baseN × 4B × 2 ≤ 256KB ⟺  baseM × baseN ≤ 32768 (即 BASE_MN_LIMIT/2)
```

> **`BASE_MK_LIMIT` 与 `GetBaseK` 的关系**：`GetBaseK`（§7.3）首行 `baseK = FloorAlign(BASE_MK_LIMIT / max(baseM, baseN), UB_ALIGN_SIZE)` 即从此常量反推 baseK 上限——保证 `max(baseM, baseN) × baseK ≤ BASE_MK_LIMIT`，从而同时满足 L0A 与 L0B 的双缓冲容量约束（因 L0A、L0B 容量相同，取 `max(baseM, baseN)` 即可覆盖两者）。

### 2.2 平台参数结构（`PlatformParam`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:42-56` 定义了基本块求解器的平台参数，含 L0 三项：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;
    int64_t ubSize;
    int64_t l1Size;       // L1 总容量（512KB）
    int64_t l0aSize;      // 64KB
    int64_t l0bSize;      // 64KB（RegBase 路径复用 l0aSize）
    int64_t l0cSize;      // 256KB
    int64_t cacheLine;    // L2 cache line（256B）
    int64_t minCacheLine; // 最小 cache line（128B）
    double frequency;
    double hbmBW;
    double l2BW;
};
```

RegBase 路径在 `DoOpTiling` 中填充（`reg_base_tiling.cpp:98-101`）：

```cpp
PlatformParam platformParam = {
    compileInfoPtr_->aicNum, compileInfoPtr_->aicNum, UB_SIZE_V100,
    static_cast<int64_t>(compileInfoPtr_->l1Size),
    L0A_SIZE_V100,           // ← l0aSize = 64KB
    L0A_SIZE_V100,           // ← l0bSize 复用 64KB
    L0C_SIZE_V100,           // ← l0cSize = 256KB
    CACHE_LINE_V100, MIN_CACHE_LINE_V100, FREQUENCY_v100, HBM_BW_V100, L2_BW_V100};
```

Adaptive Split 路径则直接使用 compileInfo 下发的 `l0aSize / l0bSize`（`adaptive_split_tiling.cpp:218、359、454、488`），用于 `baseK` 上限推导。

### 2.3 `TCubeTiling` 中的 L0 字段

`TCubeTiling`（来自 `kernel_tiling.h`，嵌入各路径的 TilingData）携带所有 L0 驱动所需的参数：

| 字段 | 含义 | L0 相关性 |
|---|---|---|
| `baseM` | L0A/L0C 的 M 维度基本块大小 | 决定 L0A 单 tile 的 M 维、L0C 单 tile 的 M 维 |
| `baseN` | L0B/L0C 的 N 维度基本块大小 | 决定 L0B 单 tile 的 N 维、L0C 单 tile 的 N 维 |
| `baseK` | L0A/L0B 的 K 维度基本块大小 | 决定单次 MMAD 的 K 维深度，**直接受 L0A/L0B 容量约束** |
| `dbL0A` | L0A 双缓冲开关（1: off, 2: on） | L0A 中保留 `dbL0A` 份 `baseM × baseK` tile |
| `dbL0B` | L0B 双缓冲开关（1: off, 2: on） | L0B 中保留 `dbL0B` 份 `baseN × baseK` tile |
| `dbL0C` | L0C 双缓冲开关（1: off, 2: on） | L0C 中保留 `dbL0C` 份 `baseM × baseN` tile |
| `stepM` | L1 在 M 方向的步进数（`stepM × baseM` = 单次 L1 M 块） | L0 在 L1 M 块内迭代 `stepM` 次 |
| `stepN` | L1 在 N 方向的步进数 | L0 在 L1 N 块内迭代 `stepN` 次 |
| `stepKa` | AL1 在 K 方向的步进数（`stepKa × baseK` = AL1 K 深度） | L0A 从一个 AL1 tile 内取 `stepKa` 次 `baseK` |
| `stepKb` | BL1 在 K 方向的步进数 | L0B 从一个 BL1 tile 内取 `stepKb` 次 `baseK` |
| `depthA1` | AL1 总 K 深度（`A1BufferNum × stepM × stepKa × baseK` 或 `stepKa × dbL0A`） | L0A 在 AL1 缓冲内的可迭代深度 |
| `depthB1` | BL1 总 K 深度 | L0B 在 BL1 缓冲内的可迭代深度 |
| `iterateOrder` | L0C 外层迭代顺序（0: ORDER_M，1: ORDER_N） | 决定 L0C 写回 GM 的 M/N 遍历顺序 |
| `shareL0CSize` | L0C 共享空间大小（Byte） | 用于 bias/quantScale 在 L0C 中的预留（Adaptive Split int8 路径） |
| `singleCoreM / singleCoreN / singleCoreK` | 单核 M/N/K 总量 | L0 外层循环次数 = `CeilDiv(singleCoreM, baseM)` 等 |
| `isBias` | 是否有 bias | bias 通过 `mmObj_.SetBias` 进入 L0C 累加 |
| `M / N / Ka / Kb` | 全量 M/N/K | L0C 写回 GM 的全量偏移计算 |

---

## 3. RegBase 路径的 L0 驱动

`weight_quant_batch_matmul_v2_reg_base_common.h` 与 `weight_quant_batch_matmul_v2_reg_base.h` 实现了 RegBase（ANTI_REG_SCSC）路径的 L0 管理。这是 arch35 上唯一完全自管 L0 驱动逻辑的路径。

### 3.1 MatmulImpl 类型定义

RegBase 路径的 `mmObj_` 类型（`reg_base_common.h:318-322`）：

```cpp
using inputXType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, aTrans>;
using inputWType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, bTrans>;
using outputYType = MatmulType<TPosition::GM, CubeFormat::ND, yType>;
using inputBiasType = MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>;
MatmulImpl<inputXType, inputWType, outputYType, inputBiasType, CFG_MDL> mmObj_;
```

- **A/B 输入位置**：`TPosition::TSCM`（L1），格式 NZ。`MatmulL1GmType`（`tool_arch35.h:125-129`）声明 `srcPos = TPosition::GM`，表示源数据在 GM，由库内部完成 GM→L1→L0A/L0B。
- **C 输出位置**：`TPosition::GM`，格式 ND。库内部经 FIXP 将 L0C 写回 GM。
- **Bias 输入位置**：`TPosition::TSCM`（L1），格式 ND。
- **配置**：`CFG_MDL`（GetMDLConfig，见 §9）。

### 3.2 L0 外层循环（`IterMatmulOut`）

RegBase 路径的 L0C 外层循环由 `IterMatmulOut`（`reg_base_common.h:1833-1838`，实现 `IterMatmulOutKNotFullloadNoReuse`，`1799-1828`）驱动，每次推进一个 `baseM` 或 `baseN`：

```cpp
__aicore__ inline bool IterMatmulOutKNotFullloadNoReuse()
{
    if (unlikely(isFirstIter_)) {
        curML0Idx_ = 0;
        curNL0Idx_ = 0;
        isFirstIter_ = false;
    } else if (likely(tiling_->matmulTiling.iterateOrder == static_cast<int>(IterateOrder::ORDER_N))) {
        // ORDER_N：内层遍历 M，外层遍历 N
        if (++curML0Idx_ >= mIter_) {
            curML0Idx_ = 0;
            if (++curNL0Idx_ >= nIter_) { return false; }
        }
    } else {
        // ORDER_M：内层遍历 N，外层遍历 M
        if (++curNL0Idx_ >= nIter_) {
            curNL0Idx_ = 0;
            if (++curML0Idx_ >= mIter_) { return false; }
        }
    }

    baseUseM_ = (curML0Idx_ + 1 == mIter_) ? tailM_ : tiling_->matmulTiling.baseM;
    baseUseN_ = (curNL0Idx_ + 1 == nIter_) ? tailN_ : tiling_->matmulTiling.baseN;
    ...
    return true;
}
```

**关键变量**（`InitTilingData`，`reg_base_common.h:516-539`）：

```cpp
mIter_ = CeilDiv(mSingleCoreSize_, tiling_->matmulTiling.baseM);  // 单核内 L0 上 M 块数量
nIter_ = CeilDiv(nSingleCoreSize_, tiling_->matmulTiling.baseN);  // 单核内 L0 上 N 块数量
tailM_ = mSingleCoreSize_ % tiling_->matmulTiling.baseM;           // L0 上 M 方向尾块
tailN_ = nSingleCoreSize_ % tiling_->matmulTiling.baseN;           // L0 上 N 方向尾块
```

> **L0 块计数**：`mIter_ × nIter_` 是单核内 L0C 输出块的总数，每块大小 `baseM × baseN`。`tailM_/tailN_` 处理尾块（小于 `baseM/baseN` 的情形），通过 `SetTail` 传入 MMAD。

**`iterateOrder` 的选择**（Host 侧，`basic_block_tiling.cpp:295`）：

```cpp
basicBlockParam_.l1Param.iterateOrder =
    mte2DataSizeOrderM < mte2DataSizeOrderN ? 0 : 1;  // 0: ORDER_M, 1: ORDER_N
```

依据 MTE2 搬运量选择遍历顺序，使外层轴的重复搬运量最小。

### 3.3 `SetTensorA`（L1→L0A）

`SetTensorA`（`reg_base_common.h:2025-2056`）将 AL1 中的 A 矩阵 tile 注册到 L0A：

```cpp
__aicore__ inline void SetTensorA(int64_t kFactorIdx)
{
    if constexpr (aTrans) {
        // (m1,k1,k0,m0)，offsetK + offsetM
        aL1Offset_ = (kFactorIdx % kAl1Factor_) * kBL1Size_ * BLOCK_CUBE;
    } else {
        // (k1,m1,m0,k0)，offsetM + offsetK
        aL1Offset_ = (kFactorIdx % kAl1Factor_) * kBL1Size_ * CeilAlign(mAL1Len_, BLOCK_CUBE);
    }

    if constexpr (L1_4BUFFER) {
        if (curAL1BufIdx_ == 0) { mmObj_.SetTensorA(aL1LocalBuf0_[aL1Offset_], aTrans); }
        else if (curAL1BufIdx_ == 1) { mmObj_.SetTensorA(aL1LocalBuf1_[aL1Offset_], aTrans); }
        else if (curAL1BufIdx_ == 2) { mmObj_.SetTensorA(aL1LocalBuf2_[aL1Offset_], aTrans); }
        else { mmObj_.SetTensorA(aL1LocalBuf3_[aL1Offset_], aTrans); }
    } else {
        if (curAL1BufIdx_ == 0) { mmObj_.SetTensorA(aL1LocalBuf0_[aL1Offset_], aTrans); }
        else { mmObj_.SetTensorA(aL1LocalBuf1_[aL1Offset_], aTrans); }
    }
}
```

- **`aL1Offset_`**：A 矩阵在当前 AL1 buffer 内的偏移。`kAl1Factor_ = CeilDiv(max(kAL1Size_, kBL1Size_), kBL1Size_)`（`reg_base_common.h:483`），即 AL1 一次载入覆盖的 K 步数。每个 `kFactorIdx` 在 AL1 内推进 `kBL1Size_`（与 BL1 步长一致）。
- **`curAL1BufIdx_`**：在 `al1pingpong_`（1/2/4）个 AL1 buffer 间轮转，配合 `SetFlag<MTE1_MTE2>` 同步。
- **`aTrans`**：告知库 A 矩阵是否转置，影响 NZ 格式的轴顺序（`k1,m1,m0,k0` vs `m1,k1,k0,m0`）。

### 3.4 `SetTensorB`（L1→L0B）

`SetTensorB`（`reg_base_common.h:2058-2087`）将 BL1 中的 B 矩阵 tile 注册到 L0B：

```cpp
__aicore__ inline void SetTensorB(int64_t kFactorIdx)
{
    if constexpr (bTrans) {
        // (k1,n1,n0,k0)，offsetN + offsetK
        bL1Offset_ = (kFactorIdx % kBl1Factor_) * kAL1Size_ * CeilAlign(nBL1Len_, BLOCK_CUBE);
    } else {
        // (n1,k1,k0,n0)，offsetK + offsetN
        bL1Offset_ = (kFactorIdx % kBl1Factor_) * kAL1Size_ * BLOCK_CUBE;
    }
    if constexpr (MAX_BL1_BUF_NUM == 4) {
        // 4 buffer 轮转
        if (curBL1BufIdx_ == 0) { mmObj_.SetTensorB(bL1LocalBuf0_[bL1Offset_], bTrans); }
        ...
    } else {
        // 2 buffer 轮转
        ...
    }
}
```

- **`bL1Offset_`**：B 矩阵在当前 BL1 buffer 内的偏移。`kBl1Factor_ = CeilDiv(max(kAL1Size_, kBL1Size_), kAL1Size_)`。
- **`curBL1BufIdx_`**：在 `bl1pingpong_`（1/2/4）个 BL1 buffer 间轮转。

### 3.5 `SetBias` 与 `SetTail`、`SetOrgShape`、`Iterate`

`IterateMatmulKNotFullloadNoReuse`（`reg_base_common.h:2089-2110`）是 L0 驱动的核心：

```cpp
__aicore__ inline void IterateMatmulKNotFullloadNoReuse(int64_t kFactorIdx)
{
    if ASCEND_IS_AIC {
        SetOrgShape();              // 设置全量 M/N/K（见下）
        SetTensorA(kFactorIdx);     // L1→L0A 注册
        SetTensorB(kFactorIdx);     // L1→L0B 注册

        if (tiling_->matmulTiling.isBias) {
            if (biasIdx_ == 0) { mmObj_.SetBias(biasL1LocalBuf0_); }
            else { mmObj_.SetBias(biasL1LocalBuf1_); }
        }

        mmObj_.SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_));  // 尾块尺寸
        mmObj_.Iterate(kFactorIdx != 0);  // 触发 MMAD，true 表示累加（K 方向累加）
    }
}
```

- **`SetOrgShape`**（`reg_base_common.h:2004-2023`）：设置全量 `M/N/K`，供库内部计算 L0C 写回 GM 的全局偏移。
- **`SetBias`**：将 biasL1 注册给 L0C 累加器，bias 在首轮 K 迭代时累加到 L0C。
- **`SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_))`**：当前 MMAD 的有效 M/N/K，处理 M/N 尾块（`tailM_/tailN_`）与 K 尾块（`kAL1Len_/kBL1Len_` 可能小于 `baseK`）。
- **`Iterate(kFactorIdx != 0)`**：`kFactorIdx != 0` 时传入 `true`，表示本次 MMAD 结果累加到 L0C 已有值上（K 方向累加）；首轮传入 `false`，L0C 清零后开始累加。

### 3.6 `GetTensorC`（L0C→GM）

`GetTensorC`（`reg_base_common.h:2112-2121`）将 L0C 累加结果经 FIXP 写回 GM：

```cpp
__aicore__ inline void GetTensorC()
{
    if ASCEND_IS_AIC {
        uint64_t outOffset = (mBlockOffset_ + curML0Idx_ * tiling_->matmulTiling.baseM) * tiling_->nSize +
                             nBlockOffset_ + curNL0Idx_ * tiling_->matmulTiling.baseN;
        mmObj_.GetTensorC(yGlobal_[outOffset]);
    }
}
```

- **`outOffset`**：当前 L0C 块在 GM 中的偏移，由 `curML0Idx_/curNL0Idx_`（L0 块索引）与 `baseM/baseN` 计算。
- **`yGlobal_`**：输出 GM tensor，`TPosition::GM`，格式 ND。
- **FIXP 管道**：库内部经 FixPipe 将 L0C（FP32）转换为 `yType`（FP16/BF16）并写回 GM。

### 3.7 RegBase 主循环（`Process`）

`reg_base.h:39-60` 展示了 L0 驱动的完整循环结构：

```cpp
__aicore__ inline void Process()
{
    AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM];
    AscendC::TEventID biasEventIdsMte1ToMte2[DOUBLE_BUFFER];
    this->InitSync(eventIdsMte1ToMte2, biasEventIdsMte1ToMte2);
    while (this->IterMatmulOut()) {                    // L0C 外层：遍历 M/N 块
        for (int32_t kFactorIdx = 0; kFactorIdx < this->kSingleCoreIterNum_; kFactorIdx++) {
            this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);   // L1←GM（A）
            this->GetBL1(kFactorIdx);                         // L1←UB（B，反量化后）
            this->GetBiasL1(kFactorIdx, biasEventIdsMte1ToMte2);  // L1←GM（bias）
            this->IterateMatmul(kFactorIdx);                  // L1→L0A/L0B→MMAD→L0C
            this->PostProcess(kFactorIdx, ...);               // 同步与 buffer 轮转
        }
        this->GetTensorC();                                   // L0C→GM
    }
    this->EndSync(...);
}
```

**L0 在循环中的位置**：
- 外层 `IterMatmulOut` 推进 L0C 输出块（`curML0Idx_/curNL0Idx_`）。
- 内层 `kFactorIdx` 在 K 方向推进 L0A/L0B 的读取，每次 `Iterate` 执行一次 `baseM × baseN × baseK` 的 MMAD，结果累加到 L0C。
- 内层结束后 `GetTensorC` 将 L0C 写回 GM，进入下一个 L0C 块。

---

## 4. BasicBlock（N-first）路径的 L0 驱动

`n_first/weight_quant_batch_matmul_v2_cube_compute.h` 实现了 Adaptive Split / N-first 路径的立方体侧 L0 管理。该路径仍通过 `MatmulImpl` 驱动 L0，但 L0 调度逻辑集中在 `LaunchMatmul`。

### 4.1 MatmulImpl 类型定义

`basic_block.h:60-63`：

```cpp
using MMImpl = MatmulImpl<MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.aTrans>,
                          MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.bTrans>,
                          MatmulType<TPosition::GM, CubeFormat::ND, yType>,
                          MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>, CFG_MDL>;
```

与 RegBase 一致，A/B 在 L1（NZ 格式），C 直出 GM（ND 格式）。差异在于：
- A/B 均为反量化后的 `xType`（FP16/BF16），由矢量核从 UB 搬入 L1 的 `weightF16L1_`。
- `weightF16L1_` 双缓冲（`weightF16L1DbOffset_`），由 `cvLoopIdx_ & 1` 选择 ping/pong。

### 4.2 `LaunchMatmul`（L0 驱动核心）

`cube_compute.h:109-160`：

```cpp
__aicore__ inline void LaunchMatmul(const LocalTensor<xType>& weightF16L1, int64_t kbOffset,
                                    uint64_t kbL1RealSize, const BasicBlockOffsetParam& param, uint64_t cvLoopIdx)
{
    mmObj_.SetOrgShape(CeilAlign(param.mL1Size, BLOCK_CUBE),
                       CeilAlign(param.nL1Size, BLOCK_CUBE),
                       CeilAlign(kbL1RealSize, BLOCK_CUBE),
                       CeilAlign(kbL1RealSize, BLOCK_CUBE), param.nSize);
    if (al1DbNum_ == SINGLE_BUFFER_NUM) {
        uint64_t maxSpace = CheckMaxSpace(param);
        if (maxSpace > 0) {
            // 单 buffer + A 全载：在 AL1 的两个半区 A0/A1 间交替读取
            mmObj_.SetTensorA(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_ +
                                      CeilAlign(param.mL1Size, BLOCK_CUBE) *
                                          (static_cast<uint64_t>(kbOffset) / (param.kbL1Size * 2) * param.kbL1Size)],
                              wqmmConfig.aTrans);
        } else {
            mmObj_.SetTensorA(aF16L1_[CeilAlign(param.mL1Size, BLOCK_CUBE) * kbOffset], wqmmConfig.aTrans);
        }
    } else {
        // 双 buffer：ping/pong 交替
        mmObj_.SetTensorA(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_], wqmmConfig.aTrans);
    }

    mmObj_.SetTensorB(weightF16L1, wqmmConfig.bTrans);

    if (isBias_) {
        mmObj_.SetBias(biasL1_[(cvLoopIdx & 1) * biasL1DbOffset_]);
    }

    mmObj_.SetTail(param.mL1Size, param.nL1Size, kbL1RealSize);

    if constexpr (IsSameType<yType, int8_t>::value) {
        if constexpr (wqmmConfig.quantType == QuantType::PER_TENSOR) {
            mmObj_.SetQuantScalar(quantScaleValue_);    // per-tensor 量化：标量
        } else {
            mmObj_.SetQuantVector(quantScaleGlobal_[param.nOffset]);  // per-channel 量化：向量
        }
    }

    mmObj_.Iterate(kbOffset != 0);   // 累加（非首轮）
}
```

**关键设计**：

1. **A 矩阵三种读取模式**（`al1DbNum_`，`cube_compute.h:395-399`）：
   - **`al1DbNum_ == DOUBLE_BUFFER_NUM`（`stepKa <= stepKb`）**：A 双缓冲，`cvLoopIdx & 1` 在 `aF16L1DbOffset_` 间隔的两个半区间交替。
   - **`al1DbNum_ == SINGLE_BUFFER_NUM` 且 `CheckMaxSpace > 0`（A 全载，`stepKa > stepKb`）**：A 一次性全载入单 buffer，但在 L1 的 A0/A1 两个半区交替写入（见 `CopyAGmToL1SingleBuffer`，`cube_compute.h:186-226`），L0A 读取时按 `kbOffset / (kbL1Size * 2)` 选择半区。注释（`cube_compute.h:122-130`）详述了块号到半区的映射。
   - **`al1DbNum_ == SINGLE_BUFFER_NUM` 且非全载**：线性 `kbOffset` 偏移读取。

2. **`al1DbNum_` 决策**（`cube_compute.h:395-399`）：
   ```cpp
   if (matmulTiling->stepKa > matmulTiling->stepKb) {
       al1DbNum_ = SINGLE_BUFFER_NUM;   // stepKa > stepKb：m 小 k 大，走全载
   } else {
       al1DbNum_ = DOUBLE_BUFFER_NUM;  // stepKa <= stepKb：保证 A 双缓冲载入
   }
   ```

3. **`SetQuantScalar / SetQuantVector`**（int8 输出路径）：当 `yType == int8_t`，L0C 累加完成后，FixPipe 在写回 GM 时对 L0C 结果做量化（`C_int8 = C_fp32 * quantScale`）。`quantScaleValue_` 在 `Init` 时从 GM 读取（`cube_compute.h:404-406`）。

4. **`SetOrgShape` 五参数**：`(mL1Size, nL1Size, kbL1RealSize, kbL1RealSize, nSize)`，比 RegBase 多两个 K 参数（分别用于 A/B 的 K 维度，因 `stepKa` 与 `stepKb` 可能不同）。

### 4.3 `GetTensorC`（两种重载）

`cube_compute.h:409-424` 提供两个重载：

```cpp
// 重载 1：L0C→GM（常规路径）
__aicore__ inline void GetTensorC(const BasicBlockOffsetParam& param)
{
    uint64_t outOffset = param.mOffset * param.nSize + param.nOffset;
    mmObj_.GetTensorC(yGlobal_[outOffset]);
}

// 重载 2：L0C→UB（VCV 路径，int32 结果）
__aicore__ inline void GetTensorC(LocalTensor<yType>& yUb)
{
    mmObj_.GetTensorC(yUb, 0, true);   // 0=偏移，true=不写回GM
}
```

- **重载 1**：`yType` 为 FP16/BF16/INT8 时使用，FIXP 将 L0C（FP32）转换并写回 GM。
- **重载 2**：VCV 路径使用，`yType = int32_t`，`GetTensorC(yUb, 0, true)` 的第三参数 `true` 表示结果只写到 UB（`yUb`）不写 GM。`0` 是 L0C 内偏移。

### 4.4 AIV/AIC 协调层的 L0 流水

`basic_block.h:225-247`（`ComputeBasicBlockAic`）展示了 MTE1→MMAD→FIXP 的 L0 流水：

```cpp
__aicore__ inline void ComputeBasicBlockAic(const BasicBlockOffsetParam& offsetParam)
{
    for (uint64_t kbL1Offset = 0; kbL1Offset < offsetParam.kSize;
         kbL1Offset += offsetParam.kbL1Size, cvLoopIdx_++) {
        uint64_t kbL1RealSize = ...;
        cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);                       // 等待上一轮 L0A 读完
        cubeCompute_.CopyAAndBiasGmToL1(...);                          // GM→L1（MTE2）
        WaitAivToAic();                                                // 等待矢量核把 B 写入 L1
        cubeCompute_.LaunchMatmul(weightF16L1_[...], kbL1Offset, ...); // L1→L0A/L0B→MMAD→L0C（MTE1+MMAD+FIXP）
        cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);                        // 通知 L0A 可复用
        SetAicToAiv();                                                 // 通知矢量核 B 可更新
    }
    cubeCompute_.GetTensorC(offsetParam);                              // L0C→GM
    cubeCompute_.ClearAFullLoadFlag();
}
```

**L0 流水阶段**：
1. `WaitMTE1ToMTE2`：等待上一轮 MTE1（L1→L0A）完成，AL1 buffer 可被 MTE2 覆盖。
2. `CopyAAndBiasGmToL1`：MTE2 将 A 与 bias 从 GM 搬入 L1（ND2NZ 转换）。
3. `LaunchMatmul`：库内部完成 MTE1（L1→L0A/L0B）、MMAD（L0A×L0B→L0C）、FIXP（L0C→...，但此时 L0C 尚未写回 GM，只在 K 累加）。
4. `SetMTE1ToMTE2`：标记本轮 MTE1 完成。
5. 循环结束后 `GetTensorC`：FIXP 将 L0C 写回 GM。

---

## 5. VCV 路径的 L0 使用（int8 cube + Y 反量化）

`n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` 实现了 VCV（Vector-Cube-Vector）路径，是 arch35 上 L0C 输出 INT32 到 UB 的特殊路径。

### 5.1 MatmulImpl 类型定义（INT32 L0C）

`vcv_basic_block.h:89-94`：

```cpp
using MMImpl = MatmulImpl<MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.aTrans>,
                          MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.bTrans>,
                          MatmulType<TPosition::VECIN, CubeFormat::ND_ALIGN, int32_t>,  // ← L0C→UB
                          MatmulType<TPosition::TSCM, CubeFormat::ND, int32_t>, CFG_MDL,
                          matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>, WQBmmCustomPolicy>;
```

- **C 输出位置**：`TPosition::VECIN`（UB），格式 `ND_ALIGN`，类型 `int32_t`。
- **含义**：MMAD 的 L0C 结果（INT32）经 FIXP 写到 UB（`ubOutputS32Buffer_`），而非 GM。这是因为 VCV 路径中 A 与 B 均为 INT8，MMAD 输出 INT32 累加结果，后续需要 Y 反量化（per-token + per-channel scale + bias）才能转为最终 FP16 输出。

### 5.2 L0C→UB 中转与双 flag 同步

`vcv_basic_block.h:139-186`（`ComputeBasicBlockNzKn`）展示了 L0C→UB 的跨核同步：

```cpp
if ASCEND_IS_AIC {
    if (cvLoopIdx_ > 0) {
        WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);  // 等待矢量核消费完上一轮 L0C
        cubeCompute_.GetTensorC(ubOutputS32Buffer_);           // L0C→UB（INT32）
        SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);      // 通知矢量核 L0C 已就绪
        cubeCompute_.ClearAFullLoadFlag();
    }
    IterateNzKnWithKAic(curOffsetParam);   // 本轮 MMAD
} else {
    // AIV 侧
    if (curCvLoopIdx > 0) {
        SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 通知立方体核 UB 已消费完
        WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);        // 等待 L0C→UB 完成
        vecCompute_.AntiQuantYWithKc(lastOffsetParam.nL1Size, lastBasicBlockMSize);  // Y 反量化
        vecCompute_.CopyYUbToGm(...);                          // UB→GM（FP16）
    }
    IterateNzKnWithKAiv(...);  // 本轮反量化生产 B
}
```

**双 flag 同步**（`vcv_basic_block.h:54-86`）：
- `SetAivToAic<PIPE_FIX>` + `WaitAicToAiv<PIPE_V>`：AIV 通知 AIC "UB 已空"，AIC 反向通知 "L0C 已写入 UB"。
- `SetAicToAiv<PIPE_FIX>` 使用 `syncFlag + FLAG_ID_MAX` 双 flag（`vcv_basic_block.h:73-77`），确保上一轮 L0C 已被矢量核消费后才写入新一轮 L0C，避免覆盖。

### 5.3 Y 反量化（`AntiQuantYWithKc`）

`vec_compute.h:1094-1115` 调用 `anti_quant_y_vf.h:46-92` 的 `AntiQuantYB32`：

```cpp
__aicore__ inline void AntiQuantYWithKc(uint64_t nRealL0Size, uint64_t mRealL0Size)
{
    ...
    if constexpr (hasBias) {
        AntiQuantYB32<yType, true>(addressParam, ..., loopN, mRealL0Size);
    } else {
        AntiQuantYB32<yType, false>(addressParam, ..., loopN, mRealL0Size);
    }
    ...
}
```

`AntiQuantYB32`（`anti_quant_y_vf.h:50-92`）在矢量核寄存器中完成：

```cpp
MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);  // INT32→FP32
MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);   // × per-channel scale (cScale)
MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);   // × per-token scale (kScale)
if constexpr (hasBias) {
    MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll);           // + bias
}
MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);  // FP32→FP16/BF16
MicroAPI::DataCopy<yType, MicroAPI::StoreDist::DIST_PACK_B32>(..., yF16Vreg, yResultMask);  // 写回 UB
```

**数据流**：
```
L0C(INT32) ──FIXP──▶ UB(INT32) ──DataCopy──▶ RegTensor(INT32)
    ──Cast──▶ RegTensor(FP32) ──Mul×cScale──▶ ──Mul×kScale──▶ ──Add bias──▶
    ──Cast──▶ RegTensor(FP16) ──DataCopy──▶ UB(FP16) ──MTE2──▶ GM(FP16)
```

> **L0C 在 VCV 路径的角色**：L0C 不再是最终输出，而是中间 INT32 累加结果的中转站。这使得 Y 反量化（per-token scale）可以在矢量核完成，支持更灵活的量化策略。

---

## 6. ASW 与 IterBatch 路径的 L0 使用（库托管）

### 6.1 ASW 路径的 L0

`weight_quant_batch_matmul_v2_adaptive_sliding_window.h:88-93`：

```cpp
using aType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, xType, aTrans>;
using bType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, wType, bTrans>;
using cType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, yType>;
using biasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, biasType>;
matmul::MatmulImpl<aType, bType, cType, biasMatmulType, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG> mm_;
```

**与 RegBase/BasicBlock 的关键差异**：
- A/B 均为 `TPosition::GM`（而非 `TSCM`），即库内部全权管理 GM→L2→L1→L0A/L0B 的完整搬运。
- B 为 `wType`（低比特 INT4/INT8），反量化由 FixPipe 硬件在 L0C→GM 阶段完成（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）。
- 配置 `MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG`（`adaptive_sliding_window.h:59`）。

**L0 驱动**（`adaptive_sliding_window.h:207-223`，`SetMMParaAndCompute`）：

```cpp
__aicore__ inline void SetMMParaAndCompute()
{
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        mm_.SetQuantScalar(block_.offset_.scaleScalar);   // FixPipe 反量化 scale
    } else {
        mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]);
    }
    if (tiling_->matmulTiling.isBias) {
        mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
    }
    mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
    mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);
    mm_.Iterate();
    mm_.GetTensorC(cGlobal_[block_.offset_.offsetC]);
}
```

- `SetQuantScalar / SetQuantVector`：设置 FixPipe 反量化的 scale，库内部在 L0C→GM 时应用。
- `Iterate()` 无参数，库内部完成全部 K 累加。
- `GetTensorC` 直出 GM。

### 6.2 IterBatch 路径的 L0 与 NBatchOut 优化

`weight_quant_batch_matmul_v2_iterbatch.h:66-70`：

```cpp
using aType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, xType, aTrans, LayoutMode::NORMAL>;
using bType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, wType, bTrans, LayoutMode::NORMAL>;
using cType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, yType, false, LayoutMode::NORMAL>;
using biasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, biasType>;
matmul::MatmulImpl<aType, bType, cType, biasMatmulType, mmCfg> mm_;
```

**L0 驱动**（`iterbatch.h:134-154`，`CalcMmWithBatch`）：

```cpp
__aicore__ inline void CalcMmWithBatch()
{
    for (uint64_t loopIndex = 0; loopIndex < block_.params_.loopTimes; loopIndex++) {
        if constexpr (antiQuantType == QuantType::PER_TENSOR) {
            mm_.SetQuantScalar(block_.offset_.scaleScalar);
        } else {
            mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]);
        }
        block_.GetMultiBatchInfo(loopIndex);
        block_.CalcGMOffset();
        if (block_.tilingData_->matmulTiling.isBias) {
            mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
        }
        mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
        mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);
        mm_.SetBatchNum(block_.params_.batchANum, block_.params_.batchBNum);   // 设置 batch 数
        mm_.IterateBatch(cGlobal_[block_.offset_.offsetC], false, 0, false,
                         block_.params_.singleASize, block_.params_.singleBSize);
    }
}
```

**`IterateBatch` 与 L0C 的 NBatchOut 优化**：

`iterbatch_block.h:104-106` 计算 `nBatchOutNum`，即 L0C 一次可容纳的 batch 数：

```cpp
params_.nBatchOutNum = Min(L0C_SIZE_256K / (tilingData_->matmulTiling.baseM *
                                             tilingData_->matmulTiling.baseN *
                                             tilingData_->matmulTiling.dbL0C * sizeof(int32_t)),
                           static_cast<uint64_t>(tilingData_->matmulTiling.BatchNum));
```

- **`L0C_SIZE_256K = 256KB`**，`baseM × baseN × dbL0C × sizeof(int32_t)` 是单个 batch 的 L0C 占用。
- `nBatchOutNum` 受 L0C 容量与 `BatchNum` 双重约束。
- 当 `enableBatchOut`（`iterbatch_tiling.cpp:224-229`，需 `baseM >= singleCoreM && baseN >= singleCoreN && CeilDiv(N,16)%2==0`）时，开启 NBatchOut（`ITERATE_BATCH`），否则走 `ITERATE_BATCH_NO_BATCH_OUT`。

> **NBatchOut 的意义**：多个 batch 的 MMAD 结果并排存于 L0C，一次 FIXP 写回 GM，减少 L0C→GM 的次数，提升效率。这要求 L0C 能容纳多个 `baseM × baseN` 的 INT32 结果。

---

## 7. Host 侧 L0 切分求解

### 7.1 RegBase 路径的 L0 切分（`SetMatmulTiling`）

`reg_base_tiling.cpp:198-244`：

```cpp
void SetMatmulTiling()
{
    ...
    tilingData_->matmulTiling.baseM = tilingRes.basicBlock.baseM;
    tilingData_->matmulTiling.baseN = tilingRes.basicBlock.baseN;
    tilingData_->matmulTiling.baseK = tilingRes.basicBlock.baseK;
    tilingData_->matmulTiling.dbL0A = DB_BUFFER;        // ← 恒为 2（双缓冲）
    tilingData_->matmulTiling.dbL0B = DB_BUFFER;        // ← 恒为 2（双缓冲）
    int32_t dbL0C = tilingRes.basicBlock.baseM * tilingRes.basicBlock.baseN * sizeof(float) * DB_BUFFER <=
                            L0C_SIZE_V100 ?
                        DB_BUFFER : 1;                  // ← L0C 容量校验
    tilingData_->matmulTiling.dbL0C = dbL0C;

    tilingData_->matmulTiling.stepM = tilingRes.l1Param.stepM;
    tilingData_->matmulTiling.stepN = tilingRes.l1Param.stepN;
    tilingData_->matmulTiling.stepKa = tilingRes.l1Param.stepKa;
    tilingData_->matmulTiling.stepKb = tilingRes.l1Param.stepKb;
    tilingData_->matmulTiling.depthA1 = tilingRes.l1Param.A1BufferNum * tilingRes.l1Param.stepM *
                                        tilingRes.l1Param.stepKa;
    tilingData_->matmulTiling.depthB1 = tilingRes.l1Param.B1BufferNum * tilingRes.l1Param.stepN *
                                        tilingRes.l1Param.stepKb;
    tilingData_->matmulTiling.iterateOrder = tilingRes.l1Param.iterateOrder;
    ...
    tilingData_->matmulTiling.shareL0CSize = 0;         // RegBase 不用 L0C 共享
}
```

**L0C 双缓冲决策**：
- `dbL0A = dbL0B = 2`（恒定）：L0A/L0B 始终双缓冲。
- `dbL0C`：当 `baseM × baseN × sizeof(float) × 2 ≤ 256KB` 时为 2，否则为 1。即 L0C 双缓冲需要能容纳两份 FP32 的 `baseM × baseN` 结果。
  - 例：`baseM = baseN = 128`，`128 × 128 × 4 × 2 = 128KB ≤ 256KB`，`dbL0C = 2`。
  - 例：`baseM = baseN = 256`，`256 × 256 × 4 × 2 = 512KB > 256KB`，`dbL0C = 1`。

### 7.2 BasicBlock 路径的 L0 容量校验（`ValidateTilingResult`）

`basic_block_tiling.cpp:818-854`：

```cpp
bool ValidateTilingResult() const
{
    ...
    int64_t a2Size = basicBlockParam_.basicBlock.baseM * basicBlockParam_.basicBlock.baseK *
                      aByteSize_ * BUFF_NUM_2;   // L0A 双缓冲占用
    int64_t b2Size = basicBlockParam_.basicBlock.baseN * basicBlockParam_.basicBlock.baseK *
                      aByteSize_ * BUFF_NUM_2;   // L0B 双缓冲占用（按 xType 算，反量化后）

    OP_TILING_CHECK(
        a2Size > platformParam_.l0aSize || b2Size > platformParam_.l0bSize || a2Size == 0 || b2Size == 0,
        OP_LOGE(opName_,
                "The load size may exceed L0 buffer limit, L0A load size: %ld, L0B load size: %ld, L0 buffer size: %ld",
                a2Size, b2Size, platformParam_.l0aSize),
        return false);
    ...
}
```

**校验公式**：
- `L0A 占用 = baseM × baseK × sizeof(xType) × 2 ≤ 64KB`
- `L0B 占用 = baseN × baseK × sizeof(xType) × 2 ≤ 64KB`（B 反量化后为 `xType`，故用 `aByteSize_`）

> **注意**：L0B 存放的是反量化后的 `xType`（FP16/BF16），而非低比特 `wType`，因此用 `aByteSize_`（非 `bByteSize_`）计算。这是 BasicBlock 路径 L0B 校验的关键。

### 7.3 BasicBlock 路径的 `GetBaseK`（L0A 驱动的 baseK 选取）

`basic_block_tiling.cpp:606-646`：

```cpp
int64_t GetBaseK(int64_t baseM, int64_t baseN) const
{
    // baseK选取能开启L0 DB的最大值(由于baseM/baseN最大取值512，因此baseK最小取值32)
    // baseK满足32对齐，方便MTE2 cache line对齐
    int64_t baseK = std::max(FloorAlign(BASE_MK_LIMIT / std::max(baseM, baseN), UB_ALIGN_SIZE), UB_ALIGN_SIZE);
    if (basicBlockParam_.groupSize > 0) {
        // per-group 场景：baseK 须为 groupSize 的因子或倍数
        if (basicBlockParam_.groupSize > baseK) {
            // groupSize > baseK：要求 baseK 为 groupSize 的因子（且为 32 的倍数）
            while (baseK > UB_ALIGN_SIZE && basicBlockParam_.groupSize % baseK > 0) {
                baseK -= UB_ALIGN_SIZE;
            }
        } else {
            // groupSize <= baseK：要求 baseK 为 groupSize 的倍数，并兼顾 4-buffer 最大载入量
            baseK = baseK / basicBlockParam_.groupSize * basicBlockParam_.groupSize;
            int64_t alignSize = (bDtypeBits == BITS_4 && weightNzFlag) ? A16W4_MAX_BUB_ELEM_SIZE_NZ
                                                                       : A16W4_MAX_BUB_ELEM_SIZE_ND;
            while (alignSize % groupSize == 0 && baseK > groupSize && alignSize % baseK > 0) {
                baseK -= basicBlockParam_.groupSize;
            }
        }
        baseK = std::min(FloorAlign(CeilAlign(kSize, BLOCK_CUBE), groupSize), baseK);
        return baseK;
    }

    // 非 per-group 场景：要求 baseK 为 256 的因子，便于 kL1 cache line 对齐
    if (baseK >= BASE_K_LIST[0]) {
        baseK = FloorAlign(baseK, BASE_K_LIST[0]);   // BASE_K_LIST = {256, 128, 64, 32, 16}
    } else if (baseK > 0 && BASE_K_LIST[0] % baseK > 0) {
        // 找到 BASE_K_LIST 中最大的能整除 256 的值
        for (const auto& tmpBaseK : BASE_K_LIST) {
            if (baseK >= tmpBaseK) { baseK = tmpBaseK; break; }
        }
    }
    baseK = std::min(CeilAlign(kSize, BLOCK_CUBE), baseK);
    return baseK;
}
```

**设计意图（三个层次）**：

1. **L0 容量反推**（首行）：`BASE_MK_LIMIT / max(baseM, baseN)` 从 L0A/L0B 双缓冲容量反推 baseK 上限（见 §2.1 的换算）。`FloorAlign(..., UB_ALIGN_SIZE=32)` 保证 32B 对齐（cache line 友好）。注释明确"baseK 选取能开启 L0 DB 的最大值"，即保证 `baseM × baseK × 2 ≤ L0A_SIZE` 与 `baseN × baseK × 2 ≤ L0B_SIZE`。

2. **per-group 分支**（`groupSize > 0`）：per-group 反量化要求 K 方向按 `groupSize` 对齐读取 scale/offset，故 baseK 须满足与 groupSize 的整除关系：
   - `groupSize > baseK`：baseK 取 groupSize 的**因子**（保证一个 group 跨多个 baseK 块时 scale 对齐）；
   - `groupSize ≤ baseK`：baseK 取 groupSize 的**倍数**（保证一个 baseK 块包含整数个 group），同时兼顾 BUB 4-buffer 最大载入量（`A16W4_MAX_BUB_ELEM_SIZE_NZ=96KB` / `A16W4_MAX_BUB_ELEM_SIZE_ND=128KB`）。
   - 最终以 `FloorAlign(kSize, groupSize)` 收敛，确保不超 K 总量。

3. **非 per-group 分支**：从 `BASE_K_LIST = {256, 128, 64, 32, 16}`（`basic_block_tiling.h:40`）中选最大的可行档，优先大值以提升 MMAD 效率，同时要求能整除 256（便于 kL1 cache line 对齐）。

> **baseK 选择对 L0 的影响**：baseK 越大，单次 MMAD 的 K 深度越大，K 方向迭代次数越少，但 L0A/L0B 单 tile 占用越大。`GetBaseK` 在 L0 容量上限内尽量选大值，以减少 MMAD 启动开销并提升 cube 利用率。

### 7.4 Adaptive Split 路径的 L0 切分

#### 7.4.1 `SetDefaultMatmulTiling`（默认 L0 参数）

`adaptive_split_tiling.cpp:202-246`：

```cpp
void SetDefaultMatmulTiling()
{
    ...
    tilingData_->matmulTiling.baseK = (compileInfoPtr_->l0aSize >> 1) / GetSizeByDataType(matmulInfoPtr_->aDtype) /
                                      tilingData_->matmulTiling.singleCoreN;
    // 910_55 转置场景：baseK 再除以 2（singleCoreN=128 会导致 baseK 增大为 128 超 L0A）
    if (compileInfoPtr_->socVersion == SocVersion::ASCEND910_55 && matmulInfoPtr_->transB) {
        tilingData_->matmulTiling.baseK = ... / 2;
    }
    tilingData_->matmulTiling.dbL0A = DOUBLE_BUFFER_NUM;   // ← 恒为 2
    tilingData_->matmulTiling.dbL0B = DOUBLE_BUFFER_NUM;   // ← 恒为 2
    tilingData_->matmulTiling.dbL0C = SINGLE_BUFFER_NUM;   // ← 恒为 1（Adaptive Split 默认不双缓冲 L0C）

    tilingData_->matmulTiling.stepKa = ops::CeilDiv(K_L1_SIZE, baseK);
    tilingData_->matmulTiling.depthA1 = stepKa * DOUBLE_BUFFER_NUM;
    tilingData_->matmulTiling.stepKb = stepKa;
    tilingData_->matmulTiling.depthB1 = depthA1;
    tilingData_->matmulTiling.iterateOrder = 0;   // ORDER_M

    if (matmulInfoPtr_->cDtype == ge::DT_INT8) {
        tilingData_->matmulTiling.shareL1Size = DOUBLE_BUFFER_NUM * baseN * sizeof(uint64_t);
    }
    tilingData_->matmulTiling.shareL0CSize = baseM * baseN * sizeof(float);   // ← L0C 共享空间
}
```

**关键点**：
- `baseK` 默认从 L0A 容量反推：`(l0aSize / 2) / sizeof(xType) / singleCoreN`。`>> 1` 是因为 L0A 双缓冲（`dbL0A = 2`），单 buffer 可用 `l0aSize / 2 = 32KB`。
- `dbL0C = 1`：Adaptive Split 路径默认 L0C 单缓冲（与 RegBase 不同）。
- `shareL0CSize = baseM × baseN × sizeof(float)`：L0C 中预留**一个 FP32 tile 大小**的空间（即 L0C 单 buffer 的占用），由 `MatmulImpl` 库内部用于 L0C 区域划分。**注意**：
  - 该值在 Adaptive Split 路径中**无条件设置**（不限于 int8 输出），并在 `baseN` 扩大时同步更新（`ReSetTilingAfterExtendedBaseN:727`）。
  - RegBase 路径中 `shareL0CSize = 0`（`reg_base_tiling.cpp:239`），因 RegBase 自管 L0C 写回逻辑，不依赖库内部的 L0C 共享划分。
  - 与之对照，`shareL1Size` 才是 int8 输出路径专用（`cDtype == DT_INT8` 时设置为 `2 × baseN × sizeof(uint64_t)`，用于 per-channel 量化参数在 L1 的存放）。

#### 7.4.2 `OptimizeMatmulTiling`（L0A 驱动的 baseK 放大）

`adaptive_split_tiling.cpp:431-478`：

```cpp
void OptimizeMatmulTiling()
{
    ...
    // 根据M值计算L0A上K的最大值
    uint64_t l0aMaxBaseK = (compileInfoPtr_->l0aSize >> 1) / GetSizeByDataType(matmulInfoPtr_->aDtype) /
                           tilingData_->matmulTiling.singleCoreM / BLOCK_CUBE * BLOCK_CUBE;
    // 根据l1的情况反推L0A上K的最大值
    if (matmulInfoPtr_->hasBias) {
        l0aMaxBaseK = std::min(l0aMaxBaseK, (A_L1_MAX_SIZE_WITH_BIAS_QUANT >> 1) / ...);
    } else {
        l0aMaxBaseK = std::min(l0aMaxBaseK, (A_L1_MAX_SIZE >> 1) / ...);
    }
    EnlargeBaseK(l0aMaxBaseK);
    ...
}
```

`EnlargeBaseK`（`adaptive_split_tiling.cpp:352-375`）同时考虑 L0A 与 L0B 的 K 上限：

```cpp
void EnlargeBaseK(uint64_t l0aMaxBaseK)
{
    // 910_55不走basek放大的优化方案
    if (socVersion == ASCEND910_55) { return; }
    // 根据理论需要处理的N推算L0B上K的最大值
    uint64_t l0bMaxBaseK = (compileInfoPtr_->l0bSize >> 1) / GetSizeByDataType(aDtype) /
                           singleCoreN / BLOCK_CUBE * BLOCK_CUBE;
    // l0b上K的取值可以分成三档，即64,128,256，默认设置为64。
    // 当前处理的singleCoreN不会超过256,因此暂不考虑baseK=32。
    std::vector<uint64_t> L0_BASE_K_LIST = (weightMxFp4Flag_ && nzSceneFlag_) ?
                                               std::vector<uint64_t>{128UL, 64UL} :   // MxFp4 NZ 场景：仅两档
                                               std::vector<uint64_t>{256UL, 128UL, 64UL};
    tilingData_->matmulTiling.baseK = L0_BASE_K_LIST.back();   // 初始化为最小档（64）
    if ((transB && antiQuantType != PER_TENSOR) || (weightMxFp4Flag_ && nzSceneFlag_)) {
        // 转置+非 per-tensor，或 MxFp4 NZ 场景才尝试放大
        for (size_t listId = 0; listId < L0_BASE_K_LIST.size(); listId++) {
            if (std::min(l0bMaxBaseK, l0aMaxBaseK) >= L0_BASE_K_LIST[listId]) {
                tilingData_->matmulTiling.baseK = L0_BASE_K_LIST[listId];   // 选满足 L0A 与 L0B 双约束的最大档
                break;
            }
        }
    }
}
```

**L0A/L0B 双约束**：
- `l0aMaxBaseK = (l0aSize/2) / sizeof(xType) / singleCoreM`：L0A 单 buffer 能容纳的 `singleCoreM × baseK` 的 K 上限。
- `l0bMaxBaseK = (l0bSize/2) / sizeof(xType) / singleCoreN`：L0B 单 buffer 能容纳的 `singleCoreN × baseK` 的 K 上限。
- `baseK = min(l0aMaxBaseK, l0bMaxBaseK)`，并向下取到 `{256, 128, 64}` 中最大的可行档。

**`L0_BASE_K_LIST` 的两种变体**：
- **默认（三档 `{256, 128, 64}`）**：适用于转置 + 非 per-tensor 场景，三档可选。
- **MxFp4 NZ（两档 `{128, 64}`）**：当 `weightMxFp4Flag_ && nzSceneFlag_` 时，去除 256 档（MxFp4 NZ 场景下 256 会引起 scale 对齐问题），仅保留 128 与 64。

> **放大触发条件**：仅当 `(transB && antiQuantType != PER_TENSOR) || (weightMxFp4Flag_ && nzSceneFlag_)` 时才尝试放大 baseK。注释（`adaptive_split_tiling.cpp:367`）说明"小 N，非转置场景不做优化，非主要性能场景，避免 tilingkey 膨胀"。

> **910_55 例外**：`EnlargeBaseK` 在 `ASCEND910_55` 平台直接返回（注释 `adaptive_split_tiling.cpp:354`），不做 baseK 放大优化。

#### 7.4.3 `CheckL0CSizeAfterExtending`（baseN 扩大时的 L0C 校验）

`adaptive_split_tiling.cpp:754-757`：

```cpp
bool CheckL0CSizeAfterExtending(uint64_t extendedBaseN) const
{
    return (tilingData_->matmulTiling.baseM * extendedBaseN * sizeof(float) <= compileInfoPtr_->l0cSize);
}
```

当尾块 N 较小（条件 `aicNum × l1NMaxSize_ < nSize < 2 × aicNum × l1NMaxSize_`，注释 `adaptive_split_tiling.cpp:664` 以 `8192 < n ≤ 8192×2` 为典型示例）且为 per-channel/per-group 反量化时，`RecalculateBaseBlockSize`（`adaptive_split_tiling.cpp:668-712`）尝试扩大 `baseN` 以提升效率。扩大后需校验 L0C 是否仍能容纳 `baseM × extendedBaseN × sizeof(float)`（单 buffer）。由于 `baseN` 扩大 1 倍时 `baseK` 减半（`ReSetTilingAfterExtendedBaseN`，`adaptive_sliding_window_tiling.cpp:714-737`），L0A/L0B 占用不变（`baseM × baseK` 与 `baseN × baseK` 均保持原值），故只需校验 L0C（注释 `adaptive_sliding_window_tiling.cpp:666`："当把baseN扩大时，需要将baseK减半，而baseN最多扩张1倍，所以L0无需重新计算"）。

**`ReSetTilingAfterExtendedBaseN` 的连带调整**（`adaptive_split_tiling.cpp:720-728`）：
- `baseN = extendedBaseN`，`singleCoreN = extendedBaseN`；
- `baseK = baseK / 2`（减半）；
- `stepKa = stepKa × 2`、`stepKb = stepKb × 2`（K 方向步进翻倍，因 baseK 减半）；
- `depthA1 = depthA1 × 2`、`depthB1 = depthB1 × 2`（L1 K 深度翻倍）；
- `shareL0CSize = baseM × extendedBaseN × sizeof(float)`（同步更新 L0C 共享空间）。

### 7.5 ASW / IterBatch 路径的 `dbL0c` 求解

`adaptive_sliding_window_tiling.cpp:202-232`（`CalL1Tiling`）与 `iterbatch_tiling.cpp:47-94`（`CalL1Tiling`）共享相同的 `dbL0c` 决策逻辑：

```cpp
basicTiling_.iterateOrder = 0;
basicTiling_.dbL0c = ((basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <=
                       compileInfoPtr_->l0cSize) &&
                      CheckAntiQuantScale(basicTiling_.baseN, DB_SIZE)) ?
                         DB_SIZE : 1;
```

- **`DATA_SIZE_L0C = 4`**（FP32/INT32 元素大小）。
- **L0C 容量校验**：`baseM × baseN × 4 × 2 ≤ 256KB` 时 `dbL0c = 2`，否则 `dbL0c = 1`。
- **`CheckAntiQuantScale`**（`adaptive_sliding_window_tiling.cpp:275-279`）：校验 per-channel scale 的 baseN 上限。`dbL0c == 1` 时上限 512，`dbL0c == 2` 时上限 256（因 L0C 需额外容纳 scale 向量）：
  ```cpp
  uint64_t maxScaleBaseN = dbL0c == 1 ? BASIC_BLOCK_SIZE_512 : BASIC_BLOCK_SIZE_256;
  bool isScaleInvalid = baseN > maxScaleBaseN;
  ```

ASW 路径最终设置（`adaptive_sliding_window_tiling.cpp:319-332`）：

```cpp
tilingData_->matmulTiling.dbL0A = 2;   // db switch, 1: off, 2: on
tilingData_->matmulTiling.dbL0B = 2;
tilingData_->matmulTiling.dbL0C = basicTiling_.dbL0c;
```

### 7.6 ASW 路径的 L0 baseK 对齐原则

`adaptive_sliding_window_tiling.cpp:86-117`（`CalcBasicBlock`）以注释形式给出了 baseM/baseN/baseK 的对齐原则，并据此推导出代码中的对齐计算方式。源码中实际包含两条原则（**原则1 针对 L1，原则2 针对 L0**，二者须同时满足）：

```
// 原则1：L1上x1、x2都是NZ排布，转置可选    须满足内轴32B对齐，外轴16对齐
// 原则2：L0上x1是Zz排布，x2是Zn排布，非转置  须满足baseM、baseN关于16对齐，baseK关于32B对齐
```

**对两条原则的解读**：

- **原则1（L1 级）**：A 与反量化后的 B 进入 L1 时均为 NZ 排布，要求**内轴（即 K0 方向）按 32B 对齐**、**外轴（M/N 方向）按 16 元素对齐**。32B 对应对齐粒度 `L1_ALIGN_SIZE = 32`，16 对应 `CUBE_BLOCK = 16`。
- **原则2（L0 级）**：在 MMAD 读取阶段，A 在 L0A 上为 **Zz 排布**（外轴为主、内轴为 K0），B 在 L0B 上为 **Zn 排布**（NZ 格式，内轴为 K0），此时要求：
  - `baseM`、`baseN` 关于 **16** 对齐（即 `CUBE_BLOCK` 对齐）；
  - `baseK` 关于 **32B** 对齐（即按字节对齐，等价于 `baseK × sizeof(dtype) ≥ 32B`）。

**两原则的相容性论证**（注释 `adaptive_sliding_window_tiling.cpp:91-97`）：伪量化场景下 `sizeof(x1Dtype) ≤ 2`（FP16/BF16）、`sizeof(x2Dtype) ≤ 1`（INT8/INT4/FP8/HF8），因此：
- `baseM` 满足原则1 时（32B 或 16 对齐）必然间接满足原则2 的 16 对齐；
- `baseN` 同理；
- `baseK` 满足 32B 对齐时同时满足两原则。

**代码中的对齐计算**（`adaptive_sliding_window_tiling.cpp:98-116`，与 IterBatch 路径 `iterbatch_tiling.cpp:64-82` 完全一致）：

```cpp
// baseM：取 min(mSize, 128)，非转置按 CUBE_BLOCK(16) 对齐，转置按 dtype 对应的 32B 元素数对齐
adaptiveWin_.baseM = std::min(matmulInfoPtr_->mSize, BASIC_BLOCK_SIZE_128);
adaptiveWin_.baseM = !transA ? CeilAlign(baseM, CUBE_BLOCK) :
                               CeilAlign(baseM, GetShapeWithDataType(L1_ALIGN_SIZE, aDtype));
// baseN：同理，但转置条件相反（B 的转置决定排布）
adaptiveWin_.baseN = std::min(matmulInfoPtr_->nSize, BASIC_BLOCK_SIZE_128);
adaptiveWin_.baseN = transB ? CeilAlign(baseN, CUBE_BLOCK) :
                              CeilAlign(baseN, GetShapeWithDataType(L1_ALIGN_SIZE, bDtype));
// baseK：取 min(128B 对应的元素数, kSize)，再按最大对齐粒度向上取整
uint64_t minBaseK = std::min(std::min(GetShapeWithDataType(128, aDtype),
                                      GetShapeWithDataType(128, bDtype)), kSize);
uint64_t maxAlignSize = std::max(GetShapeWithDataType(CUBE_REDUCE_BLOCK=32, aDtype),
                                 GetShapeWithDataType(CUBE_REDUCE_BLOCK=32, bDtype));
adaptiveWin_.baseK = CeilAlign(minBaseK, maxAlignSize);
```

- **`GetShapeWithDataType(shapeSize, dtype)`**（`adaptive_sliding_window_tiling.cpp:119-127`）：4bit 类型（INT4/FP4）返回 `shapeSize × 2`（因 2 个元素共用 1 字节），其他类型返回 `shapeSize / sizeof(dtype)`，将"字节数"换算为"元素数"。
- **`BASIC_BLOCK_SIZE_128 = 128`**：ASW/IterBatch 路径 baseM/baseN 的硬上限（元素数），保证 L0A/L0B 单 tile 不超容。
- **`CUBE_REDUCE_BLOCK = 32`**：baseK 的对齐基准（对应 32 元素，FP16 下即 64B，满足 32B 对齐要求）。

> **与 RegBase/BasicBlock 路径对齐差异**：RegBase/BasicBlock 路径的 `baseK` 选取从 `BASE_K_LIST = {256, 128, 64, 32, 16}` 中选取（§7.3），优先大值；ASW/IterBatch 路径则直接以 128 元素为上限、按 `maxAlignSize` 向上对齐，选取范围更窄但约束更强（因 ASW 走库托管，库内部对 L0 排布有更严格的要求）。

---

## 8. CMCT（CANN Matmul Compute Template）路径的 L0

`cmct_convertor.h` 实现了基于 CMCT 库的 Adaptive Split / N-first 路径（`MmadAPrefetchBAntiquantScmc`）。该路径的 L0 由 CMCT `BlockMmad` 模板托管。

### 8.1 `TileShapeL0` 与 `TileShapeL1`

`cmct_convertor.h:139-141`：

```cpp
using ProblemShape = AscendC::Std::tuple<uint64_t, uint64_t, uint64_t>;          // m, n, k
using TileShapeL1 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>; // m, n, ka, kb
using TileShapeL0 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t>;           // m, n, k
```

- **`TileShapeL0 = (m, n, k)`**：即 `(baseM, baseN, baseK)`，对应单次 MMAD 的 L0A `(m, k)`、L0B `(n, k)`、L0C `(m, n)`。
- **`TileShapeL1 = (m, n, ka, kb)`**：L1 的 tile 形状，`ka = stepKa × baseK`，`kb = stepKb × baseK`。

### 8.2 `BlockMmad` 与 `BlockPrologue`

`cmct_convertor.h:415-424`：

```cpp
using DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>;
using BlockMmad = BlockMmad<DispatchPolicyMmad, TileShapeL1, TileShapeL0, AType, BType, CType, BiasType>;

using DispatchPolicyPrologue = typename ConfigBAntiquantScmc<...>::Type;
using BlockPrologue = BlockPrologue<DispatchPolicyPrologue, BType, ScaleType, TileShapeL1>;

using Kernel = KernelMatmulAPrefetchBAntiquant<ProblemShape, BlockMmad, BlockPrologue,
                                               BlockSchedulerTailResplitExpanded>;
```

- **`BlockMmad`**：CMCT 的 MMAD 块，内部管理 L0A/L0B/L0C 的双缓冲与 MTE1/MMAD/FIXP 流水。`DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc` 是"A 预取 + B 反量化"的调度策略。
- **`BlockPrologue`**：B 矩阵的反量化 prologue（矢量核 UB 内反量化后写入 L1），由 `ConfigBAntiquantScmc` 配置。
- **`SUB_BLOCK_NUM`**：`__DAV_310R6__` 时为 1，arch35 为 2（双子核）。

> **CMCT 与 MatmulImpl 的关系**：CMCT 是更新的 matmul 计算模板库，提供更细粒度的 `TileShapeL0` 控制。Adaptive Split / N-first 路径在 `weight_quant_batch_matmul_v2.cpp:164-170` 通过 `InvokeKernel` 分派到 CMCT，而 RegBase / VCV 仍使用传统 `MatmulImpl`。

### 8.3 `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 编译开关

`weight_quant_batch_matmul_v2.cpp:30` 与 `73`：

```cpp
#if !defined(__DAV_310R6__) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
// ... RegBase / Adaptive Split / N-first / CMCT 路径
#endif
```

- **`__FIXED_POINT_ONLY_CUBE_TO_L0C__`**：当平台只支持定点（Cube）结果直接到 L0C（不支持浮点 MMAD）时，禁用上述路径。
- 该开关同时出现在 `weight_quant_batch_matmul_v2_arch35_tiling_key.h:169`，控制 tiling key 的模板选择。

---

## 9. L0 相关的同步与流水

### 9.1 L0 涉及的管道与 HardEvent

| 管道 | 全称 | L0 相关操作 | 典型 HardEvent |
|---|---|---|---|
| **MTE1** | Memory Transfer Engine 1 | L1→L0A / L1→L0B | `MTE1_MTE2`（L0A/L0B 读完可覆盖 L1）、`MTE2_MTE1`（L1 写完可读入 L0） |
| **MMAD** | Matrix Multiply-Accumulate | L0A × L0B → L0C | 库内部调度，无显式 HardEvent |
| **FIXP** | FixPipe | L0C → GM / L0C → UB | `PIPE_FIX`（VCV 路径跨核同步） |

### 9.2 RegBase 路径的 L0 同步

`reg_base_common.h:2094-2110`（`IterateMatmulKNotFullloadNoReuse`）在 AIC 上执行，L0 的同步通过 AL1/BL1 的 buffer 轮转隐式完成：

- **AL1 同步**（`GetAL1`，`reg_base_common.h:1840-1869`）：
  - `WaitFlag<MTE1_MTE2>(eventIdsMte1ToMte2[curAL1BufIdx_])`：等待上一轮 MTE1（L1→L0A）读完该 AL1 buffer。
  - `CopyND2NZ` 内部 `SetFlag<MTE2_MTE1>`：通知 MTE1 数据已就绪。
- **BL1 同步**（`GetBL1`，`reg_base_common.h:1879-1900`）：
  - AIV 侧 `CopyUb2L1` 内含 `WaitForCube()` / `NotifyCube()`（跨核同步，`PIPE_MTE3`）。
  - AIC 侧 `WaitForVector(curBL1BufIdx_)`：等待矢量核把 B 写入 BL1。
- **PostProcess**（`reg_base_common.h:2266-2295`）：
  - `NotifyVector(curBL1BufIdx_)`：通知矢量核 BL1 已被 MMAD 消费完，可写入下一轮。
  - `SetFlag<MTE1_MTE2>(eventIdsMte1ToMte2[curAL1BufIdx_])`：标记 AL1 已被 MTE1 消费完。
  - `curAL1BufIdx_ = (curAL1BufIdx_ + 1) % al1pingpong_`：buffer 轮转。

### 9.3 BasicBlock 路径的 L0 同步

`cube_compute.h:162-183`：

```cpp
__aicore__ inline void WaitMTE1ToMTE2(uint64_t cvLoopIdx)
{
    AscendC::TEventID tempEventIdsMte1ToMte2[DOUBLE_BUFFER_NUM] = {...};
    // 单buffer时保证了A一次全载不需要Wait，Double buffer时首次使用不需要Wait
    if (al1DbNum_ > SINGLE_BUFFER_NUM && cvLoopIdx >= DOUBLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}

__aicore__ inline void SetMTE1ToMTE2(uint64_t cvLoopIdx)
{
    AscendC::TEventID tempEventIdsMte1ToMte2[DOUBLE_BUFFER_NUM] = {...};
    if (al1DbNum_ > SINGLE_BUFFER_NUM) {
        SetFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}
```

- **单 buffer 全载**：A 一次全载入 L1，无需 `WaitMTE1ToMTE2`（`al1DbNum_ == 1` 时跳过）。
- **双 buffer**：`cvLoopIdx & 1` 在两个 AL1 buffer 间交替，`cvLoopIdx >= 2` 后才开始 Wait（前两次无需等待）。

### 9.4 VCV 路径的 L0C 跨核同步（双 flag）

`vcv_basic_block.h:54-86` 的双 flag 机制（详见 §5.2）确保 L0C→UB 的生产消费正确同步：

```cpp
template <const pipe_t pipe>
__aicore__ inline void SetAicToAiv(uint64_t syncFlag)
{
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);   // 先发 FLAG_ID_MAX 偏移
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);                 // 再发原 flag
}

template <const pipe_t pipe>
__aicore__ inline void WaitAivToAic(uint64_t syncFlag)
{
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);  // 等两个 flag 都到
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);
}
```

双 flag 确保跨核同步的严格顺序：必须先收到 `syncFlag + FLAG_ID_MAX` 与 `syncFlag` 两个 flag 才继续，避免单 flag 可能被上一轮遗留的信号误触发。

---

## 10. 端到端 L0 数据流

### 10.1 RegBase 路径 L0 数据流

```
GM(A, ND) ──MTE2(ND2NZ)──▶ AL1(NZ, ping/pong 1/2/4)
                                  │
GM(weight, low-bit) ──MTE2──▶ UB ──V(Cast/Mul/Add)──▶ UB(FP16) ──MTE3──▶ BL1(NZ, ping/pong 1/2/4)
                                  │                                                       │
                                  └─────────────────MTE1─────────▶ L0A(NZ)     L0B(NZ) ──MTE1──┘
                                                                     │         │
                                                                     └──MMAD───┘
                                                                          │
                                                                         L0C(FP32)
                                                                          │
GM(bias) ──MTE2──▶ BiasL1 ──MTE1──▶ L0C(累加 bias)                       │
                                                                          FIXP
                                                                            │
                                                                       GM(C, FP16/BF16)
```

### 10.2 BasicBlock（N-first）路径 L0 数据流

```
GM(A, ND) ──MTE2(ND2NZ)──▶ AL1(NZ, ping/pong)
                                  │
GM(weight, low-bit) ──MTE2──▶ UB ──V(反量化)──▶ UB(FP16) ──MTE3──▶ BL1(weightF16L1, ping/pong)
                                  │                                          │
                                  └──────────MTE1──────────▶ L0A(NZ)    L0B(NZ) ──MTE1──┘
                                                               │          │
                                                               └──MMAD────┘
                                                                    │
                                                                   L0C(FP32)
                                                                    │
GM(bias) ──MTE2──▶ BiasL1 ──MTE1──▶ L0C(累加 bias)                 │
                                                                    FIXP
                                                              (int8 路径: SetQuantScalar/Vector)
                                                                      │
                                                                GM(C, FP16/BF16/INT8)
```

### 10.3 VCV 路径 L0 数据流（INT32 L0C→UB）

```
GM(A, INT8) ──MTE2──▶ AL1(NZ, INT8)
                          │
GM(weight, INT8) ──MTE2──▶ UB ──V(反量化 INT8→INT8)──▶ UB(INT8) ──MTE3──▶ BL1(weightS8L1, INT8)
                          │                                                │
                          └──────────MTE1──────────▶ L0A(INT8)   L0B(INT8) ──MTE1──┘
                                                      │            │
                                                      └──MMAD─────┘  (int8 × int8 → int32)
                                                           │
                                                          L0C(INT32)
                                                           │
                                                           FIXP
                                                             │
                                                          UB(INT32) ──跨核同步──▶ AIV
                                                                                     │
GM(scale/bias) ──MTE2──▶ UB ──V(AntiQuantYB32)──▶ UB(FP16) ◀──Cast(INT32→FP32)──Mul×cScale──Mul×kScale──Add bias
                                                          │
                                                          MTE2
                                                            │
                                                       GM(C, FP16)
```

### 10.4 ASW / IterBatch 路径 L0 数据流（FixPipe 硬件反量化）

```
GM(A, ND) ──库内部 MTE2──▶ L1 ──MTE1──▶ L0A
GM(weight, low-bit) ──库内部 MTE2──▶ L1 ──MTE1──▶ L0B(low-bit)
                                                  │     │
                                                  └─MMAD─┘  (含硬件反量化)
                                                       │
                                                      L0C(FP32)
                                                       │
                                                   FIXP(应用 SetQuantScalar/Vector)
                                                       │
                                                  GM(C, FP16/BF16)
```

---

## 11. L0 相关的 Tiling Key 与平台分派

### 11.1 `WQBMMV2_SOC_SUPPORT_L0C_TO_OUT`

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:80`：

```cpp
#define WQBMMV2_SOC_SUPPORT_L0C_TO_OUT 1
```

- 该 tiling key 字段标记平台是否支持 L0C 直接写回 GM（经 FIXP）。
- RegBase 路径在 `GetTilingKey`（`reg_base_tiling.cpp:127`）中设置 `socVersionType = 1UL`（即 `SUPPORT_L0C_TO_OUT`），表明 arch35 支持 L0C→GM 直出。
- Adaptive Split 路径同样使用 `1UL`（`adaptive_split_tiling.cpp:833`）。

### 11.2 `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:82`：

```cpp
#define WQBMMV2_SOC_SUPPORT_MMAD_S8S4 3
```

- IterBatch 路径（`iterbatch_tiling.cpp:217`）使用此值，表明平台支持 INT8 × INT8 MMAD（S8S4 指令）。
- 这是 VCV 路径与 IterBatch 路径的硬件基础：L0A/L0B 存放 INT8，MMAD 输出 INT32 到 L0C。

### 11.3 `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:81`：

```cpp
#define WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16 2
```

- RegBase 路径在非 910_55 平台使用此值（`reg_base_tiling.cpp:131`），标记 L1→L0B 支持 BF16（反量化后 B 可为 BF16）。

### 11.4 路径选择与 L0 的关系

`weight_quant_batch_matmul_v2.cpp:153-170` 根据 `SUB_ALGORITHM` 分派：

| `SUB_ALGORITHM` | 路径 | L0 特征 |
|---|---|---|
| `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC`（5） | RegBase | 自管 L0，FP16 MMAD，L0C→GM |
| `WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT`（2）/ `N_FIRST_BASIC_BLOCK`（3） | CMCT Adaptive Split | 库托管 L0，`TileShapeL0` |
| `WQBMMV2_SUB_ALGO_ASW`（4） | ASW | 库托管 L0，FixPipe 硬件反量化 |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH`（6）/ `ITERATE_BATCH_NO_BATCH_OUT`（8） | IterBatch | 库托管 L0，`IterateBatch`，NBatchOut |
| （VCV） | VCV（int8 cube） | 自管 L0，INT8 MMAD，L0C→UB(INT32) |

---

## 12. 总结

### 12.1 L0 使用的核心要点

1. **L0 不可直接分配**：L0A/L0B/L0C 由 `MatmulImpl` 或 CMCT `BlockMmad` 库托管，开发者通过 `SetTensorA/B`、`Iterate`、`GetTensorC` 等 API 驱动。
2. **L0 容量约束体现于 Tiling**：`baseM × baseK × sizeof(xType) × dbL0A ≤ 64KB`（L0A）、`baseN × baseK × sizeof(xType) × dbL0B ≤ 64KB`（L0B）、`baseM × baseN × sizeof(C dtype) × dbL0C ≤ 256KB`（L0C）。
3. **双缓冲策略**：L0A/L0B 通常恒定双缓冲（`dbL0A = dbL0B = 2`），L0C 根据容量动态决策（`dbL0C ∈ {1, 2}`）。
4. **五条路径的 L0 差异**：
   - RegBase / N-first / VCV：矢量核反量化，B 以 FP16/BF16（或 INT8）进 L0B。
   - ASW / IterBatch：FixPipe 硬件反量化，B 以低比特进 L0B。
   - VCV：L0C 输出 INT32 到 UB，再由矢量核 Y 反量化；其余路径 L0C 直出 GM。
5. **L0C 共享空间**（`shareL0CSize`）：Adaptive Split 路径无条件预留 `baseM × baseN × sizeof(float)`（一个 FP32 tile）给库内部 L0C 区域划分；RegBase 路径置 0。`shareL1Size` 才是 int8 输出路径专用。
6. **NBatchOut 优化**：IterBatch 路径利用 L0C 容量（256KB）容纳多个 batch 的 INT32 结果，减少 FIXP 次数。

### 12.2 L0 与其他层级的协作

| 层级 | 与 L0 的关系 |
|---|---|
| **GM** | L0C 经 FIXP 写回 GM；A/B 从 GM 经 L2/L1 进入 L0 |
| **L2 Cache** | weight 的 L2 缓存（`weightL2Cacheable`）影响 MTE2→L1→L0 的带宽 |
| **L1（TSCM）** | L0 的上级仓库，L1 的 `depthA1/depthB1` 决定 L0 可迭代的 K 深度 |
| **UB** | VCV 路径 L0C→UB(INT32)；反量化后 B 从 UB→L1→L0B |
| **寄存器** | VCV 的 Y 反量化在矢量核寄存器中完成（`AntiQuantYB32`） |

### 12.3 关键文件索引

| 关注点 | 文件:行号 |
|---|---|
| L0 硬件常量 | `reg_base_tiling.cpp:34-35`、`iterbatch_block.h:28` |
| L0 容量元素级上限常量 | `basic_block_table.h:28-33`（`BASE_MN_LIMIT`、`BASE_MK_LIMIT`、`BASE_BLOCK_MAX`、`BLOCK_CUBE`） |
| `TCubeTiling` L0 字段设置 | `reg_base_tiling.cpp:212-244`、`adaptive_split_tiling.cpp:202-246`、`adaptive_sliding_window_tiling.cpp:319-332` |
| L0A/L0B 容量校验 | `basic_block_tiling.cpp:832-842` |
| L0C 容量校验 | `adaptive_split_tiling.cpp:754-757`、`iterbatch_tiling.cpp:88-92`、`adaptive_sliding_window_tiling.cpp:221-223` |
| `baseK` 从 L0 反推 | `basic_block_tiling.cpp:606-646`（含 per-group 分支）、`adaptive_split_tiling.cpp:218、352-375、431-478`、`basic_block_table.h:29` |
| L0 baseK 对齐原则 | `adaptive_sliding_window_tiling.cpp:86-117`、`iterbatch_tiling.cpp:64-82` |
| RegBase L0 驱动 | `reg_base_common.h:2025-2121`（`SetTensorA/B`、`IterateMatmul`、`GetTensorC`） |
| BasicBlock L0 驱动 | `cube_compute.h:109-160`（`LaunchMatmul`）、`cube_compute.h:410-422`（`GetTensorC` 重载） |
| VCV INT32 L0C→UB | `vcv_basic_block.h:89-94、139-186` |
| ASW L0 库托管 | `adaptive_sliding_window.h:207-223` |
| IterBatch L0 与 NBatchOut | `iterbatch.h:134-154`、`iterbatch_block.h:104-106` |
| CMCT `TileShapeL0` | `cmct_convertor.h:139-141、415-424` |
| Y 反量化（L0C INT32→FP16） | `anti_quant_y_vf.h:46-92`、`vec_compute.h:1094-1115` |
| L0C→GM 直出 tiling key | `arch35_tiling_key.h:80`、`reg_base_tiling.cpp:127` |
| INT8 MMAD tiling key | `arch35_tiling_key.h:82`、`iterbatch_tiling.cpp:217` |
| `shareL0CSize` 设置 | `reg_base_tiling.cpp:239`（=0）、`adaptive_split_tiling.cpp:244-245、727-728` |
