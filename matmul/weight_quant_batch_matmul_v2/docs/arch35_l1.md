# arch35 L1（TSCM）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对 **L1 Cache（一级缓存，又称 TSCM，Tile Static Cache Memory）** 的使用方式，包括 L1 硬件参数、四条 Tiling 路径下的 L1 布局、L1 多缓冲（ping-pong）策略、Host 侧 L1 切分求解、A 矩阵预加载、UB→L1 搬运、跨核 L1 同步、bank 冲突规避，以及端到端的 L1 数据流。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`L1_SIZE = 512`（KB）等公共常量
> - `op_kernel/arch35/cmct_convertor.h`：CMCT L1 tile 形状（`TileShapeL1`）、反量化 prologue 策略
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径 L1 buffer 管理（`InitL1Buffer`、`GetAL1`、`GetBL1`、`GetBiasL1`、`CopyUb2L1`、`CopyND2NZ`、`CopyVecOut2L1`、`BL1Process*`、跨核同步函数）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase kernel 主循环 `Process`（含 `GetBiasL1`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：BasicBlock 路径立方体侧 L1 布局（`Init` 的 4 种布局）、`PreloadA`、`CopyAAndBiasGmToL1`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：BasicBlock 路径矢量侧 `WeightHighBitUbToL1`（UB→L1 搬运）、`ComputeWeightHighBitL1Offset`、`C0_SIZE`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIV/AIC 协调层，L1 weight tile 生产者/消费者流水线，双 flag 跨核同步
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：多核驱动，L1 三段 N 切分
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 L1 布局（int8 cube + Y 反量化），模板化双 flag 同步
> - `op_kernel/arch35/n_first/basic_block_config.h`：UB 缓冲配置（`GetBufferConfig`、`GetVfConfig`，影响 L1 搬运粒度）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW kernel（库托管 L1，无自定义 L1 分配）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` / `_iterbatch_block.h`：IterBatch kernel（库托管 L1，多 batch 打包）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：各路径 tiling 数据结构及 L1 字段
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`GetL1LoadSize`、`DoL1Tiling`、`GetL1Param`、`PlatformParam.l1Size`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`A_L1_MAX_SIZE`、`L1_MAX_SIZE`、`SetDefaultMatmulTiling`、`OptimizeMatmulTiling`、`SetPreLoad`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`：ASW 路径 `CalL1Tiling`+`CalL1TilingDepth`+`CalStepKs`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp`：IterBatch 路径 `CalL1Tiling`、`CalcIterBatch`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`PlatformParam` 填充（`l1Size`）、`SetBubTiling`、`SetMatmulTiling`

---

## 1. 概述

### 1.1 L1 在 arch35 内存层级中的位置

arch35（V100）的内存层级如下：

```
GM (HBM) ──MTE2──▶ L2 Cache ──MTE2──▶ L1 (TSCM, 512KB/核) ──MTE1──▶ L0A/L0B ──MMAD──▶ L0C
                      ▲                                                       │
                      │                                                       ▼
                   共享于                                                    FIXP
                   所有核                                                      │
                                                                             GM (C)
```

L1（TSCM，Tile Static Cache Memory）是**核内私有**的一级缓存，每核 512 KB，位于 L2 Cache 与 L0A/L0B 之间。在 `WeightQuantBatchMatmulV2` 这类 VCV（Vector-Cube-Vector）流水线算子中，L1 承担：

- **A 矩阵（x）**：FP16/BF16 的 A 矩阵从 GM 经 MTE2（ND2NZ 转换）进入 L1 的 AL1 区，供立方体核的 MTE1 读取送入 L0A。
- **B 矩阵（weight，反量化后）**：低比特 weight 经矢量核反量化为 FP16/BF16 后，由 MTE3 从 UB 搬入 L1 的 BL1 区，供立方体核的 MTE1 读取送入 L0B。
- **Bias**：FP32/FP16/BF16 的 bias 从 GM 经 MTE2 进入 L1 的 BiasL1 区。
- **quantScale**：仅 `yType == int8` 路径，per-channel quantScale 预留 8 KB L1 空间。

> **关键特征**：与 L2 Cache（所有核共享、硬件自动管理）不同，L1 是**核内私有**且由**软件显式管理**——开发者通过 `LocalTensor<T>(TPosition::TSCM, offset, size)` 在 L1 中分配缓冲，并通过 MTE2/MTE3/MTE1 管道搬运数据。L1 的命中率完全由 Tiling 策略决定，不存在硬件自动替换。
>
> **例外**：ASW 与 IterBatch 路径不自行分配 L1，而是把 L1 管理委托给 `matmul::MatmulImpl` 库（见 §5）。这两条路径的 kernel 无 `LocalTensor<TSCM>` 调用，L1 切分参数通过 `TCubeTiling` 传给库，由库内部完成 GM→L1→L0→MMAD。

### 1.2 L1 与 L0 的分工

| 层级 | 容量 | 存放内容 | 访问管道 | 管理方式 |
|---|---|---|---|---|
| **L1（TSCM）** | 512 KB/核 | A、B（反量化后）、bias、quantScale 的大块缓冲 | MTE2（GM→L1）、MTE3（UB→L1）、MTE1（L1→L0） | 软件 `LocalTensor` 显式分配 |
| **L0A** | 64 KB/核 | A 矩阵的 L0 级 tile（供 MMAD） | MTE1（L1→L0A） | matmul 库 `SetTensorA` |
| **L0B** | 64 KB/核 | B 矩阵的 L0 级 tile（供 MMAD） | MTE1（L1→L0B） | matmul 库 `SetTensorB` |
| **L0C** | 256 KB/核 | MMAD 累加结果（C） | MMAD（L0A×L0B→L0C）、FIXP（L0C→GM/UB） | matmul 库 `Iterate`/`GetTensorC` |

L1 是 L0 的"上级仓库"：L0 只放当前一次 MMAD 所需的 `(baseM, baseK)` / `(baseN, baseK)` 小块，L1 放多个 K 步的 A/B 数据并通过 ping-pong 缓冲向 L0 供给。

### 1.3 L1 在四条 Tiling 路径中的角色

| 路径 | 反量化方式 | L1 主要存放 | L1 管理方式 | L1 布局管理文件 |
|---|---|---|---|---|
| **RegBase**（ANTI_REG_SCSC） | 矢量核 UB 内反量化 → MTE3 → L1 | AL1、BL1、BiasL1（多缓冲 1/2/4） | 软件自管（`LocalTensor<TSCM>`） | `reg_base_common.h::InitL1Buffer` |
| **Adaptive Split / N-first** | 矢量核 UB 内反量化 → MTE3 → L1 | WeightL1、AL1、BiasL1、quantScale（双缓冲） | 软件自管（`LocalTensor<TSCM>`） | `cube_compute.h::Init` |
| **ASW**（FixPipe） | FixPipe 硬件反量化（L0C→GM 阶段） | AL1（A）、BL1（weight 低比特）、bias、scale | **库托管**（`MatmulImpl`，无自定义 L1 分配） | `adaptive_sliding_window_tiling.cpp::CalL1TilingDepth` |
| **IterBatch**（FixPipe） | FixPipe 硬件反量化（L0C→GM 阶段） | 多 batch 的 A/B tile 并排 | **库托管**（`MatmulImpl`，`IterateBatch`） | `iterbatch_tiling.cpp::CalL1Tiling`+`CalcIterBatch` |
| **VCV**（int8 cube + Y 反量化） | 矢量核 UB 内反量化 → MTE3 → L1（INT8） | weightS8L1（INT8）、AL1、UB（INT32 C） | 软件自管（`LocalTensor<TSCM>`） | `vcv_basic_block.h::Init` |

---

## 2. L1 硬件参数

arch35 上与 L1 相关的硬件建模参数：

| 参数 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `L1_SIZE` | 512 | KB | `tool_arch35.h:45` | 每核 L1 总容量 |
| `L1_BUFFER_SIZE` | 512 × 1024 | Byte | `reg_base_common.h:435` | RegBase 路径 L1 总容量（字节） |
| `L1_BUFFER_HALF_SIZE` | 256 × 1024 | Byte | `reg_base_common.h:436` | L1 半区大小（用于 4-buffer 交错布局） |
| `L1_MAX_SIZE` | 512 × 1024 | Byte | `adaptive_split_tiling.cpp:50` | Adaptive Split 路径 L1 上限 |
| `L1_MAX_SIZE_WITH_BIAS_QUANT` | 496 × 1024 | Byte | `adaptive_split_tiling.cpp:51` | 有 bias 或 INT8 输出时 L1 上限（预留 bias/quantScale 空间） |
| `A_L1_MAX_SIZE` | 256 × 1024 | Byte | `adaptive_split_tiling.cpp:48` | A 矩阵在 L1 的最大占用（无 bias） |
| `A_L1_MAX_SIZE_WITH_BIAS_QUANT` | 240 × 1024 | Byte | `adaptive_split_tiling.cpp:49` | A 矩阵在 L1 的最大占用（有 bias/INT8 输出） |
| `L0A_SIZE_V100` | 64 | KB | `reg_base_tiling.cpp:34` | L0A 容量（L0B 复用同一常量，无独立 `L0B_SIZE_V100`） |
| `L0C_SIZE_V100` | 256 | KB | `reg_base_tiling.cpp:35` | L0C 容量（累加器） |
| `L0C_SIZE_256K` | 256 | KB | `iterbatch_block.h:28` | IterBatch 路径 L0C 容量（同 256KB，独立常量） |
| `BLOCK_CUBE` | 16 | 元素 | 公共头 | NZ 格式 C0（FP16/BF16/INT8） |
| `BLOCK_CUBE_INT4` | 8 | 元素 | `reg_base_common.h:442` | 4-bit 类型的 C0（`BLOCK_CUBE >> 1`） |
| `C0_SIZE_B8` | 32 | 元素 | `tool_arch35.h:51` | int8 立方体路径（S8S4/KCG）的 C0 |
| `C0_SIZE` | 16 或 32 | 元素 | `vec_compute.h:154` | 立方体 C0 维度，`IsSameType<xType,int8_t> ? C0_SIZE_B8 : BLOCK_CUBE`，用于 `ComputeWeightHighBitL1Offset` 的 NZ 偏移计算 |
| `UB_SIZE_V100` | 248 × 1024 | Byte | `reg_base_tiling.cpp:36`、`adaptive_split_tiling.cpp:47` | UB 总容量（注释：当前框架实际可用 240KB） |
| `K_L1_SIZE` | 256 | 元素 | `adaptive_split_tiling.cpp:43` | N-first 路径 K 方向 L1 默认深度（`stepKa = CeilDiv(256, baseK)`） |
| `A16W4_MAX_BL1_SIZE_NZ` | 96 × 1024 | Byte | `basic_block_tiling.h:32` | A16W4 NZ 路径 BL1 单缓冲上限 |
| `A16W4_MAX_BUB_ELEM_SIZE_NZ` | 24 × 1024 | 元素 | `basic_block_tiling.h:33` | A16W4 NZ 路径 BUB 元素上限 |
| `A16W4_MAX_BUB_ELEM_SIZE_ND` | 32 × 1024 | 元素 | `basic_block_tiling.h:34` | A16W4 ND 路径 BUB 元素上限 |
| `MIN_A1_MTE2_LOAD_SIZE` | 32 × 1024 | Byte | `basic_block_tiling.h:37` | A 矩阵 MTE2 最小载入量 |
| `MTE2_MIN_LOAD_SIZE_V100` | 32 × 1024 | Byte | `reg_base_tiling.cpp:37` | RegBase 路径 MTE2 最小载入量 |
| `BUFF_NUM_2` / `BUFF_NUM_3` / `BUFF_NUM_4` | 2 / 3 / 4 | 个 | `basic_block_tiling.h:28-30` | 缓冲数枚举（3 缓冲被禁用，遇 3 降级为 2） |
| `UB_ALIGN_SIZE` | 32 | Byte | `basic_block_tiling.h:31` | UB 搬运最小对齐粒度（L1 步长对齐的基准） |
| `DB_SIZE` | 2 | 个 | `iterbatch_tiling.cpp:29` | 双缓冲常量（ASW/IterBatch 路径用） |

> **关于 `L1_MAX_SIZE` 与 `L1_SIZE` 的关系**：`L1_SIZE = 512KB` 是硬件物理容量。当存在 bias 或 INT8 输出时，L1 需预留 bias（`baseN × biasDtypeSize`）与 quantScale（8KB）空间，故可用上限降为 `L1_MAX_SIZE_WITH_BIAS_QUANT = 496KB`。类似地，A 矩阵的 L1 上限在有 bias 时从 256KB 降至 240KB（预留 16KB 给 bias ping-pong）。

### 2.1 平台参数结构（`PlatformParam`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:42-56` 定义了基本块求解器的平台参数：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;
    int64_t ubSize;
    int64_t l1Size;       // L1 总容量（512KB，来自 compileInfo）
    int64_t l0aSize;      // 64KB
    int64_t l0bSize;      // 64KB（实际复用 l0aSize）
    int64_t l0cSize;      // 256KB
    int64_t cacheLine;    // L2 cache line（256B，影响 L1 步长对齐）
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
    static_cast<int64_t>(compileInfoPtr_->l1Size),   // ← L1 容量来自 compileInfo
    L0A_SIZE_V100, L0A_SIZE_V100, L0C_SIZE_V100, CACHE_LINE_V100,
    MIN_CACHE_LINE_V100, FREQUENCY_v100, HBM_BW_V100, L2_BW_V100};
tilingSolver_.SetPlatformParam(platformParam);
```

`platformParam_.l1Size` 随后驱动 `GetL1LoadSize` 容量校验与 `DoL1Tiling` 步长枚举（见 §6）。

---

## 3. RegBase 路径的 L1 布局

`weight_quant_batch_matmul_v2_reg_base_common.h` 实现了 RegBase（ANTI_REG_SCSC）路径的 L1 管理。这是 arch35 上最复杂的 L1 布局，支持 1/2/4 缓冲。

### 3.1 L1 缓冲类型

RegBase 路径在 L1 中分配以下 `LocalTensor`（`reg_base_common.h:415-425`）：

```cpp
LocalTensor<xType> aL1LocalBuf0_, aL1LocalBuf1_, aL1LocalBuf2_, aL1LocalBuf3_;  // AL1 多缓冲（最多 4）
LocalTensor<xType> bL1LocalBuf0_, bL1LocalBuf1_, bL1LocalBuf2_, bL1LocalBuf3_;  // BL1 多缓冲（最多 4）
LocalTensor<biasType> biasL1LocalBuf0_, biasL1LocalBuf1_;                        // BiasL1 双缓冲
LocalTensor<xType> l1Local_;  // B 矩阵 UB→L1 的目标地址（vsstb 指令用）
```

**缓冲数量常量**（`reg_base_common.h:72-105`）：

```cpp
// AL1 最大缓冲数
template <typename DtypeWeight>
constexpr int32_t GetMaxAL1BufNum() {
    if (Is4BitWeight<DtypeWeight>() && weightNz) {
        return 4;   // w4 weightNz 场景 AL1 最多 4 buffer
    }
    return 2;       // w8/w4 weightNd 场景 AL1 最多 2 buffer
}

// BL1/BUB 最大缓冲数
template <typename DtypeWeight, bool transposeWeight, bool weightNz, QuantType antiQuantType>
constexpr int32_t GetMaxBubOutBufNum() {
    if (Is4BitWeight<DtypeWeight>()) {
        if (weightNz) return 4;   // w4 NZ 最多 4 buffer
        return 2;                 // w4 ND 最多 2 buffer
    }
    if (IsSameType<DtypeWeight, int8_t>::value && antiQuantType == QuantType::PER_GROUP) {
        return 2;                 // A16W8 ND per-Group 最多 2 buffer
    }
    if (transposeWeight) return 2;  // w8 转置最多 2 buffer
    return 4;                       // w8 非转置最多 4 buffer
}
```

> **RegBase 主循环与 L1 加载函数的对应关系**（`reg_base.h:39-60`）：`Process()` 内层 K 循环依次调用 `GetAL1 → GetBL1 → GetBiasL1 → IterateMatmul → PostProcess`。其中 `GetAL1`/`GetBL1`/`GetBiasL1` 负责把 A、weight、bias 从 GM/UB 搬入 L1，`IterateMatmul` 触发 L1→L0→MMAD，`PostProcess` 回收 L1 buffer。注意 `GetBiasL1` 仅在 `isBias && kFactorIdx == 0` 时执行（每个 N 块首轮 K 迭代加载一次 bias）。

### 3.2 A16W4 NZ 4-buffer 布局（`L1_4BUFFER`）

当 `Is4BitWeight<wType>() && weightNz` 时（即 A16W4 NZ 或 A16MxFp4 NZ），`L1_4BUFFER = true`，BL1 可使用 4 缓冲。此时 L1 的 512KB 被分为两个 256KB 半区，BL1 与 AL1 的 ping/pong 交错放置（`reg_base_common.h:606-687`）：

**情况 1：AL1 使能 4 buffer（`al1pingpong_ == 4`）**

```
L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | AL1_P3 | BIAS_P1
L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | AL1_P2 | BIAS_P0
```

**情况 2：AL1 使能 2 buffer（`al1pingpong_ == 2`）**

```
L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | BIAS_P1
L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | BIAS_P0
```

**情况 3：AL1 使能 1 buffer（`al1pingpong_ == 1`）**

```
L1 (0~512KB):   BL1_P0 | BL1_P2 | AL1_P0 | BL1_P1 | BL1_P3 | BIAS_P0 | BIAS_P1
```

**设计意图**：BL1 的 P0/P2 与 P1/P3 分居两个半区，AL1 的 P0/P2 与 P1/P3 也分居两个半区。这样立方体核从 AL1_P0 读取 A 时，矢量核可同时向 BL1_P1 写入反量化后的 B，两者位于不同半区，避免 bank 冲突。BIAS 紧跟 AL1 放置，因为 bias 仅在 K 循环首次迭代时读取，与 A 的访问时序重叠。

### 3.3 A16W8 / A16W4 ND 布局（非 `L1_4BUFFER`）

当 `L1_4BUFFER = false`（A16W8 或 A16W4 ND）时，BL1 最多 2 缓冲，L1 布局简化为线性排列（`reg_base_common.h:688-706`）：

```
L1 (0~512KB):   BL1_P0 | [BL1_P1] | AL1_P0 | [AL1_P1] | BIAS_P0 | [BIAS_P1]
```

- BL1_P0 从 L1 起始（offset 0）放置。
- 若 `bl1pingpong_ == 2`，BL1_P1 紧跟 BL1_P0。
- AL1_P0 从 `bl1pingpong_ * bL1DataSize_` 处开始。
- 若 `al1pingpong_ == 2`，AL1_P1 紧跟 AL1_P0。
- BiasL1 双缓冲放在 AL1 之后。

### 3.4 L1 缓冲尺寸计算

`InitL1Params`（`reg_base_common.h:476-512`）计算各缓冲的元素数：

```cpp
kAL1Size_ = tiling_->matmulTiling.stepKa * tiling_->matmulTiling.baseK;  // AL1 单缓冲 K 方向大小
kBL1Size_ = tiling_->matmulTiling.stepKb * tiling_->matmulTiling.baseK;  // BL1 单缓冲 K 方向大小

aL1DataSize_ = tiling_->matmulTiling.baseM * kAL1Size_;   // AL1 单缓冲元素数 = baseM × kAL1
bL1DataSize_ = tiling_->matmulTiling.baseN * kBL1Size_;   // BL1 单缓冲元素数 = baseN × kBL1
biasL1DataSize_ = tiling_->matmulTiling.baseN;            // BiasL1 单缓冲元素数 = baseN
```

**L1 总占用**（`GetL1LoadSize`，`basic_block_tiling.cpp:774-799`）：

```cpp
// 常规场景（非 W4 NZ 4-buffer）
int64_t l1LoadSize =
    baseM * stepM * baseK * stepKa * A1BufferNum * aByteSize_ +   // AL1 总占用
    baseN * stepN * baseK * stepKb * b1BufferNum * aByteSize_ +   // BL1 总占用（反量化后按 xType 算）
    baseN * biasBufferNum * biasByteSize_;                        // BiasL1 总占用

// A16W4 NZ 4-buffer 特殊场景
// AL1=1, BL1=4 时，取 max(l1Size/2, 2×BL1 + AL1) 作为前半区，再加 2×BL1 + bias
int64_t l1LoadSize = std::max(l1Size / 2, 2 * bL1 + aL1) + 2 * bL1 + bias;
```

该值在 `GetInvalidFlag` 中与 `platformParam_.l1Size` 比较，超限则剪枝该候选。

### 3.5 A 矩阵的 ND2NZ 转换（`CopyND2NZ`）

A 矩阵在 GM 中是 ND 格式（行主序），进入 L1 前需转为 NZ 格式（`[CeilDiv(M,16), CeilDiv(K,16), 16, 16]`）。`CopyND2NZ`（`reg_base_common.h:803-844`）封装了这一转换：

```cpp
AscendC::Nd2NzParams nd2nzParams;
nd2nzParams.ndNum = 1;
if constexpr (aTrans) {
    nd2nzParams.nValue = kAL1Len_;      // 转置时 n 轴是 K
    nd2nzParams.dValue = mAL1Len_;      // d 轴是 M
    nd2nzParams.srcDValue = tiling_->matmulTiling.M;
} else {
    nd2nzParams.nValue = mAL1Len_;      // 非转置时 n 轴是 M
    nd2nzParams.dValue = kAL1Len_;      // d 轴是 K
    nd2nzParams.srcDValue = tiling_->matmulTiling.Ka;
}
nd2nzParams.dstNzC0Stride = CeilAlign(nd2nzParams.nValue, BLOCK_CUBE);
nd2nzParams.dstNzNStride = 1;
nd2nzParams.dstNzMatrixStride = 0;

// 写入对应的 AL1 ping/pong 缓冲
if (al1PongFlag == 0) {
    DataCopy(aL1LocalBuf0_, xGlobal_[aGmOffset_], nd2nzParams);
} else if (al1PongFlag == 1) {
    DataCopy(aL1LocalBuf1_, xGlobal_[aGmOffset_], nd2nzParams);
} // ... 4 buffer 时还有 buf2, buf3

SetFlag<HardEvent::MTE2_MTE1>(al1PongFlag);   // 通知 MTE1 数据就绪
WaitFlag<HardEvent::MTE2_MTE1>(al1PongFlag);  // 等待 MTE1 消费完（下一轮）
```

**关键点**：ND2NZ 是硬件指令，在 MTE2 管道完成 GM→L1 的格式转换。`dstNzC0Stride = CeilAlign(nValue, 16)` 保证 NZ 格式的 C0 维度对齐。

### 3.6 B 矩阵的 UB→L1 搬运（`CopyVecOut2L1`）

反量化后的 weight 从 UB 搬到 L1 的 BL1 区，由 `CopyVecOut2L1`（`reg_base_common.h:1511-1578`）完成。该函数按 `bTrans` 与 `weightNz` 分派不同的搬运模式：

**ND 转置路径（`bTrans=true, USE_VSSTB=true`）**：使用 `DataCopyParams`（vsstb 指令），`srcStride` 加 1 解决 bank 冲突：

```cpp
params.blockLen = bubNLen;
params.blockCount = CeilDiv(bubKLen, BLOCK_CUBE);
params.srcStride = 1 + CeilAlign(bubNLen, BLOCK_CUBE) - bubNLen;   // +1 规避 bank 冲突
params.dstStride = CeilAlign(nBL1Len_, BLOCK_CUBE) - bubNLen;
DataCopy(l1Local_[l1Offset], ubLocal, params);
```

**NZ 路径（`weightNz=true, USE_VSSTB=false`）**：按 256B 块搬运，`srcStride` 按 buffer 数跳写：

```cpp
params.blockLen = BLOCK_NUM_REG;   // 256B = 8 个 32B block
params.blockCount = CeilAlign(bubNLen, BLOCK_CUBE) * CeilAlign(bubKLen, BLOCK_CUBE) * sizeof(xType) / VECTOR_REG_WIDTH;
params.srcStride = (bubpingpong_ - 1) * BLOCK_NUM_REG;  // 4 buffer 时跳 1024B
params.dstStride = 0;                                     // L1 目标连续
DataCopy(l1Local_[l1Offset], ubLocal, params);
```

**bank 冲突规避原理**：UB 的 bank 宽度为 32B，共 32 个 bank。若连续两个 256B 写入的起始地址相差 256B 的整数倍，则会命中同一组 bank 导致冲突。`srcStride` 加 1（即 32B）使相邻写入错开一个 bank，消除冲突。

### 3.7 Bias 的 GM→L1 搬运（`GetBiasL1`）

`GetBiasL1`（`reg_base_common.h:1910-1936`）仅在立方体核上执行，且仅在每个 N 块的首轮 K 迭代（`kFactorIdx == 0`）加载 bias 一次，后续 K 步复用同一份 biasL1：

```cpp
__aicore__ inline void GetBiasL1(int64_t kFactorIdx, AscendC::TEventID biasEventIdsMte1ToMte2[DOUBLE_BUFFER])
{
    if ASCEND_IS_AIC {
        if (!tiling_->matmulTiling.isBias || kFactorIdx != 0) {
            return;   // 仅首轮 K 迭代加载
        }
        WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[biasIdx_]);

        int64_t biasOffset = nBlockOffset_ + curNL0Idx_ * biasL1DataSize_;
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = baseUseN_ * sizeof(biasType);
        intriParams.srcStride = 0;
        if (biasIdx_ == 0) {
            DataCopyPad(biasL1LocalBuf0_, biasGlobal_[biasOffset], intriParams, padParams);
        } else {
            DataCopyPad(biasL1LocalBuf1_, biasGlobal_[biasOffset], intriParams, padParams);
        }

        // bias 的 HardEvent flag 偏移 al1pingpong_，避免与 AL1 的 flag 冲突
        SetFlag<HardEvent::MTE2_MTE1>(biasIdx_ + al1pingpong_);
        WaitFlag<HardEvent::MTE2_MTE1>(biasIdx_ + al1pingpong_);
    }
}
```

**关键设计**：
1. **bias 双缓冲**：`biasIdx_` 在 0/1 间切换（ping/pong），与 AL1 的 ping/pong 解耦。
2. **flag 偏移 `al1pingpong_`**：bias 的 `HardEvent` 标志 ID 为 `biasIdx_ + al1pingpong_`，使 bias 的同步事件与 AL1 的（ID 为 `0..al1pingpong_-1`）不冲突，复用同一套 `eventIdsMte1ToMte2` 数组空间。
3. **`baseUseN_`**：bias 实际搬运元素数，处理 N 方向尾块（小于 `baseN`）。

### 3.8 A 矩阵 L1 加载驱动（`GetAL1`）

`GetAL1`（`reg_base_common.h:1871-1877`）是 `GetAL1KNotFullloadNoReuse`（`reg_base_common.h:1840-1869`）的薄包装：

```cpp
__aicore__ inline void GetAL1(int64_t kFactorIdx, AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM])
{
    GetAL1KNotFullloadNoReuse(kFactorIdx, eventIdsMte1ToMte2);
}
```

`GetAL1KNotFullloadNoReuse` 的核心逻辑：
- **全载跳过**：若 `fullloadKaIn1Buf_` 为真且非首轮（`kFactorIdx != 0 || curNL0Idx_ != 0`），直接返回——A 已全载入单缓冲，无需重复搬运。
- **步进跳过**：若 `kFactorIdx % kAl1Factor_ != 0`，返回——`kAl1Factor_` 是 AL1 一次载入覆盖的 K 步数，未到载入点则跳过。
- **缓冲轮转**：通过 `curAL1BufIdx_` 在 `0..al1pingpong_-1` 间轮转，决定写入哪个 AL1 buffer。
- **同步**：`WaitFlag<MTE1_MTE2>` 等待上一轮 MTE1 读完该 buffer；`CopyND2NZ` 内部 `SetFlag<MTE2_MTE1>` 通知 MTE1 数据就绪。

### 3.9 B 矩阵 L1 加载驱动（`GetBL1` / `CopyUb2L1` / `BL1Process*`）

`GetBL1`（`reg_base_common.h:1902-1908`）包装 `GetBL1KNotFullloadNoReuse`（`reg_base_common.h:1879-1900`）。其在 AIV 与 AIC 上行为不同：

```cpp
__aicore__ inline void GetBL1KNotFullloadNoReuse(int64_t kFactorIdx)
{
    if (kFactorIdx % kBl1Factor_ != 0) { return; }
    // 计算 kBL1Offset_ / kBL1Len_ / nBL1Offset_
    if ASCEND_IS_AIV {
        // WaitForCube 在 CopyUb2L1 内
        CopyUb2L1();
        // NotifyCube 在 CopyUb2L1 内
    } else {
        WaitForVector(curBL1BufIdx_);   // AIC 等待 AIV 把 weight 写入 BL1
    }
}
```

**`CopyUb2L1`（`reg_base_common.h:1941-2000`）——AIV 侧 BL1 驱动**：该函数是 AIV 侧 UB→L1 weight 搬运的入口，负责将 BL1 tile 在两个 AIV 子核（AIV-0/AIV-1）间切分，然后调用 `VectorProcess()`（内含 `CopyVecOut2L1`）。切分策略按反量化类型与 weight 格式分派：

| 场景 | 切分方式 | 说明 |
|---|---|---|
| per-Group ND 转置（`bTrans`） | N 方向切分 | AIV-1 处理 `nBL1Offset_ + nBubSize` 起的段 |
| per-Group ND 非转置 | K 方向切分 | `twoVectorCoreSplitK_` 标志，AIV-1 处理 `kBL1Offset_ + kBubSize` 起的段 |
| 4-bit NZ | 优先 N 方向，其次 K 方向 | `nBubFactor > 1` → N 切；`kBubFactor > 1` → K 切；仅 1 块时只用 AIV-0 |

`CopyUb2L1` 内部包含 `WaitForCube()`（等待立方体消费完上一轮 BL1）与 `NotifyCube()`（通知立方体 weight 已就绪）的跨核同步调用。

**`BL1Process*`（`reg_base_common.h:1596-1760`）——BL1 加载内循环**：`VectorProcess` 调用这些函数执行 UB 内的反量化与 MTE3 搬运。按 N/K 遍历顺序与切分方式分派：

| 函数 | 行号 | 适用场景 | L1 偏移计算 |
|---|---|---|---|
| `BL1ProcessNK1Vs1` | 1596-1633 | per-Group ND，N 方向 1 任务 vs 1 | `curBL1BufIdx * bL1DataSize_`（简单线性） |
| `BL1ProcessNK1VsN` | 1635-1690 | per-Group ND，N 方向多 UB 块 | `nBL1Len_ * kl1Offset + vecNBL1Offset * BLOCK_CUBE + curBL1BufIdx * bL1DataSize_` |
| `BL1ProcessNK` | 1692-1704 | per-Group ND 入口，分派到 `NK1Vs1` | — |
| `BL1ProcessKN1Vs1` | 1706-1760 | 4-bit NZ per-Group，KN 顺序 | 见下方 4-buffer 运行时偏移 |

**4-buffer 运行时 L1 偏移**（`BL1ProcessKN1Vs1`，`reg_base_common.h:1714-1720`）：这是 §3.2 中 4-buffer 交错布局的运行时对应。当 `bl1pingpong_ == QUADRUPLE_BUFFER` 时，BL1 buffer 的 L1 偏移按半区交错计算：

```cpp
// l1 space: bp0 bp1
int64_t l1Offset = curBL1BufIdx * bL1DataSize_;
if constexpr (IS_4BIT_WEIGHT && weightNz) {
    if constexpr (antiQuantType == QuantType::PER_GROUP && !bTrans) {
        if (bl1pingpong_ == QUADRUPLE_BUFFER) {
            l1Offset = (curBL1BufIdx & 0x1) *                       // 低 bit 选半区
                           Max(L1_BUFFER_HALF_SIZE / sizeof(xType),
                               DOUBLE_BUFFER * bL1DataSize_ + aL1DataSize_) +
                       ((curBL1BufIdx & 0x2) > 1) * bL1DataSize_;   // 高 bit 选半区内 P0/P2
        }
    }
}
```

- `curBL1BufIdx & 0x1`（bit0）决定写入第 0 还是第 1 半区（偏移 `L1_BUFFER_HALF_SIZE` 或 `2*bL1+aL1`）。
- `curBL1BufIdx & 0x2`（bit1）决定半区内是 P0 还是 P2（偏移 `bL1DataSize_`）。

这与 §3.2 的 `InitL1Buffer` 静态分配一一对应：P0/P2 在前半区，P1/P3 在后半区。

---

## 4. BasicBlock（N-first）路径的 L1 布局

`n_first/weight_quant_batch_matmul_v2_cube_compute.h` 实现了 Adaptive Split / N-first 路径的立方体侧 L1 管理。该路径由 CMCT（CANN Matmul Compute Template）库驱动，L1 布局相对固定。

### 4.1 四种 L1 布局

`CubeCompute::Init`（`cube_compute.h:347-407`）按 `(yType, hasBias)` 分派四种 L1 布局。L1 总容量 512KB，其中 WeightL1 单缓冲固定占 `baseN × stepKb × baseK` 元素（即 `weightL1Space`），双缓冲时占两份。

**布局 1：`yType == int8_t` 且有 bias**

```
L1 (0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(120KB) | AL1_P1(120KB) | Bias_P1(4KB) | WeightL1_P1(128KB) | quantScale(8KB)
```

**布局 2：`yType == int8_t` 且无 bias**

```
L1 (0~512KB): WeightL1_P0(128KB) | AL1_P0(124KB) | AL1_P1(124KB) | WeightL1_P1(128KB) | quantScale(8KB)
```

**布局 3：有 bias 且 `yType != int8_t`**

```
L1 (0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(124KB) | AL1_P1(124KB) | Bias_P1(4KB) | WeightL1_P1(128KB)
```

**布局 4：其他（无 bias 且 `yType != int8_t`）**

```
L1 (0~512KB): WeightL1_P0(128KB) | AL1_P0(128KB) | AL1_P1(128KB) | WeightL1_P1(128KB)
```

**关键设计**：
1. **WeightL1 放在 L1 两端**：P0 在起始，P1 在末尾。这样 AL1 的双缓冲（P0、P1）位于 L1 中部，与 WeightL1 物理隔离，减少 bank 争用。
2. **AL1 双缓冲大小动态**：`aF16L1DbOffset_ = (L1总容量 - 2 × weightL1Space - biasSpace) / 2`，即 A 可用空间均分给 ping/pong。
3. **quantScale 仅 INT8 输出路径**：`yType == int8_t` 时需预留 8KB 给 per-channel quantScale（`mmObj_.SetQuantVector`）。
4. **bias 4KB 固定**：`biasL1Space = 4 * KB_UNIT`（KB_UNIT 因 dtype 而异），bias 双缓冲各占 4KB。

### 4.2 L1 地址分配代码

```cpp
uint64_t biasL1Space = matmulTiling->isBias ? 4 * KB_UNIT : 0;   // bias 单块 4KB
uint64_t aF16L1Offset = weightL1Space + biasL1Space;              // A 跳过 WeightL1_P0 + Bias_P0

if constexpr (IsSameType<yType, int8_t>::value) {
    // INT8 输出：L1 总可用 504KB（预留 8KB quantScale）
    uint64_t aF16L1Space = 504 * KB_UNIT - DOUBLE_BUFFER_NUM * aF16L1Offset;
    aF16L1DbOffset_ = aF16L1Space >> 1;   // A 双缓冲偏移
} else if (matmulTiling->isBias) {
    // 有 bias：L1 总可用 512KB
    uint64_t aF16L1Space = L1_SIZE * KB_UNIT - DOUBLE_BUFFER_NUM * aF16L1Offset;
    aF16L1DbOffset_ = aF16L1Space >> 1;
    // bias 地址：FP32 bias 放在 WeightL1 半区之后，非 FP32 bias 放在 AL1 之后
    if constexpr (IsSameType<biasType, float>::value) {
        biasL1_ = LocalTensor<biasType>(TPosition::TSCM, (weightL1Space >> 1) * sizeof(biasType), ...);
        biasL1DbOffset_ = (aF16L1Space + biasL1Space) >> 1;
    } else {
        biasL1_ = LocalTensor<biasType>(TPosition::TSCM, weightL1Space * sizeof(biasType), ...);
        biasL1DbOffset_ = aF16L1Space + biasL1Space;
    }
} else {
    // 无 bias：A 双缓冲偏移 = 256KB - weightL1Space
    aF16L1DbOffset_ = 256 * KB_UNIT - weightL1Space;
}

aF16L1_ = LocalTensor<xType>(TPosition::TSCM, aF16L1Offset * sizeof(xType), ...);
```

### 4.3 A 矩阵搬运（`CopyAAndBiasGmToL1`）

BasicBlock 路径的 A 矩阵搬运有两种模式（`cube_compute.h:228-270`，单缓冲全载辅助函数 `CopyAGmToL1SingleBuffer` 在 `cube_compute.h:186-226`）：

**双缓冲模式（`al1DbNum_ == DOUBLE_BUFFER_NUM`）**：

```cpp
// 每次搬运一个 (mL1Size, kbL1RealSize) 块到 AL1 的 ping 或 pong
DataCopy(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_], xGlobal_[aGmOffset], nd2nzParams);
```

`cvLoopIdx & 1` 在 ping（offset 0）与 pong（offset `aF16L1DbOffset_`）之间切换。

**单缓冲全载模式（`al1DbNum_ == SINGLE_BUFFER_NUM`）**：

当 `stepKa > stepKb`（M 小 K 大场景）时，A 矩阵一次性全载到 L1，后续所有 K 步复用。`CheckMaxSpace` 判断是否可将 A 的多个 K 块放入单个 AL1 缓冲：

```cpp
uint64_t maxSpace = aL1MaxHalfCount_ * param.kbL1Size * CeilAlign(param.mL1Size, BLOCK_CUBE);
if (param.kbL1Size > 0 && param.kSize % param.kbL1Size == 0 && !wqmmConfig.aTrans && maxSpace <= aF16L1DbOffset_) {
    return maxSpace;   // 可全载，返回所需空间
}
return 0;   // 不可全载
```

全载时通过两次 `DataCopy` 把 A 的前半与后半分别写入 AL1 的两个区域（`cube_compute.h:191-207`），后续 `SetTensorA` 按块内偏移读取。

### 4.4 A 矩阵预加载（`PreloadA`）

`PreloadA`（`cube_compute.h:326-343`）在 `Init` 阶段预先把 A 的一部分加载到 L1：

```cpp
__aicore__ inline void PreloadA(uint64_t aPreloadSize, const LocalTensor<xType>& perloadBuffer,
                                const TCubeTiling* __restrict matmulTiling)
{
    uint64_t xOffset = GetBlockIdx() * aPreloadSize;
    uint64_t xSizeLimit = matmulTiling->M * matmulTiling->Ka;
    if (aPreloadSize == 0 || xOffset >= xSizeLimit) {
        return;
    }
    DataCopyPadExtParams<xType> extParams;
    DataCopyExtParams param;
    param.blockCount = 1;
    param.blockLen = (xOffset + aPreloadSize > xSizeLimit ? xSizeLimit - xOffset : aPreloadSize) * sizeof(xType);
    param.srcStride = 0;
    param.dstStride = 0;
    DataCopyPad(perloadBuffer, xGlobal_[xOffset], param, extParams);
    PipeBarrier<PIPE_MTE2>();
}
```

**机制**：`aPreloadSize` 由 Host 侧 `SetPreLoad` 计算（见 §7）。当 `mSize < 512` 且 A 总大小可放入所有核的 L1 时，每个核预加载自己负责的 A 段，之后所有 K 步与 N 步复用 L1 中的 A，无需重复 MTE2。

**与 L2 的协作**：预加载后 A 常驻 L1，L2 不再参与 A 的缓存，可腾出 L2 空间给 weight（详见 `arch35_l2_cache.md` §8）。

### 4.5 WeightL1 的 UB→L1 搬运（`WeightHighBitUbToL1`）

BasicBlock 路径的矢量核在 UB 中完成反量化后，通过 `WeightHighBitUbToL1`（`vec_compute.h:97-99` 调用处，实现在同文件）把 FP16/BF16 weight 从 UB 搬到 L1 的 WeightL1 区：

```cpp
// vec_compute.h:639
WeightHighBitUbToL1(weightHighBitL1Offset, nRealLen, kRealLen, weightHighBitL1,
                    l1ConsumeConfig.l1RealExternalLen);
```

搬运目标地址 `weightHighBitL1Offset` 由 `ComputeWeightHighBitL1Offset`（`vec_compute.h:648-672`）计算：

```cpp
// ND 非转置：(n1, k1, k0, n0) → L1 offset = nAlign × antiQuantNOffset + (kOffset + splitOffset) × 16
// ND 转置：(k1, n1, n0, k0) → L1 offset = nAlign × antiQuantKOffset + (nOffset + splitOffset) × 16
// NZ：(n1, k1, k0, n0) → L1 offset = kRealAlign × (nOffset + splitOffset) + kOffset × C0_SIZE
```

**双矢量核切分**：当 `nL1Size > nBubSize` 或 `kL1Size > kBubSize` 时，两个 AIV 子核分别搬运 L1 weight 的不同段（N 方向或 K 方向切分），`l1SplitTwoVecExternalOffset` 控制各核在 L1 中的写入偏移。

### 4.6 `cvLoopIdx` 与 WeightL1 ping-pong

`cvLoopIdx_`（`basic_block.h:66`）是 BasicBlock 路径的核心循环计数器，控制 WeightL1 与 AL1 的 ping/pong 切换：

```cpp
// basic_block.h:164, 239
vectorCompute_.WeightAntiQuantCompute(..., weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);
cubeCompute_.LaunchMatmul(weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_], ...);
```

- `cvLoopIdx_ & 1 == 0`：使用 WeightL1 的 ping 区（offset 0）。
- `cvLoopIdx_ & 1 == 1`：使用 WeightL1 的 pong 区（offset `weightF16L1DbOffset_`）。

矢量核向 ping 区写入反量化结果的同时，立方体核从 pong 区读取上一轮的 weight 做 MMAD，反之亦然。这种 ping-pong 重叠是 VCV 流水线的核心。

### 4.7 UB 缓冲配置与 L1 搬运粒度（`basic_block_config.h`）

BasicBlock 路径的 UB→L1 搬运粒度由 `basic_block_config.h` 中的 `GetBufferConfig`（`basic_block_config.h:176-196`）决定。该函数按 `(weightFormat, antiQuantType, xType)` 分派不同的 UB 缓冲配置，直接影响 MTE3 的 ping-pong 深度与单次搬运 tile 大小：

| 分派函数 | 适用场景 | `ubWeightOutputHighBitBufferNum` | `highBitDataUbTotalSize` | `weightInputLowbitUbTotalSize` |
|---|---|---|---|---|
| `GetNzBufferInfo` | NZ（FP16/BF16） | 4 | 128 KB | 112 KB |
| `GetS8S4NzBufferInfo` | NZ int8（S8S4/KCG） | 4 | 128 KB | 96 KB |
| `GetNdBufferInfo` | ND（FP16/BF16） | 2 | 66 KB | 174 KB |
| `GetMxFp4NdBufferInfo` | ND MxFp4 | 2 | 66 KB | 128 KB |
| `GetMxFp4NzBufferInfo` | NZ MxFp4 | 4 | 128 KB | 64 KB |

**与 L1 的关系**：
1. `ubWeightOutputHighBitBufferNum` 决定 UB 中反量化后 weight 的 ping-pong 深度（NZ 用 4 缓冲，ND 用 2 缓冲）。缓冲数越多，MTE3 向 L1 搬运的流水线并行度越高。
2. `highBitDataUbTotalSize` 约束单次 MTE3 搬运的 tile 大小——单缓冲大小 = `highBitDataUbTotalSize / ubWeightOutputHighBitBufferNum`（如 NZ FP16：128KB/4 = 32KB/块）。
3. `ubMte2InnerSize`（`VecAntiQuantConfig`，默认 512）决定 GM→UB 的 K 方向分块粒度，间接决定 L1 的 K 步长。

**VF 标准处理长度**（`GetVfConfig`，`basic_block_config.h:203-221`）决定矢量核反量化的标准分块，进一步影响 UB→L1 的写入模式：

| 场景 | `vfNStandardLen` | `vfKStandardLen` |
|---|---|---|
| ND 转置 | 64 | 256 |
| ND 非转置 | 256 | 64 |
| NZ int8 | 64 | 512 |
| NZ FP16/BF16 | 64 | 256 |
| NZ MxFp4 | `32*KBUnit/ubMte2InnerSize` | `ubMte2InnerSize` |

### 4.8 AIV 侧 L1 weight 写入的两条路径

BasicBlock 路径的 AIV 侧有两条 L1 weight 写入循环，由 `ComputeBasicBlock`（`basic_block.h:253-264`）按 weight 格式与转置分派：

```cpp
if ASCEND_IS_AIV {
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ && !wqmmConfig.bTrans) {
        ComputeBasicBlockAivNdKn(offsetParam);   // ND 非转置
    } else {
        ComputeBasicBlockAivNdNkNzKn(offsetParam);  // ND 转置 / NZ
    }
}
```

| 函数 | 行号 | 适用场景 | K 切分方式 |
|---|---|---|---|
| `ComputeBasicBlockAivNdNkNzKn` | `basic_block.h:117-169` | ND 转置 / NZ（所有格式） | 外层 N、内层 K，`kMte2BaseSize = kbL1Size` |
| `ComputeBasicBlockAivNdKn` | `basic_block.h:177-223` | ND 非转置 | 外层 K、内层 N，`kMte2BaseSize = kbL1Size >> 1`（1:2 cube:vector 比） |

**`ComputeBasicBlockAivNdKn` 的特殊性**：ND 非转置场景采用 1:2 的 cube:vector 子核比（`__DAV_310R6__` 上为 1:1），K 方向步长减半（`kbL1Size >> 1`），使矢量核的 MTE2 与立方体的 MMAD 更均衡。该路径同样通过 `WeightHighBitUbToL1` 把反量化后的 weight 写入 L1 的 WeightL1 区。

---

## 5. ASW / IterBatch 路径的 L1 布局

ASW（Adaptive Sliding Window）与 IterBatch 路径使用 FixPipe 硬件反量化，weight 直接以低比特形式进入 L1，无需矢量核参与反量化。

> **关键特征：库托管 L1**。与 RegBase / BasicBlock 路径"软件显式分配 `LocalTensor<T>(TPosition::TSCM, ...)`"不同，ASW 与 IterBatch 路径的 kernel（`weight_quant_batch_matmul_v2_adaptive_sliding_window.h`、`weight_quant_batch_matmul_v2_iterbatch.h`）**不包含任何自定义 L1 缓冲分配**。两者均使用 `matmul::MatmulImpl`，通过 `mm_.Init(&tiling_->matmulTiling, tPipe)` 把 L1 管理完全委托给 matmul 库——库内部根据 `matmulTiling` 中的 `depthA1`/`depthB1`/`stepKa`/`stepKb`/`dbL0A`/`dbL0B` 字段自动完成 GM→L1→L0→MMAD→L0C→GM。Host 侧计算的 L1 切分参数仅通过 `TCubeTiling` 传给库，不被 kernel 自身读取。

### 5.1 ASW 路径的 L1 切分

ASW 路径的 L1 切分由三个函数协作完成（`adaptive_sliding_window_tiling.cpp`）：

- `CalL1Tiling`（`adaptive_sliding_window_tiling.cpp:202-232`）：计算 `totalL1Size`、`singleCoreBiasSize`、`singleCoreScaleSize`、`leftL1Size`、`dbL0c`。
- `CalL1TilingDepth`（`adaptive_sliding_window_tiling.cpp:234-250`）：由 `leftL1Size` 计算 `depthA1`/`depthB1`。
- `CalStepKs`（`adaptive_sliding_window_tiling.cpp:252-273`）：由 `depthA1`/`depthB1` 计算 `stepKa`/`stepKb`，并调整使两者互为因数。

L1 切分逻辑：

```cpp
uint64_t totalL1Size = compileInfoPtr_->l1Size;   // 512KB

// 预留 bias 与 per-channel scale 的 L1 空间
uint64_t singleCoreBiasSize = matmulInfoPtr_->hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
uint64_t singleCoreScaleSize = matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ?
                                   basicTiling_.baseN * scaleDtypeSize : 0;
uint64_t leftL1Size = totalL1Size - singleCoreBiasSize - singleCoreScaleSize;

// A 和 B 均分剩余 L1 空间（双缓冲）
basicTiling_.depthA1 = leftL1Size / NUM_HALF /
                       GetSizeWithDataType(baseM * baseK, aDtype);
basicTiling_.depthB1 = leftL1Size / NUM_HALF /
                       GetSizeWithDataType(baseN * baseK, bDtype);

// stepK = depth / 2（双缓冲）
basicTiling_.stepKa = basicTiling_.depthA1 / DB_SIZE;
basicTiling_.stepKb = basicTiling_.depthB1 / DB_SIZE;
```

**特点**：
- A 与 B 在 L1 中**均分**剩余空间（各占 `(L1 - bias - scale) / 2`）。
- `depthA1/B1` 恒 ≥ 2（因 `baseM/N/K ≤ 128`，单块 ≤ 32KB，L1 ≥ 129.5KB 即可保证）。
- `stepKa` 与 `stepKb` 强制互为因数（`CalStepKs` 中调整），保证 K 循环对齐。

### 5.2 IterBatch 路径的多 batch L1 打包

IterBatch 路径（`weight_quant_batch_matmul_v2_iterbatch_tiling.cpp`）与 ASW 共享 `CalL1TilingDepth` 的 L1 均分逻辑（`CalL1Tiling` 在 `iterbatch_tiling.cpp:47-94`，内部调用 `CalL1TilingDepth(leftL1Size_)`），但额外引入 **iterBatch（多 batch L1 打包）** 概念——这是 IterBatch 独有的、ASW 不具备的特性。

**`CalcIterBatch`（`iterbatch_tiling.cpp:96-122`）** 计算单次可同时放入 L1 的 batch 数：

```cpp
uint32_t iterBatch = ops::FloorDiv(leftL1Size_,
                                   GetSizeWithDataType(alignMValue * alignKValue, aDtype) +
                                       GetSizeWithDataType(alignKValue * alignNValue, bDtype));
```

即 `iterBatch = 剩余L1 / (单个batch的A块 + 单个batch的B块)`。batch 数越大，单次 `mm_.IterateBatch()` 同时计算的 batch 越多，GM→L1 的搬运次数越少。

**`nBatchOutNum`（`iterbatch_block.h:104-106`）** 计算 L0C 可容纳的 batch 数（决定 FixPipe 一次写出的 batch 数）：

```cpp
params_.nBatchOutNum = Min(L0C_SIZE_256K / (baseM * baseN * dbL0C * sizeof(int32_t)),
                           static_cast<uint64_t>(tilingData_->matmulTiling.BatchNum));
```

**ASW vs IterBatch 对比**：

| 维度 | ASW | IterBatch |
|---|---|---|
| kernel 入口 | `mm_.Iterate()`（单 batch 滑窗） | `mm_.IterateBatch()`（多 batch 一次计算） |
| L1 打包 | 单 batch 的 A/B tile | 多 batch 的 A/B tile 并排放入 L1 |
| L0C 利用 | 单 batch 的 C | `nBatchOutNum` 个 batch 的 C 并排 |
| L1 切分 | `CalL1TilingDepth`（A/B 均分） | 同 ASW 的 `CalL1TilingDepth` + `CalcIterBatch` |
| 适用场景 | 大 M/N、单 batch | 小 M/N、多 batch（batch 维度并行） |
| L1 管理 | 库托管（`MatmulImpl`） | 库托管（`MatmulImpl`） |

**IterBatch 的准入条件**（`IsCapable`，`iterbatch_tiling.cpp:167-213`）：要求 `batchX > 1 && batchWeight > 1`，且最多只允许一个 batch 轴广播，且 `CalcIterBatch() > 1`。

### 5.3 FixPipe 反量化与 L1 的关系

FixPipe 路径的反量化在 L0C→GM 阶段由硬件完成（`mm_.SetQuantScalar/SetQuantVector`），因此 L1 中存放的是**低比特 weight（INT4/INT8）**而非反量化后的 FP16。这使得 L1 的 B 空间占用减半（INT4）或不变（INT8），但省去了矢量核反量化的 UB→L1 搬运开销。

```
ASW / IterBatch 路径 L1 数据流（库托管）:
  GM(低比特 weight) ──mm_.SetTensorB──▶ [MatmulImpl 内部] L1(BL1, 低比特) ──MTE1──▶ L0B ──MMAD──▶ L0C ──FIXP(反量化)──▶ GM(y)
  GM(A, FP16) ──mm_.SetTensorA──▶ [MatmulImpl 内部] L1(AL1) ──MTE1──▶ L0A ──┘
```

> 上述 L1 的分配、MTE2 搬运、MTE1→L0、MMAD、FIXP 均由 `MatmulImpl` 内部完成，kernel 仅调用 `mm_.SetTensorA/SetTensorB/SetQuantScalar/SetQuantVector/Iterate|IterateBatch`。

---

## 6. Host 侧 L1 切分求解

### 6.1 `GetL1LoadSize`：L1 容量核算

`basic_block_tiling.cpp:774-799` 计算给定基本块与 L1 参数下的 L1 总占用：

```cpp
int64_t GetL1LoadSize(const BasicBlock& basicBlock, const L1TilingParam& l1Param) const
{
    int64_t b1BufferNum = l1Param.B1BufferNum;
    // A16W4-ND per-group 及 A16W8-ND per-group 场景，weightOut/weightL1 buffer 数最大为 2
    if (basicBlockParam_.groupSize > 0 && !basicBlockParam_.weightNzFlag && b1BufferNum > 1) {
        b1BufferNum = BUFF_NUM_2;
    }
    int64_t biasBufferNum = std::min(BUFF_NUM_2, CeilDiv(basicBlockParam_.singleN, basicBlock.baseN));

    // A16W4 NZ 4-buffer 特殊场景：AL1=1, BL1=4
    if (basicBlockParam_.bDtypeBits == BITS_4 && basicBlockParam_.weightNzFlag &&
        l1Param.A1BufferNum == 1 && l1Param.B1BufferNum == BUFF_NUM_4) {
        return std::max(platformParam_.l1Size / BUFF_NUM_2,
                        bL1 * 2 + aL1) +         // 前半区最大值
               bL1 * 2 + bias;                    // 后半区
    }

    // 常规场景：AL1 + BL1 + BiasL1
    return aL1_total + bL1_total + bias_total;
}
```

该函数在 `GetInvalidFlag`（`basic_block_tiling.cpp:485-514`）与 `ValidateTilingResult`（`basic_block_tiling.cpp:818`，L1 容量校验在 line 827）中作为容量上限校验：`GetL1LoadSize > platformParam_.l1Size` 则剪枝/报错。

### 6.2 `DoL1Tiling`：L1 步长枚举

`basic_block_tiling.cpp:557-604` 对给定 `(baseM, baseN, baseK, mDim, nDim)` 枚举 `(stepKa, stepKb)` 组合：

```cpp
void DoL1Tiling(bool isCubeBoundSolution)
{
    int64_t stepKMax = CeilDiv(basicBlockParam_.singleK, basicBlockParam_.basicBlock.baseK);

    // stepKa 上限：受 L1 容量约束
    int64_t stepKaMax = std::min(
        CeilDiv(stepKMax, BUFF_NUM_2),
        CeilDiv(platformParam_.l1Size, baseM * baseK * aByteSize_));   // ← L1 容量限制

    // stepKa 最小步长：以 cache line 为粒度（A 非转置且非 group 场景）
    int64_t stepKaMin = !basicBlockParam_.transA &&
                        GetCachelineAlignFlag(aDtypeBits, platformParam_.cacheLine) ?
                            std::min(CeilDiv(cacheLine, baseK * aByteSize_), stepKaMax) : 1;

    // stepKb 最小步长：cube-bound 用 minCacheLine(128B)，mte2-bound 用 cacheLine(256B)
    int64_t stepKbMinPruneLimit = std::min(
        CeilDiv(isCubeBoundSolution ? platformParam_.minCacheLine : platformParam_.cacheLine,
                baseK * bByteSize_),
        stepKMax);

    // 二重循环枚举 (stepKa, stepKb)
    for (int64_t stepKaTmp = stepKaMin; stepKaTmp <= stepKaMax; stepKaTmp += stepKaMin) {
        // stepKb 上限：L1 剩余空间 / (baseN × baseK × aByteSize)
        int64_t stepKbMax = std::min(stepKbMaxPruneLimit,
            CeilDiv(platformParam_.l1Size - baseM * baseK * stepKaTmp * aByteSize_,
                    baseN * baseK * aByteSize_));
        for (int64_t stepKbTmp = stepKbMin; stepKbTmp <= stepKbMax; stepKbTmp += stepKbMin) {
            GetL1Param(isCubeBoundSolution, stepKMax, stepKaTmp, stepKbTmp);
            if (GetInvalidFlag(isCubeBoundSolution, stepKMax)) { continue; }
            UpdateMte2DataSize();
            mte2BoundResults_.push_back(basicBlockParam_);
        }
    }
}
```

**关键点**：
1. **L1 容量约束驱动枚举上界**：`stepKaMax` 与 `stepKbMax` 都由 `platformParam_.l1Size` 反推——A 占用 `baseM × baseK × stepKa × aByteSize`，剩余空间给 B。
2. **cache line 对齐驱动枚举步长**：`stepKaMin` / `stepKbMin` 以 cache line（256B 或 128B）为粒度，保证每个枚举出的候选都 cache line 对齐。
3. **cube-bound vs mte2-bound**：cube-bound 解（立方体是瓶颈）用更松的 `minCacheLine`（128B），mte2-bound 解（MTE2 是瓶颈）用更严的 `cacheLine`（256B）。

### 6.3 `GetL1Param`：缓冲数决策

`basic_block_tiling.cpp:516-550` 决定 AL1 与 BL1 的缓冲数：

```cpp
void GetL1Param(bool isCubeBoundSolution, int64_t stepKMax, int64_t stepKaTmp, int64_t stepKbTmp)
{
    int64_t a1BufferNum, b1BufferNum;
    if (basicBlockParam_.groupSize > 0) {
        // per-group 场景
        int64_t a1BufferNumMax = (bDtypeBits == BITS_4 && weightNzFlag) ? BUFF_NUM_4 : BUFF_NUM_2;
        a1BufferNum = std::min(CeilDiv(stepKMax, stepKaTmp) * CeilDiv(singleM, baseM), a1BufferNumMax);
        // 单 M 块且 K 步数 ≤ bufMax 时，A 全载单缓冲
        if (CeilDiv(singleM, baseM) == 1 && CeilDiv(stepKMax, stepKaTmp) <= a1BufferNumMax) {
            a1BufferNum = 1;
            stepKaTmp = stepKMax;   // 强制 A 全载
        }
        b1BufferNum = std::min(CeilDiv(stepKMax, stepKbTmp) * CeilDiv(singleN, baseN), BUFF_NUM_4);
        // NK-per-group 且 K < 1024 时，cube-bound 解强制 B 全载
        if (isCubeBoundSolution && !weightNzFlag && groupSize > 0 && transB && kSize < 1024L) {
            stepKbTmp = stepKMax;
            b1BufferNum = std::min(CeilDiv(singleN, baseN), BUFF_NUM_4);
        }
        // 不支持 3 buffer
        a1BufferNum = a1BufferNum == BUFF_NUM_3 ? BUFF_NUM_2 : a1BufferNum;
        b1BufferNum = b1BufferNum == BUFF_NUM_3 ? BUFF_NUM_2 : b1BufferNum;
    } else {
        // 非 per-group：全载则 1 buffer，否则 2 buffer
        a1BufferNum = stepKaTmp == stepKMax ? 1 : BUFF_NUM_2;
        b1BufferNum = stepKbTmp == stepKMax ? 1 : BUFF_NUM_2;
    }
    basicBlockParam_.l1Param = {1, 1, 1, stepKaTmp, stepKbTmp, a1BufferNum, b1BufferNum};
}
```

**决策规则**：
- **全载 → 单缓冲**：若 `stepK == stepKMax`（K 方向一次载满），则该矩阵用 1 buffer（无需 ping-pong，因为不会重复加载）。
- **非全载 → 双缓冲（或 4 缓冲）**：K 方向需多次加载时，用 ping-pong 重叠 MTE2 与 MMAD。
- **3 缓冲禁用**：kernel 不支持 3 buffer，遇到则降级为 2 buffer。
- **W4 NZ 最多 4 缓冲**：4-bit weight 占用减半，L1 可容纳更多缓冲，提升流水线并行度。

### 6.4 Adaptive Split 路径的 L1 尺寸常量

`adaptive_split_tiling.cpp:48-51` 定义了 N-first 路径的 L1 尺寸常量：

```cpp
constexpr uint64_t A_L1_MAX_SIZE = 256UL * 1024UL;              // A 矩阵 L1 上限（无 bias）
constexpr uint64_t A_L1_MAX_SIZE_WITH_BIAS_QUANT = 240UL * 1024UL;  // A 矩阵 L1 上限（有 bias/INT8 输出）
constexpr uint64_t L1_MAX_SIZE = 512UL * 1024UL;                // L1 总上限（无 bias）
constexpr uint64_t L1_MAX_SIZE_WITH_BIAS_QUANT = 496UL * 1024UL;    // L1 总上限（有 bias/INT8 输出）
```

`OptimizeMatmulTiling`（`adaptive_split_tiling.cpp:431-478`）使用这些常量判断 A 是否可全载：

```cpp
uint64_t aL1MaxSize = (matmulInfoPtr_->hasBias || matmulInfoPtr_->cDtype == ge::DT_INT8) ?
                          A_L1_MAX_SIZE_WITH_BIAS_QUANT : A_L1_MAX_SIZE;
uint64_t kAlign = ops::CeilAlign(matmulInfoPtr_->kSize, BLOCK_CUBE);
if (tilingData_->matmulTiling.baseM * kAlign * GetSizeByDataType(aDtype) <= aL1MaxSize) {
    // A 可全载：stepKa = CeilDiv(kAlign, baseK)，depthA1 = stepKa（单缓冲）
    tilingData_->matmulTiling.stepKa = ops::CeilDiv(kAlign, baseK);
    tilingData_->matmulTiling.depthA1 = tilingData_->matmulTiling.stepKa;
}
```

### 6.5 `SetDefaultMatmulTiling` 中的 L1 初始化

`adaptive_split_tiling.cpp:202-246` 设置 N-first 路径的默认 L1 参数：

```cpp
void SetDefaultMatmulTiling()
{
    // baseM = singleCoreM（240 或 256），baseN = l1NMaxSize_（256 或 128）
    tilingData_->matmulTiling.baseM = tilingData_->matmulTiling.singleCoreM;
    tilingData_->matmulTiling.baseN = tilingData_->matmulTiling.singleCoreN;
    // baseK 受 L0A 容量约束：baseK = (l0aSize/2) / aDtypeSize / singleCoreN
    tilingData_->matmulTiling.baseK = (compileInfoPtr_->l0aSize >> 1) / aDtypeSize / singleCoreN;

    tilingData_->matmulTiling.dbL0A = DOUBLE_BUFFER_NUM;   // L0A 双缓冲
    tilingData_->matmulTiling.dbL0B = DOUBLE_BUFFER_NUM;   // L0B 双缓冲
    tilingData_->matmulTiling.dbL0C = SINGLE_BUFFER_NUM;   // L0C 单缓冲

    // K_L1_SIZE = 256（常量），stepKa = CeilDiv(256, baseK)
    tilingData_->matmulTiling.stepKa = ops::CeilDiv(K_L1_SIZE, baseK);
    tilingData_->matmulTiling.depthA1 = stepKa * DOUBLE_BUFFER_NUM;   // AL1 双缓冲
    tilingData_->matmulTiling.stepKb = stepKa;
    tilingData_->matmulTiling.depthB1 = depthA1;                       // BL1 双缓冲

    // INT8 输出时，L1 预留 quantScale 空间
    if (matmulInfoPtr_->cDtype == ge::DT_INT8) {
        tilingData_->matmulTiling.shareL1Size = DOUBLE_BUFFER_NUM * baseN * sizeof(uint64_t);
    }
}
```

### 6.6 RegBase 路径的 L1 字段组装（`SetMatmulTiling`）

`reg_base_tiling.cpp:198-244` 的 `SetMatmulTiling` 把基本块求解器的结果组装为 `TCubeTiling`，其中 L1 相关字段的填法与 AS 路径（§6.5）有重要差异：

```cpp
void WeightQuantBatchMatmulV2RegBase::SetMatmulTiling()
{
    const BasicBlockParam& tilingRes = tilingSolver_.GetTilingResult();
    // ...
    tilingData_->matmulTiling.stepKa = tilingRes.l1Param.stepKa;
    tilingData_->matmulTiling.stepKb = tilingRes.l1Param.stepKb;
    // ★ RegBase 的 depthA1/B1 含 buffer 数与 stepM/stepN，与 AS 路径不同
    tilingData_->matmulTiling.depthA1 = tilingRes.l1Param.A1BufferNum * tilingRes.l1Param.stepM *
                                        tilingRes.l1Param.stepKa;
    tilingData_->matmulTiling.depthB1 = tilingRes.l1Param.B1BufferNum * tilingRes.l1Param.stepN *
                                        tilingRes.l1Param.stepKb;
    tilingData_->matmulTiling.iterateOrder = tilingRes.l1Param.iterateOrder;

    // ★ RegBase 的 shareL1Size = bias 空间（非 quantScale 空间）
    tilingData_->matmulTiling.shareL1Size = 0;
    if (matmulInfoPtr_->hasBias) {
        tilingData_->matmulTiling.shareL1Size = tilingRes.l1Param.stepN * tilingRes.basicBlock.baseN *
                                                GetSizeByDataType(matmulInfoPtr_->biasDtype);
    }

    tilingData_->AL1Pingpong = tilingRes.l1Param.A1BufferNum;   // AL1 缓冲数
    tilingData_->BL1Pingpong = tilingRes.l1Param.B1BufferNum;   // BL1 缓冲数
}
```

**RegBase vs AS 路径的 L1 字段差异**：

| 字段 | RegBase（`reg_base_tiling.cpp:227-242`） | AS（`adaptive_split_tiling.cpp:233-242`） |
|---|---|---|
| `depthA1` | `A1BufferNum * stepM * stepKa`（含 stepM） | `stepKa * DOUBLE_BUFFER_NUM`（无 stepM） |
| `depthB1` | `B1BufferNum * stepN * stepKb`（含 stepN） | `= depthA1`（等于 A） |
| `shareL1Size` | `stepN * baseN * biasDtypeSize`（**bias 空间**） | `DOUBLE_BUFFER_NUM * baseN * sizeof(uint64_t)`（**quantScale 空间**，仅 INT8 输出） |
| `AL1Pingpong` | `= A1BufferNum`（独立字段，1/2/4） | 无独立字段（恒为 `DOUBLE_BUFFER_NUM`） |
| `BL1Pingpong` | `= B1BufferNum`（独立字段，1/2/4） | 无独立字段 |

> **`shareL1Size` 的双重含义**：在 RegBase 路径，`shareL1Size` 表示 bias 在 L1 的占用（`hasBias` 时才有值）；在 AS 路径，`shareL1Size` 表示 per-channel quantScale 在 L1 的占用（仅 `cDtype == INT8` 时才有值）。两者语义完全不同，使用时需注意路径上下文。

**`SetBubTiling`（`reg_base_tiling.cpp:183-196`）**：该函数不直接设置 L1 字段，而是设置 `nBubSize`/`kBubSize`（UB 子切分尺寸），决定 §3.9 中 `CopyUb2L1` 的双 AIV 子核切分粒度，间接影响 L1 的搬运 tile 大小。按场景分派：A16W8 ND per-Group（`GetBubTilingA16W8NDPerGroup`）、A16W4 NZ（`GetBubTilingA16W4NZ`）、A16W4 ND（`GetBubTilingA16W4ND`）。

---

## 7. A 矩阵预加载（`aPreloadSize`）

### 7.1 Host 侧计算

`adaptive_split_tiling.cpp:779-795`（在 `arch35_l2_cache.md` §8 亦有提及）：

```cpp
void WeightQuantBatchMatmulV2TilingAS::SetPreLoad()
{
    uint64_t aSize = matmulInfoPtr_->mSize * matmulInfoPtr_->kSize * GetSizeByDataType(matmulInfoPtr_->aDtype);
    uint64_t aL1MaxSize = (matmulInfoPtr_->hasBias || matmulInfoPtr_->cDtype == ge::DT_INT8) ?
                              A_L1_MAX_SIZE_WITH_BIAS_QUANT : A_L1_MAX_SIZE;
    // 准入条件：m < 512 且 a矩阵size < cubeDimM * cubeDimN * aL1MaxSize
    if (matmulInfoPtr_->mSize < 512 && aSize < tilingData_->cubeNumBlocksM * tilingData_->cubeNumBlocksN * aL1MaxSize) {
        tilingData_->aPreloadSize = ops::CeilAlign(
            ops::CeilDiv(mSize * kSize, cubeNumBlocksM * cubeNumBlocksN), 64);   // 64 元素 = 128B cache line 对齐
    }
}
```

**准入条件**：
1. `mSize < 512`：M 较小，A 矩阵总大小可控。
2. `aSize < cubeNumBlocksM × cubeNumBlocksN × aL1MaxSize`：A 矩阵总大小小于所有核的 L1 可用空间总和，保证每核能放下一份 A 的分片。

**对齐**：`aPreloadSize` 以 64 元素为对齐粒度（FP16 下 64 元素 = 128B = `MIN_CACHE_LINE_V100`），确保预加载的 A 块按 cache line 对齐。

### 7.2 Kernel 侧执行

`PreloadA`（`cube_compute.h:326-343`）在 `Init` 阶段执行预加载（见 §4.4）。预加载后，A 矩阵的分片常驻 L1，后续所有 K 步与 N 步迭代复用，`CopyAAndBiasGmToL1` 在 `al1DbNum_ == SINGLE_BUFFER_NUM && kaGmOffset == 0` 时跳过重复搬运（`cube_compute.h:258`）。

### 7.3 预加载与 L1 布局的交互

预加载开启时，`al1DbNum_` 被设为 `SINGLE_BUFFER_NUM`（`cube_compute.h:395-399`）：

```cpp
if (matmulTiling->stepKa > matmulTiling->stepKb) {
    al1DbNum_ = SINGLE_BUFFER_NUM;   // A 全载，单缓冲
} else {
    al1DbNum_ = DOUBLE_BUFFER_NUM;   // A 非全载，双缓冲
}
```

此时 AL1 只用 P0，P1 空间闲置（或被 `CheckMaxSpace` 的全载逻辑复用为多 K 块存储）。

---

## 8. VCV 路径的 L1 布局

`vcv_basic_block.h` 实现了 VCV（Vector-Cube-Vector）路径，用于 `xType == int8_t`（KCG 路径，立方体产出 INT32 部分和）。

### 8.1 L1 布局

`WeightQuantVcvMatmulBasicBlock::Init`（`vcv_basic_block.h:105-123`）：

```cpp
uint64_t weightL1Space = matmulTiling->baseN * matmulTiling->stepKb * matmulTiling->baseK;

// WeightL1 双缓冲偏移 = 512KB - weightL1Space
weightS8L1DbOffset_ = 512 * GetKBUnit<int8_t>() - weightL1Space;
weightS8L1_ = LocalTensor<xType>(TPosition::TSCM, 0, 512 * 1024 / sizeof(xType));

// UB 上存放 INT32 的 C（立方体输出），复用为矢量反量化的输入
ubOutputS32Buffer_ = LocalTensor<int32_t>(TPosition::LCM, 0, 248 * 1024 / sizeof(int32_t));

if ASCEND_IS_AIC {
    cubeCompute_.Init(512 * 1024, weightL1Space, aPreloadSize, matmulTiling, tPipe);
} else {
    // 矢量核复用 UB：前 128KB 给 weightS8，后 120KB 给 scale/bias
    LocalTensor<xType> ubWeightS8Buffer = ubOutputS32Buffer_.ReinterpretCast<xType>();
    vecCompute_.InitKCG(antiQuantGroupSize, hasBias, ubWeightS8Buffer, 128 * 1024);
}
```

**特点**：
1. **WeightL1 存放 INT8 weight**：VCV 路径中，矢量核把 INT4 weight 反量化为 INT8（而非 FP16），送入 L1 供立方体做 `int8 × int8` MMAD。因此 `weightS8L1_` 的元素类型是 `xType`（即 `int8_t`）。
2. **L0C 输出到 UB**：立方体的 MMAD 结果是 INT32，不直接写 GM，而是写到 `ubOutputS32Buffer_`（`TPosition::LCM`，248KB），供矢量核做 Y 反量化（`y = int32(C) × cScale × kScale + bias`）。注意 buffer 位置是 `LCM`（Local Cache Memory），matmul 的 C 类型走 `VECIN`。
3. **UB 复用**：`ubOutputS32Buffer_` 在立方体侧是输出（INT32 C），在矢量侧被 `ReinterpretCast<xType>` 复用为 weight INT8 输入缓冲（前 128KB）与 scale/bias 缓冲（后 120KB）。

### 8.2 VCV 的 L1 数据流

```
AIV: GM(INT4 weight) ──MTE2──▶ UB ──V(反量化: S4→F16→×scale→S8)──▶ UB ──MTE3──▶ L1(weightS8L1, INT8)
                                                                                              │
                                                                                              ▼
AIC:                                                                                    L1(weightS8L1) ──MTE1──▶ L0B
        GM(A, INT8) ──MTE2──▶ L1(AL1) ──MTE1──▶ L0A ──MMAD(INT8×INT8)──▶ L0C ──FIXP──▶ UB(INT32 C, LCM)
                                                                                              │
                                                                                              ▼
AIV:                                                                              UB(INT32 C) ──V(Y反量化)──▶ GM(y, FP16)
```

---

## 9. 跨核 L1 同步

L1 是核内私有的，但 VCV 流水线需要矢量核向立方体核的 L1 写入数据，这通过**跨核标志**（CrossCore Set/Wait Flag）同步。

### 9.1 RegBase 路径的 L1 同步

RegBase 路径在 `reg_base_common.h` 中局部重定义了同步常量（覆盖 `tool_arch35.h` 的全局值）：

```cpp
// reg_base_common.h:438
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 2;   // 注意：覆盖了 tool_arch35.h 的 8
```

使用 **flag 1 与 flag 2** 两条标志线：

| 方向 | 函数 | flag | 管道 | 语义 |
|---|---|---|---|---|
| AIV → AIC | `NotifyCube()` | 1 | MTE3 set | weight tile 已写入 BL1，立方体可读 |
| AIC → AIV | `WaitForVector()` | 1 | MTE1 wait | 立方体等待矢量写入 BL1 |
| AIC → AIV | `NotifyVector()` | 2 (`SYNC_AIV_AIC_FLAG`) | MTE1 set | 立方体已消费 BL1，矢量可复用缓冲 |
| AIV → AIC | `WaitForCube()` | 2 | MTE3 wait | 矢量等待立方体消费完 BL1 |

`FLAG_ID_MAX = 16` 偏移有**双重用途**：
1. **双缓冲 ping/pong 区分**：`bl1pingpong_ == 2` 时，`bL1BufIdx == 0` 用 flag `1`（ping），`bL1BufIdx == 1` 用 flag `1 + 16 = 17`（pong）。
2. **双 AIV 子核同步**：4-bit weight 或 W8 per-Group 场景下（`WaitForVector`/`NotifyVector` 中 `IS_4BIT_WEIGHT || (int8_t && (!bTrans || PER_GROUP))` 分支），**同时** set/wait 两条 flag（`flag` 与 `flag + 16`），用于同步两个 AIV 子核（AIV-0 用基础 flag，AIV-1 用 `flag + 16`），而非 ping/pong。

`WaitForVector`/`NotifyVector`（`reg_base_common.h:227-282`）按场景分派：
- **4-bit/W8-per-Group**：恒双 flag（`1` + `1+16`），同步两 AIV 子核。
- **`bl1pingpong_ == 1` 且 `vecCoreParallel == 0`**：单 flag（仅 AIV-0 参与）。
- **`bl1pingpong_ == 1` 且 `vecCoreParallel == 1`**：双 flag（两 AIV 子核）。
- **`bl1pingpong_ == 2`**：按 `bL1BufIdx` 选 flag `1` 或 `1+16`（ping/pong）。

### 9.2 BasicBlock 路径的 L1 同步

BasicBlock 路径（`basic_block.h`）使用 `tool_arch35.h` 的全局常量：

```cpp
// tool_arch35.h:54-55
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 8;   // AIC→AIV（weight 消费完）
static constexpr uint64_t SYNC_AIC_AIV_FLAG = 9;   // AIV→AIC（weight 就绪）
```

BasicBlock 的同步函数（`basic_block.h:286-328`）采用**双 flag 模式**——同时操作 `flag` 与 `flag + FLAG_ID_MAX`，以同步两个 AIV 子核（AIV-0 与 AIV-1）：

```cpp
// basic_block.h:286-328
void SetAivToAic()  {       // AIV → AIC（weight 就绪），单 flag
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG);
}
void WaitAivToAic() {       // AIC 等 AIV，双 flag（同步两 AIV 子核），310R6 除外
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // AIV-1
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);                // AIV-0
}
void SetAicToAiv()  {       // AIC → AIV（weight 消费完），双 flag
#ifndef __DAV_310R6__
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);  // 通知 AIV-1
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                // 通知 AIV-0
}
void WaitAicToAiv() {       // AIV 等 AIC，单 flag（AIV 侧两子核各自 wait 同一 flag）
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);
}
```

> **双 flag 的本质**：AIC 是单核，AIV 侧有两个子核（AIV-0/AIV-1）。AIC 通知 AIV 时需 set 两条 flag，使两个 AIV 子核都能被唤醒；AIC 等待 AIV 时也需 wait 两条 flag，确保两个 AIV 子核都已完成。`__DAV_310R6__`（310R6 平台）只有一个 AIV 子核，故跳过 `flag + FLAG_ID_MAX`。

**同步时序**（`basic_block.h:229-247`）：

```cpp
// AIC 侧（ComputeBasicBlockAic）：
for (kbL1Offset = 0; kbL1Offset < kSize; kbL1Offset += kbL1Size, cvLoopIdx_++) {
    cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);                      // 等 A 的 MTE2 完成
    cubeCompute_.CopyAAndBiasGmToL1(...);                         // GM A → L1 AL1
    WaitAivToAic();                                                // 等矢量把 weight 写入 BL1
    cubeCompute_.LaunchMatmul(weightF16L1_[(cvLoopIdx_ & 1) * ...], ...);  // L1 → L0 → MMAD
    cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);
    SetAicToAiv();                                                 // 通知矢量：BL1 可复用
}
```

### 9.3 VCV 路径的额外同步

VCV 路径需要额外的 INT32 C 所有权移交（`tool_arch35.h:56-57`）：

```cpp
static constexpr uint64_t SYNC_AIC_FIX_AIV_VF_FLAG = 3;   // AIC FIX → AIV V（INT32 C 所有权移交矢量）
static constexpr uint64_t SYNC_AIV_MTE3_AIC_FIX_FLAG = 4;  // AIV MTE3 → AIC FIX（上一块 C 已消费）
```

这两个标志实现"立方体算当前块 C"与"矢量反量化上一块 Y"的重叠流水线。

**VCV 同步函数的特点**（`vcv_basic_block.h:54-86`）：与 BasicBlock 的固定管道同步不同，VCV 的 `SetAivToAic<pipe>`/`WaitAivToAic<pipe>`/`SetAicToAiv<pipe>`/`WaitAicToAiv<pipe>` 是**模板函数**（参数化管道类型），且同样采用双 flag 模式（`flag` + `flag + FLAG_ID_MAX`）同步两个 AIV 子核。这些函数配合 flag 3/4/8/9 覆盖 VCV 路径的全部 L1 与 UB 所有权移交场景。

### 9.4 管道内 L1 同步（MTE2↔MTE1）

L1 的写入（MTE2 或 MTE3）与读取（MTE1）之间通过 `HardEvent` 同步：

| HardEvent | 语义 | 典型用途 |
|---|---|---|
| `MTE2_MTE1` | MTE2 写 L1 完成 → MTE1 可读 | A 矩阵 GM→L1 后通知立方体读取 |
| `MTE1_MTE2` | MTE1 读 L1 完成 → MTE2 可复用缓冲 | 立方体读完 AL1 ping 后通知 MTE2 可写下一轮 |
| `MTE3_MTE1` | MTE3 写 L1 完成 → MTE1 可读 | weight UB→L1 后通知立方体读取 |
| `MTE1_MTE3` | MTE1 读 L1 完成 → MTE3 可复用缓冲 | 立方体读完 BL1 ping 后通知矢量可写下一轮 |

```cpp
// reg_base_common.h:842-843（CopyND2NZ 内）
SetFlag<HardEvent::MTE2_MTE1>(al1PongFlag);    // A 写入 L1 完成
WaitFlag<HardEvent::MTE2_MTE1>(al1PongFlag);   // 等待 A 被 MTE1 消费（下一轮）
```

---

## 10. `iterateOrder` 与 L1 复用

`iterateOrder` 决定核内 M/N 循环的外层轴，直接影响 L1 的复用模式（详见 `arch35_l2_cache.md` §5.4.2）。

### 10.1 两种遍历顺序

| `iterateOrder` | 外层轴 | 内层轴 | L1 复用对象 | 受益方 |
|---|---|---|---|---|
| `0`（orderM） | M | N | A 全载只搬一次，B 按 N 块重复 | B（weight）受益于 L1/L2 |
| `1`（orderN） | N | M | B 全载只搬一次，A 按 M 块重复 | A 受益于 L1/L2 |

### 10.2 Host 侧选择

`basic_block_tiling.cpp:287-295`（`UpdateMte2DataSize`）在 A、B 均 K 全载时比较两种顺序的 MTE2 总量，取较小者：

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

**与 L1 的关系**：被复用的张量（外层轴对应的 A 或 B）在 L1 中只需单缓冲（`stepK == stepKMax` → `bufferNum = 1`），节省 L1 空间给另一个张量做 ping-pong。

---

## 11. L1 bank 冲突规避

### 11.1 UB→L1 搬运的 bank 冲突

UB（Unified Buffer）的 bank 宽度为 32B，共 32 个 bank。当连续两个 256B 写入的起始地址相差 256B 的整数倍时，会命中同一组 bank 导致冲突。

**ND 转置路径**（`reg_base_common.h:1526`）：

```cpp
params.srcStride = 1 + CeilAlign(bubNLen, BLOCK_CUBE) - bubNLen;   // +1 规避 bank 冲突
```

**NZ 路径**（`reg_base_common.h:1571`）：

```cpp
params.srcStride = (bubpingpong_ - 1) * BLOCK_NUM_REG;   // 4 buffer 时跳 1024B
```

**BasicBlock ND 路径**（`basic_block_config.h:29`）：

```cpp
constexpr static uint16_t WEIGHT_F16_UB_NZ_STRIDE = 65;   // = CeilAlign(64, 16) + 1
```

`WEIGHT_F16_UB_NZ_STRIDE = 65` 用于 ND→NZ 重排时的 `dataBlockStride`：64 元素（128B）+ 1 个 32B block = 65，使相邻 256B 写入错开 32B，消除 bank 冲突。

### 11.2 L1 内部的 bank 冲突

L1（TSCM）也有 bank 结构。RegBase 路径的 4-buffer 交错布局（§3.2）把 BL1 的 P0/P2 与 P1/P3 分居两个 256KB 半区，正是为了规避 L1 bank 冲突——立方体从 P0 读取时，矢量向 P1 写入，两者位于不同半区，不会争用同一组 bank。

---

## 12. L1 数据流总结

### 12.1 RegBase 路径（矢量反量化）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  GM (HBM)                                                                    │
│    │ A (FP16/BF16, ND)              │ weight (低比特, INT4/INT8/FP4/FP8)     │
│    │                                │   │                                    │
│    │ MTE2 (Nd2Nz)                   │   ▼ MTE2                              │
│    ▼                                │  L2 Cache ◄── weightL2Cacheable       │
│  L1 (AL1, NZ 格式)                  │   │                                    │
│    │                                │   ▼ MTE2                              │
│    │                                │  AIV UB (低比特 weight)                │
│    │                                │   │                                    │
│    │                                │   ▼ V (Cast + Add + Mul)              │
│    │                                │  AIV UB (FP16/BF16 weight)            │
│    │                                │   │                                    │
│    │                                │   ▼ MTE3 (CopyVecOut2L1)              │
│    │                                │  L1 (BL1, NZ 格式) ◄── ping-pong      │
│    │                                │   │                                    │
│    ▼                                ▼   ▼                                    │
│  AIC MTE1: L1(AL1) → L0A     AIC MTE1: L1(BL1) → L0B                       │
│    │                                │                                        │
│    └────────────┬───────────────────┘                                        │
│                 ▼                                                            │
│  AIC MMAD: L0A(A) × L0B(weight) ──▶ L0C                                     │
│                 │                                                            │
│                 ▼                                                            │
│  AIC FIXP: L0C ──▶ GM (y)                                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 12.2 ASW 路径（FixPipe 反量化）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  GM (HBM)                                                                    │
│    │ A (FP16/BF16, ND)              │ weight (低比特, INT4/INT8)             │
│    │                                │   │                                    │
│    │ MTE2 (Nd2Nz)                   │   ▼ MTE2                              │
│    ▼                                │  L2 Cache                              │
│  L1 (AL1, NZ 格式)                  │   │                                    │
│    │                                │   ▼ MTE2                              │
│    │                                │  L1 (BL1, 低比特, NZ 格式)             │
│    │                                │   │                                    │
│    ▼                                ▼   ▼                                    │
│  AIC MTE1: L1(AL1) → L0A     AIC MTE1: L1(BL1) → L0B                       │
│    │                                │                                        │
│    └────────────┬───────────────────┘                                        │
│                 ▼                                                            │
│  AIC MMAD: L0A × L0B ──▶ L0C                                                │
│                 │                                                            │
│                 ▼                                                            │
│  AIC FIXP: L0C ──SetQuantScalar/Vector──▶ GM (y)  (硬件反量化)              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 12.3 VCV 路径（int8 cube + Y 反量化）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  GM (HBM)                                                                    │
│    │ A (INT8, ND)                   │ weight (INT4, NZ)                      │
│    │                                │   │                                    │
│    │ MTE2 (Nd2Nz)                   │   ▼ MTE2 → UB → V(S4→F16→S8) → MTE3   │
│    ▼                                │   ▼                                    │
│  L1 (AL1, INT8 NZ)                  │  L1 (weightS8L1, INT8 NZ) ◄── ping-pong│
│    │                                │   │                                    │
│    ▼                                ▼   ▼                                    │
│  AIC MTE1: L1(AL1) → L0A     AIC MTE1: L1(weightS8L1) → L0B                 │
│    │                                │                                        │
│    └────────────┬───────────────────┘                                        │
│                 ▼                                                            │
│  AIC MMAD: INT8 × INT8 ──▶ L0C (INT32)                                      │
│                 │                                                            │
│                 ▼ FIXP                                                       │
│  UB (LCM, INT32 C) ◄── 跨核移交                                            │
│    │                                                                         │
│    ▼ AIV V (Y 反量化: int32 × cScale × kScale + bias → FP16)                │
│  GM (y, FP16)                                                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 13. Tiling 数据结构与 L1 字段

`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` 定义了 arch35 各路径的 tiling 数据结构。以下是与 L1 相关的字段及其所属路径。

### 13.1 RegBase 路径（`WeightQuantBatchMatmulV2RegBaseTilingDataParams`，行 25-41）

| 字段 | 类型 | 含义 | 设置位置 |
|---|---|---|---|
| `cubeNumBlocksM` / `cubeNumBlocksN` | `uint8_t` | M/N 方向分核数 | `reg_base_tiling.cpp:201-202` |
| `vecCoreParallel` | `uint8_t` | 矢量核并行度（0=单 AIV，1=双 AIV） | `reg_base_tiling.cpp` |
| `AL1Pingpong` | `uint16_t` | AL1 缓冲数（1/2/4） | `reg_base_tiling.cpp:241`（`= A1BufferNum`） |
| `BL1Pingpong` | `uint16_t` | BL1 缓冲数（1/2/4） | `reg_base_tiling.cpp:242`（`= B1BufferNum`） |
| `nBubSize` / `kBubSize` | `uint64_t` | UB 子切分尺寸（影响 L1 搬运粒度） | `reg_base_tiling.cpp:194-195`（`SetBubTiling`） |
| `matmulTiling` | `TCubeTiling` | 立方体 tiling（见下表） | `reg_base_tiling.cpp:204-238`（`SetMatmulTiling`） |

`TCubeTiling` 内的 L1 字段（RegBase 路径）：

| 字段 | 含义 | RegBase 填法 |
|---|---|---|
| `stepKa` / `stepKb` | K 方向 L1 步长 | `= l1Param.stepKa / stepKb` |
| `depthA1` | AL1 深度 | `A1BufferNum * stepM * stepKa` |
| `depthB1` | BL1 深度 | `B1BufferNum * stepN * stepKb` |
| `shareL1Size` | 共享 L1 空间 | `stepN * baseN * biasDtypeSize`（bias 空间） |
| `iterateOrder` | M/N 遍历顺序 | `= l1Param.iterateOrder` |
| `dbL0A` / `dbL0B` | L0A/L0B 双缓冲 | 恒为 `DB_BUFFER`(2) |
| `dbL0C` | L0C 双缓冲 | `baseM*baseN*4*2 ≤ 256KB ? 2 : 1` |

### 13.2 Adaptive Split 路径（`WeightQuantBatchMatmulV2ASTilingDataParams`，行 45-62）

| 字段 | 类型 | 含义 | 设置位置 |
|---|---|---|---|
| `cubeNumBlocksM` / `cubeNumBlocksN` | `uint32_t` | M/N 方向分核数 | `adaptive_split_tiling.cpp` |
| `mainBlockL1Size` | `uint32_t` | 主块 L1 大小 | `adaptive_split_tiling.cpp` |
| `firstTailBlockL1Size` / `secondTailBlockL1Size` | `uint32_t` | 尾块 L1 大小（三段 N 切分） | `adaptive_split_tiling.cpp` |
| `aPreloadSize` | `uint32_t` | A 预加载元素数（0=不预加载） | `adaptive_split_tiling.cpp:793`（`SetPreLoad`） |
| `weightL2Cacheable` | `uint32_t` | weight 是否走 L2 缓存 | `adaptive_split_tiling.cpp` |
| `matmulTiling` | `TCubeTiling` | 立方体 tiling | `adaptive_split_tiling.cpp:202-246` |

AS 路径的 `TCubeTiling` L1 字段：`depthA1 = stepKa * DOUBLE_BUFFER_NUM`，`depthB1 = depthA1`，`shareL1Size = DOUBLE_BUFFER_NUM * baseN * sizeof(uint64_t)`（仅 INT8 输出，quantScale 空间）。

### 13.3 ASW / IterBatch 路径（`WeightQuantBatchMatmulV2ASWTilingDataParams`，行 87-95）

| 字段 | 类型 | 含义 | 设置位置 |
|---|---|---|---|
| `hasBias` | `uint32_t` | 是否有 bias（预留，当前 ASW 不支持 bias） | `iterbatch_tiling.cpp` / `adaptive_sliding_window_tiling.cpp` |
| `mTailTile` / `nTailTile` | `uint32_t` | M/N 尾块 tile 大小 | `adaptive_sliding_window_tiling.cpp` |
| `matmulTiling` | `TCubeTiling` | 立方体 tiling（含 `depthA1`/`depthB1`/`stepKa`/`stepKb`） | `CalL1TilingDepth` |
| `params` | `WeightQuantBatchMatmulV2BatchParams` | 多 batch 参数（batchA1-4/batchB1-4/batchC1-4） | `SetBatchParams` |

IterBatch 路径额外通过 `matmulTiling.BatchNum` 传递 `iterBatch`（单次 L1 打包的 batch 数），由 `CalcIterBatch` 计算。

### 13.4 旧版 Tiling 结构（`WeightQuantBatchMatmulV2TilingData`，行 99-159）

该结构为兼容旧版 tiling 保留，包含显式的 L1 尺寸字段（`mAL1Size`/`kAL1Size`/`nBL1Size`/`kBL1Size`，行 154-157）与 `AL1Pingpong`/`BL1Pingpong`（行 114-115）。新代码应使用上述路径专用结构。

---

## 14. 关键代码索引

### 14.1 Kernel 侧

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_kernel/arch35/tool_arch35.h` | 45 | `L1_SIZE = 512`（KB） |
| `op_kernel/arch35/tool_arch35.h` | 51 | `C0_SIZE_B8 = 32`（int8 立方体 C0） |
| `op_kernel/arch35/tool_arch35.h` | 54-59 | L1 跨核同步常量（`SYNC_AIV_AIC_FLAG=8`、`FLAG_ID_MAX=16` 等） |
| `op_kernel/arch35/cmct_convertor.h` | 140 | `TileShapeL1 = tuple<m,n,ka,kb>`（CMCT L1 tile 形状） |
| `op_kernel/arch35/cmct_convertor.h` | 415-421 | `MmadAPrefetchBAntiquantScmc`、`BlockPrologue`（CMCT 反量化与 L1 prologue 策略） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 435-436 | `L1_BUFFER_SIZE`、`L1_BUFFER_HALF_SIZE` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 438 | RegBase 路径局部 `SYNC_AIV_AIC_FLAG = 2`（覆盖全局 8） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 72-105 | `GetMaxAL1BufNum`、`GetMaxBubOutBufNum`（缓冲数决策） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 225-310 | `NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube`（L1 跨核同步实现，含双 flag 逻辑） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 478-512 | `InitL1Params`（AL1/BL1/BiasL1 尺寸计算） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 591-709 | `InitL1Buffer`（RegBase L1 布局，4-buffer 交错） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 803-844 | `CopyND2NZ`（A 矩阵 GM→L1 ND2NZ 转换） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1511-1578 | `CopyVecOut2L1`（B 矩阵 UB→L1，含 bank 冲突规避） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1596-1690 | `BL1ProcessNK1Vs1`/`BL1ProcessNK1VsN`（BL1 加载循环，含 NK 偏移） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1706-1760 | `BL1ProcessKN1Vs1`（KN 顺序 BL1 加载，含 4-buffer 运行时偏移） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1840-1869 | `GetAL1KNotFullloadNoReuse`（AL1 加载实现） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1871-1877 | `GetAL1`（AL1 加载驱动，包装 `GetAL1KNotFullloadNoReuse`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1879-1900 | `GetBL1KNotFullloadNoReuse`（BL1 加载实现，含跨核同步分派） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1902-1908 | `GetBL1`（BL1 加载驱动，包装 `GetBL1KNotFullloadNoReuse`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1910-1936 | `GetBiasL1`（bias GM→L1 搬运，仅首轮 K 迭代） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1941-2000 | `CopyUb2L1`（AIV 侧 BL1 驱动，含双 AIV 子核 N/K 切分） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h` | 39-60 | `Process`（RegBase 主循环：GetAL1→GetBL1→**GetBiasL1**→IterateMatmul→PostProcess） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 186-226 | `CopyAGmToL1SingleBuffer`（单缓冲全载辅助） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 228-270 | `CopyAAndBiasGmToL1`（A 与 bias 的 GM→L1 搬运） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 326-343 | `PreloadA`（A 预加载执行点） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 347-407 | `Init`（BasicBlock L1 四种布局） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 109-160 | `LaunchMatmul`（L1→L0→MMAD，含 AL1 ping/pong 选择） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 154 | `C0_SIZE`（int8→32，其他→16，用于 L1 NZ 偏移） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 596-646 | `WeightAntiQuantCompute`（UB→V→MTE3→L1 驱动） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 648-672 | `ComputeWeightHighBitL1Offset`（L1 写入偏移计算） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 74-94 | `Init`（WeightL1 空间分配） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 117-169 | `ComputeBasicBlockAivNdNkNzKn`（AIV 侧 L1 weight 写入循环，ND 转置/NZ） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 177-223 | `ComputeBasicBlockAivNdKn`（AIV 侧 L1 weight 写入循环，ND 非转置） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 228-247 | `ComputeBasicBlockAic`（AIC 侧 L1 读取与 MMAD 循环） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 286-328 | `SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv`（L1 跨核同步，双 flag） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | 72-124 | `Process`（多核 L1 三段 N 切分驱动） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 54-86 | `SetAivToAic<pipe>` 等（VCV 模板化双 flag 同步） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 105-123 | `Init`（VCV L1 布局：weightS8L1 + UB INT32 C） |
| `op_kernel/arch35/n_first/basic_block_config.h` | 29 | `WEIGHT_F16_UB_NZ_STRIDE = 65`（bank 冲突规避） |
| `op_kernel/arch35/n_first/basic_block_config.h` | 176-196 | `GetBufferConfig`（UB buffer 配置分派，影响 L1 搬运粒度） |
| `op_kernel/arch35/n_first/basic_block_config.h` | 203-221 | `GetVfConfig`（VF 标准处理长度，决定 UB→L1 分块） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | 70-152 | `CalcMmWithBatch`（IterBatch 多 batch matmul，`mm_.IterateBatch`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | 28 | `L0C_SIZE_256K = 256*1024` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | 104-106 | `nBatchOutNum`（L0C 可容纳 batch 数计算） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | 92-107 | `Init`（ASW 库托管 L1：`mm_.Init`，无自定义 L1 分配） |

### 14.2 Host 侧

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 28-37 | `BUFF_NUM_2/3/4`、`A16W4_MAX_BL1_SIZE_NZ` 等常量 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 42-56 | `PlatformParam`（含 `l1Size`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 66-74 | `L1TilingParam`（`stepKa`、`stepKb`、`A1BufferNum`、`B1BufferNum`、`iterateOrder`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 485-514 | `GetInvalidFlag`（L1 容量校验） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 516-550 | `GetL1Param`（缓冲数决策） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 557-604 | `DoL1Tiling`（L1 步长枚举，cache line 对齐） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 774-799 | `GetL1LoadSize`（L1 容量核算） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 818（L1 校验在 827） | `ValidateTilingResult`（最终 L1 容量校验） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 43,47-51 | `K_L1_SIZE`、`UB_SIZE_V100`、`A_L1_MAX_SIZE`、`L1_MAX_SIZE` 常量 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 202-246 | `SetDefaultMatmulTiling`（N-first L1 默认参数） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 431-478 | `OptimizeMatmulTiling`（A 全载判定与 baseK 放大） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 480-541 | `OptimizeMatmulTilingInA16W4Nz`（W4 NZ L1 专用优化） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 779-795 | `SetPreLoad`（A 预加载计算） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | 202-273 | `CalL1Tiling`+`CalL1TilingDepth`+`CalStepKs`（ASW L1 均分 A/B） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | 47-94 | `CalL1Tiling`（IterBatch L1 切分，调用 `CalL1TilingDepth`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | 96-122 | `CalcIterBatch`（IterBatch 多 batch L1 打包计算） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 34-39 | `L0A_SIZE_V100`、`L0C_SIZE_V100`、`CACHE_LINE_V100` 常量 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 98-101 | `PlatformParam` 填充（`l1Size` 来自 compileInfo） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 183-196 | `SetBubTiling`（UB 子切分，影响 L1 搬运粒度） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 198-244 | `SetMatmulTiling`（L1 字段组装：`depthA1/B1`、`shareL1Size`、`AL1Pingpong`） |

---

## 15. 设计要点总结

1. **512KB 核内私有**：L1（TSCM）每核 512KB，由软件通过 `LocalTensor<T>(TPosition::TSCM, offset, size)` 显式管理，无硬件自动替换。
2. **四类内容**：AL1（A 矩阵）、BL1（B/weight 反量化后或低比特）、BiasL1、quantScale（仅 INT8 输出）。
3. **路径差异**：
   - RegBase：最多 4 buffer（W4 NZ），交错布局规避 bank 冲突。
   - BasicBlock（N-first）：固定双缓冲，WeightL1 放 L1 两端，AL1 居中。
   - ASW：A/B 均分 L1 剩余空间，weight 以低比特形式存放（FixPipe 反量化）。
   - VCV：L1 存 INT8 weight，L0C 输出 INT32 到 UB（LCM）。
4. **缓冲数决策**：全载→单缓冲；非全载→双缓冲；W4 NZ→最多 4 缓冲。3 缓冲禁用（降级为 2）。
5. **Host 侧容量校验**：`GetL1LoadSize = AL1 + BL1 + BiasL1`，超 `platformParam_.l1Size` 则剪枝。
6. **L1 步长枚举**：`DoL1Tiling` 以 cache line（256B/128B）为粒度枚举 `(stepKa, stepKb)`，cube-bound 用 128B，mte2-bound 用 256B。
7. **A 预加载**：`mSize < 512` 且 A 总大小可放入所有核 L1 时，预加载 A 到单缓冲 AL1，后续复用。
8. **ND2NZ 转换**：A 矩阵从 GM ND 格式经 MTE2 硬件指令转为 L1 NZ 格式，`dstNzC0Stride = CeilAlign(nValue, 16)`。
9. **UB→L1 搬运**：反量化后的 weight 由 MTE3 从 UB 搬到 L1，`srcStride` 加 1 或按 buffer 数跳写规避 bank 冲突。
10. **跨核同步**：AIV 向 AIC 的 L1 写入通过 `CrossCoreSetFlag/WaitFlag` 同步，RegBase 用 flag 1/2，BasicBlock 用 flag 8/9，VCV 额外用 flag 3/4。
11. **双 flag 机制**：`FLAG_ID_MAX=16` 偏移有双重用途——(a) 双缓冲 ping/pong 区分（`bL1BufIdx` 选 flag 或 flag+16）；(b) 双 AIV 子核同步（同时 set/wait `flag` 与 `flag+16`，唤醒 AIV-0/AIV-1 两个子核）。BasicBlock 与 VCV 的 AIC→AIV 方向恒用双 flag；RegBase 在 4-bit/W8-per-Group 场景用双 flag。
12. **管道内同步**：L1 的 MTE2/MTE3 写入与 MTE1 读取通过 `HardEvent`（`MTE2_MTE1`、`MTE1_MTE2`、`MTE3_MTE1`、`MTE1_MTE3`）同步。
13. **`iterateOrder`**：决定 M/N 循环外层轴，被复用的张量在 L1 中用单缓冲，另一个做 ping-pong。
14. **bank 冲突规避**：4-buffer 交错布局（BL1 P0/P2 与 P1/P3 分居两半区）、`WEIGHT_F16_UB_NZ_STRIDE=65`、`srcStride` 加 1。
15. **L1 与 L2 的分工**：L1 是核内私有的软件管理缓冲，存放当前核所需的 A/B/bias 大块；L2 是所有核共享的硬件缓存，存放 weight 供多核复用。两者互补——A 用 L1（预加载）或 L1 ping-pong，weight 用 L2（`weightL2Cacheable`）。
16. **库托管 vs 软件自管**：RegBase / BasicBlock / VCV 路径由软件通过 `LocalTensor<T>(TPosition::TSCM, ...)` 显式分配 L1 并管理搬运；ASW / IterBatch 路径把 L1 管理完全委托给 `matmul::MatmulImpl`，kernel 无自定义 L1 分配，Host 计算的 `depthA1/depthB1/stepKa/stepKb` 仅通过 `TCubeTiling` 传给库。
17. **`depthA1/depthB1` 公式差异**：RegBase 路径 `depthA1 = A1BufferNum * stepM * stepKa`（含 stepM 与缓冲数），AS 路径 `depthA1 = stepKa * DOUBLE_BUFFER_NUM`（仅含缓冲数），ASW 路径 `depthA1 = leftL1Size/2 / sizeof(baseM*baseK block)`（按字节反推）。
18. **`shareL1Size` 双重含义**：RegBase 路径表示 bias 的 L1 占用（`hasBias` 时），AS 路径表示 quantScale 的 L1 占用（仅 INT8 输出），两者语义不同。
19. **IterBatch 多 batch L1 打包**：IterBatch 路径独有 `iterBatch` 概念（`CalcIterBatch`），将多个 batch 的 A/B tile 并排放入 L1，单次 `mm_.IterateBatch()` 同时计算多个 batch，ASW 无此特性。
20. **RegBase 主循环含 `GetBiasL1`**：`Process` 的 K 循环为 `GetAL1 → GetBL1 → GetBiasL1 → IterateMatmul → PostProcess`，`GetBiasL1` 仅在首轮 K 迭代执行，bias 的 HardEvent flag 偏移 `al1pingpong_` 避免与 AL1 冲突。

---

## 16. 调优建议

针对 arch35 上 L1 的使用，以下是从源码行为推导出的实践建议：

### 16.1 保证 L1 容量不超限

- 基本块求解器会自动枚举 `(stepKa, stepKb)` 并校验 `GetL1LoadSize ≤ l1Size`，无需手工干预。
- 若自定义 Tiling，确保 `baseM × stepKa × baseK × aByteSize × A1BufferNum + baseN × stepKb × baseK × aByteSize × B1BufferNum + biasSize ≤ 512KB`。
- 有 bias 或 INT8 输出时，L1 上限降为 496KB（预留 bias/quantScale）。

### 16.2 小 M 场景触发 A 预加载

- 当 `mSize < 512` 且 A 总大小可放入所有核 L1 时，`SetPreLoad` 自动触发（§7）。
- 预加载后 A 常驻 L1 单缓冲，省去重复 MTE2，同时腾出 L2 空间给 weight。
- 若 M 略大于 512 但 A 仍较小，可考虑上层图优化把 M 维拆分到 512 以下。

### 16.3 让 `iterateOrder` 自动选择

- `UpdateMte2DataSize` 在 A、B 均 K 全载时自动比较 orderM/orderN 的 MTE2 量，取较小者（§10）。
- 不要强行固定 `iterateOrder`——它依赖于 `stepKa/stepKb` 与 `singleM/singleN` 的具体值，手工指定可能破坏均衡。

### 16.4 W4 NZ 场景信任 4-buffer

- A16W4 NZ 路径的 4-buffer 交错布局（§3.2）已针对 bank 冲突优化，无需手工调整。
- 4 buffer 的代价是 BL1 单缓冲较小（≤ 96KB，`A16W4_MAX_BL1_SIZE_NZ`），但这正是为了换取更高的流水线并行度。

### 16.5 关注 ASW 路径的 L1 均分

- ASW 路径的 A/B 在 L1 中均分剩余空间（§5.1），`depthA1/B1 ≥ 2` 恒成立。
- 若 `baseM/N/K` 过大导致 `depthA1/B1` 仅为 2（最小值），说明 L1 接近满载，无法再增大基本块——此时应减小 `baseM/N/K` 或增加核数。

### 16.6 VCV 路径的 UB 复用

- VCV 路径的 `ubOutputS32Buffer_`（248KB UB）被复用为 INT32 C（立方体输出）与 weight INT8 输入（前 128KB）+ scale/bias（后 120KB）。
- 不要试图单独增大 weight UB 缓冲——这会挤压 INT32 C 的空间，限制 `nBatchOutNum`（L0C 能放下的 batch 数）。
