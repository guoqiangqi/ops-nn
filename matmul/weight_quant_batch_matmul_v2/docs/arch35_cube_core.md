# arch35 立方体核（Cube Core / AIC）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对**立方体核（Cube Core，又称 AIC，AI Cube Core）**的使用方式，包括 Cube 核在 arch35 处理器中的位置、Cube 核硬件参数与双子核结构、MMAD（Matrix Multiply-Accumulate）计算单元、Cube 核三条管道（MTE1 / MMAD / FIXP）与 HardEvent 同步、`MatmulImpl` 与 CMCT `BlockMmad` 两套 Cube 驱动库、五条 Cube Tiling 路径的核内驱动方式、AIC↔AIV 跨核同步机制、Cube 核三套任务比（`MIX_AIC_1_2` / `MIX_AIC_1_1` / `AIC_ONLY`）、Cube 核 L1 内存布局（4 种）、RegBase 多缓冲机制、`VecAntiQuantConfig` 模板定制、Cube 侧 `TCubeTiling` 参数，以及端到端的 Cube 核数据流。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`L1_SIZE = 512`、`C0_SIZE_B8 = 32`、`SYNC_AIV_AIC_FLAG = 8`、`SYNC_AIC_AIV_FLAG = 9`、`SYNC_MODE4 = 4`、`FLAG_ID_MAX = 16` 等公共常量
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：Cube 核任务比 `KERNEL_TYPE_MIX_AIC_1_2` / `MIX_AIC_1_1`、`SUB_ALGORITHM` 路径分派
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `BlockMmad`、`MmadAPrefetchBAntiquantScmc`、`SUB_BLOCK_NUM`、`TileShapeL0`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径 Cube 驱动（`SetTensorA/B`、`SetBias`、`SetOrgShape`、`SetTail`、`Iterate`、`GetTensorC`、`IterateMatmul`、`NotifyCube`/`WaitForVector` 跨核同步）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase Cube 主循环 `Process`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：BasicBlock / VCV 路径 Cube 侧驱动（`LaunchMatmul`：`SetTensorA/B/Bias`、`SetQuantScalar/Vector`、`Iterate`、`GetTensorC`，`PreloadA`、`CopyAAndBiasGmToL1`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIV/AIC 协调层，`ComputeBasicBlockAic`（MTE1→MMAD→FIXP 流水）、`SetAivToAic`/`WaitAicToAiv` 跨核同步
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：Cube 多核驱动，M/N 二维切分
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 INT8 Cube + L0C→UB(INT32) + Y 反量化
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW 路径 Cube 库托管（`mm_.SetTensorA/B`、`Iterate`、`GetTensorC`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` / `_iterbatch_block.h`：IterBatch 路径 Cube 库托管（`IterateBatch`、`SetBatchNum`、`L0C_SIZE_256K`、`nBatchOutNum`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`TCubeTiling matmulTiling`（Cube 全部字段）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：`WQBMMV2_SOC_SUPPORT_L0C_TO_OUT`、`WQBMMV2_SOC_SUPPORT_MMAD_S8S4`、`WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`、`__FIXED_POINT_ONLY_CUBE_TO_L0C__`、`KERNEL_TYPE_MIX_AIC_*` 模板选择
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`BLK_NUM_V100 = 32`、`L0A_SIZE_V100 = 64KB`、`L0C_SIZE_V100 = 256KB`、`UB_SIZE_V100 = 248KB`、`SetMatmulTiling`、`SetBlockDim(cubeNumBlocksM * cubeNumBlocksN)`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`PlatformParam.aicNum`、`ValidateTilingResult`、Cube 核数求解
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`SetDefaultMatmulTiling`、`OptimizeMatmulTiling`、Cube baseM/baseN/baseK 求解

---

## 1. 概述

### 1.1 Cube 核在 arch35 处理器中的位置

arch35（V100）是一颗 **AIC + AIV 异构混合** 的 NPU 芯片：每个 AI Core 包含一个**立方体核（AIC，AI Cube Core）**与若干**矢量核（AIV，AI Vector Core）**，二者共享 L1（TSCM）但拥有各自独立的执行管道与寄存器堆。Cube 核专司**密集矩阵乘（GEMM）**，是 `WeightQuantBatchMatmulV2` 这类 `y = x @ ANTIQUANT(weight) + bias` 算子的计算主体。

```
                    ┌──────────────────────── arch35 AI Core ────────────────────────┐
                    │                                                                  │
   GM (HBM) ──MTE2──▶ L2 Cache（全核共享）──MTE2──▶ L1 / TSCM（512KB，AIC/AIV 共享） │
                    │                                  ▲                ▲               │
                    │                                  │                │               │
                    │                      ┌───────────┴────┐  ┌────────┴────────┐      │
                    │                      │   AIC（Cube）   │  │   AIV（Vector）  │      │
                    │                      │  MTE1→MMAD→FIXP │  │  MTE2→V→MTE3    │      │
                    │                      │  L0A/L0B/L0C    │  │  UB / Vector Reg │      │
                    │                      │  双子核(SUB=2)  │  │  双子核(SUB=2)  │      │
                    │                      └─────────────────┘  └─────────────────┘      │
                    └──────────────────────────────────────────────────────────────────┘
```

> **关键特征**：Cube 核（AIC）与 Vector 核（AIV）是**物理独立的执行单元**，各自有独立的 PC、寄存器堆与管道，但**共享 L1（TSCM）**。二者通过 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 进行软件同步（见 §7）。Cube 核内最末级存储 L0A/L0B/L0C **为 AIC 私有**，AIV 无法访问。

### 1.2 Cube 核与 Vector 核的分工

在 `WeightQuantBatchMatmulV2` 的 VCV（Vector-Cube-Vector）流水线中，AIC 与 AIV 的分工如下：

| 角色 | 承担工作 | 涉及存储 | 关键管道 |
|---|---|---|---|
| **AIV（矢量核）** | weight 低比特→FP16/BF16 反量化、Y 反量化（VCV 路径 INT32→FP16）、quantScale 加载 | UB（Unified Buffer）、Vector Register | MTE2、V（Vector）、MTE3 |
| **AIC（立方体核）** | 矩阵乘 `x @ weight_antiquant`、bias 累加、（FixPipe 路径）硬件反量化、（int8 输出路径）输出量化 | L1、L0A、L0B、L0C | MTE1、MMAD、FIXP |

> **数据交接点**：AIV 在 UB 内完成 weight 反量化后，通过 **MTE3 管道**将结果写入 L1（`TPosition::TSCM`），AIC 通过 **MTE1 管道**从 L1 读入 L0A/L0B，再由 **MMAD** 完成乘加、**FIXP** 将 L0C 结果写回 GM 或 UB。L1 是 AIC 与 AIV 的唯一共享数据通路。

### 1.3 Cube 核在五条 Tiling 路径中的角色

| 路径 | Cube 反量化方式 | Cube 驱动方式 | Cube L0C 输出目标 | 任务比 | Cube 驱动 API |
|---|---|---|---|---|---|
| **RegBase**（`ANTI_REG_SCSC`） | 矢量核 UB 反量化 → MTE3 → L1 → MTE1 → L0B | `mmObj_`（MatmulImpl）显式驱动 | GM（FP16/BF16） | `MIX_AIC_1_2` | `SetTensorA/B`、`Iterate`、`GetTensorC` |
| **Adaptive Split / N-first**（CMCT） | 矢量核 UB 反量化 → MTE3 → L1 → MTE1 → L0B | `CubeCompute::LaunchMatmul` + CMCT `BlockMmad` | GM（FP16/BF16/INT8） | `MIX_AIC_1_2` | `SetTensorA/B`、`SetQuantScalar/Vector`、`Iterate` |
| **ASW**（`FixPipe` 硬件反量化） | FixPipe 硬件反量化（L0C→GM 阶段） | `mm_`（MatmulImpl）库托管 | GM（FP16/BF16） | `AIC_ONLY` | `SetTensorA/B`、`SetSingleShape`、`Iterate`、`GetTensorC` |
| **IterBatch**（`FixPipe` 硬件反量化） | FixPipe 硬件反量化（L0C→GM 阶段） | `mm_` 库托管，`IterateBatch` | GM（FP16/BF16） | `AIC_ONLY` | `SetTensorA/B`、`SetBatchNum`、`IterateBatch` |
| **VCV**（int8 cube + Y 反量化） | 矢量核 UB 反量化 INT8→L1→L0B | `CubeCompute::LaunchMatmul` 显式驱动 | **UB（INT32）** | `MIX_AIC_1_2` | `GetTensorC(yUb)` → `AntiQuantYWithKc` |

> **核心差异**：
> - **RegBase / N-first / VCV**：反量化在 AIV 完成，B 矩阵以 FP16/BF16（或 INT8）进入 L0B，MMAD 输出 FP32（或 INT32）到 L0C。任务比为 `MIX_AIC_1_2`，AIC 与 AIV 协同工作。
> - **ASW / IterBatch**：反量化由 **FixPipe 硬件**在 L0C→GM 阶段完成（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`），B 矩阵以低比特进入 L0B，MMAD 内部完成反量化与累加。任务比为 `AIC_ONLY`，**Cube 核独立运行，不配对 AIV**（`Process()` 中 `if ASCEND_IS_AIV { return; }`）。
> - **VCV**：L0C 输出 INT32 到 UB（`GetTensorC(yUb, 0, true)`），再由 AIV 做 Y 反量化（`AntiQuantYWithKc`），是唯一不直接写 GM 的 Cube 路径。

---

## 2. Cube 核硬件参数

### 2.1 Cube 核硬件建模常量

arch35 上与 Cube 核相关的硬件建模参数：

| 参数 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `BLK_NUM_V100` | 32 | 核 | `reg_base_tiling.cpp:33` | Cube 核总数（RegBase 路径可用核数上限） |
| `compileInfoPtr_->aicNum` | 平台下发 | 核 | compileInfo | Cube 核数（Adaptive Split / BasicBlock 路径用） |
| `L0A_SIZE_V100` | 64 | KB | `reg_base_tiling.cpp:34` | 每 Cube 核 L0A 容量 |
| `L0C_SIZE_V100` | 256 | KB | `reg_base_tiling.cpp:35` | 每 Cube 核 L0C 容量 |
| `L0C_SIZE_256K` | 256 × 1024 | Byte | `iterbatch_block.h:28` | IterBatch 路径 L0C 容量（独立常量，同 256KB） |
| `L1_SIZE` | 512 | KB | `tool_arch35.h:45` | 每核 L1（AIC/AIV 共享）总容量 |
| `UB_SIZE_V100` | 248 | KB | `reg_base_tiling.cpp:36` | AIV UB 容量（Cube 路径预算 UB 时用） |
| `SUB_BLOCK_NUM` | 2（arch35）/ 1（`__DAV_310R6__`） | 子核 | `cmct_convertor.h:389-393` | Cube 核双子核数 |
| `BLOCK_CUBE` | 16 | 元素 | `AscendC::BLOCK_CUBE` / `basic_block_table.h:33` | Cube 基本块粒度（NZ 格式 C0，FP16/BF16/INT8） |
| `C0_SIZE_B8` | 32 | 元素 | `tool_arch35.h:51` | INT8 立方体路径（S8S4/KCG）的 C0 |
| `MX_GROUPSIZE` | 32 | 元素 | `tool_arch35.h:48` | MX 反量化组大小 |
| `FREQUENCY_v100` | 1.6 | GHz | `reg_base_tiling.cpp:42` | Cube 核主频 |
| `HBM_BW_V100` | 1.6 | TB/s | `reg_base_tiling.cpp:43` | HBM 带宽 |
| `L2_BW_V100` | 5.4 | TB/s | `reg_base_tiling.cpp:44` | L2 带宽 |
| `CACHE_LINE_V100` | 256 | B | `reg_base_tiling.cpp:39` | L2 cache line |
| `MIN_CACHE_LINE_V100` | 128 | B | `reg_base_tiling.cpp:38` | 最小 cache line |

> **关于 L0B 容量**：arch35 上 L0A 与 L0B 容量相同（均 64KB），RegBase 路径中 `L0A_SIZE_V100` 同时用于 L0A 与 L0B 校验（`reg_base_tiling.cpp:100` 的 `PlatformParam` 中 `l0bSize` 复用 `L0A_SIZE_V100`），无独立 `L0B_SIZE_V100` 常量。

### 2.2 Cube 核双子核结构（`SUB_BLOCK_NUM`）

arch35 的 Cube 核内部包含**两个子核（sub-block）**，由 `cmct_convertor.h:389-393` 的 `SUB_BLOCK_NUM` 描述：

```cpp
struct ScmcKernel {
#if defined(__DAV_310R6__)
    static constexpr int SUB_BLOCK_NUM = 1;   // 310R6 单子核
#else
    static constexpr int SUB_BLOCK_NUM = 2;   // arch35 双子核
#endif
    ...
};
```

- **双子核并行**：每个 Cube 核的两个子核可并行执行 MMAD，理论吞吐翻倍。CMCT `BlockMmad` 通过 `MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>` 将 MMAD 工作分派到两个子核。
- **子核索引**：传统 `MatmulImpl` 路径通过 `mmObj_.SetSubBlockIdx(0)` 显式设置当前子核（`cube_compute.h:400`、`iterbatch.h:84`、`adaptive_sliding_window.h:106`），CMCT 路径由库内部统一调度。
- **AIV 同步对齐**：AIV 同样为双子核（`GetSubBlockIdx() ∈ {0, 1}`），BasicBlock 路径中两个 AIV 子核按 N 或 K 切分协同搬运 weight（`basic_block.h:140-142`、`194-195`），与 Cube 双子核一一对应。

> **`__DAV_310R6__` 例外**：310R6 平台 Cube 核为单子核（`SUB_BLOCK_NUM = 1`），C:V 任务比为 `MIX_AIC_1_1`（见 §6.2），BasicBlock 路径中 AIV 不做 N/K 二切分（`basic_block.h:128-138`、`182-188`）。

### 2.3 Cube 核平台参数结构（`PlatformParam`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:42-56` 定义了 Cube 核求解器的平台参数：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;        // Cube 核数
    int64_t ubSize;        // AIV UB（248KB）
    int64_t l1Size;        // L1 总容量（512KB，AIC/AIV 共享）
    int64_t l0aSize;       // 64KB
    int64_t l0bSize;       // 64KB（RegBase 路径复用 l0aSize）
    int64_t l0cSize;       // 256KB
    int64_t cacheLine;     // L2 cache line（256B）
    int64_t minCacheLine;  // 最小 cache line（128B）
    double frequency;      // Cube 核主频（1.6GHz）
    double hbmBW;          // HBM 带宽（1.6TB/s）
    double l2BW;           // L2 带宽（5.4TB/s）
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

Cube 核数通过 `SetBlockDim(tilingData_->cubeNumBlocksM * tilingData_->cubeNumBlocksN)` 下发（`reg_base_tiling.cpp:168`），即 Cube 核按 M×N 二维网格组织。

---

## 3. MMAD 计算单元

### 3.1 MMAD 的功能与数据流

**MMAD（Matrix Multiply-Accumulate）** 是 Cube 核的核心计算单元，位于 L0 之后，完成一次 `(baseM × baseK) × (baseK × baseN) → (baseM × baseN)` 的矩阵乘加：

```
L0A (A tile, baseM×baseK) ──┐
                            ├──▶ MMAD ──▶ L0C (C tile, baseM×baseN, 累加)
L0B (B tile, baseK×baseN) ──┘                    │
                                                 ▼
                                              FIXP ──▶ GM (C) / UB (C)
```

- **左操作数 A**：来自 L0A，即输入矩阵 `x`（FP16/BF16）的 L0 级 tile。
- **右操作数 B**：来自 L0B，即 weight 反量化后的 L0 级 tile（FP16/BF16，或 INT8）。
- **累加结果 C**：写入 L0C，FP32（浮点 MMAD）或 INT32（定点 MMAD），由 FIXP 写回。

> **MMAD 不可由开发者直接调用**：MMAD 指令由 `matmul::MatmulImpl` 或 CMCT `BlockMmad` 库内部发射，开发者通过 `mmObj_.Iterate(enPartialSum)` 触发一次 MMAD（库内部完成 L0A/L0B 读取、MMAD 发射、L0C 写入）。

### 3.2 MMAD 支持的数据类型

arch35 Cube 核的 MMAD 支持两类数据类型组合，由 tiling key 中的 `SOC_VERSION_TYPE` 标记：

| MMAD 类型 | A dtype | B dtype | C dtype | tiling key | 说明 |
|---|---|---|---|---|---|
| **浮点 MMAD** | FP16 / BF16 | FP16 / BF16 | FP32 | `WQBMMV2_SOC_SUPPORT_L0C_TO_OUT`（1）或 `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`（2） | 反量化在 AIV 完成，B 以 FP16/BF16 进 L0B |
| **定点 MMAD（S8S4）** | INT8 | INT8 | INT32 | `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`（3） | INT8×INT8→INT32，需配合 FixPipe 硬件反量化或 VCV Y 反量化 |

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:79-84`：

```cpp
#define WQBMMV2_SOC_RESERVERD 0
#define WQBMMV2_SOC_SUPPORT_L0C_TO_OUT 1     // 支持 L0C→GM 直出（浮点 MMAD）
#define WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16 2  // L1→L0B 支持 BF16
#define WQBMMV2_SOC_SUPPORT_MMAD_S8S4 3      // 支持 INT8×INT8 MMAD（S8S4 指令）
```

- **`WQBMMV2_SOC_SUPPORT_L0C_TO_OUT`**：RegBase 路径（`reg_base_tiling.cpp:127`）使用此值，标记 L0C 可直接写回 GM（FIXP 输出浮点）。
- **`WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`**：RegBase 路径非 910_55 平台（`reg_base_tiling.cpp:131`）使用，标记 L1→L0B 通路支持 BF16（反量化后 B 可为 BF16）。
- **`WQBMMV2_SOC_SUPPORT_MMAD_S8S4`**：IterBatch / ASW / VCV 路径使用（`iterbatch_tiling.cpp:217`），标记平台支持 INT8×INT8 MMAD（S8S4 指令），是 VCV 与 IterBatch 的硬件基础。

### 3.3 `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 编译开关

`weight_quant_batch_matmul_v2.cpp:30` 与 `73`：

```cpp
#if !defined(__DAV_310R6__) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
// ... RegBase / Adaptive Split / N-first / CMCT 浮点 MMAD 路径
#endif
```

- **`__FIXED_POINT_ONLY_CUBE_TO_L0C__`**：当平台**只支持定点（INT8）MMAD 且结果直接到 L0C**（不支持浮点 MMAD）时，禁用上述浮点路径，仅保留 INT8 Cube 路径（VCV / IterBatch / ASW）。
- 该开关同时出现在 `weight_quant_batch_matmul_v2_arch35_tiling_key.h:169`，控制 tiling key 的模板选择。

### 3.4 MMAD 单 tile 形状与容量约束

单次 MMAD 的 tile 形状由 `TCubeTiling` 的 `baseM / baseN / baseK` 决定，受 L0 容量约束（详见 `arch35_l0.md`）：

```
L0A 单 tile:  baseM × baseK × sizeof(xType) × dbL0A ≤ 64KB
L0B 单 tile:  baseN × baseK × sizeof(xType) × dbL0B ≤ 64KB
L0C 单 tile:  baseM × baseN × sizeof(C dtype) × dbL0C ≤ 256KB
```

Host 侧 `basic_block_table.h:28-33` 将 L0 容量换算为元素级上限常量，用于快速过滤：

| 常量 | 值 | 物理含义 |
|---|---|---|
| `BASE_MN_LIMIT` | 256×256 = 65536 | L0C 单 buffer MN 元素上限（256KB / 4B） |
| `BASE_MK_LIMIT` | 256×64 = 16384 | L0A/L0B 单 buffer MK 元素上限（64KB / 2B / 2 db） |
| `BASE_BLOCK_MAX` | 512 | baseM / baseN 最大取值 |
| `BLOCK_CUBE` | 16 | Cube 基本块粒度（baseM/baseN/baseK 须为其倍数） |
| `BASE_K_LIST` | {256, 128, 64, 32, 16} | 非 per-group 场景 baseK 可选档位 |

---

## 4. Cube 核管道与 HardEvent 同步

### 4.1 Cube 核三条管道

Cube 核内部有三条独立的执行管道，构成 `MTE1 → MMAD → FIXP` 流水：

| 管道 | 全称 | 功能 | 涉及存储 |
|---|---|---|---|
| **MTE1** | Memory Transfer Engine 1 | L1 → L0A / L1 → L0B 搬运 | L1（源）、L0A/L0B（目的） |
| **MMAD** | Matrix Multiply-Accumulate | L0A × L0B → L0C 矩阵乘加 | L0A/L0B（源）、L0C（目的） |
| **FIXP** | FixPipe | L0C → GM / L0C → UB 写回（含硬件反量化、量化、bias 累加） | L0C（源）、GM/UB（目的） |

> **流水线并行**：三条管道在库内部（`MatmulImpl` / `BlockMmad`）自动流水化——当 MMAD 在计算第 N 个 tile 时，MTE1 可同时搬运第 N+1 个 tile 到 L0A/L0B，FIXP 可同时写回第 N-1 个 tile 的 L0C 结果。L0A/L0B/L0C 的双缓冲（`dbL0A/dbL0B/dbL0C`）是流水化的前提。

### 4.2 Cube 核内 HardEvent

Cube 核内通过 `HardEvent` 进行管道间同步（`SetFlag<HardEvent::X_Y>` / `WaitFlag<HardEvent::X_Y>`）：

| HardEvent | 含义 | 典型用途 |
|---|---|---|
| `MTE1_MTE2` | L0A/L0B 读完（MTE1 完成）后可覆盖 L1（MTE2 可写） | `cube_compute.h:170、181`：AL1 双缓冲覆盖同步 |
| `MTE2_MTE1` | L1 写完（MTE2 完成）后可读入 L0（MTE1 可读） | `cube_compute.h:268-269`：A/bias GM→L1→L0 同步 |

`cube_compute.h:163-183` 的 `WaitMTE1ToMTE2` / `SetMTE1ToMTE2` 实现了 AL1 双缓冲的覆盖同步：

```cpp
__aicore__ inline void WaitMTE1ToMTE2(uint64_t cvLoopIdx)
{
    AscendC::TEventID tempEventIdsMte1ToMte2[DOUBLE_BUFFER_NUM] = {...};
    // 单 buffer 时保证了A一次全载不需要Wait，Double buffer 时首次使用不需要Wait
    if (al1DbNum_ > SINGLE_BUFFER_NUM && cvLoopIdx >= DOUBLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}
```

### 4.3 Cube 核 `ComputeBasicBlockAic` 流水

`basic_block.h:225-247` 的 `ComputeBasicBlockAic` 展示了 Cube 核内 `MTE1 → MMAD → FIXP` 流水的驱动方式：

```cpp
__aicore__ inline void ComputeBasicBlockAic(const BasicBlockOffsetParam& offsetParam)
{
    for (uint64_t kbL1Offset = 0; kbL1Offset < offsetParam.kSize;
         kbL1Offset += offsetParam.kbL1Size, cvLoopIdx_++) {
        uint64_t kbL1RealSize = ...;
        cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);                 // ① 等 L0A/L0B 读完可覆盖 L1
        cubeCompute_.CopyAAndBiasGmToL1(...);                    // ② MTE2: GM→L1 (A、bias)
        WaitAivToAic();                                          // ③ 等 AIV 反量化 weight 到 L1
        cubeCompute_.LaunchMatmul(...);                          // ④ MTE1+MMAD: L1→L0→MMAD（库内流水）
        cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);                  // ⑤ 设置 L0A/L0B 读完事件
        SetAicToAiv();                                           // ⑥ 通知 AIV 可写下一块 L1
    }
    cubeCompute_.GetTensorC(offsetParam);                        // ⑦ FIXP: L0C→GM
    cubeCompute_.ClearAFullLoadFlag();
}
```

- **步骤④ `LaunchMatmul`**（`cube_compute.h:109-160`）：一次调用完成 `SetOrgShape`、`SetTensorA`、`SetTensorB`、`SetBias`、`SetTail`、`SetQuantScalar/Vector`、`Iterate`。库内部发射 MTE1（L1→L0A/L0B）与 MMAD（L0A×L0B→L0C）指令并流水化。
- **步骤⑦ `GetTensorC`**（`cube_compute.h:409-416`）：触发 FIXP 将 L0C 累加结果写回 GM（`mmObj_.GetTensorC(yGlobal_[outOffset])`）。

---

## 5. Cube 核驱动库

arch35 上 Cube 核有两套驱动库，由路径决定：

### 5.1 `matmul::MatmulImpl`（传统库）

RegBase / BasicBlock / VCV / ASW / IterBatch 路径使用 `MatmulImpl`。其类型定义（`basic_block.h:60-63`）：

```cpp
using MMImpl = MatmulImpl<
    MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.aTrans>,  // A: L1 NZ
    MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.bTrans>,  // B: L1 NZ
    MatmulType<TPosition::GM, CubeFormat::ND, yType>,                           // C: GM ND
    MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>,                      // bias: L1 ND
    CFG_MDL>;                                                                    // 配置
```

- **`MatmulL1GmType`**（`tool_arch35.h:125-129`）：继承 `MatmulType` 但将 `srcPos = TPosition::GM`，表示源数据在 GM，由库内部完成 GM→L1→L0A/L0B 的全链路搬运（ASW / IterBatch 路径）。
- **`CFG_MDL`**：MatmulConfig，声明双缓冲、batch 模式等。各路径使用的配置：
  - RegBase / BasicBlock / VCV：`CFG_MDL`（标准双缓冲配置）
  - ASW：`MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG`（`adaptive_sliding_window.h:59`，不预加载 A，开启 unit flag）
  - IterBatch：`MM_CFG_MULTI_BATCH`（`weight_quant_batch_matmul_v2.cpp:68`，多 batch 输出）或 `MM_CFG_MULTI_BATCH_NO_BATCH_OUT`（`:71`，单 batch 输出）

Cube 核驱动 API（`matmul::MatmulImpl`）：

| API | 功能 | 调用位置 |
|---|---|---|
| `SetSubBlockIdx(idx)` | 设置当前 Cube 子核 | `cube_compute.h:400`、`iterbatch.h:84`、`adaptive_sliding_window.h:106` |
| `Init(tiling, pipe)` | 初始化 Cube 驱动 | `cube_compute.h:401`、`iterbatch.h:85` |
| `SetOrgShape(M, N, Ka, Kb, ...)` | 设置 A/B 全量形状（NZ 偏移计算用） | `cube_compute.h:114-117`、`reg_base_common.h:2095` |
| `SetTensorA(aL1, aTrans)` | 设置 A 的 L1 tile（库内 MTE1 送 L0A） | `cube_compute.h:131-140`、`reg_base_common.h:2041-2055` |
| `SetTensorB(bL1, bTrans)` | 设置 B 的 L1 tile（库内 MTE1 送 L0B） | `cube_compute.h:143`、`reg_base_common.h:2072-2085` |
| `SetBias(biasL1)` | 设置 bias（送 L0C 累加） | `cube_compute.h:146`、`reg_base_common.h:2099-2105` |
| `SetTail(m, n, k)` | 设置当前 tile 尾块实际尺寸 | `cube_compute.h:149`、`reg_base_common.h:2107` |
| `SetQuantScalar(v)` / `SetQuantVector(gm)` | 设置输出量化 scale（int8 输出路径） | `cube_compute.h:152-156`、`iterbatch.h:139-141` |
| `SetSingleShape(M, N, K)` | 设置单核形状（ASW 路径） | `adaptive_sliding_window.h:158` |
| `SetBatchNum(aNum, bNum)` | 设置 batch 数（IterBatch 路径） | `iterbatch.h:150` |
| `Iterate(enPartialSum)` | 触发一次 MMAD（`enPartialSum` 控制部分和累加） | `cube_compute.h:159`、`reg_base_common.h:2108`、`adaptive_sliding_window.h:221` |
| `IterateBatch(cGm, ...)` | 触发多 batch MMAD（IterBatch 路径） | `iterbatch.h:151` |
| `GetTensorC(cGm)` / `GetTensorC(cUb, 0, true)` | 触发 FIXP 写回 GM / UB | `cube_compute.h:414、422`、`adaptive_sliding_window.h:222` |

### 5.2 CMCT `BlockMmad`（新库）

Adaptive Split / N-first 路径使用 CMCT（Cube Matmul Compute Template）库，`cmct_convertor.h:415-424`：

```cpp
using DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>;  // A 预取 + B 反量化调度
using BlockMmad = BlockMmad<DispatchPolicyMmad, TileShapeL1, TileShapeL0,
                            AType, BType, CType, BiasType>;
using Kernel = KernelMatmulAPrefetchBAntiquant<ProblemShape, BlockMmad, BlockPrologue,
                                               BlockSchedulerTailResplitExpanded>;
```

- **`BlockMmad`**：CMCT 的 MMAD 块，内部管理 L0A/L0B/L0C 的双缓冲与 MTE1/MMAD/FIXP 流水，提供更细粒度的 `TileShapeL0 = tuple<m, n, k>`（`cmct_convertor.h:141`）控制。
- **`MmadAPrefetchBAntiquantScmc`**："A 预取 + B 反量化"调度策略，A 矩阵预加载常驻 L1，B 矩阵由 AIV 反量化后流入。
- **`BlockPrologue`**：B 矩阵反量化 prologue（AIV UB 内反量化后写入 L1），由 `ConfigBAntiquantScmc` 配置（`cmct_convertor.h:273-384`）。该模板有 4 种特化，按 weight 格式（NZ/ND）与反量化类型（PerChannel/PerGroup/MX）选择：

| 特化条件 | `UB_OUT_BUF_NUM` | `VF_N` | `VF_K` | 说明 |
|---|---|---|---|---|
| NZ + PerChannel | 4 | 64 | 256 | NZ 格式 PerChannel 反量化 |
| NZ + PerGroup（INT4） | 2 | 32 | 512 | NZ 格式 PerGroup 反量化 |
| ND + PerChannel/PerTensor | 2 | 64/256 | 256/64 | ND 格式，bTrans 决定 vfN/vfK |
| ND + MX | 2 | 64/256 | 256/64 | ND 格式 MX 反量化，含 scale after cast |
| NZ + MX | 4 | `32*KB_ELEM/ubMte2InnerSize` | `ubMte2InnerSize` | NZ 格式 MX 反量化 |

- **`BlockSchedulerTailResplitExpanded`**：Cube 多核调度器，支持尾块重切分。

> **CMCT 与 MatmulImpl 的关系**：CMCT 是更新的 matmul 计算模板库，提供更细粒度的 `TileShapeL0` 控制与 prologue 策略。Adaptive Split / N-first 路径在 `weight_quant_batch_matmul_v2.cpp:164-170` 通过 `InvokeKernel` 分派到 CMCT，而 RegBase / VCV / ASW / IterBatch 仍使用传统 `MatmulImpl`。

### 5.3 两套库的对比

| 维度 | `MatmulImpl` | CMCT `BlockMmad` |
|---|---|---|
| 路径 | RegBase / BasicBlock / VCV / ASW / IterBatch | Adaptive Split / N-first |
| L0 tile 控制 | 通过 `TCubeTiling`（baseM/baseN/baseK/dbL0*） | 额外支持 `TileShapeL0 = tuple<m,n,k>` |
| 反量化 prologue | kernel 自管（AIV UB→L1） | `BlockPrologue` 库内托管 |
| 多核调度 | kernel 自管（`BasicBlockController`） | `BlockSchedulerTailResplitExpanded` 库内托管 |
| 子核调度 | `mmObj_.SetSubBlockIdx(0)` | `MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>` |
| 入口 | `op.Process()` | `Kernel op; op(kernelParams);`（`cmct_convertor.h:462-463`） |

---

## 6. Cube 核任务分派与核数

### 6.1 Cube 核任务比（`KERNEL_TYPE_MIX_AIC_*` / `AIC_ONLY`）

arch35 上 Cube 核与 Vector 核的任务比由 `KERNEL_TASK_TYPE_DEFAULT` 或 tiling key 中的 `ASCENDC_TPL_KERNEL_TYPE_SEL` 指定。**三套编译分支**对应三种任务比：

| 任务比 | 含义 | 适用路径 | 定义位置 |
|---|---|---|---|
| `KERNEL_TYPE_MIX_AIC_1_2` | 1 AIC : 2 AIV | arch35 浮点 MMAD 主路径（RegBase / Adaptive Split / N-first / CMCT / Custom Backward） | `weight_quant_batch_matmul_v2.cpp:154` |
| `KERNEL_TYPE_MIX_AIC_1_1` | 1 AIC : 1 AIV | `__DAV_310R6__`（910_55）路径 | `weight_quant_batch_matmul_v2.cpp:180` |
| `AIC_ONLY` | 仅 AIC（无 AIV 配对） | `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 定点路径（ASW / IterBatch） | `arch35_tiling_key.h:591`（`ASCENDC_TPL_AIC_ONLY`） |

```cpp
// 分支1: arch35 浮点 MMAD 主路径（!__DAV_310R6__ && !__FIXED_POINT_ONLY_CUBE_TO_L0C__）
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);   // weight_quant_batch_matmul_v2.cpp:154

// 分支2: DAV_310R6 路径
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);   // weight_quant_batch_matmul_v2.cpp:180

// 分支3: __FIXED_POINT_ONLY_CUBE_TO_L0C__ 定点路径（ASW / IterBatch）
// 无 KERNEL_TASK_TYPE_DEFAULT 调用，由 tiling key 的 ASCENDC_TPL_AIC_ONLY 指定
```

> **关键区别**：
> - **`MIX_AIC_1_2`（浮点路径）**：1 个 Cube 核配 2 个 Vector 核。AIV 负责 weight 反量化，通过 L1 与 AIC 交接。BasicBlock 路径中两个 AIV 子核（`GetSubBlockIdx() ∈ {0, 1}`）按 N 或 K 切分协同搬运 weight（`basic_block.h:140-142`），喂给 1 个 AIC 的 Cube 流水。
> - **`AIC_ONLY`（定点路径）**：ASW / IterBatch 路径**不配对 AIV**，Cube 核独立运行。`Process()` 中 `if ASCEND_IS_AIV { return; }` 直接跳过 AIV（`adaptive_sliding_window.h:100-102、135-137`、`iterbatch.h:78-80、113-115`）。反量化由 FixPipe 硬件在 Cube 核 L0C→GM 阶段完成，无需 AIV 协助。
> - **`MIX_AIC_1_1`（310R6）**：C:V 为 1:1，AIV 不做二切分（`basic_block.h:182-188` 的 `kMte2BaseSize = offsetParam.kbL1Size`）。

> **`__CUBE_S8S4_S4S4__` 编译开关**：ASW / IterBatch 路径的头文件包含由 `#if __CUBE_S8S4_S4S4__` 控制（`weight_quant_batch_matmul_v2.cpp:58-61`），仅当平台支持 S8S4/S4S4 定点 MMAD 指令时编译。

### 6.2 Cube 核 `SUB_ALGORITHM` 路径分派

`weight_quant_batch_matmul_v2.cpp:139-176` 根据 `SUB_ALGORITHM` 分派 Cube 核执行路径：

```cpp
template <int SOC_VERSION_TYPE, ..., int SUB_ALGORITHM, ...>
__global__ __aicore__ void weight_quant_batch_matmul_v2(...)
{
    ...
    if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ANTI_REG_SCSC) {
        INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(..., WeightQuantBatchMatmulV2RegBaseKernel, ...);
    } else if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT ||
                         SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK) {
        InvokeKernel<...>(KERNEL_PARAMS);   // CMCT
    } else if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_CUSTOM_BACKWARD_COMPATIBLE) {
        INVOKE_WEIGHT_QUANT_BMM_OP_IMPL(..., WeightQuantBatchMatmulV2CustomWeightNzKernel, ...);
    }
    ...
}
```

| `SUB_ALGORITHM` | 路径 | Cube Kernel 类 | 入口 |
|---|---|---|---|
| `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC`（5） | RegBase | `WeightQuantBatchMatmulV2RegBaseKernel` | `reg_base.h::Process` |
| `WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT`（2）/ `N_FIRST_BASIC_BLOCK`（3） | CMCT Adaptive Split | `InvokeKernel` → `ScmcKernel` | `cmct_convertor.h:462` |
| `WQBMMV2_SUB_ALGO_ASW`（4） | ASW | `WeightQuantBatchMatmulV2ASWKernel` | `adaptive_sliding_window.h::Process` |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH`（6）/ `ITERATE_BATCH_NO_BATCH_OUT`（8） | IterBatch | `WeightQuantBatchMatmulV2IterBatchKernel` | `iterbatch.h::Process` |
| （VCV） | VCV（int8 cube） | `WeightQuantVcvMatmulBasicBlock` | `vcv_basic_block.h::ComputeBasicBlockNzKn` |

### 6.3 Cube 核多核切分

Cube 核按 M×N 二维网格组织，由 Host 侧 Tiling 求解 `cubeNumBlocksM × cubeNumBlocksN`：

- **RegBase**（`reg_base_tiling.cpp:201-202、168`）：`cubeNumBlocksM/N` 由 BasicBlock 求解器决定，`SetBlockDim(cubeNumBlocksM * cubeNumBlocksN)`。
- **BasicBlock / Adaptive Split**（`basic_block_controller.h:68-69`）：`mDimIdx_ = curBlockIdx_ / cubeNumBlocksN`，`nDimIdx_ = curBlockIdx_ % cubeNumBlocksN`，每个 Cube 核负责一组 (mDim, nDim) tile。
- **ASW**（`adaptive_sliding_window.h:151-163`）：按 `round` 轮次调度，每轮每个 Cube 核处理一个 `(mIndex, nIndex)` tile，尾轮支持 `mTailTile × nTailTile` 重切分。
- **IterBatch**（`iterbatch.h:111-132`）：Cube 核按 batch 轮询，`mainLoopPerCoreBatchNum` 控制每核每轮 batch 数。

> **AIV 核数对齐**：AIV 的 `curBlockIdx_` 需除以 `GetTaskRation()` 才能对齐到 Cube 核索引（`basic_block_controller.h:52-54`），因为 1:2 任务比下 AIV 总数是 AIC 的 2 倍。

### 6.4 BasicBlock 路径的三段 N 切分

`basic_block_controller.h:92-121` 的 `Process` 在 N 方向采用**三段切分**策略，将 N 维 tile 分为主块、第一段尾块、第二段尾块：

```cpp
// 第1段：主块（mainBlock），每块大小 mainBlockL1Size
for (mainBasicBlockIdx = nDimIdx_; mainBasicBlockIdx < tiling_->mainBlockCount;
     mainBasicBlockIdx += tiling_->cubeNumBlocksN) { ... }

// 第2段：第一段尾块（firstTailBlock），每块大小 firstTailBlockL1Size
for (tailBasicBlockIdx = nDimIdx_; tailBasicBlockIdx < tiling_->firstTailBlockCount;
     tailBasicBlockIdx += tiling_->cubeNumBlocksN) { ... }

// 第3段：第二段尾块（secondTailBlock），每块大小 secondTailBlockL1Size
for (; tailBasicBlockIdx < totalTailBlockCount; tailBasicBlockIdx += tiling_->cubeNumBlocksN) { ... }
```

- **主块（`mainBlockCount × mainBlockL1Size`）**：N 方向的主体部分，使用标准 `baseN` 大小的 tile。
- **第一段尾块（`firstTailBlockCount × firstTailBlockL1Size`）**：主块之后的中间粒度尾块。
- **第二段尾块（`secondTailBlockCount × secondTailBlockL1Size`）**：最末的细粒度尾块，处理 N 方向剩余部分。

> **三段切分的目的**：在 N 方向无法被 `baseN` 整除时，通过两段不同粒度的尾块减少尾块浪费，提高 Cube 核利用率与 L1 带宽效率。

### 6.5 ASW 路径的滑动窗口调度

`asw_block.h:77` 定义 `WINDOW_LEN = 4`，ASW 路径采用**滑动窗口**多核调度策略：

- **轮次调度（`round`）**：`ComputeBasicOptiLoop`（`adaptive_sliding_window.h:149-164`）按 `roundIndex` 遍历，每轮通过 `UpdateBasicIndex` / `UpdateBlockParams` 计算当前 Cube 核处理的 `(mIndex, nIndex)` tile。
- **`SetSingleShape`**：ASW 路径独有 API，每轮设置当前 Cube 核的单核 M/N 形状（`adaptive_sliding_window.h:158`），支持尾轮 `mTailTile × nTailTile` 重切分。
- **多 batch 支持**：`ComputeBmmOptiLoop`（`adaptive_sliding_window.h:167-205`）支持 4 维 batch 嵌套循环（b1/b2/b3/b4），每层 batch 独立计算 GM 偏移。

---

## 7. AIC↔AIV 跨核同步

### 7.1 跨核同步常量

`tool_arch35.h:53-59` 定义了 AIC↔AIV 跨核同步常量：

```cpp
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 8;            // AIV→AIC 主同步 flag
static constexpr uint64_t SYNC_AIC_AIV_FLAG = 9;            // AIC→AIV 主同步 flag
static constexpr uint64_t SYNC_AIC_FIX_AIV_VF_FLAG = 3;     // AIC FIXP→AIV V Y 反量化同步（VCV）
static constexpr uint64_t SYNC_AIV_MTE3_AIC_FIX_FLAG = 4;   // AIV MTE3→AIC FIXP 同步（VCV）
static constexpr uint64_t SYNC_MODE4 = 4;                   // 跨核同步模式 4
static constexpr uint64_t FLAG_ID_MAX = 16;                 // flag id 上限（双 flag 扩展用）
```

- **`SYNC_MODE4`**：跨核同步模式 4，配合 `CrossCoreSetFlag<SYNC_MODE4, PIPE_*>` 使用。
- **`FLAG_ID_MAX = 16`**：用于"双 flag"机制——`flag + FLAG_ID_MAX` 作为第二套 flag，实现 ping-pong 双缓冲的独立同步（如 `flag=8` 与 `flag=8+16=24` 分别同步两块 buffer）。

### 7.2 BasicBlock 路径的跨核同步

`basic_block.h:287-328` 实现了 BasicBlock 路径的 AIV↔AIC 双 flag 同步：

| 方向 | API | flag | 管道 | 含义 |
|---|---|---|---|---|
| AIV→AIC | `SetAivToAic()` | `SYNC_AIC_AIV_FLAG`（9） | AIV `PIPE_MTE3` | AIV 完成 weight 反量化并 MTE3 写入 L1 |
| AIC←AIV | `WaitAivToAic()` | `SYNC_AIC_AIV_FLAG`（9）+ `FLAG_ID_MAX` | AIC `PIPE_MTE1` | AIC 等 AIV 的 weight 就绪 |
| AIC→AIV | `SetAicToAiv()` | `SYNC_AIV_AIC_FLAG`（8）+ `FLAG_ID_MAX` | AIC `PIPE_MTE1` | AIC 完成 L1→L0 读取，L1 可覆盖 |
| AIV←AIC | `WaitAicToAiv()` | `SYNC_AIV_AIC_FLAG`（8） | AIV `PIPE_MTE3` | AIV 等 AIC 释放 L1 |

```cpp
__aicore__ inline void SetAivToAic()
{
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG);
}

__aicore__ inline void WaitAivToAic()
{
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // 双 flag
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);
}
```

> **双 flag 机制**：`WaitAivToAic` 同时 wait `SYNC_AIC_AIV_FLAG` 与 `SYNC_AIC_AIV_FLAG + FLAG_ID_MAX`，对应两块 L1 weight buffer 的独立就绪信号，实现 ping-pong 流水。310R6 单子核只需单 flag。

### 7.3 RegBase 路径的跨核同步

RegBase 路径在 `reg_base_common.h:225-316` 实现了更复杂的跨核同步（支持 1/2/4 buffer）：

| 方法 | 方向 | flag | 说明 |
|---|---|---|---|
| `NotifyCube()` | AIV→AIC | `1` | AIV 通知 AIC weight 就绪 |
| `WaitForVector(bL1BufIdx)` | AIC←AIV | `1` 或 `1 + FLAG_ID_MAX` | AIC 等 AIV 的 BL1 buffer 就绪（按 bufIdx 选 flag） |
| `NotifyVector(bL1BufIdx)` | AIC→AIV | `SYNC_AIV_AIC_FLAG`（8）或 `8 + FLAG_ID_MAX` | AIC 通知 AIV BL1 可覆盖 |
| `WaitForCube()` | AIV←AIC | `SYNC_AIV_AIC_FLAG`（8） | AIV 等 AIC 释放 BL1 |
| `EndWaitForCube()` | AIV←AIC | `SYNC_AIV_AIC_FLAG`（8）多次 | 收尾时按 `bl1pingpong_`（1/2/4）多次 wait |

> **RegBase 局部覆盖**：RegBase 路径在 `reg_base_common.h:438` 局部重定义了 `SYNC_AIV_AIC_FLAG = 2`（覆盖 `tool_arch35.h` 的 8），与 BasicBlock 路径的全局值不同（详见 `arch35_l1.md` §11.3）。

### 7.4 VCV 路径的跨核同步

VCV 路径（`vcv_basic_block.h:54-86`）使用模板化的双 flag 同步，额外引入 `PIPE_FIX` 与 `PIPE_V` 管道（用于 L0C INT32 → Y 反量化移交）：

| 方向 | flag | 管道 | 含义 |
|---|---|---|---|
| AIV MTE3 → AIC FIXP | `SYNC_AIV_MTE3_AIC_FIX_FLAG`（4） | AIV `PIPE_MTE3` | AIV 完成 weight INT8 反量化写入 L1 |
| AIC FIXP → AIV V | `SYNC_AIC_FIX_AIV_VF_FLAG`（3） | AIC `PIPE_FIX` | AIC 完成 L0C→UB(INT32) 写入，可做 Y 反量化 |
| AIV MTE3 → AIC MTE1 | `SYNC_AIV_AIC_FLAG`（8） | AIV `PIPE_MTE3` | AIV 完成 weight 就绪（同 BasicBlock） |
| AIC MTE1 → AIV MTE3 | `SYNC_AIC_AIV_FLAG`（9） | AIC `PIPE_MTE1` | AIC 完成 L1→L0 读取（同 BasicBlock） |

```cpp
// VCV 路径 Cube 侧（vcv_basic_block.h:178-186）
if (cvLoopIdx_ > 0) {
    WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 等 AIV weight 就绪
    cubeCompute_.GetTensorC(ubOutputS32Buffer_);           // FIXP: L0C→UB(INT32)
    SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);      // 通知 AIV 可 Y 反量化
    cubeCompute_.ClearAFullLoadFlag();
}
```

---

## 8. Cube 核 `TCubeTiling` 参数

`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` 各路径 TilingData 均嵌入 `AscendC::tiling::TCubeTiling matmulTiling`，携带 Cube 核驱动所需的全部参数：

### 8.1 Cube 形状与切分字段

| 字段 | 含义 | Cube 相关性 |
|---|---|---|
| `M` / `N` / `Ka` / `Kb` | 全量 M/N/K（A 的 K 为 Ka，B 的 K 为 Kb） | Cube 核 GM 偏移计算、`SetOrgShape` |
| `singleCoreM / singleCoreN / singleCoreK` | 单 Cube 核 M/N/K 总量 | Cube 核外层循环次数 = `CeilDiv(singleCoreM, baseM)` 等 |
| `usedCoreNum` | 使用的 Cube 核数 | ASW / IterBatch 路径核数 |
| `cubeNumBlocksM / cubeNumBlocksN` | Cube 核 M/N 维度数 | RegBase / BasicBlock 路径核数 = `cubeNumBlocksM × cubeNumBlocksN` |

### 8.2 Cube L0 tile 字段

| 字段 | 含义 | Cube 相关性 |
|---|---|---|
| `baseM` | L0A/L0C 的 M 维基本块大小 | 决定单次 MMAD 的 M 维 |
| `baseN` | L0B/L0C 的 N 维基本块大小 | 决定单次 MMAD 的 N 维 |
| `baseK` | L0A/L0B 的 K 维基本块大小 | 决定单次 MMAD 的 K 维，受 L0A/L0B 容量约束 |
| `dbL0A` / `dbL0B` / `dbL0C` | L0A/L0B/L0C 双缓冲开关（1: off, 2: on） | L0 流水化前提 |

### 8.3 Cube L1 步进与迭代字段

| 字段 | 含义 | Cube 相关性 |
|---|---|---|
| `stepM` / `stepN` | L1 在 M/N 方向的步进数 | Cube 在 L1 M/N 块内迭代 `stepM/stepN` 次 |
| `stepKa` / `stepKb` | AL1/BL1 在 K 方向的步进数 | L0A/L0B 从一个 L1 tile 内取 `stepKa/stepKb` 次 `baseK` |
| `depthA1` / `depthB1` | AL1/BL1 总 K 深度 | L0A/L0B 在 L1 缓冲内的可迭代深度 |
| `iterateOrder` | L0C 外层迭代顺序（0: ORDER_M，1: ORDER_N） | 决定 L0C 写回 GM 的 M/N 遍历顺序 |
| `isBias` | 是否有 bias | bias 通过 `SetBias` 进入 L0C 累加 |
| `shareL0CSize` | L0C 共享空间大小（Byte） | Adaptive Split int8 路径 bias/quantScale 在 L0C 预留 |
| `shareL1Size` | L1 共享空间大小（Byte） | int8 输出路径专用 |
| `BatchNum` | 单次 IterateBatch 的 batch 数 | IterBatch 路径 NBatchOut 优化 |

### 8.4 Cube 字段的 Host 侧设置

RegBase 路径在 `reg_base_tiling.cpp:198-244` 的 `SetMatmulTiling` 中填充 Cube 字段：

```cpp
tilingData_->matmulTiling.baseM = tilingRes.basicBlock.baseM;
tilingData_->matmulTiling.baseN = tilingRes.basicBlock.baseN;
tilingData_->matmulTiling.baseK = tilingRes.basicBlock.baseK;
tilingData_->matmulTiling.dbL0A = DB_BUFFER;       // 恒定双缓冲
tilingData_->matmulTiling.dbL0B = DB_BUFFER;       // 恒定双缓冲
int32_t dbL0C = tilingRes.basicBlock.baseM * tilingRes.basicBlock.baseN * sizeof(float) * DB_BUFFER <=
                        L0C_SIZE_V100 ? DB_BUFFER : 1;   // L0C 按容量动态决策
tilingData_->matmulTiling.dbL0C = dbL0C;
tilingData_->matmulTiling.iterateOrder = tilingRes.l1Param.iterateOrder;
tilingData_->matmulTiling.shareL0CSize = 0;        // RegBase 不用 L0C 共享
```

---

## 9. Cube 核端到端数据流

### 9.1 BasicBlock / Adaptive Split 路径（浮点 MMAD）

```
GM(x, FP16) ──MTE2──▶ L1(AL1) ──MTE1──▶ L0A ──┐
                                                ├──▶ MMAD ──▶ L0C(FP32) ──FIXP──▶ GM(y, FP16/BF16)
GM(weight, INT4/8) ──MTE2──▶ UB ──V(反量化)──▶ UB(FP16) ──MTE3──▶ L1(BL1) ──MTE1──▶ L0B ──┘
                                                                        ▲
                                                              AIV↔AIC 跨核同步
```

1. AIV 从 GM 读取低比特 weight 到 UB（MTE2），在 UB 内反量化为 FP16/BF16（V 管道）。
2. AIV 将反量化后的 weight 通过 MTE3 写入 L1（BL1），`SetAivToAic` 通知 AIC。
3. AIC 从 GM 读取 x 到 L1（AL1）（MTE2），`WaitAivToAic` 后 `LaunchMatmul`。
4. 库内部：MTE1 将 AL1→L0A、BL1→L0B，MMAD 完成 `L0A × L0B → L0C(FP32)`。
5. `GetTensorC` 触发 FIXP 将 L0C 写回 GM（`yGlobal_[outOffset]`）。

### 9.2 VCV 路径（定点 MMAD + Y 反量化）

```
GM(x, FP16) ──MTE2──▶ L1(AL1) ──MTE1──▶ L0A(FP16) ──┐
                                                      ├──▶ MMAD ──▶ L0C(INT32) ──FIXP──▶ UB(INT32)
GM(weight, INT8) ──MTE2──▶ UB ──V(反量化)──▶ UB(INT8) ──MTE3──▶ L1(BL1) ──MTE1──▶ L0B(INT8) ──┘
                                                                                              │
GM(scale/bias) ──MTE2──▶ UB ───────────────────────────────────────────────────▶ V(Y反量化) ──▶ GM(y, FP16)
```

1. AIV 将 INT8 weight 反量化为 INT8（KCG 路径，scale 为 FP16），MTE3 写入 L1（BL1）。
2. AIC `LaunchMatmul`：MTE1 将 AL1→L0A(FP16)、BL1→L0B(INT8)，MMAD 完成 `FP16 × INT8 → INT32`（S8S4 指令）。
3. `GetTensorC(ubOutputS32Buffer_, 0, true)` 触发 FIXP 将 L0C(INT32) 写入 UB（`TPosition::VECIN`）。
4. AIV `AntiQuantYWithKc` 在寄存器内完成 INT32→FP32→FP16 的 Y 反量化，`CopyYUbToGm` 写回 GM。

> **VCV 路径的 MatmulImpl 特殊配置**（`vcv_basic_block.h:89-93`）：
> - **C 的 TPosition 为 `VECIN`**（而非 `GM`）：L0C 结果通过 FIXP 写入 UB（`TPosition::LCM`），而非 GM。
> - **C 的 CubeFormat 为 `ND_ALIGN`**：INT32 结果在 UB 中按对齐格式存放。
> - **bias 类型为 `int32_t`**：与 L0C 的 INT32 累加结果匹配。
> - **`WQBmmCustomPolicy`**：VCV 路径使用自定义的 MatmulPolicy，覆盖默认的 L0C 输出行为。
> - **UB 共享**：`ubOutputS32Buffer_`（248KB，`TPosition::LCM`）同时被 AIC 的 FIXP 写入和 AIV 的 Y 反量化读取，通过 `SYNC_AIC_FIX_AIV_VF_FLAG`（3）同步。
> - **AIV 切 M**：Y 反量化阶段，两个 AIV 子核按 M 方向二切分（`vcv_basic_block.h:159-162`），各自处理一半的 M。

### 9.3 ASW / IterBatch 路径（FixPipe 硬件反量化）

```
GM(x) ──MTE2──▶ L1(AL1) ──MTE1──▶ L0A ──┐
                                        ├──▶ MMAD ──▶ L0C ──FixPipe(硬件反量化+bias+quant)──▶ GM(y)
GM(weight, 低比特) ──MTE2──▶ L1(BL1) ──MTE1──▶ L0B ──┘
GM(scale/bias) ──────────────────────────────▶ L0C 共享区（shareL0CSize）
```

1. 低比特 weight 直接进入 L1（BL1），**不经 AIV 反量化**。
2. AIC `mm_.Iterate`：MTE1 将 AL1→L0A、BL1→L0B，MMAD 完成乘加。
3. `mm_.GetTensorC(cGm)` 触发 FixPipe，**硬件在 L0C→GM 阶段完成反量化**（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）、bias 累加、（int8 输出时）量化。
4. IterBatch 路径额外用 `IterateBatch` 一次发射多 batch MMAD，利用 L0C 256KB 容纳多 batch INT32 结果（`nBatchOutNum`，`iterbatch_block.h:104-106`）。

> **`nBatchOutNum` 计算**（`iterbatch_block.h:104-106`）：
> ```cpp
> params_.nBatchOutNum = Min(L0C_SIZE_256K / (baseM * baseN * dbL0C * sizeof(int32_t)),
>                            static_cast<uint64_t>(tilingData_->matmulTiling.BatchNum));
> ```
> 即 L0C 容量（256KB）除以单 batch INT32 结果大小，取 min 与总 batch 数。`nBatchOutNum` 决定一次 `IterateBatch` 可输出的最大 batch 数，减少 FIXP 写回 GM 的次数。
>
> **IterBatch 的 batch 广播**（`iterbatch_block.h:123-164`）：支持 A/B 矩阵在 batch1~batch4 四个维度上的广播（`A_NEED_BROADCAST` / `B_NEED_BROADCAST`），通过 `GetBatchInfo`（`iterbatch_block.h:166-191`）动态计算 `batchANum` / `batchBNum`，`SetBatchNum(aNum, bNum)` 传入 MMAD。

---

## 10. Cube 核寄存器与 VF 配置

### 10.1 Cube 核 L1 内存布局（4 种布局）

`cube_compute.h:351-362` 的 `Init` 注释详细描述了 Cube 核 L1（512KB）的 4 种内存布局，根据输出数据类型、bias 有无动态选择：

**布局 1：`yType == int8_t`（int8 输出，需 quantScale 预留）**
```
L1 (0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(120KB) | AL1_P1(120KB) | Bias_P1(4KB) | WeightL1_P1(128KB) | quantScale(8KB)
```
- A 可用空间：`504KB - 2 × (WeightL1 + Bias)`，即 `504 * KB_UNIT - DOUBLE_BUFFER_NUM * aF16L1Offset`

**布局 2：有 bias（非 int8 输出）**
```
L1 (0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(124KB) | AL1_P1(124KB) | Bias_P1(4KB) | WeightL1_P1(128KB)
```
- A 可用空间：`512KB - 2 × (WeightL1 + Bias)`，即 `L1_SIZE * KB_UNIT - DOUBLE_BUFFER_NUM * aF16L1Offset`

**布局 3：无 bias、非 int8 输出（默认）**
```
L1 (0~512KB): WeightL1_P0(128KB) | AL1_P0(128KB) | AL1_P1(128KB) | WeightL1_P1(128KB)
```
- A 可用空间：`256KB - WeightL1`，即 `256 * KB_UNIT - weightL1Space`

> **WeightL1 空间**：`weightL1Space = baseN × stepKb × baseK`（`basic_block.h:79`），即 weight 在 L1 中的单块大小。A 矩阵和 weight 矩阵在 L1 中以 ping-pong 双缓冲方式共存，A 跳过 `WeightL1_P0 + Bias_P0` 的偏移后开始存放（`aF16L1Offset = weightL1Space + biasL1Space`）。

### 10.2 Cube 核 `al1DbNum_` 决策与全载机制

`cube_compute.h:391-399` 根据 tiling 决定 Cube 核 AL1 双缓冲策略：

```cpp
// 1. stepKa <= stepKb：当前限制 baseM 最大值，A 矩阵 <=128KB，固定走 db 分支
// 2. stepKa > stepKb：m 小 k 大场景，走全载分支
// 3. gmm 场景：不知道真实 m，保守走 db 分支
if (matmulTiling->stepKa > matmulTiling->stepKb) {
    al1DbNum_ = SINGLE_BUFFER_NUM;   // 全载
} else {
    al1DbNum_ = DOUBLE_BUFFER_NUM;   // 双缓冲
}
```

- **全载（`SINGLE_BUFFER_NUM`）**：A 矩阵一次性全部载入 L1，无需 ping-pong。`CheckMaxSpace`（`cube_compute.h:100-107`）判断是否可全载。
- **双缓冲（`DOUBLE_BUFFER_NUM`）**：A 矩阵在 L1 中保留两份 tile，一份供 MTE1 读入 L0A，另一份供 MTE2 覆盖写入。

#### 全载判定（`CheckMaxSpace`）

`cube_compute.h:100-107` 的 `CheckMaxSpace` 判断 A 矩阵是否可全载到 L1 单 buffer：

```cpp
uint64_t maxSpace = aL1MaxHalfCount_ * param.kbL1Size * CeilAlign(param.mL1Size, BLOCK_CUBE);
if (param.kbL1Size > 0 && param.kSize % param.kbL1Size == 0 && !wqmmConfig.aTrans && maxSpace <= aF16L1DbOffset_) {
    return maxSpace;  // 可全载
}
return 0;  // 不可全载
```

- **全载条件**：K 方向整除（无尾块）、A 不转置、A 矩阵一半的数据量 ≤ 单 buffer 容量。
- **全载时的 Nd2Nz 双 buffer 预载**：`CopyAGmToL1SingleBuffer`（`cube_compute.h:186-226`）在全载场景下一次性将 A 矩阵分成两半，分别写入 L1 的 ping/pong buffer（`aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_]` 与 `aF16L1_[((cvLoopIdx+1) & 1) * aF16L1DbOffset_]`），后续迭代通过 `SetTensorA` 的偏移计算（`cube_compute.h:131-134`）从正确的 buffer 位置读取，无需再次 MTE2 搬运。

> **全载偏移计算**（`cube_compute.h:122-134`）：
> ```
> L1A: |0|2|4|      |1|3|
>      |A0:0~128KB  |A1:128KB~256KB|
> 第5块（block=5）→ A1中偏移3 → 块内偏移 = m × (3 × kbL1Size)
> k = (kbOffset / kbL1Size) / 2 × kbL1Size
> ```

### 10.3 Cube 核 `PreloadA`（A 预加载）

`cube_compute.h:325-343` 的 `PreloadA` 在 Cube 核 Init 阶段预加载 A 矩阵到 L1：

```cpp
__aicore__ inline void PreloadA(uint64_t aPreloadSize, ...)
{
    uint64_t xOffset = GetBlockIdx() * aPreloadSize;
    uint64_t xSizeLimit = matmulTiling->M * matmulTiling->Ka;
    if (aPreloadSize == 0 || xOffset >= xSizeLimit) { return; }
    DataCopyPad(perloadBuffer, xGlobal_[xOffset], param, extParams);
    PipeBarrier<PIPE_MTE2>();
}
```

- **预加载常驻**：A 预加载后常驻 L1，后续迭代不再从 GM 读取 A，减少 MTE2 带宽压力。
- **CMCT 等价**：CMCT 路径通过 `MmadAPrefetchBAntiquantScmc`（"A Prefetch"）实现等价的 A 预取策略。

### 10.4 Cube 核 VF 配置（`VfConfig`）

`basic_block_config.h:203-221` 的 `GetVfConfig` 根据 weight 格式与转置决定 Cube 核每次 MMAD 对应的 AIV 反量化粒度（`vfNStandardLen` / `vfKStandardLen`）：

| weight 格式 | bTrans | vfN | vfK |
|---|---|---|---|
| ND | true | 64 | 256 |
| ND | false | 256 | 64 |
| NZ | false（MX） | `32 * KB_ELEM<half> / ubMte2InnerSize` | `ubMte2InnerSize` |
| NZ | false（INT8） | 64 | 512 |
| NZ | false（FP16） | 64 | 256 |

> **C:V 协同**：`vfN × vfK` 是 AIV 一次反量化产出的 weight tile 大小，须与 Cube 核单次 MMAD 的 `baseN × baseK` 匹配（通过 `vecCubeNRatio` / `vecCubeKRatio` 调整，见 `arch35_tiling_data.h:126-129`）。

### 10.5 RegBase 路径多缓冲机制（`MAX_AL1_BUF_NUM` / `MAX_BL1_BUF_NUM`）

RegBase 路径根据 weight 数据类型与格式，支持 2~4 buffer 的多缓冲策略，由编译期常量决定：

**AL1 buffer 数量（`MAX_AL1_BUF_NUM`，`reg_base_common.h:72-81`）**：

| weight 类型 | weightNz | `MAX_AL1_BUF_NUM` | 说明 |
|---|---|---|---|
| INT4 / FP4 | true（NZ） | 4 | W4 NZ 场景 AL1 最多 4 buffer |
| INT4 / FP4 / INT8 | false（ND） | 2 | W4 ND / W8 场景 AL1 最多 2 buffer |

**BL1 buffer 数量（`MAX_BL1_BUF_NUM`，`reg_base_common.h:83-105`）**：

| weight 类型 | weightNz | bTrans | antiQuantType | `MAX_BL1_BUF_NUM` | 说明 |
|---|---|---|---|---|---|
| INT4 / FP4 | NZ | — | — | 4 | W4 NZ 场景 UB/L1 输出 buffer 最多 4 |
| INT4 / FP4 | ND | — | — | 2 | W4 ND 场景最多 2 |
| INT8 | ND | — | PER_GROUP | 2 | A16W8 ND per-Group 最多 2 |
| INT8 | ND | true | 非 PER_GROUP | 2 | W8 转置场景最多 2 |
| INT8 | ND | false | 非 PER_GROUP | 4 | W8 非转置场景最多 4 |

> **多缓冲与跨核同步配合**：`InitSync`（`reg_base_common.h:2143-2210`）根据 `bl1pingpong_`（1/2/4）初始化对应数量的 `NotifyVector` 与 `MTE1_MTE2` event。`EndWaitForCube`（`reg_base_common.h:286-316`）在收尾时按 `bl1pingpong_` 多次 `WaitForCube()` 消耗遗留的同步信号，防止遗留到下一个算子。

### 10.6 `VecAntiQuantConfig` 模板定制（`TEMPLATE_CUSTOM`）

`weight_quant_batch_matmul_v2.cpp:74-85` 定义了 7 种 `VecAntiQuantConfig`，由 tiling key 的 `TEMPLATE_CUSTOM` 字段选择，控制 AIV 的 MTE2 搬运粒度与 buffer 数量：

| `TEMPLATE_CUSTOM` | 值 | `ubMte2InnerSize` | `ubMte2BufNum` | 典型场景 |
|---|---|---|---|---|
| `MTE2_INNER_SIZE_512_BUF_NUM_2` | 0 | 512 | 2 | 默认浮点路径 |
| `MTE2_INNER_SIZE_512_BUF_NUM_4` | 1 | 512 | 4 | 大 batch 浮点 |
| `MTE2_INNER_SIZE_1024_BUF_NUM_2` | 2 | 1024 | 2 | 大 K 浮点 |
| `MTE2_INNER_SIZE_256_BUF_NUM_4` | 3 | 256 | 4 | 小 K 浮点 |
| `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 4 | 512 | 2/4 | W8 时 buf=4，其余 buf=2 |
| `MTE2_INNER_SIZE_256_BUF_NUM_2` | 5 | 256 | 2 | 小 K 310R6 |
| `MTE2_INNER_SIZE_1024_BUF_NUM_4` | 6 | 1024 | 4 | 大 K 大 batch |

CMCT 路径的 `InvokeKernel`（`cmct_convertor.h:467-491`）同样从 `TEMPLATE_CUSTOM` 推导 `UB_MTE2_INNER_SIZE` 与 `UB_MTE2_BUF_NUM`，传入 `ScmcKernel` 模板。

---

## 11. Cube 核路径选择与 tiling key

### 11.1 Cube 路径选择优先级

Host 侧 `op_host/op_tiling/arch35/` 下各路径注册了 `REGISTER_TILING_TEMPLATE_WITH_ARCH`，带优先级：

| 路径 | 类 | 优先级 | arch | 能力判断 |
|---|---|---|---|---|
| RegBase | `WeightQuantBatchMatmulV2RegBase` | `ANTI_REG_PRIORITY = 8` | `DAV_3510` | `IsCapable()`：仅 per-group、INT4/FP4/INT8 weight、非 int8 y |
| Adaptive Split | `WeightQuantBatchMatmulV2AdaptiveSplit` | — | `DAV_3510` | N-first 默认路径 |
| ASW | `WeightQuantBatchMatmulV2ASW` | — | `DAV_3510` | FixPipe 硬件反量化路径 |
| IterBatch | `WeightQuantBatchMatmulV2IterBatch` | — | `DAV_3510` | 多 batch 场景 |

### 11.2 Cube tiling key 与 SOC 类型

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:79-84` 的 `SOC_VERSION_TYPE` 编码 Cube 核能力：

| `SOC_VERSION_TYPE` | 值 | Cube 能力 | 典型路径 |
|---|---|---|---|
| `WQBMMV2_SOC_RESERVERD` | 0 | 保留 | — |
| `WQBMMV2_SOC_SUPPORT_L0C_TO_OUT` | 1 | L0C→GM 直出（浮点 MMAD） | RegBase（910_55） |
| `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16` | 2 | L1→L0B 支持 BF16 | RegBase（非 910_55） |
| `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` | 3 | INT8×INT8 MMAD（S8S4） | ASW / IterBatch / VCV |
| `WQBMMV2_SOC_ASCEND910_55` | 5 | 910_55 平台 | DAV_310R6 路径 |

### 11.3 Cube `ALGORITHM` 与 `SUB_ALGORITHM`

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:88-100`：

```cpp
#define WQBMMV2_ALGO_VECTOR_ANTIQUANT 0     // 矢量核反量化（Cube 做浮点 MMAD）
#define WQBMMV2_ALGO_MULTI_SCALE_DEQUANT 1  // 多 scale 反量化
#define WQBMMV2_ALGO_FIXPIPE_ANTIQUANT 2    // FixPipe 硬件反量化（Cube 做定点 MMAD + 硬件反量化）

#define WQBMMV2_SUB_ALGO_ANTI_REG_SCSC 5            // RegBase
#define WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT 2     // Adaptive Split
#define WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK 3      // BasicBlock
#define WQBMMV2_SUB_ALGO_ASW 4                      // ASW
#define WQBMMV2_SUB_ALGO_ITERATE_BATCH 6            // IterBatch
#define WQBMMV2_SUB_ALGO_ITERATE_BATCH_NO_BATCH_OUT 8
```

- **`ALGORITHM = VECTOR_ANTIQUANT`**（0）：反量化在 AIV 完成，Cube 做浮点 MMAD（RegBase / Adaptive Split / N-first / VCV）。
- **`ALGORITHM = FIXPIPE_ANTIQUANT`**（2）：反量化由 FixPipe 硬件在 Cube 核 L0C→GM 阶段完成（ASW / IterBatch）。

---

## 12. 总结

### 12.1 Cube 核使用的核心要点

1. **Cube 核（AIC）专司 GEMM**：arch35 上每个 AI Core 含 1 个 AIC + 2 个 AIV（`MIX_AIC_1_2`），AIC 内部有 MTE1/MMAD/FIXP 三条管道与 L0A/L0B/L0C 三级私有存储。
2. **三套任务比**：浮点 MMAD 路径用 `MIX_AIC_1_2`（1 AIC : 2 AIV），310R6 用 `MIX_AIC_1_1`，定点 FixPipe 路径（ASW / IterBatch）用 `AIC_ONLY`（无 AIV 配对，Cube 独立运行）。
3. **双子核并行**：arch35 Cube 核含 2 个子核（`SUB_BLOCK_NUM = 2`），CMCT 通过 `MmadAPrefetchBAntiquantScmc<2>` 调度，传统库通过 `SetSubBlockIdx` 设置。
4. **MMAD 由库托管**：开发者通过 `MatmulImpl` 或 CMCT `BlockMmad` 的 `SetTensorA/B`、`Iterate`、`GetTensorC` 等 API 间接驱动，库内部发射 MTE1/MMAD/FIXP 指令并流水化。
5. **两类 MMAD**：浮点 MMAD（FP16/BF16→FP32，`SOC_SUPPORT_L0C_TO_OUT/L1_TO_BT_BF16`）与定点 MMAD（INT8×INT8→INT32，`SOC_SUPPORT_MMAD_S8S4`），由 `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 开关切换。
6. **五条 Cube 路径**：RegBase（自管 L0/L1，浮点）、Adaptive Split/N-first（CMCT，浮点）、ASW（库托管，FixPipe 硬件反量化，AIC_ONLY）、IterBatch（库托管，多 batch，AIC_ONLY）、VCV（自管，INT8 Cube + L0C→UB）。
7. **AIC↔AIV 跨核同步**：通过 `CrossCoreSetFlag<SYNC_MODE4, PIPE_*>` / `CrossCoreWaitFlag` 与 `SYNC_AIV_AIC_FLAG=8` / `SYNC_AIC_AIV_FLAG=9` 等 flag 实现，双 flag 机制（`flag + FLAG_ID_MAX`）支持 ping-pong。
8. **Cube 核数二维网格**：`cubeNumBlocksM × cubeNumBlocksN`，每个 Cube 核负责一组 (mDim, nDim) tile，AIV 核数需除以 `GetTaskRation()` 对齐。
9. **L1 内存布局动态化**：根据 int8 输出 / bias 有无，L1 有 4 种布局（`cube_compute.h:351-362`），A 矩阵空间在 WeightL1 + Bias 之后分配。
10. **多缓冲策略**：RegBase 路径支持 2~4 buffer 的 AL1/BL1 多缓冲（`MAX_AL1_BUF_NUM` / `MAX_BL1_BUF_NUM`），由 weight 类型与格式决定。

### 12.2 Cube 核与其他层级的协作

| 层级/单元 | 与 Cube 核的关系 |
|---|---|
| **AIV（矢量核）** | 1:2 配对，AIV 负责 weight 反量化与 Y 反量化，通过 L1 与 AIC 交接数据，跨核同步 |
| **L1（TSCM）** | AIC/AIV 共享，AIC 的 MTE1 从 L1 读 A/B 到 L0A/L0B，AIV 的 MTE3 写反量化 weight 到 L1 |
| **L0A/L0B/L0C** | AIC 私有，L0A/L0B 供 MMAD 读取，L0C 存累加结果，由库托管 |
| **GM（HBM）** | A 的源、C 的目的；AIC 通过 MTE2 读 GM→L1，FIXP 写 L0C→GM |
| **UB** | AIC 私有 UB 不可访问；VCV 路径 L0C→UB(INT32) 后由 AIV 接管 Y 反量化 |
| **寄存器** | Cube 核有独立寄存器堆；VCV 的 Y 反量化在 AIV 寄存器中完成（`AntiQuantYB32`） |

### 12.3 关键文件索引

| 关注点 | 文件:行号 |
|---|---|
| Cube 核任务比 | `weight_quant_batch_matmul_v2.cpp:154`（`MIX_AIC_1_2`）、`:180`（`MIX_AIC_1_1`）、`arch35_tiling_key.h:591`（`AIC_ONLY`） |
| `__CUBE_S8S4_S4S4__` 编译开关 | `weight_quant_batch_matmul_v2.cpp:58-61`（ASW / IterBatch 头文件包含） |
| Cube 核双子核 | `cmct_convertor.h:389-393`（`SUB_BLOCK_NUM`） |
| Cube 核硬件常量 | `reg_base_tiling.cpp:33-44`（`BLK_NUM_V100`、`L0A/L0C_SIZE_V100`、`FREQUENCY_v100`） |
| MMAD 数据类型 tiling key | `arch35_tiling_key.h:79-84`（`SOC_SUPPORT_L0C_TO_OUT`、`SOC_SUPPORT_MMAD_S8S4`） |
| `__FIXED_POINT_ONLY_CUBE_TO_L0C__` | `weight_quant_batch_matmul_v2.cpp:30、73、96、153`、`arch35_tiling_key.h:169` |
| Cube 路径分派 | `weight_quant_batch_matmul_v2.cpp:159-176`（`SUB_ALGORITHM`） |
| RegBase Cube 驱动 | `reg_base_common.h:2025-2121`（`SetTensorA/B`、`IterateMatmul`、`GetTensorC`）、`reg_base.h:39-60`（`Process`） |
| RegBase 多缓冲 | `reg_base_common.h:72-105`（`GetMaxAL1BufNum`、`GetMaxBubOutBufNum`）、`:2143-2210`（`InitSync`）、`:286-316`（`EndWaitForCube`） |
| BasicBlock Cube 驱动 | `cube_compute.h:109-160`（`LaunchMatmul`）、`:409-422`（`GetTensorC`）、`basic_block.h:225-247`（`ComputeBasicBlockAic`） |
| Cube L1 内存布局 | `cube_compute.h:351-362`（4 种布局注释）、`:364-383`（布局分配逻辑） |
| Cube 全载判定 | `cube_compute.h:100-107`（`CheckMaxSpace`）、`:186-226`（`CopyAGmToL1SingleBuffer`） |
| VCV INT8 Cube + L0C→UB | `vcv_basic_block.h:89-94`（`VECIN`/`ND_ALIGN`/`WQBmmCustomPolicy`）、`:178-250`（`ComputeBasicBlockNzKn`） |
| ASW Cube 库托管 | `adaptive_sliding_window.h:207-223`（`SetTensorA/B`、`Iterate`、`GetTensorC`）、`:158`（`SetSingleShape`） |
| ASW 滑动窗口调度 | `asw_block.h:77`（`WINDOW_LEN=4`）、`adaptive_sliding_window.h:149-164`（`ComputeBasicOptiLoop`） |
| IterBatch Cube 库托管 | `iterbatch.h:134-154`（`IterateBatch`）、`iterbatch_block.h:104-106`（`nBatchOutNum`）、`:123-191`（batch 广播） |
| CMCT `BlockMmad` | `cmct_convertor.h:415-424`（`BlockMmad`、`MmadAPrefetchBAntiquantScmc`、`Kernel`） |
| CMCT `ConfigBAntiquantScmc` | `cmct_convertor.h:273-384`（4 种特化：NZ PerChannel / NZ PerGroup / ND / ND MX） |
| `VecAntiQuantConfig` 模板定制 | `weight_quant_batch_matmul_v2.cpp:74-85`（7 种配置）、`arch35_tiling_key.h:102-109`（`TEMPLATE_CUSTOM` 值） |
| Cube 跨核同步常量 | `tool_arch35.h:53-59`（`SYNC_AIV_AIC_FLAG=8`、`SYNC_AIC_AIV_FLAG=9`、`FLAG_ID_MAX=16`） |
| BasicBlock 跨核同步 | `basic_block.h:287-328`（`SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv`） |
| RegBase 跨核同步 | `reg_base_common.h:225-316`（`NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`） |
| VCV 跨核同步 | `vcv_basic_block.h:54-86`（模板化 `SetAivToAic<pipe>`/`WaitAicToAiv<pipe>`） |
| Cube `TCubeTiling` 字段 | `arch35_tiling_data.h:40-41、61、92`（各路径 `matmulTiling`） |
| Cube `SetMatmulTiling` | `reg_base_tiling.cpp:198-244`、`adaptive_split_tiling.cpp:202-246`、`adaptive_sliding_window_tiling.cpp:319-332` |
| Cube 多核切分 | `basic_block_controller.h:68-69、92-121`（三段 N 切分）、`adaptive_sliding_window.h:151-163`、`iterbatch.h:111-132` |
| Cube `PreloadA` | `cube_compute.h:325-343`、CMCT `MmadAPrefetchBAntiquantScmc` |
| Cube `al1DbNum_` 决策 | `cube_compute.h:391-399` |
| Cube VF 配置 | `basic_block_config.h:203-221`（`GetVfConfig`）、`:91-196`（`GetBufferConfig` / UB 布局） |
| Cube 平台参数 | `basic_block_tiling.h:42-56`（`PlatformParam`）、`reg_base_tiling.cpp:98-101` |
| Cube 核数设置 | `reg_base_tiling.cpp:168`（`SetBlockDim`）、`basic_block_controller.h:52-54`（AIV 对齐） |

---

> **配套文档**：
> - [`arch35_l0.md`](arch35_l0.md)：Cube 核 L0A/L0B/L0C 缓存详细介绍
> - [`arch35_l1.md`](arch35_l1.md)：Cube/AIV 共享 L1（TSCM）缓存详细介绍
> - [`arch35_l2_cache.md`](arch35_l2_cache.md)：L2 Cache 详细介绍
> - [`arch35_registers.md`](arch35_registers.md)：寄存器详细介绍
> - [`arch35_tiling.md`](arch35_tiling.md)：Tiling 策略详细介绍
