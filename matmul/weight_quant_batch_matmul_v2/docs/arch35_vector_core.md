# arch35 矢量核（Vector Core / AIV）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对**矢量核（Vector Core，又称 AIV，AI Vector Core）**的使用方式，包括 AIV 核在 arch35 处理器中的位置、AIV 核硬件参数与双子核结构、Unified Buffer（UB）与 Vector Register 寄存器堆、AIV 核三条管道（MTE2 / V / MTE3）与 HardEvent 同步、MicroAPI 编程模型（`RegTensor` / `MaskReg` / `AddrReg`）、AIV 的 UB 内存布局（5 种）、AIV 驱动类（`BasicBlockLibVectorAntiQuantCompute` 及其 `UpdateGlobalAddr`/`CopyGmToUb`/`WeightAntiQuantCompute`/`ComputeWeightHighBitL1Offset` 内部流水、RegBase AIV 侧、VCV `vecCompute_`、Custom WeightNz `ProcessVector`）、AIV 多核组织（1:2 任务比、双子核 N/K 切分）、AIV↔AIC 跨核同步机制（双 flag 与四 flag）、AIV 反量化计算（W8/W4 ND/NZ、MX、PerTensor/PerChannel/PerGroup）、GM→UB 2D 搬运机制（`DataCopyPad2D`/`GetKBUnit`）、L1 weight 双缓冲（`weightF16L1DbOffset_`）、MX scale 的 E8M0→BF16/FP16 位级转换巧思（`Interleave`+`ShiftRights`）、FP8 奇偶位置拆分（`TRAIT_0`/`TRAIT_2`+`Or`）、S8S4/KCG INT4→FP16→INT8 两步 cast、VCV 路径 Y 反量化、`VecAntiQuantConfig` 模板定制、CMCT `BlockPrologue` 库内托管路径，以及端到端的 AIV 核数据流。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`L1_SIZE = 512`、`VEC_MAX_ELEM_B16`、`MX_GROUPSIZE = 32`、`C0_SIZE_B8 = 32`、`SYNC_AIV_AIC_FLAG = 8`、`SYNC_AIC_AIV_FLAG = 9`、`SYNC_AIC_FIX_AIV_VF_FLAG = 3`、`SYNC_AIV_MTE3_AIC_FIX_FLAG = 4`、`SYNC_MODE4 = 4`、`FLAG_ID_MAX = 16` 等公共常量
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：AIV 任务比 `KERNEL_TYPE_MIX_AIC_1_2` / `MIX_AIC_1_1`、`VecAntiQuantConfig` 7 种配置、`SUB_ALGORITHM` 路径分派
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`：AIV 反量化微核（W8/W4 ND/NZ PerGroup，`AntiquantW8PerGroupNK`、`AntiquantPerGroupKN`、`AntiquantW4Pergroup32/64/128/256NK`、`AntiquantW4PergroupGt128NKCase1/2`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：BasicBlock/VCV 路径 AIV 驱动（`BasicBlockLibVectorAntiQuantCompute`：`CopyGmToUb`、`WeightAntiQuantCompute`、`WeightHighBitUbToL1`、`AntiQuantYWithKc`、`CopyYUbToGm`、`CopyKcScaleBiasGmToUb`、`WaitVToMTE2`/`SetVToMTE2`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIV/AIC 协调层，`ComputeBasicBlockAivNdNkNzKn` / `ComputeBasicBlockAivNdKn`、`SetAivToAic`/`WaitAicToAiv` 跨核同步
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：AIV 多核驱动，`curBlockIdx_ / GetTaskRation()` 对齐、三段 N 切分
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 AIV 侧（INT8 反量化 + Y 反量化），`IterateNzKnWithKAiv`、`ubOutputS32Buffer_`、模板化双 flag 同步
> - `op_kernel/arch35/n_first/basic_block_config.h`：AIV UB 缓冲配置（`UbBufferInfo`、`GetBufferConfig` 5 种、`GetVfConfig`、`VecAntiQuantConfig`、`WEIGHT_F16_UB_NZ_STRIDE = 65`）
> - `op_kernel/arch35/n_first/basic_block_vf_nd.h`：ND 格式反量化微核（FP8/INT8/INT4 NK/KN）
> - `op_kernel/arch35/n_first/basic_block_vf_nz.h`：NZ 格式反量化微核（INT4/S8S4，`AntiQuantInt4NzKnVf`）
> - `op_kernel/arch35/n_first/basic_block_vf_mx.h`：MX（FP4+E8M0）反量化微核（`MxKnScaleVf`、`MxNkScaleVf`、`MxKnWeightVf`、`MxNkWeightVf`、`Fp4Nz`）
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：Y 输出反量化微核（`AntiQuantYB32`，VCV 路径 INT32→FP16/BF16）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径 AIV 侧（`InitUbBuffer`、`CopyInWeight`、`CopyInScaleOffset`、`AntiQuantCompute`、`CopyVecOut2L1`、`BL1Process*`、`VectorProcess`、`NotifyCube`/`WaitForCube`/`NotifyVector`/`WaitForVector` 跨核同步、`MAX_AL1_BUF_NUM`/`MAX_BL1_BUF_NUM` 多缓冲）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase kernel 主循环 `Process`（AIV 侧走 `VectorProcess`）
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `BlockPrologue`（AIV 反量化 prologue 库内托管）、`ConfigBAntiquantScmc` 5 种特化、`SUB_BLOCK_NUM = 2`、`InvokeKernel`
> - `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h`：Custom Backward Compatible 路径 AIV 侧（`ProcessVector`、`AntiquantWeight`、`WeightCopyIn`/`WeightCast`/`WeightCopyOut`、`SYNC_AIV_ONLY_ALL_FLAG`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：`TEMPLATE_CUSTOM` 值、`KERNEL_TYPE_MIX_AIC_1_2` / `MIX_AIC_1_1` / `AIC_ONLY` 模板选择
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`UB_SIZE_V100 = 248KB`、`BLK_NUM_V100 = 32`、`SetBubTiling`（AIV UB 切分）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`PlatformParam.aivNum`、AIV UB 预算求解

---

## 1. 概述

### 1.1 AIV 核在 arch35 处理器中的位置

arch35（V100）是一颗 **AIC + AIV 异构混合** 的 NPU 芯片：每个 AI Core 包含一个**立方体核（AIC，AI Cube Core）**与若干**矢量核（AIV，AI Vector Core）**，二者共享 L1（TSCM）但拥有各自独立的执行管道、UB 与寄存器堆。AIV 核专司**元素级运算**，在 `WeightQuantBatchMatmulV2` 这类 `y = x @ ANTIQUANT(weight) + bias` 算子中承担 weight 低比特→FP16/BF16 反量化、（VCV 路径）Y 反量化等关键工作。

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

> **关键特征**：AIV 核（Vector）与 AIC 核（Cube）是**物理独立的执行单元**，各自有独立的 PC、寄存器堆、UB 与管道，但**共享 L1（TSCM）**。AIV 拥有**私有 UB（248KB）**与**私有 Vector Register 寄存器堆**，AIC 无法直接访问 UB。二者通过 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 进行软件同步（见 §7），数据通过 L1 交接。

### 1.2 AIV 核与 Cube 核的分工

在 `WeightQuantBatchMatmulV2` 的 VCV（Vector-Cube-Vector）流水线中，AIC 与 AIV 的分工如下：

| 角色 | 承担工作 | 涉及存储 | 关键管道 |
|---|---|---|---|
| **AIV（矢量核）** | weight 低比特→FP16/BF16/INT8 反量化、Y 反量化（VCV 路径 INT32→FP16/BF16）、quantScale/perTokenScale/perChannelScale/bias 加载 | UB（Unified Buffer）、Vector Register | MTE2、V（Vector）、MTE3 |
| **AIC（立方体核）** | 矩阵乘 `x @ weight_antiquant`、bias 累加、（FixPipe 路径）硬件反量化、（int8 输出路径）输出量化 | L1、L0A、L0B、L0C | MTE1、MMAD、FIXP |

> **数据交接点**：AIV 在 UB 内完成 weight 反量化后，通过 **MTE3 管道**将结果写入 L1（`TPosition::TSCM`），AIC 通过 **MTE1 管道**从 L1 读入 L0A/L0B。L1 是 AIC 与 AIV 的唯一共享数据通路。VCV 路径额外通过 UB（`TPosition::LCM`）反向交接：AIC 的 FIXP 将 L0C(INT32) 写入 UB，AIV 的 V 管道再做 Y 反量化。

### 1.3 AIV 核在五条 Tiling 路径中的角色

| 路径 | AIV 反量化方式 | AIV 驱动类 | AIV 任务 | 任务比 | AIV 是否参与 |
|---|---|---|---|---|---|
| **RegBase**（`ANTI_REG_SCSC`） | 矢量核 UB 反量化 → MTE3 → L1 | `WeightQuantBatchMatmulV2RegBaseCommonKernel`（AIV 侧 `VectorProcess`） | weight 反量化 + UB→L1 搬运 | `MIX_AIC_1_2` | 是（双子核 N/K 切分） |
| **Adaptive Split / N-first**（CMCT） | 矢量核 UB 反量化 → MTE3 → L1 | CMCT `BlockPrologue`（库内托管） | weight 反量化 prologue | `MIX_AIC_1_2` | 是（`SUB_BLOCK_NUM=2`） |
| **BasicBlock**（`N_FIRST_BASIC_BLOCK`） | 矢量核 UB 反量化 → MTE3 → L1 | `BasicBlockLibVectorAntiQuantCompute` | weight 反量化 + UB→L1 搬运 | `MIX_AIC_1_2` / `MIX_AIC_1_1` | 是（双子核 N/K 切分） |
| **VCV**（int8 cube + Y 反量化） | 矢量核 UB 反量化 INT8→L1→L0B + Y 反量化 | `BasicBlockLibVectorAntiQuantCompute`（`InitKCG`） | weight INT8 反量化 + Y 反量化 + Y 搬回 GM | `MIX_AIC_1_2` | 是（切 N + 切 M） |
| **ASW**（`FixPipe` 硬件反量化） | **无 AIV 参与**（FixPipe 硬件反量化） | — | — | `AIC_ONLY` | **否**（`if ASCEND_IS_AIV { return; }`） |
| **IterBatch**（`FixPipe` 硬件反量化） | **无 AIV 参与** | — | — | `AIC_ONLY` | **否**（`if ASCEND_IS_AIV { return; }`） |
| **Custom Backward**（`CUSTOM_BACKWARD_COMPATIBLE`） | 矢量核 UB 反量化 → MTE3 → L1 | `WeightQuantBatchMatmulV2CustomWeightNzKernel::ProcessVector` | weight 反量化 + workspace 缓存 | `MIX_AIC_1_2` | 是（多核 N/K 切分） |

> **核心差异**：
> - **RegBase / BasicBlock / VCV / Custom Backward / CMCT**：反量化在 AIV 完成，AIV 与 AIC 协同工作，任务比为 `MIX_AIC_1_2`（1 AIC : 2 AIV）。
> - **ASW / IterBatch**：反量化由 **FixPipe 硬件**在 AIC 的 L0C→GM 阶段完成（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`），**AIV 核不参与**——`Process()` 中 `if ASCEND_IS_AIV { return; }` 直接跳过（`adaptive_sliding_window.h:100-102、135-137`、`iterbatch.h:78-80、113-115`）。

---

## 2. AIV 核硬件参数

### 2.1 AIV 核硬件建模常量

arch35 上与 AIV 核相关的硬件建模参数：

| 参数 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `UB_SIZE_V100` | 248 | KB | `reg_base_tiling.cpp:36` | AIV UB 总容量（注释：框架实际可用 240KB） |
| `UB_AVAILABLE_SIZE` | 248 × 1024 | Byte | `vec_compute.h:156` | AIV UB 可用字节数（`248 * GetKBUnit<int8_t>()`） |
| `VECTOR_REG_WIDTH` | 256 | Byte | `AscendC::VECTOR_REG_WIDTH` | 矢量寄存器宽度（AIV 核心计算单元） |
| `VEC_MAX_ELEM_B16` | 128 | 元素 | `tool_arch35.h:49` | B16 下单寄存器元素数（`VECTOR_REG_WIDTH / sizeof(half)`） |
| `BLOCK_NUM_REG` | 8 | block | `reg_base_common.h:443` | 一个寄存器包含 8 个 32B block（`VECTOR_REG_WIDTH / ONE_BLK_SIZE`） |
| `BLOCK_CUBE` | 16 | 元素 | `AscendC::BLOCK_CUBE` | NZ 格式 C0（FP16/BF16/INT8），AIV 搬运对齐粒度 |
| `C0_SIZE_B8` | 32 | 元素 | `tool_arch35.h:51` | INT8 立方体路径（S8S4/KCG）的 C0，AIV VCV 路径用 |
| `C0_SIZE` | 16 或 32 | 元素 | `vec_compute.h:154` | `IsSameType<xType,int8_t> ? C0_SIZE_B8 : BLOCK_CUBE`，AIV NZ 偏移计算用 |
| `MX_GROUPSIZE` | 32 | 元素 | `tool_arch35.h:48` | MX 反量化组大小（FP4+E8M0） |
| `FP32_BLOCK_SIZE` | 8 | 元素 | `tool_arch35.h:50` | FP32 UB 对齐粒度（32B / 4B） |
| `ONE_BLK_SIZE` | 32 | Byte | `AscendC::ONE_BLK_SIZE` | UB 最小对齐单元（32B） |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | 元素 | `basic_block_config.h:29` | NZ 格式 weight F16 UB 跳写步长（避免 bank 冲突） |
| `SUB_BLOCK_NUM` | 2（arch35）/ 1（`__DAV_310R6__`） | 子核 | `cmct_convertor.h:389-393` | AIV 双子核数（与 AIC 一致） |
| `L1_SIZE` | 512 | KB | `tool_arch35.h:45` | 每核 L1（AIC/AIV 共享）总容量 |

### 2.2 AIV 核双子核结构（`SUB_BLOCK_NUM`）

arch35 的 AIV 核内部包含**两个子核（sub-block）**，与 AIC 双子核一一对应：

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

- **双子核并行**：每个 AIV 核的两个子核可并行执行 V（Vector）指令，理论吞吐翻倍。
- **子核索引**：通过 `AscendC::GetSubBlockIdx()` 获取当前子核索引（`∈ {0, 1}`），用于 N 或 K 方向二切分。
- **AIC 同步对齐**：AIC 同样为双子核，BasicBlock 路径中两个 AIV 子核按 N 或 K 切分协同搬运 weight（`basic_block.h:140-142`、`194-195`），喂给 1 个 AIC 的 Cube 流水。

> **`__DAV_310R6__` 例外**：310R6 平台 AIV 核为单子核（`SUB_BLOCK_NUM = 1`），C:V 任务比为 `MIX_AIC_1_1`（见 §6.1），BasicBlock 路径中 AIV 不做 N/K 二切分（`basic_block.h:128-138`、`182-188` 的 `kMte2BaseSize = offsetParam.kbL1Size`）。

### 2.3 AIV 核平台参数结构（`PlatformParam`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:42-56` 定义了包含 AIV 参数的平台结构：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;        // Cube 核数
    int64_t ubSize;        // AIV UB（248KB）
    int64_t l1Size;        // L1 总容量（512KB，AIC/AIV 共享）
    int64_t l0aSize;       // 64KB（AIC 私有）
    int64_t l0bSize;       // 64KB（AIC 私有）
    int64_t l0cSize;       // 256KB（AIC 私有）
    int64_t cacheLine;     // L2 cache line（256B）
    int64_t minCacheLine;  // 最小 cache line（128B）
    double frequency;      // Cube 核主频（1.6GHz）
    double hbmBW;          // HBM 带宽（1.6TB/s）
    double l2BW;           // L2 带宽（5.4TB/s）
};
```

> AIV 的核数隐式由 `blockNum / aicNum` 推导（1:2 任务比下 AIV 总数是 AIC 的 2 倍）。AIV 的 UB 预算通过 `ubSize`（248KB）在 Host 侧 Tiling 时求解。

---

## 3. AIV 核管道与 HardEvent 同步

### 3.1 AIV 核三条管道

AIV 核内部有三条独立的执行管道，构成 `MTE2 → V → MTE3` 流水：

| 管道 | 全称 | 功能 | 涉及存储 |
|---|---|---|---|
| **MTE2** | Memory Transfer Engine 2 | GM → UB 搬运（含 ND→UB、NZ→UB、scale/offset/bias 加载） | GM（源）、UB（目的） |
| **V** | Vector | UB ↔ Vector Register 搬运 + 元素级运算（Cast/Add/Mul 等） | UB、Vector Register |
| **MTE3** | Memory Transfer Engine 3 | UB → L1 搬运（反量化后 weight 写入 L1 供 AIC 读取） | UB（源）、L1（目的） |

> **流水线并行**：三条管道可并行——当 V 在反量化第 N 块 weight 时，MTE2 可同时搬运第 N+1 块 weight 到 UB，MTE3 可同时将第 N-1 块反量化结果写入 L1。UB 的多缓冲（2/4 buffer）是流水化的前提（见 §5）。

### 3.2 AIV 核内 HardEvent

AIV 核内通过 `HardEvent` 进行管道间同步（`SetFlag<HardEvent::X_Y>` / `WaitFlag<HardEvent::X_Y>`）：

| HardEvent | 含义 | 典型用途 |
|---|---|---|
| `MTE2_V` | UB 写完（MTE2 完成）后 V 可读 | `vec_compute.h:378-380`：GM→UB 后 V 反量化前同步 |
| `V_MTE2` | V 计算完可覆盖 UB（MTE2 可写下一块） | `vec_compute.h:334、350`：`WaitVToMTE2`/`SetVToMTE2` 控制 UB weight 输入 buffer 覆盖 |
| `V_MTE3` | V 计算完（结果在 UB）后 MTE3 可搬走 | `vec_compute.h:636-638`：反量化后 weight 从 UB 搬到 L1 前同步 |
| `MTE3_V` | MTE3 搬完（L1 已写）后 V 可覆盖 UB | `vec_compute.h:623-624、641-642`：UB weight 输出 buffer 覆盖同步 |
| `V_MTE2`（Y 反量化） | Y 反量化 V 计算完可覆盖 UB（Y 输入 buffer） | `vec_compute.h:553-555`：`CopyKcScaleBiasGmToUb` 后的 Y 反量化同步 |

`vec_compute.h:327-353` 的 `WaitVToMTE2` / `SetVToMTE2` 实现了 UB weight 输入 buffer 的多缓冲覆盖同步：

```cpp
__aicore__ inline void WaitVToMTE2()
{
    TEventID vecEventIdVToMte2[QUADRUPLE_BUFFER_NUM] = {...};
    if (likely(ubMte2LoopIdx_ > vecConfig.ubMte2BufferNum - 1)) {
        if constexpr (vecConfig.ubMte2BufferNum == 2 || vecConfig.ubMte2BufferNum == 4) {
            WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ & (vecConfig.ubMte2BufferNum - 1)]);
        } else {
            WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum]);
        }
    }
}
```

> **按位与优化**：当 `ubMte2BufferNum` 为 2 或 4（2 的幂）时，取模运算 `%` 优化为按位与 `& (N-1)`，减少指令开销。

### 3.3 AIV 核 `ComputeBasicBlockAivNdNkNzKn` 流水

`basic_block.h:117-169` 的 `ComputeBasicBlockAivNdNkNzKn` 展示了 AIV 核内 `MTE2 → V → MTE3` 流水的驱动方式（NZ/ND-NK 场景）：

```cpp
__aicore__ inline void ComputeBasicBlockAivNdNkNzKn(const BasicBlockOffsetParam& offsetParam)
{
    // 两个 AIV 子核按 N 方向二切分
    uint64_t curVecCoreMte2RealN = offsetParam.nL1Size >> 1;
    ubConsumeConfig.l1RequireVfComputeRealN = GetSubBlockIdx() == 0 ?
        curVecCoreMte2RealN : offsetParam.nL1Size - curVecCoreMte2RealN;

    for (uint64_t kMte2Offset = 0; kMte2Offset < offsetParam.kSize;
         kMte2Offset += vecConfig.ubMte2InnerSize) {
        vectorCompute_.WaitVToMTE2();                              // ① 等 UB weight 输入 buffer 可覆盖
        vectorCompute_.CopyGmToUb(...);                            // ② MTE2: GM→UB (weight, scale, offset)

        for (ubConsumeConfig.kWeightLowBitUbOffset = 0; ...; cvLoopIdx_++) {
            if (cvLoopIdx_ > 1) { WaitAicToAiv(); }                // ③ 等 AIC 释放 L1 weight buffer
            vectorCompute_.WeightAntiQuantCompute(...);            // ④ V: 反量化 (UB→Reg→Cast/Add/Mul→Reg→UB)
            SetAivToAic();                                         // ⑤ 通知 AIC weight 就绪（触发 MTE3）
        }
        vectorCompute_.SetVToMTE2();                               // ⑥ 设置 UB weight 输入 buffer 可覆盖
    }
}
```

- **步骤② `CopyGmToUb`**（`vec_compute.h:359-382`）：调用 `CopyWeightGmToUb` + `CopyAntiQuantParamsGmToUb`，通过 `DataCopyPad2D` 将低比特 weight 与 scale/offset 从 GM 搬入 UB，并 `SetFlag/WaitFlag<HardEvent::MTE2_V>` 同步。
- **步骤④ `WeightAntiQuantCompute`**（`vec_compute.h:597-646`）：核心反量化循环，按 `VF_CONFIG.vfNStandardLen × vfKStandardLen` 粒度遍历，调用 `WeightAntiQuantProcess` → `AntiQuantProcess`（ND/NZ/MX 分派）→ `WeightHighBitUbToL1`（MTE3: UB→L1）。

### 3.4 AIV 核 `ComputeBasicBlockAivNdKn` 流水

`basic_block.h:177-223` 的 `ComputeBasicBlockAivNdKn` 处理 ND 格式非转置场景，两个 AIV 子核按 **K 方向**二切分：

```cpp
__aicore__ inline void ComputeBasicBlockAivNdKn(const BasicBlockOffsetParam& offsetParam)
{
#if defined(__DAV_310R6__)
    uint64_t kMte2BaseSize = offsetParam.kbL1Size;       // 1:1，单 AIV 提供
#else
    uint64_t kMte2BaseSize = offsetParam.kbL1Size >> 1;  // 1:2，两 AIV 各搬一半 K
#endif
    l1ConsumeConfig.l1SplitTwoVecExternalOffset = GetSubBlockIdx() * kMte2BaseSize;

    for (uint64_t kMte2Offset = 0; kMte2Offset < offsetParam.kSize;
         kMte2Offset += offsetParam.kbL1Size, cvLoopIdx_++) {
        // 场景1: v0 搬 min(kMte2BaseSize, l1RealK)
        // 场景2: v1 且 l1RealK > kMte2BaseSize，搬差额
        // 场景3: v1 且 l1RealK <= kMte2BaseSize，不搬（mte2RealK = 0）
        uint64_t mte2RealK = GetSubBlockIdx() == 0 ? min(kMte2BaseSize, l1RealExternalLen) :
                             l1RealExternalLen > kMte2BaseSize ? l1RealExternalLen - kMte2BaseSize : 0;
        vectorCompute_.WaitVToMTE2();
        vectorCompute_.CopyGmToUb(offsetParam.nL1Size, mte2RealK, ...);
        if (cvLoopIdx_ > 1) { WaitAicToAiv(); }
        vectorCompute_.WeightAntiQuantCompute(...);
        SetAivToAic();
        vectorCompute_.SetVToMTE2();
    }
}
```

> **NK vs KN 切分**：AIV 双子核的切分维度由 weight 格式与转置决定——NZ 格式或 ND 转置走 **N 切分**（`ComputeBasicBlockAivNdNkNzKn`），ND 非转置走 **K 切分**（`ComputeBasicBlockAivNdKn`），由 `basic_block.h:256-260` 的 `ComputeBasicBlock` 分派。

---

## 4. AIV 核 MicroAPI 编程模型

### 4.1 MicroAPI 命名空间与三类寄存器

arch35 AIV 使用 **MicroAPI** 编程模型，通过 `AscendC::MicroAPI` 命名空间暴露三类核心寄存器抽象：

| 寄存器类型 | 命名空间 | 说明 |
|---|---|---|
| `RegTensor<T>` | `AscendC::MicroAPI` | 矢量寄存器（Vector Register），承载计算数据，宽度为 `VECTOR_REG_WIDTH = 256B` |
| `MaskReg` | `AscendC::MicroAPI` | 掩码寄存器，控制逐元素运算的有效位（处理尾块） |
| `AddrReg` | `AscendC::MicroAPI` | 地址寄存器，用于 `DataCopy` 时的多维度寻址（VAG 模式） |

```cpp
namespace MicroAPI = AscendC::MicroAPI;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
```

### 4.2 RegTensor<T>（矢量寄存器）

`RegTensor<T>` 是 AIV 最核心的寄存器抽象，代表一个 `VECTOR_REG_WIDTH`（256B）宽的寄存器。**容量随元素类型变化**：

| 数据类型 | 单寄存器元素数 | 说明 |
|---|---|---|
| `half` / `bfloat16_t` | 128 | `VEC_MAX_ELEM_B16 = 256/2` |
| `int8_t` / `int4x2_t` | 256 | `VECTOR_REG_WIDTH / 1` |
| `float` / `int32_t` | 64 | `VECTOR_REG_WIDTH / 4` |

**类型映射**（`vf.h:29-36`）：INT4 在硬件上以 `int4x2_t`（即 `uint8_t`）形式存储，需通过 `RegTensorActualT` 模板做类型萃取：

```cpp
template <typename TIN>
struct RegTensorActualT {
    using T = TIN;            // 默认透传
};
template <>
struct RegTensorActualT<AscendC::int4b_t> {
    using T = int4x2_t;       // int4b_t → int4x2_t（按 uint8_t 处理）
};
```

### 4.3 MaskReg（掩码寄存器）

`MaskReg` 控制 `Cast`/`Add`/`Mul` 等逐元素运算的有效位，处理尾块时尤为重要：

```cpp
// 全 1 掩码（所有元素有效）
MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

// 按指定元素数更新掩码（处理尾块）
MicroAPI::MaskReg maskWeight = MicroAPI::UpdateMask<XType>(maskWeightValue);

// 半掩码（低半部分有效，用于 Select 拼接）
MicroAPI::MaskReg maskRegSelect = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::H>();
```

### 4.4 AddrReg（地址寄存器）

`AddrReg` 用于 `DataCopy` 时的多维度寻址（VAG 模式），通过 `CreateAddrReg<T>` 创建，支持最多 6 维地址计算：

```cpp
// 6 维地址：(gIdx, groupSize, nIdx, kBubWTypeAlign, kIdx, vfElemB16)
MicroAPI::AddrReg addRegWeight = MicroAPI::CreateAddrReg<typename RegTensorActualT<WType>::T>(
    gIdx, param.groupSize, nIdx, param.kBubWTypeAlign, kIdx, param.vfElemB16);
MicroAPI::DataCopy<typename RegTensorActualT<WType>::T, MicroAPI::LoadDist::DIST_UNPACK_B8>(
    weightIn, (__local_mem__ typename RegTensorActualT<WType>::T*)(param.weightInBaseAddr), addRegWeight);
```

> **VAG 模式**：手写 `AddrReg` 可避免部分场景下编译器无法优化的地址计算（`vf.h:585`、`basic_block_vf_nd.h`），但部分场景需用直接地址偏移（`!useVag` 分支）以避免 `areg` 限制导致的编译失败。

### 4.5 DataCopy 的 LoadDist / StoreDist

AIV 的 `MicroAPI::DataCopy` 支持多种搬运模式，通过 `LoadDist` / `StoreDist` 模板参数指定：

| 搬运模式 | 含义 | 典型用途 |
|---|---|---|
| `DIST_NORM` | 常规搬运 | UB→RegTensor 标准载入 |
| `DIST_BRC_B16` | B16 广播搬运 | scale/offset 广播到整个寄存器（`vf.h:271-273`） |
| `DIST_BLK` | 32B 块搬运并广播 | NZ 格式 scale 广播（`basic_block_vf_nz.h:72-73`） |
| `DIST_E2B_B16` | 元素扩展搬运 | 8 元素扩展为 128 元素（`vf.h:476-484`） |
| `DIST_UNPACK_B8` | 8-bit 解包搬运 | INT8/FP8 → RegTensor（`vf.h:280-282`） |
| `DIST_UNPACK4_B8` | 4-bit 解包搬运 | INT4/FP4 → RegTensor（`vf.h:497-503`） |
| `DATA_BLOCK_COPY` + `POST_MODE_UPDATE` | 块搬运 + 地址自增 | RegTensor→UB 写回（`vf.h:298-300`） |
| `DIST_PACK_B32` | B32 打包搬运 | Y 反量化结果写回 UB（`anti_quant_y_vf.h:87-88`） |
| `DIST_NORM_B16` | B16 常规搬运 | NZ 格式 weight F16 写回（`basic_block_vf_nz.h:99-100`） |

### 4.6 CastTrait 常量

`CastTrait` 描述 `Cast` 指令的舍入、饱和等行为，定义为编译期常量：

```cpp
static constexpr MicroAPI::CastTrait castTraitNorm = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                      MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
// CAST_RINT 表示采用四舍六入五成双的舍入模式（F16→BF16）
static constexpr MicroAPI::CastTrait castTraitF162Bf16 = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                                          MicroAPI::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};
```

各微核文件定义了专用 `CastTrait`：
- `basic_block_vf_nd.h:52-71`：`FP8_TO_FP32_TRAIT_0/2`、`FP32_TO_F16_ODD/EVEN`、`S8_TO_FP16_TRAIT_ODD`、`FP16_TO_BF16_TRAIT`
- `basic_block_vf_nz.h:50-56`：`CAST_S4_TO_F16_TRAIT`、`CAST_F16_TO_S8_TRAIT`
- `anti_quant_y_vf.h:39-44`：`C32_TO_FP32_TRAIT`、`FP32_TO_F16`

---

## 5. AIV 核 UB 内存布局

### 5.1 UB 缓冲配置结构（`UbBufferInfo`）

`basic_block_config.h:76-89` 定义了 AIV UB 缓冲配置结构：

```cpp
struct UbBufferInfo {
    uint64_t ubWeightOutputHighBitBufferNum;       // 反量化后 weight 输出 buffer 数（2 或 4）
    uint64_t weightInputLowbitUbTotalSize;         // 低比特 weight 输入 buffer 总大小
    uint64_t highBitDataUbTotalSize;               // 反量化后 weight 输出 buffer 总大小
    uint64_t antiQuantScaleUbTotalSize;            // scale buffer 总大小
    uint64_t antiQuantScaleAfterCastUbTotalSize;   // scale cast 后 buffer 总大小（MX 专用）
    uint64_t antiQuantOffsetUbTotalSize;           // offset buffer 总大小
    // ... 单 buffer 大小
};
```

### 5.2 AIV UB 5 种布局

`basic_block_config.h:91-196` 的 `GetBufferConfig` 根据 weight 格式（ND/NZ）、反量化类型（PerChannel/PerGroup/MX）、数据类型（INT4/INT8/FP8/FP4）选择 5 种 UB 布局之一：

| 布局 | 选择条件 | weightInputLowbit | highBitData | scale | offset | afterCast | 输出 buffer 数 |
|---|---|---|---|---|---|---|---|
| **`GetNzBufferInfo`** | NZ + PerChannel（FP16/BF16） | 112KB | 128KB | 4KB | 4KB | 0 | 4（QUADRUPLE） |
| **`GetS8S4NzBufferInfo`** | NZ + INT8（S8S4/KCG） | 96KB | 128KB | 12KB | 0 | 0 | 4（QUADRUPLE） |
| **`GetNdBufferInfo`** | ND + PerChannel/PerTensor | 174KB | 66KB | 4KB | 4KB | 0 | 2（DOUBLE） |
| **`GetMxFp4NdBufferInfo`** | ND + MX（FP4+E8M0） | 128KB | 66KB | 8KB | 0 | 32KB | 2（DOUBLE） |
| **`GetMxFp4NzBufferInfo`** | NZ + MX（FP4+E8M0） | 64KB | 128KB | 8KB | 0 | 16KB | 4（QUADRUPLE） |

> **布局选择逻辑**（`basic_block_config.h:176-196`）：
> ```cpp
> if (antiQuantType == MX) { return weightFormat != NZ ? GetMxFp4NdBufferInfo : GetMxFp4NzBufferInfo; }
> if (weightFormat == ND) { return GetNdBufferInfo; }
> else { return IsSameType<xType, int8_t> ? GetS8S4NzBufferInfo : GetNzBufferInfo; }
> ```

### 5.3 AIV UB 实际分配（`Init`）

`vec_compute.h:207-243` 的 `Init` 在 AIV 核上通过 `LocalTensor<T>(TPosition::LCM, offset, size)` 分配 UB：

```cpp
// ND 格式（非 MX）
ubWeightInputLowBitTotalBuffer_ = LocalTensor<int8_t>(TPosition::LCM, 0, 174*KB);       // 174KB
ubHighBitTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 174*KB, 66*KB);              // 33KB*2
ubAntiQuantScaleTotalBuffer_ = LocalTensor<antiQuantScaleType>(TPosition::LCM, 240*KB, 4*KB);  // 4KB
ubAntiQuantOffsetTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 244*KB, 4*KB);       // 4KB
```

> **`TPosition::LCM`**：UB 在 AscendC 中的 TPosition 标识（Local Cache Memory）。AIC 无法访问 `LCM`。
>
> **NZ vs ND 差异**：NZ 格式 weight 输出 buffer 用 4 buffer（`QUADRUPLE_BUFFER_NUM`），因 NZ 的 C0=16 对齐使 4 块可交错流水；ND 格式只需 2 buffer。

### 5.4 VCV 路径 UB 复用（`InitKCG`）

VCV 路径在 `vec_compute.h:284-322` 的 `InitKCG` 中复用 `ubOutputS32Buffer_`（248KB，AIC FIXP 写入的 INT32 结果）作为 AIV 的 weight 反量化 UB：

```cpp
// AIV 侧：ubOutputS32Buffer_（248KB）的前 128KB 作为 weightS8/cS32/cF16 复用 UB
LocalTensor<xType> ubWeightS8Buffer = ubOutputS32Buffer_.template ReinterpretCast<xType>();
vecCompute_.InitKCG(antiQuantGroupSize, hasBias, ubWeightS8Buffer, 128 * 1024);
```

VCV 路径 UB 布局（`InitKCG`）：
```
UB (0~248KB):
  ├── [0, 128KB):    weightS8 / cS32 / cF16 复用（AIV 反量化 weight + AIC FIXP 写 INT32）
  │   ├── [0, 96KB):   weightInputLowbit（32KB*3）
  │   ├── [96, 108KB): antiQuantScale（4KB*3）
  │   ├── [108, 110KB): perTokenScale（1KB*2）
  │   ├── [110, 112KB): perChannelScale（1KB*2）
  │   └── [112, 114KB): bias（1KB*2）
  └── [128, 248KB):  Y 反量化用 UB（INT32→FP16/BF16）
```

> **AIC/AIV UB 共享**：VCV 路径的 `ubOutputS32Buffer_` 同时被 AIC 的 FIXP 写入（INT32）和 AIV 的 V 读取（Y 反量化），通过 `SYNC_AIC_FIX_AIV_VF_FLAG`（3）跨核同步（见 §7.4）。

---

## 6. AIV 核任务分派与多核组织

### 6.1 AIV 核任务比（`KERNEL_TYPE_MIX_AIC_*`）

arch35 上 AIV 与 AIC 的任务比由 `KERNEL_TASK_TYPE_DEFAULT` 指定：

| 任务比 | 含义 | AIV 参与情况 | 定义位置 |
|---|---|---|---|
| `KERNEL_TYPE_MIX_AIC_1_2` | 1 AIC : 2 AIV | arch35 浮点 MMAD 主路径（RegBase / BasicBlock / VCV / CMCT / Custom Backward） | `weight_quant_batch_matmul_v2.cpp:154` |
| `KERNEL_TYPE_MIX_AIC_1_1` | 1 AIC : 1 AIV | `__DAV_310R6__`（910_55）路径 | `weight_quant_batch_matmul_v2.cpp:180` |
| `AIC_ONLY` | 仅 AIC（无 AIV） | `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 定点路径（ASW / IterBatch），AIV 直接 return | `arch35_tiling_key.h:591` |

```cpp
// arch35 浮点 MMAD 主路径
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);   // weight_quant_batch_matmul_v2.cpp:154
```

> **关键区别**：
> - **`MIX_AIC_1_2`（浮点路径）**：1 个 AIC 配 2 个 AIV。AIV 负责 weight 反量化，两个 AIV 子核（`GetSubBlockIdx() ∈ {0, 1}`）按 N 或 K 切分协同搬运 weight，喂给 1 个 AIC 的 Cube 流水。
> - **`AIC_ONLY`（定点路径）**：ASW / IterBatch 路径**不配对 AIV**，AIV 核在 `Process()` 开头 `if ASCEND_IS_AIV { return; }` 直接退出（`adaptive_sliding_window.h:100-102、135-137`、`iterbatch.h:78-80、113-115`）。反量化由 FixPipe 硬件完成。
> - **`MIX_AIC_1_1`（310R6）**：C:V 为 1:1，AIV 不做二切分（`basic_block.h:182-188`）。

### 6.2 AIV 核索引对齐（`GetTaskRation`）

由于 1:2 任务比下 AIV 总数是 AIC 的 2 倍，AIV 的 `curBlockIdx_` 需除以 `GetTaskRation()` 才能对齐到 AIC 核索引：

```cpp
// basic_block_controller.h:52-54
curBlockIdx_ = GetBlockIdx();
if ASCEND_IS_AIV {
    curBlockIdx_ = curBlockIdx_ / AscendC::GetTaskRation();
}
```

- **`GetTaskRation()`**：返回任务比，`MIX_AIC_1_2` 时为 2，`MIX_AIC_1_1` 时为 1。
- **AIC/AIV 共享 tiling**：AIV 对齐后与 AIC 使用相同的 `(mDimIdx_, nDimIdx_)`，二者协同处理同一 (mDim, nDim) tile，AIV 生产 weight，AIC 消费 weight。

### 6.3 AIV 双子核 N/K 切分

AIV 核内的两个子核（`GetSubBlockIdx() ∈ {0, 1}`）按 N 或 K 方向二切分，由 weight 格式与转置决定：

| 场景 | 切分维度 | 选择函数 | 切分逻辑 |
|---|---|---|---|
| NZ 格式（任意转置） | N | `ComputeBasicBlockAivNdNkNzKn` | `curVecCoreMte2RealN = nL1Size >> 1`，v0 搬前一半 N，v1 搬后一半 N |
| ND 格式 + 转置 | N | `ComputeBasicBlockAivNdNkNzKn` | 同上 |
| ND 格式 + 非转置 | K | `ComputeBasicBlockAivNdKn` | `kMte2BaseSize = kbL1Size >> 1`，v0 搬前一半 K，v1 搬后一半 K |
| VCV（NZ + INT8） | N（weight）+ M（Y 反量化） | `ComputeBasicBlockNzKn` | weight 搬运切 N，Y 反量化切 M |
| 310R6（单子核） | 不切分 | `ComputeBasicBlockAivNdKn` | `kMte2BaseSize = kbL1Size`，单 AIV 提供全部 |

> **N 切分 vs K 切分**：N 切分时两 AIV 子核各搬一半 N 方向 weight，写到 L1 不同 N 偏移；K 切分时两 AIV 子核各搬一半 K 方向 weight，写到 L1 不同 K 偏移。切分维度选择基于 weight 内存布局——NZ 格式内轴是 K（C0=16），切 N 不破坏内轴连续性；ND 非转置内轴是 N，切 K 不破坏内轴连续性。

### 6.4 AIV 核多核切分（与 AIC 对齐）

AIV 核按 M×N 二维网格组织，与 AIC 共享 `cubeNumBlocksM × cubeNumBlocksN`：

- **BasicBlock / RegBase**（`basic_block_controller.h:68-69`）：`mDimIdx_ = curBlockIdx_ / cubeNumBlocksN`，`nDimIdx_ = curBlockIdx_ % cubeNumBlocksN`，每个 AIV 核负责一组 (mDim, nDim) tile 的 weight 反量化。
- **三段 N 切分**（`basic_block_controller.h:92-121`）：AIV 与 AIC 一样按主块、第一段尾块、第二段尾块三段遍历 N 方向。
- **Custom Backward**（`custom_weight_nz.h:598-603`）：AIV 按 `vecBlockDimN` 多核切分，`singleCoreLoop = CeilDiv(loopLimit, vecBlockDimN)`。

---

## 7. AIV↔AIC 跨核同步

### 7.1 跨核同步常量

`tool_arch35.h:53-59` 定义了 AIV↔AIC 跨核同步常量：

```cpp
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 8;            // AIV→AIC 主同步 flag
static constexpr uint64_t SYNC_AIC_AIV_FLAG = 9;            // AIC→AIV 主同步 flag
static constexpr uint64_t SYNC_AIC_FIX_AIV_VF_FLAG = 3;     // AIC FIXP→AIV V Y 反量化同步（VCV）
static constexpr uint64_t SYNC_AIV_MTE3_AIC_FIX_FLAG = 4;   // AIV MTE3→AIC FIXP 同步（VCV）
static constexpr uint64_t SYNC_MODE4 = 4;                   // 跨核同步模式 4
static constexpr uint64_t FLAG_ID_MAX = 16;                 // flag id 上限（双 flag 扩展用）
```

- **`SYNC_MODE4`**：跨核同步模式 4，配合 `CrossCoreSetFlag<SYNC_MODE4, PIPE_*>` 使用。
- **`FLAG_ID_MAX = 16`**：用于"双 flag"机制——`flag + FLAG_ID_MAX` 作为第二套 flag，实现 ping-pong 双缓冲的独立同步（如 `flag=9` 与 `flag=9+16=25` 分别同步两块 buffer）。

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
>
> **四 flag 机制**（`bl1pingpong_ == 4`）：A16W4 NZ 场景 BL1 用 4 buffer，`EndWaitForCube` 连续调用 4 次 `WaitForCube()` 消耗遗留同步信号（`reg_base_common.h:290-294`）。

### 7.4 VCV 路径的跨核同步

VCV 路径（`vcv_basic_block.h:54-86`）使用模板化的双 flag 同步，额外引入 `PIPE_FIX` 与 `PIPE_V` 管道（用于 L0C INT32 → Y 反量化移交）：

| 方向 | flag | 管道 | 含义 |
|---|---|---|---|
| AIV MTE3 → AIC FIXP | `SYNC_AIV_MTE3_AIC_FIX_FLAG`（4） | AIV `PIPE_MTE3` | AIV 完成 weight INT8 反量化写入 L1 |
| AIC FIXP → AIV V | `SYNC_AIC_FIX_AIV_VF_FLAG`（3） | AIC `PIPE_FIX` | AIC 完成 L0C→UB(INT32) 写入，可做 Y 反量化 |
| AIV MTE3 → AIC MTE1 | `SYNC_AIV_AIC_FLAG`（8） | AIV `PIPE_MTE3` | AIV 完成 weight 就绪（同 BasicBlock） |
| AIC MTE1 → AIV MTE3 | `SYNC_AIC_AIV_FLAG`（9） | AIC `PIPE_MTE1` | AIC 完成 L1→L0 读取（同 BasicBlock） |

```cpp
// VCV 路径 AIV 侧（vcv_basic_block.h:164-169）
SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 通知 AIC weight 就绪
WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);       // 等 AIC FIXP 写完 INT32 到 UB
vecCompute_.AntiQuantYWithKc(...);                    // V: Y 反量化
vecCompute_.CopyYUbToGm(...);                         // MTE3: Y 写回 GM
```

> **VCV 的 4 套 flag**：VCV 路径同时使用 4 套 flag（3、4、8、9），分别同步 weight 搬运（8/9）与 Y 反量化移交（3/4），实现 weight 反量化与 Y 反量化解耦流水。

### 7.5 Custom Backward 路径的跨核同步

Custom Backward 路径（`custom_weight_nz.h`）使用 `SYNC_MODE0` 与 `SYNC_MODE2` 两种模式：

| 方法 | 方向 | flag | 模式 | 说明 |
|---|---|---|---|---|
| `NotifyCube()` | AIV→AIC | `SYNC_AIV_AIC_FLAG`（8） | `SYNC_MODE2` | AIV 通知 AIC weight 就绪 |
| `WaitForCube()` | AIV←AIC | `SYNC_AIV_AIC_FLAG`（8） | `SYNC_MODE2` | AIV 等 AIC 释放 weight 缓存 |
| `SYNC_AIV_ONLY_ALL_FLAG` | AIV→AIV（全核） | — | `SYNC_MODE0` | AIV 多核间同步（`custom_weight_nz.h:564`） |

---

## 8. AIV 核驱动类

arch35 上 AIV 核有四套驱动类，由路径决定：

### 8.1 `BasicBlockLibVectorAntiQuantCompute`（BasicBlock / VCV 路径）

`vec_compute.h:52-179` 定义了 BasicBlock 与 VCV 路径共用的 AIV 驱动类：

```cpp
template <typename xType, typename wType, typename antiQuantScaleType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
class BasicBlockLibVectorAntiQuantCompute {
public:
    __aicore__ inline void Init(TPipe* tPipe);
    __aicore__ inline void InitKCG(uint32_t antiQuantGroupSize, bool hasBias, ...);  // VCV 专用
    __aicore__ inline void WaitVToMTE2();
    __aicore__ inline void SetVToMTE2();
    __aicore__ inline void CopyGmToUb(uint64_t ubMte2NSize, uint64_t ubMte2KSize, ...);
    __aicore__ inline void WeightAntiQuantCompute(const UbConsumeConfig&, const LocalTensor<xType>&, ...);
    __aicore__ inline void CopyKcScaleBiasGmToUb(...);   // VCV: 加载 perToken/perChannel scale/bias
    __aicore__ inline void AntiQuantYWithKc(...);        // VCV: Y 反量化
    __aicore__ inline void CopyYUbToGm(...);             // VCV: Y 写回 GM
    __aicore__ inline void End();
private:
    // UB buffer、GlobalTensor、EventID、VF_CONFIG 等
};
```

AIV 驱动 API：

| API | 功能 | 调用位置 |
|---|---|---|
| `Init(tPipe)` | 初始化 UB buffer 与 EventID | `basic_block.h:92` |
| `InitKCG(...)` | VCV 路径专用初始化（复用 UB） | `vcv_basic_block.h:120` |
| `WaitVToMTE2()` / `SetVToMTE2()` | UB weight 输入 buffer 覆盖同步 | `basic_block.h:148、167` |
| `CopyGmToUb(...)` | MTE2: GM→UB（weight + scale + offset） | `basic_block.h:149、211` |
| `WeightAntiQuantCompute(...)` | V: 反量化 + MTE3: UB→L1 | `basic_block.h:163、218、219` |
| `CopyKcScaleBiasGmToUb(...)` | VCV: MTE2 加载 perToken/perChannel scale/bias | `vcv_basic_block.h:175` |
| `AntiQuantYWithKc(...)` | VCV: V 管道 Y 反量化（INT32→FP16/BF16） | `vcv_basic_block.h:166、271` |
| `CopyYUbToGm(...)` | VCV: MTE3 Y 写回 GM | `vcv_basic_block.h:167、272` |
| `End()` | AIV 收尾同步 | `basic_block.h:280` |

#### 8.1.1 `UpdateGlobalAddr`（AIV 侧全局地址绑定）

`vec_compute.h:181-202` 的 `UpdateGlobalAddr` 按 `xType` 是否为 `int8_t` 分两条路径绑定 GlobalTensor，对应 VCV 与非 VCV 两种场景：

```cpp
wGlobal_.SetGlobalBuffer(weight);
antiQuantScaleGlobal_.SetGlobalBuffer(antiQuantScale);
if constexpr (IsSameType<xType, int8_t>::value) {
    // VCV 路径：绑定 perTokenScale / perChannelScale / bias（Y 反量化用）
    antiQuantYPerTokenScaleGlobal_.SetGlobalBuffer(perTokenScale);
    antiQuantYPerChannelScaleGlobal_.SetGlobalBuffer(perChannelScale);
    antiQuantYBiasGlobal_.SetGlobalBuffer(bias);
} else {
    // 非 VCV 路径：绑定 antiQuantOffset（weight 反量化用）
    antiQuantOffsetGlobal_.SetGlobalBuffer(antiQuantOffset);
}
if (!weightL2Cacheable) {
    wGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);   // 关闭 weight 的 L2 cache
}
```

> **L2 Cache 控制**：当 `weightL2Cacheable == false`（如 weight 复用度低、避免污染 L2），AIV 通过 `SetL2CacheHint(CACHE_MODE_DISABLE)` 关闭 weight 的 L2 缓存，直接走 HBM→MTE2→UB 路径。该标志由 Host 侧 tiling 下发（`weightL2Cacheable`）。

#### 8.1.2 GM→UB 2D 搬运机制（`DataCopyPad2D` + `GetKBUnit`）

AIV 所有 MTE2 搬运（`CopyWeightGmToUb` / `CopyAntiQuantParamsGmToUb`）均通过 `tool_arch35.h:85-108` 的 `DataCopyPad2D` 完成，它封装了 `AscendC::DataCopyPad` 并处理尾块对齐与 4-bit 折半：

```cpp
template <typename T>
__aicore__ inline void DataCopyPad2D(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                     uint32_t blockCount, uint32_t blockLen,
                                     uint32_t dstInnerLength, uint32_t srcInnerLength)
{
    DataCopyExtParams params;
    params.blockCount = blockCount;
    params.blockLen = blockLen * sizeof(T);
    params.srcStride = (srcInnerLength - blockLen) * sizeof(T);
    params.dstStride = (dstInnerLength - blockLen) * sizeof(T) / ONE_BLK_SIZE;
    // 尾块按 32B 对齐补 0
    DataCopyPadExtParams<T> padParams;
    if (blockLen % (32 / sizeof(T)) != 0) {
        padParams.isPad = true;
        padParams.rightPadding = CeilAlign(blockLen, 32/sizeof(T)) - blockLen;
    }
    // INT4/FP4：步长与长度全部折半（一个 byte 存 2 个元素）
    if constexpr (IsSameType<T, int4b_t> || IsSameType<T, fp4x2_e2m1_t>) {
        params.blockLen >>= 1;  params.srcStride >>= 1;
        params.dstStride >>= 1; padParams.rightPadding >>= 1;
    }
    DataCopyPad(dst, src, params, padParams);
}
```

`tool_arch35.h:110-123` 的 `GetKBUnit<T>()` 给出"1KB 对应的元素数"，是 UB 偏移计算的基础：

| `T` | `GetKBUnit<T>()` | 含义 |
|---|---|---|
| `int4b_t` | 2048 | 1KB = 2048 个 4-bit 元素 |
| `int8_t` | 1024 | 1KB = 1024 个 8-bit 元素 |
| `float` | 256 | 1KB = 256 个 32-bit 元素 |
| 其他（`half`/`bfloat16_t`） | 512 | 1KB = 512 个 16-bit 元素 |

> **关键作用**：UB 分配语句 `LocalTensor<T>(TPosition::LCM, offset * GetKBUnit<int8_t>(), size * GetKBUnit<half>())` 中，偏移以 `int8_t`（字节语义）为单位、大小以目标类型为单位，`GetKBUnit` 完成两者的统一换算。

#### 8.1.3 `CopyGmToUb` 搬运顺序与 MX 特化

`vec_compute.h:359-382` 的 `CopyGmToUb` 在 MX 与非 MX 场景下搬运顺序相反：

```cpp
if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
    CopyAntiQuantParamsGmToUb(...);   // ① 先搬 scale（E8M0）
    CopyWeightGmToUb(...);            // ② 再搬 weight（FP4）
} else {
    CopyWeightGmToUb(...);            // ① 先搬 weight
    CopyAntiQuantParamsGmToUb(...);   // ② 再搬 scale/offset
}
event_t eventIdMTE2ToV = FetchEventID<HardEvent::MTE2_V>();
SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);   // MTE2→V 同步
```

> **MX 先搬 scale 的原因**：MX 的 `CopyAntiQuantParamsGmToUb` 末尾会调用 `MxScaleProcess`（`vec_compute.h:502`），在 V 管道把 E8M0 scale cast 为 FP16/BF16 存入 `ubAntiQuantScaleAfterCastTotalBuffer_`。该 cast 必须在 weight 反量化前完成，故 MX 场景 scale 搬运优先。

`CopyAntiQuantParamsGmToUb`（`vec_compute.h:436-468`）按反量化类型分 4 条路径：

| `antiQuantType` | 搬运内容 | 搬运形状 | 写入 UB 对齐 |
|---|---|---|---|
| `PER_CHANNEL` | scale（+ offset） | `[1, ubMte2NSize]` | `VECTOR_REG_WIDTH`（256B） |
| `PER_TENSOR` | 单个标量 `scaleValue_`（+ `offsetValue_`） | 1 个元素 | 标量存寄存器，不占 UB |
| `PER_GROUP` | scale | `[CeilDiv(ubMte2KSize, groupSize), ubMte2NSize]` | `VEC_MAX_ELEM_B16`（128 元素） |
| `MX` | E8M0 scale | 转发 `CopyMxAntiQuantParamsGmToUb` | 见 §9.5 |

> **PerTensor 优化**：PerTensor 只读取 1 个 scale/offset 标量（`GetValue(0)`），存入成员 `scaleValue_` / `offsetValue_`，反量化时用 `MicroAPI::Duplicate` 广播到整个寄存器、用 `MicroAPI::Adds` 做标量加（`basic_block_vf_nd.h:279-285、311-313`），避免占用 UB 与额外搬运。

#### 8.1.4 `WeightAntiQuantCompute` 内部流水

`vec_compute.h:597-646` 的 `WeightAntiQuantCompute` 是 AIV 反量化主循环，按 `VF_CONFIG.vfNStandardLen × vfKStandardLen` 粒度遍历，每块经历 **Wait→Process→SetFlag→MTE3→SetFlag** 五步：

```cpp
for (antiQuantKOffset = 0; ...; antiQuantKOffset += VF_CONFIG.vfKStandardLen) {
    for (antiQuantNOffset = 0; ...; antiQuantNOffset += VF_CONFIG.vfNStandardLen) {
        // ① 等 MTE3 释放 weight 输出 buffer（多缓冲覆盖同步）
        if (likely(ubComputeLoopIdx_ > bufNum - 1)) {
            WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (bufNum - 1)]);
        }
        // ② V 管道反量化（ND/NZ/MX 分派）
        WeightAntiQuantProcess(nRealLen, kRealLen, antiQuantNOffset, antiQuantKOffset, ubConsumeConfig);
        // ③ V→MTE3 同步
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3); WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        // ④ MTE3: UB→L1
        WeightHighBitUbToL1(weightHighBitL1Offset, nRealLen, kRealLen, weightHighBitL1, l1RealExternalLen);
        // ⑤ MTE3→V 同步（释放输出 buffer）
        SetFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (bufNum - 1)]);
        ubComputeLoopIdx_++;
    }
}
```

`WeightAntiQuantProcess`（`vec_compute.h:678-691`）按 weight 格式与转置决定**外轴/内轴**的映射——这是 ND 路径的一个关键细节：

| 条件 | `vfExternalRealLen`（外轴） | `vfInnerRealLen`（内轴） |
|---|---|---|
| ND + `!bTrans`（KN 布局） | `kRealLen` | `nRealLen` |
| ND + `bTrans`（NK 布局） | `nRealLen` | `kRealLen` |
| NZ + `!bTrans` | `nRealLen` | `kRealLen` |

#### 8.1.5 `ComputeWeightHighBitL1Offset`（L1 写入偏移）

`vec_compute.h:650-672` 计算 AIV 反量化后 weight 写入 L1 的偏移，是**双子核协同写入 L1** 的关键。NZ 与 ND 的偏移公式不同：

```cpp
if constexpr (weightFormat != NZ) {        // ND
    uint64_t l1RealExternalLenAlign = CeilAlign(l1RealExternalLen, BLOCK_CUBE);
    if constexpr (!bTrans) {   // KN: 外轴 K，内轴 N（BLOCK_CUBE 对齐）
        return l1RealExternalLenAlign * antiQuantNOffset +
               (antiQuantKOffset + l1SplitTwoVecExternalOffset) * BLOCK_CUBE;
    } else {                    // NK: 外轴 N，内轴 K
        return l1RealExternalLenAlign * antiQuantKOffset +
               (antiQuantNOffset + l1SplitTwoVecExternalOffset) * BLOCK_CUBE;
    }
} else {                                   // NZ
    uint64_t kRealLenAlign = CeilAlign(kRealLen, BLOCK_CUBE);
    return kRealLenAlign * (antiQuantNOffset + l1SplitTwoVecExternalOffset) +
           antiQuantKOffset * C0_SIZE;
}
```

> **`l1SplitTwoVecExternalOffset`**：即 `GetSubBlockIdx() * curVecCoreMte2RealN`（NK/NZ）或 `GetSubBlockIdx() * kMte2BaseSize`（KN），使两个 AIV 子核的反量化结果写入 L1 的不同 N（或 K）偏移，互不覆盖，拼成完整的 weight L1 tile 供 AIC 读取。

#### 8.1.6 L1 weight 双缓冲（`weightF16L1DbOffset_`）

`basic_block.h:79-88` 的 `Init` 在 L1 上为反量化后 weight 分配双缓冲空间，偏移 `weightF16L1DbOffset_`：

```cpp
uint64_t weightL1Space = matmulTiling->baseN * matmulTiling->stepKb * matmulTiling->baseK; // weight单块大小
if constexpr (IsSameType<yType, int8_t>::value) {
    totalSize = 504 * 1024;    // INT8 输出：预留 8KB 给 quantScale
    weightF16L1DbOffset_ = 504 * GetKBUnit<half>() - weightL1Space;
} else {
    totalSize = 512 * 1024;    // FP16/BF16 输出：用满 512KB
    weightF16L1DbOffset_ = 512 * GetKBUnit<half>() - weightL1Space;
}
weightF16L1_ = LocalTensor<xType>(TPosition::TSCM, 0, totalSize / sizeof(xType));
```

- **双缓冲切分**：`weightF16L1_[0]` 与 `weightF16L1_[weightF16L1DbOffset_]` 两块，通过 `weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_]` 按 `cvLoopIdx_` 奇偶切换，使 AIV 写第 N+1 块时 AIC 可读第 N 块。
- **INT8 输出预留**：INT8 输出路径需在 L1 存放 `quantScale`，故 weight L1 仅用 504KB（预留 8KB）。

### 8.2 RegBase 路径 AIV 侧（`WeightQuantBatchMatmulV2RegBaseCommonKernel`）

RegBase 路径的 AIV 侧与 AIC 侧共用同一个 kernel 类，通过 `if ASCEND_IS_AIV` 分支区分。AIV 侧核心方法：

| 方法 | 功能 | 定义位置 |
|---|---|---|
| `InitUbBuffer()` | 初始化 AIV UB（weightInUb_、weightOutUb_、scaleInUb_、offsetInUb_） | `reg_base_common.h:713-801` |
| `CopyInWeight(...)` | MTE2: GM→UB weight 低比特 | `reg_base_common.h:849-899` |
| `CopyInScaleOffset(...)` | MTE2: GM→UB scale/offset | `reg_base_common.h:901-942` |
| `AntiQuantCompute(...)` | V: 反量化主入口 | `reg_base_common.h:1469-1512` |
| `AntiQuantComputeKNGroupWeightNz(...)` | V: NZ PerGroup 反量化 | `reg_base_common.h:944-1468` |
| `CopyVecOut2L1(...)` | MTE3: UB→L1 反量化后 weight | `reg_base_common.h:1514-1586` |
| `BL1Process*(...)` | BL1 完整流水（CopyIn + AntiQuant + CopyOut） | `reg_base_common.h:1599-1792` |
| `VectorProcess()` | AIV 主循环（WaitForCube + BL1Process + NotifyCube） | `reg_base_common.h:2133-2138` |
| `WaitForCube()` / `NotifyCube()` | AIV←AIC / AIV→AIC 跨核同步 | `reg_base_common.h:225、284` |

```cpp
__aicore__ inline void VectorProcess()
{
    WaitForCube();                                              // 等 AIC 释放 BL1 buffer
    BL1Process(curBL1BufIdx_, nBL1Offset_, kBL1Offset_, kBL1Len_, baseUseN_);
    NotifyCube();                                               // 通知 AIC weight 就绪
}
```

> **RegBase AIV 多缓冲**：AIV 侧 UB 输入 buffer 数 `bubpingpong_`（1/2/4）与 L1 BL1 buffer 数 `bl1pingpong_`（1/2/4）解耦，由 `tiling_->BL1Pingpong` 下发。A16W4 NZ 场景 `bl1pingpong_ = 4`，配合 4 flag 同步。

### 8.3 VCV 路径 AIV 侧（`WeightQuantVcvMatmulBasicBlock`）

`vcv_basic_block.h:36-101` 定义了 VCV 路径的 AIV/AIC 协调类。AIV 侧在 `ComputeBasicBlockNzKn` 中完成：

1. **weight INT8 反量化**：`IterateNzKnWithKAiv` 调用 `vecCompute_.WeightAntiQuantCompute`，将 INT8 weight 反量化为 INT8（KCG 路径，scale 为 FP16），MTE3 写入 L1。
2. **Y 反量化**：`vecCompute_.AntiQuantYWithKc` 在 V 管道完成 INT32→FP32→FP16/BF16 的 Y 反量化。
3. **Y 写回 GM**：`vecCompute_.CopyYUbToGm` 通过 MTE3 将 Y 写回 GM。

```cpp
// VCV AIV 侧（vcv_basic_block.h:145-176）
if ASCEND_IS_AIV {
    // weight 反量化（切 N）
    IterateNzKnWithKAiv(kMte2Offset, Min(curOffsetParam.kSize, 2*curOffsetParam.kbL1Size), mte2RealN, nL1Offset, ...);

    if (curCvLoopIdx > 0) {
        // Y 反量化（切 M）
        SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);
        WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);
        vecCompute_.AntiQuantYWithKc(lastOffsetParam.nL1Size, lastBasicBlockMSize);
        vecCompute_.CopyYUbToGm(lastOffsetParam.nL1Size, lastBasicBlockMSize, ...);
    }
    // 加载下一块的 scale/bias
    vecCompute_.CopyKcScaleBiasGmToUb(curOffsetParam.nL1Size, antiquantYMSize, ...);
}
```

> **VCV AIV 切 M**：Y 反量化阶段，两个 AIV 子核按 M 方向二切分（`vcv_basic_block.h:159-162、171-173`），各自处理一半的 M。

### 8.4 Custom Backward 路径 AIV 侧（`ProcessVector`）

`custom_weight_nz.h:543-567` 的 `ProcessVector` 实现了 Custom Backward 路径的 AIV 驱动：

```cpp
__aicore__ inline void ProcessVector()
{
    for (int32_t cubeNLoopIdx = 0; cubeNLoopIdx < tiling_->cubeSingleNLoop; cubeNLoopIdx++) {
        this->weightCacheIdx_ = cubeNLoopIdx % this->WEIGHT_CACHE_COUNT;  // workspace 轮询
        AntiquantWeight(cubeNLoopIdx, nBaseOffset, nRealSize, nLoopLimit, weightSplitInfo);
        CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(this->SYNC_AIV_ONLY_ALL_FLAG);  // AIV 多核同步
    }
    NotifyCube();
}
```

- **`AntiquantWeight`**（`custom_weight_nz.h:593-639`）：循环调用 `WeightCopyIn`（MTE2）、`WeightCast`（V: 类型转换）、`AntiQuantCompute`（V: scale/offset 应用）、`WeightCopyOut`（MTE3: UB→L1/workspace）。
- **workspace 缓存**：Custom 路径将反量化后 weight 缓存到 workspace（`WEIGHT_CACHE_COUNT` 块轮询），供 AIC 后续读取，减少重复反量化。

### 8.5 CMCT `BlockPrologue`（库内托管 AIV）

Adaptive Split / N-first 路径的 AIV 反量化由 CMCT 库的 `BlockPrologue` 托管，`cmct_convertor.h:418-421`：

```cpp
using DispatchPolicyPrologue = typename ConfigBAntiquantScmc<...>::Type;
using BlockPrologue = BlockPrologue<DispatchPolicyPrologue, BType, ScaleType, TileShapeL1>;
```

- **`BlockPrologue`**：CMCT 的反量化 prologue 块，内部管理 AIV 的 MTE2/V/MTE3 流水与 UB 多缓冲，由 `ConfigBAntiquantScmc` 配置（`cmct_convertor.h:273-384`）。该模板有 5 种特化，按 weight 格式（NZ/ND）、反量化类型（PerChannel/PerGroup/MX）选择：

| 特化条件 | `UB_OUT_BUF_NUM` | `UB_IN_SIZE` | `UB_OUT_SIZE` | `VF_N` | `VF_K` | 说明 |
|---|---|---|---|---|---|---|
| NZ + PerChannel | 4 | 112 | 128 | 64 | 256 | NZ PerChannel 反量化 |
| NZ + PerGroup（INT4） | 2 | 128 | 64 | 32 | 512 | NZ PerGroup 反量化 |
| ND + PerChannel/PerTensor | 2 | 174 | 66 | 64/256 | 256/64 | ND，bTrans 决定 vfN/vfK |
| ND + MX | 2 | 128 | 66 | 64/256 | 256/64 | ND MX，含 scale after cast |
| NZ + MX | 4 | 64 | 128 | `32*KB_ELEM/ubMte2InnerSize` | `ubMte2InnerSize` | NZ MX 反量化 |

> **CMCT 与手写 AIV 驱动的关系**：CMCT 是更新的 matmul 计算模板库，AIV 反量化 prologue 库内托管。Adaptive Split / N-first 路径在 `weight_quant_batch_matmul_v2.cpp:164-170` 通过 `InvokeKernel` 分派到 CMCT，而 RegBase / BasicBlock / VCV / Custom Backward 仍使用手写 AIV 驱动。

---

## 9. AIV 核反量化计算

### 9.1 反量化核心公式

arch35 AIV 反量化的核心计算公式：

```
weightF16 = Cast(weightLowBit)           // INT4/INT8/FP4/FP8 → FP16/BF16
weightF16 = weightF16 + offset           // 可选，per-channel/per-group offset
weightF16 = weightF16 * scale            // per-tensor/per-channel/per-group scale
```

整个反量化过程在 AIV 的寄存器中完成，数据流为：

```
GM ──MTE2──▶ UB ──DataCopy──▶ RegTensor ──Cast/Add/Mul──▶ RegTensor ──DataCopy──▶ UB ──MTE3──▶ L1
                            (Load)        (Compute)                 (Store)
```

### 9.2 W8 ND PerGroup 反量化（`AntiquantW8PerGroupNK`）

`vf.h:258-343` 的 `AntiquantW8PerGroupNK` 处理 INT8 weight ND 格式 PerGroup 反量化（NK 布局）：

```cpp
for (uint16_t gIdx = 0; gIdx < param.groupNum; ++gIdx) {        // 遍历 group
    for (uint16_t nIdx = 0; nIdx < param.nBub; ++nIdx) {         // 遍历 N
        // 1. 加载 scale/offset（DIST_BRC_B16 广播）
        MicroAPI::DataCopy<XType, DIST_BRC_B16>(scale, param.scaleBaseAddr, addRegScale);
        // 2. 遍历 K（按 vlNum 分块）
        for (uint16_t kIdx = 0; kIdx < param.vlNum; ++kIdx) {
            maskWeight = MicroAPI::UpdateMask<XType>(maskWeightValue);
            // 3. 加载 weight INT8（DIST_UNPACK_B8 解包）
            MicroAPI::DataCopy<int4x2_t, DIST_UNPACK_B8>(weightIn, param.weightInBaseAddr, addRegWeight);
            // 4. Cast: INT8 → FP16（或 INT8 → FP16 → BF16）
            MicroAPI::Cast<XType, int4x2_t, castTraitNorm>(weightOut, weightIn, maskWeight);
            // 5. Add offset（可选）
            if (hasAntiquantOffset) { MicroAPI::Add(weightOut, weightOut, offset, maskWeight); }
            // 6. Mul scale
            MicroAPI::Mul(weightOut, weightOut, scale, maskWeight);
            // 7. 写回 UB（DATA_BLOCK_COPY + POST_MODE_UPDATE 地址自增）
            MicroAPI::DataCopy<XType, DATA_BLOCK_COPY, POST_MODE_UPDATE>(
                param.weightOutBaseAddr, weightOut, param.dataBlockStride, param.repeatStride, maskWeight);
        }
    }
}
```

### 9.3 W4 ND PerGroup 反量化（`AntiquantW4Pergroup*NK`）

`vf.h:445-906` 提供了 W4 ND PerGroup 反量化的多个特化，按 groupSize 选择：

| 函数 | groupSize | 说明 |
|---|---|---|
| `AntiquantW4Pergroup32NK` | 32 | 32 元素一组，用 `DIST_E2B_B16` + `Interleave` |
| `AntiquantW4Pergroup64NK` | 64 | 64 元素一组，用 `Select` 拼接 |
| `AntiquantW4Pergroup128NK` | 128 | 128 元素一组，标准流程 |
| `AntiquantW4Pergroup256NK` | 256 | 256 元素一组，双 RegTensor 并行 |
| `AntiquantW4PergroupGt128NKCase1/2` | >128 | 大 group 场景，按 128 对齐 + 尾块处理 |

W4 反量化的核心差异：INT4 以 `int4x2_t`（uint8_t）存储，需 `DIST_UNPACK4_B8` 解包（每次读取 1/4 寄存器）：

```cpp
// DIST_UNPACK4_B8 表示搬运模式如下，Vn 中一个数字 4bit(0.5Byte)：
// Vn 0 1 2 3 4 5 6 7 8 9 a b c d e f
// Vd 0 1 x x x x x x 2 3 x x x x x x
MicroAPI::DataCopy<int4x2_t, DIST_UNPACK4_B8>(weightB4Vl0, param.weightInBaseAddr, addrRegWeight);
// Cast: INT4 → FP16
MicroAPI::Cast<XType, int4x2_t, castTrait>(weightB16Vl0, weightB4Vl0, maskRegB4);
```

### 9.4 NZ 格式反量化（`AntiQuantInt4NzKnVf`）

`basic_block_vf_nz.h:62-100` 的 `AntiQuantInt4NzKnVf` 处理 NZ 格式 INT4 反量化：

```cpp
for (uint16_t LoopN1Idx = 0; LoopN1Idx < loopN1; LoopN1Idx++) {
    // scale/offset 用 DIST_BLK 广播（32B → 256B，即 16 元素 → 128 元素）
    MicroAPI::DataCopy<XType, DIST_BLK>(antiQuantScaleVreg, scaleBasePhyAddr + LoopN1Idx * BLOCK_CUBE);
    for (uint16_t LoopInnerNumIdx = 0; LoopInnerNumIdx < loopInnerNum; LoopInnerNumIdx++) {
        // 加载 INT4 weight（DIST_UNPACK4_B8）
        MicroAPI::DataCopy<int4x2_t, DIST_UNPACK4_B8>(weightS4Vreg, weightLowBitPhyAddr + ...);
        // Cast: INT4 → FP16
        MicroAPI::Cast<XType, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);
        // Add offset（可选）+ Mul scale
        if (hasAntiQuantOffset) { MicroAPI::Add(weightF16Vreg, weightF16Vreg, antiQuantOffsetVreg, maskAll); }
        MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);
        // 写回 UB（DIST_NORM_B16 或 VAG 模式）
        MicroAPI::DataCopy<XType, DIST_NORM_B16>(weightHighBitPhyAddr, weightF16Vreg, weightF16PhyAddrReg, maskAll);
    }
}
```

> **NZ 格式特性**：NZ 内轴是 C0=16（FP16/BF16）或 C0=32（INT8），scale/offset 用 `DIST_BLK` 广播（32B 块 → 256B 寄存器），weight 用 `DIST_UNPACK4_B8` 解包，写回时用 `DIST_NORM_B16` 跳写避免 bank 冲突（`WEIGHT_F16_UB_NZ_STRIDE = 65`）。

### 9.4.1 S8S4/KCG 路径 INT4→FP16→INT8 反量化（`AntiQuantS8S4NzKnGroupVf`）

`basic_block_vf_nz.h:111-164` 的 `AntiQuantS8S4NzKnGroupVf` 是 VCV 路径的 weight 反量化微核，将 INT4 weight 经 FP16 中转变换为 INT8（供 AIC 的 S8S4 MMAD 使用）。它与普通 NZ INT4 反量化（§9.4）的关键区别：**多一步 FP16→INT8 cast**，且 scale 广播用 `Select` + mask 实现：

```cpp
// 从 ubAntiQuantScaleMaskBuffer_ 加载预置 mask（0x00000000ffffffff）
MicroAPI::MaskReg maskSelect = MicroAPI::CreateMask<uint8_t>();
MicroAPI::DataCopy(maskSelect, int4NzParams.antiQuantScaleMaskPhyAddr);

for (loopN1Idx ...) {
    for (loopGroupIdx ...) {
        // ① 读取相邻 2 个 32B scale 块（各 16 个 FP16）
        MicroAPI::DataCopy<antiQuantScaleType, DIST_BLK>(antiQuantScaleVreg,  scaleBaseAddr);
        MicroAPI::DataCopy<antiQuantScaleType, DIST_BLK>(antiQuantScaleVreg1, scaleBaseAddr + ONE_BLK_ELEM_B16);
        // ② Select 拼接：前 128 元素用 scale0，后 128 元素用 scale1
        MicroAPI::Select(antiQuantScaleVreg, antiQuantScaleVreg, antiQuantScaleVreg1, maskSelect);
        for (loopGroupInnerIdx ...) {
            // ③ INT4 → FP16（DIST_UNPACK4_B8 + CAST_S4_TO_F16_TRAIT）
            MicroAPI::Cast<half, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);
            // ④ 乘 scale
            MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);
            // ⑤ FP16 → INT8（CAST_F16_TO_S8_TRAIT，带饱和 NO_SAT）
            MicroAPI::Cast<xType, half, CAST_F16_TO_S8_TRAIT>(weightS8Vreg, weightF16Vreg, maskAll);
            // ⑥ 写回 UB（DIST_PACK_B16 + VAG 6 维地址）
            MicroAPI::DataCopy<xType, DIST_PACK_B16>(weightHighBitPhyAddr, weightS8Vreg, weightHighBitPhyAddrReg, maskAll);
        }
    }
}
```

> **`ubAntiQuantScaleMaskBuffer_`**：VCV 路径 `InitKCG`（`vec_compute.h:304-309`）预置 4 个 `uint64_t` 为 `0x00000000ffffffff`，作为 `Select` 的掩码。其作用是把两个 32B scale 块（各 16 个 FP16，对应 C0_SIZE_B8=32 的前后各 16）拼成一个 256B 寄存器：前 128 元素取 `scale0`、后 128 元素取 `scale1`，实现 NZ INT8 路径（C0=32）的 per-channel scale 广播。
>
> **`CAST_F16_TO_S8_TRAIT`**：`SatMode::NO_SAT`（不饱和），`RoundMode::CAST_RINT`（四舍六入五成双），将 FP16 中间结果舍入回 INT8。
>
> **`DIST_PACK_B16`**：INT8 结果以 B16 打包写回（2 个 INT8 打包成 1 个 B16），节省 UB 写带宽。

### 9.5 MX 反量化（FP4+E8M0）

`basic_block_vf_mx.h` 提供了 MX（Microscaling）反量化微核，分两步：

1. **scale 处理**（`MxKnScaleVf` / `MxNkScaleVf`）：将 E8M0 scale（`fp8_e8m0_t`）cast 为 FP16/BF16，存入 `ubAntiQuantScaleAfterCastTotalBuffer_`。
2. **weight 反量化**（`MxKnWeightVf` / `MxNkWeightVf`）：FP4 weight 解包后 cast 为 FP16/BF16，乘以对应 group 的 scale（每 32 元素一组，`MX_GROUPSIZE = 32`）。

```cpp
// MX scale 处理（vec_compute.h:507-543）
MxFp4NdScaleParams<xType> mxFp4NdScaleParams;
mxFp4NdScaleParams.antiQuantScaleBasePhyAddr = ...;      // E8M0 scale
mxFp4NdScaleParams.antiQuantScaleF16PhyAddr0 = ...;     // cast 后 FP16 scale
if (wqmmConfig.bTrans) {
    AscendC::VF_CALL<MxNkScaleVf<xType>>(mxFp4NdScaleParams);
} else {
    AscendC::VF_CALL<MxKnScaleVf<xType>>(mxFp4NdScaleParams);
}

// MX weight 反量化（vec_compute.h:714-768）
MxFp4NdWeightParams<xType, wType> mxFp4NdWeightParams;
mxFp4NdWeightParams.antiQuantScaleF16PhyAddr0 = ...;    // cast 后 scale
mxFp4NdWeightParams.weightLowBitPhyAddr0 = ...;          // FP4 weight
mxFp4NdWeightParams.weightF16PhyAddr0 = ...;             // 反量化后 weight
AscendC::VF_CALL<MxKnWeightVf<xType, wType, vecConfig>>(mxFp4NdWeightParams);
```

> **MX 反量化特点**：scale 为 E8M0（8-bit 浮点指数），需先 cast 为 FP16/BF16；weight 为 FP4（`fp4x2_e2m1_t`），每 32 个元素共享一个 scale（`MX_GROUPSIZE = 32`）。

#### 9.5.1 E8M0 → FP16/BF16 scale 转换机制（`MxScaleVf`）

`basic_block_vf_mx.h:74-113` 的 `MxScaleVf` 是 MX 反量化的核心技巧——硬件无直接 E8M0→FP16 指令，需通过 **Interleave + ShiftRights** 两步构造 BF16，再 cast 为 FP16：

```cpp
RegTensor<uint8_t> zeroVreg;
MicroAPI::Duplicate(zeroVreg, 0);   // 全 0 寄存器

// 步骤1：Interleave 交织 E8M0 与 0，得到 [s1,0,s2,0,...] 的 uint8 序列
//   antiQuantScaleE8m0Vreg0 (前半): s1 0 s2 0 s3 0 ... s128 0
//   antiQuantScaleE8m0Vreg1 (后半): s128 0 s129 0 ... s255 0
MicroAPI::Interleave(antiQuantScaleE8m0Vreg0, antiQuantScaleE8m0Vreg1, zeroVreg, antiQuantScaleE8m0Vreg0);

// 步骤2：逻辑右移 1 位，把 [8bit E8M0, 8bit 0] 拼成 [16bit BF16{S1E8M7}]
//   原理：BF16 = sign(1) + exponent(8) + mantissa(7)，E8M0 恰好是 BF16 的高 8 位
//   右移 1 位后：[s1,0] = [10101011, 00000000] → [01010101 10000000] = BF16
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleBF16Vreg0,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg0, SHIFT_FOR_BF16, maskAll);
```

- **`SHIFT_FOR_BF16 = 1`**（`basic_block_config.h:30`）：右移 1 位。
- **目标为 `half` 时**：再额外 `Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>`（`CAST_RINT` 舍入）将 BF16 转 FP16（`basic_block_vf_mx.h:101-112`）。
- **NK 与 KN 的搬运差异**：`MxNkScaleVf` 用 `DIST_US_B8`（2 倍上采样，128→256），`MxKnScaleVf` 用 `DIST_NORM`（直接搬运 256 个）。

> **设计巧思**：利用 E8M0 与 BF16 的位级兼容性（E8M0 = BF16 高 8 位），用 Interleave 插 0 + ShiftRights 移位即可完成浮点格式转换，无需专用 cast 指令。

#### 9.5.2 FP4 weight 反量化（`MxKnWeightVf` / `MxNkWeightVf` / `AntiQuantFp4NzKnVf`）

`basic_block_vf_mx.h` 提供三个 FP4 weight 反量化入口：

| 微核 | 适用场景 | scale 载入 | weight 载入 |
|---|---|---|---|
| `MxNkWeightVf` | ND + NK | `DIST_E2B_B16`（1→16 广播） | `DIST_UNPACK4_B8` |
| `MxKnWeightVf` | ND + KN | `DIST_NORM` | `DIST_UNPACK4_B8`（按 groupIdx 内循环 32 次） |
| `AntiQuantFp4NzKnVf` | NZ + KN | `DIST_BLK`（32B→256B 广播） | `DIST_UNPACK4_B8` + VAG 6 维地址 |

`CastFp4ToF16`（`basic_block_vf_mx.h:115-129`）封装 FP4→FP16/BF16 cast：目标为 BF16 时直接 `CAST_FP4_TO_BF16_TRAIT`；目标为 FP16 时先 FP4→BF16 再 BF16→FP16（因硬件无 FP4→FP16 直转指令）。

> **NZ MX 反量化**（`AntiQuantFp4NzKnVf`，`basic_block_vf_mx.h:278-316`）：scale 按 `BLOCK_CUBE`（16）和 128 对齐，weight 用 6 维 `AddrReg` 寻址（`loopN1Idx, BLOCK_CUBE*ubMte2KSize>>1, loopGroupIdx, MX_GROUPSIZE*BLOCK_CUBE>>1, loopGroupInnerIdx, VEC_MAX_ELEM_B16>>1`），其中 4-bit 物理地址均右移 1 位（`>>1`）。

### 9.6 FP8 / S8 ND 反量化（`basic_block_vf_nd.h`）

`basic_block_vf_nd.h` 提供了 ND 格式 FP8/INT8 反量化微核：

- **`AntiQuantFP8NdNkVf`**：FP8 weight NK 布局反量化，FP8→FP32→FP16（奇偶位置分散到 2 个 FP32 寄存器）。
- **`AntiQuantS8NdKnVf` / `AntiQuantS8NdNkVf`**：INT8 weight KN/NK 布局反量化。
- **`AntiQuantInt4NdNkVf` / `AntiQuantInt4NdKnVf`**：INT4 weight ND 格式反量化。

#### 9.6.1 FP8 奇偶位置拆分机制

`basic_block_vf_nd.h:104-155` 的 `AntiQuantFP8NdNkVf` 处理 FP8（E4M3）反量化时，因 FP8→FP32 cast 会把每个 FP8 扩展为 4 字节 FP32，故将**奇数位与偶数位**分别 cast 到 2 个 FP32 寄存器，再用 `Or` 合并：

```cpp
// ① FP8 → FP32（TRAIT_0 取偶数位，TRAIT_2 取奇数位）
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_0>(weightF32Vreg0, weightF8Vreg0, maskAll);  // 偶数
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_2>(weightF32Vreg1, weightF8Vreg0, maskAll);  // 奇数
// ② FP32 → FP16（ODD/EVEN 对应）
MicroAPI::Cast<xType, float, FP32_TO_F16_ODD>(weightF16Vreg0, weightF32Vreg0, maskAll);
MicroAPI::Cast<xType, float, FP32_TO_F16_EVEN>(weightF16Vreg1, weightF32Vreg1, maskAll);
// ③ Or 合并：把奇偶两个 FP16 寄存器拼回一个完整寄存器
MicroAPI::Or<uint16_t, ZEROING>((RegTensor<uint16_t>&)weightF16Vreg0,
                                (RegTensor<uint16_t>&)weightF16Vreg0,
                                (RegTensor<uint16_t>&)weightF16Vreg1, maskAll);
```

| `CastTrait` 常量 | `RegLayout` | 含义 |
|---|---|---|
| `FP8_TO_FP32_TRAIT_0` | `ZERO` | FP8→FP32 取偶数位（第 0、2、4... 个 FP8） |
| `FP8_TO_FP32_TRAIT_2` | `TWO` | FP8→FP32 取奇数位（第 1、3、5... 个 FP8） |
| `FP32_TO_F16_ODD` | `ZERO` | FP32→FP16 取奇数位置（`CAST_ROUND`） |
| `FP32_TO_F16_EVEN` | `ONE` | FP32→FP16 取偶数位置（`CAST_ROUND`） |

> **双 RegTensor 并行**：`AntiQuantFP8NdNkVf` 一次载入 2 个 FP8 寄存器（`weightF8Vreg0/1`），分别处理并写回 2 个 FP16 输出地址（`weightF16PhyAddr0/1`，间隔 `WEIGHT_F16_UB_NZ_STRIDE * 128B`），吞吐翻倍。

#### 9.6.2 S8 / INT4 ND 反量化通用框架

`basic_block_vf_nd.h` 将 S8 与 INT4 的 ND 反量化抽象为通用三步框架，通过 `CastS8RegTensorToF16RegTensor` / `CastFp4ToF16` 适配不同 weight 类型：

```
① LoadScaleOffset   ──  scale/offset 载入（PerTensor 用 Duplicate，PerChannel 用 DIST_BRC_B16 / DIST_NORM）
② LoadWeight + Cast  ──  weight 低比特 → FP16/BF16（DIST_UNPACK_B8 用于 INT8/FP8，DIST_UNPACK4_B8 用于 INT4/FP4）
③ Add + Mul + Store  ──  (+ offset) * scale，DataCopy 写回 UB（DATA_BLOCK_COPY + POST_MODE_UPDATE）
```

| 微核 | weight 类型 | 载入模式 | Cast 路径 | 外轴/内轴 |
|---|---|---|---|---|
| `AntiQuantB8CommonNdKn` | INT8/FP8 | `DIST_UNPACK_B8` | S8→FP16（或 S8→FP16→BF16） | 外轴 K，内轴 N |
| `AntiQuantB8CommonNdNk` | INT8/FP8 | `DIST_UNPACK_B8` | S8→FP16（或 S8→FP16→BF16） | 外轴 N，内轴 K |
| `AntiQuantInt4NdNk` | INT4 | `DIST_UNPACK4_B8` | S4→FP16（或 S4→BF16） | 外轴 N，内轴 K |
| `AntiQuantInt4NdKn` | INT4 | `DIST_UNPACK4_B8` | S4→FP16（或 S4→BF16） | 外轴 K，内轴 N |

> **BF16 目标的两步 cast**：当 `xType` 为 `bfloat16_t` 时，`CastS8RegTensorToF16RegTensor`（`basic_block_vf_nd.h:255-268`）先 S8→FP16 再 FP16→BF16（`FP16_TO_BF16_TRAIT`，`CAST_RINT`），因硬件无 S8→BF16 直转指令。FP4 路径的 `CastFp4ToF16` 同理（§9.5.2）。
>
> **`__VEC_SCOPE__`**：`AntiQuantB8CommonNdKn` / `AntiQuantInt4NdNk` 等微核用 `__VEC_SCOPE__ { ... }` 包裹寄存器计算体，向编译器标记 Vector 计算作用域，便于寄存器分配优化。
>
> **`Adds` vs `Add`**：PerTensor offset 为标量，用 `MicroAPI::Adds(reg, reg, offsetValue, mask)`（标量加）；PerChannel offset 为向量，用 `MicroAPI::Add(reg, reg, offsetReg, mask)`（向量加）。`AddMulWeightF16RegTensorNdKn/Nk`（`basic_block_vf_nd.h:270-322`）通过 `if constexpr (antiQuantType == PER_TENSOR)` 在编译期选择。

### 9.7 AIV 反量化粒度（`VfConfig`）

`basic_block_config.h:198-221` 的 `GetVfConfig` 根据 weight 格式与转置决定 AIV 每次 V 计算的粒度（`vfNStandardLen × vfKStandardLen`）：

| weight 格式 | bTrans | vfN | vfK | 说明 |
|---|---|---|---|---|
| ND | true | 64 | 256 | ND 转置，外轴 N 小内轴 K 大 |
| ND | false | 256 | 64 | ND 非转置，外轴 K 大内轴 N 小 |
| NZ | false（MX） | `32 * KB_ELEM<half> / ubMte2InnerSize` | `ubMte2InnerSize` | NZ MX，动态计算 |
| NZ | false（INT8） | 64 | 512 | NZ INT8（S8S4） |
| NZ | false（FP16） | 64 | 256 | NZ FP16/BF16 |

> **C:V 协同**：`vfN × vfK` 是 AIV 一次反量化产出的 weight tile 大小，须与 AIC 单次 MMAD 的 `baseN × baseK` 匹配（通过 `vecCubeNRatio` / `vecCubeKRatio` 调整，见 `arch35_tiling_data.h:126-129`）。

---

## 10. VCV 路径 Y 反量化

### 10.1 Y 反量化公式

VCV 路径中 AIC 输出 INT32 累加结果到 UB，AIV 完成 Y 反量化：

```
yF16 = Cast(yInt32, FP32)              // INT32 → FP32
yF32 = yF32 * perChannelScale          // 乘 per-channel scale（N 维度）
yF32 = yF32 * perTokenScale            // 乘 per-token scale（M 维度）
yF32 = yF32 + bias                     // 可选，加 bias
yF16 = Cast(yF32, FP16/BF16)           // FP32 → FP16/BF16
```

### 10.2 `AntiQuantYB32` 微核

`anti_quant_y_vf.h:46-92` 的 `AntiQuantYB32` 实现 Y 反量化：

```cpp
template <typename yType, bool hasBias>
__aicore__ inline void AntiQuantYB32(LocalAddressYParam<yType>& localAddressParam, ...)
{
    __VEC_SCOPE__
    {
        RegTensor<int32_t> yOriginVreg;
        RegTensor<float> yVreg;
        RegTensor<float> antiQuantCScaleVreg;   // per-channel scale
        RegTensor<float> antiQuantKScaleVreg;   // per-token scale
        RegTensor<float> biasVreg;
        RegTensor<yType> yF16Vreg;
        MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MaskPattern::ALL>();

        for (uint16_t nId = 0; nId < ubLoopN; nId++) {
            if constexpr (hasBias) {
                MicroAPI::DataCopy<float, DIST_NORM>(biasVreg, biasPhyAddr + nId * nRealVRegSize);
            }
            MicroAPI::DataCopy<float, DIST_NORM>(antiQuantCScaleVreg, cScalePhyAddr + nId * nRealVRegSize);
            for (uint16_t mId = 0; mId < ubLoopM; mId++) {
                // 1. 加载 INT32 Y（AIC FIXP 写入）
                MicroAPI::DataCopy<int32_t, DIST_NORM>(yOriginVreg, yOriginPhyAddr + yOffset);
                // 2. 加载 per-token scale（DIST_BRC_B32 广播）
                MicroAPI::DataCopy<float, DIST_BRC_B32>(antiQuantKScaleVreg, kScalePhyAddr + mId);
                // 3. Cast: INT32 → FP32
                MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);
                // 4. Mul perChannelScale
                MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);
                // 5. Mul perTokenScale
                MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);
                // 6. Add bias（可选）
                if constexpr (hasBias) { MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll); }
                // 7. Cast: FP32 → FP16/BF16
                MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);
                // 8. 写回 UB（DIST_PACK_B32 打包）
                MicroAPI::DataCopy<yType, DIST_PACK_B32>(yPhyAddr + ubYOffset * 2, yF16Vreg, yResultMask);
            }
        }
    }
}
```

> **`__VEC_SCOPE__`**：Vector 计算作用域标记，确保内部寄存器分配优化。
>
> **`DIST_BRC_B32`**：per-token scale 是标量（每 M 行一个），用 B32 广播到整个寄存器。
>
> **`DIST_PACK_B32`**：FP16/BF16 结果以 B32 打包写回 UB，节省 UB 空间。

### 10.3 VCV Y 反量化数据流

```
AIC L0C(INT32) ──FIXP──▶ UB(ubOutputS32Buffer_, INT32)
                                │
                      SYNC_AIC_FIX_AIV_VF_FLAG(3)
                                ▼
AIV V 管道: Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → Add(bias) → Cast(FP32→F16)
                                │
                                ▼
                         UB(yF16) ──MTE3──▶ GM(y, FP16/BF16)
```

1. AIC `GetTensorC(ubOutputS32Buffer_)` 触发 FIXP 将 L0C(INT32) 写入 UB（`TPosition::LCM`）。
2. AIC `SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG)` 通知 AIV 可读取。
3. AIV `WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG)` 等待后，`AntiQuantYWithKc` 在 V 管道完成反量化。
4. AIV `CopyYUbToGm` 通过 MTE3 将 FP16/BF16 结果写回 GM。

---

## 11. AIV 核 `VecAntiQuantConfig` 模板定制

### 11.1 7 种配置

`weight_quant_batch_matmul_v2.cpp:74-85` 定义了 7 种 `VecAntiQuantConfig`，由 tiling key 的 `TEMPLATE_CUSTOM` 字段选择，控制 AIV 的 MTE2 搬运粒度与 buffer 数量：

| `TEMPLATE_CUSTOM` | 值 | `ubMte2InnerSize` | `ubMte2BufferNum` | 典型场景 |
|---|---|---|---|---|
| `MTE2_INNER_SIZE_512_BUF_NUM_2` | 0 | 512 | 2 | 默认浮点路径 |
| `MTE2_INNER_SIZE_512_BUF_NUM_4` | 1 | 512 | 4 | 大 batch 浮点 |
| `MTE2_INNER_SIZE_1024_BUF_NUM_2` | 2 | 1024 | 2 | 大 K 浮点 |
| `MTE2_INNER_SIZE_256_BUF_NUM_4` | 3 | 256 | 4 | 小 K 浮点 |
| `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 4 | 512 | 2/4 | W8 时 buf=4，其余 buf=2 |
| `MTE2_INNER_SIZE_256_BUF_NUM_2` | 5 | 256 | 2 | 小 K 310R6 |
| `MTE2_INNER_SIZE_1024_BUF_NUM_4` | 6 | 1024 | 4 | 大 K 大 batch |

```cpp
struct VecAntiQuantConfig {
    uint64_t ubMte2BufferNum = 2;
    uint64_t ubMte2InnerSize = 512;
};
```

- **`ubMte2InnerSize`**：AIV 单次 MTE2 搬运的内轴（K 方向）元素数，决定 UB weight 输入单 buffer 大小。
- **`ubMte2BufferNum`**：UB weight 输入 buffer 数（2 或 4），决定 ping-pong 流水深度。

### 11.2 CMCT 路径的配置推导

CMCT 路径的 `InvokeKernel`（`cmct_convertor.h:467-491`）同样从 `TEMPLATE_CUSTOM` 推导 `UB_MTE2_INNER_SIZE` 与 `UB_MTE2_BUF_NUM`，传入 `ScmcKernel` 模板：

```cpp
static constexpr uint32_t UB_MTE2_INNER_SIZE = TemplateCustom == 0 || TemplateCustom == 1 || TemplateCustom == 4 ?
                                                   512 :
                                               TemplateCustom == 2 || TemplateCustom == 6 ? 1024 : 256;
static constexpr uint32_t UB_MTE2_BUF_NUM = TemplateCustom == 0 || TemplateCustom == 2 ||
                                                    (TemplateCustom == 4 && B8) || TemplateCustom == 5 ?
                                                2 : 4;
```

> **W8 特殊处理**：`TEMPLATE_CUSTOM == 4`（`MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT`）时，INT8 weight 用 4 buffer，其余用 2 buffer（`B8 = IsSameType<DTYPE_WEIGHT, int8_t>`）。

---

## 12. AIV 核端到端数据流

### 12.1 BasicBlock / RegBase 路径（浮点反量化）

```
GM(weight, INT4/8/FP4/FP8) ──MTE2──▶ UB(weightInputLowBit) ──V(Cast+Add+Mul)──▶ UB(weightF16) ──MTE3──▶ L1(BL1)
GM(scale, FP16/BF16) ──MTE2──▶ UB(scale) ────────▲
GM(offset, FP16/BF16) ──MTE2──▶ UB(offset) ──────┘
                                                                    │
                                                          AIV↔AIC 跨核同步
                                                                    ▼
                                                          AIC MTE1: L1(BL1)→L0B
```

1. AIV `CopyGmToUb`（MTE2）：从 GM 读取低比特 weight、scale、offset 到 UB。
2. AIV `WeightAntiQuantCompute`（V）：在寄存器中完成 Cast + Add + Mul，结果写回 UB。
3. AIV `WeightHighBitUbToL1`（MTE3）：将反量化后 weight 从 UB 搬到 L1（BL1）。
4. AIV `SetAivToAic`：通知 AIC weight 就绪。
5. AIC `WaitAivToAic` 后 `LaunchMatmul`：MTE1 从 L1 读 weight 到 L0B，MMAD 计算。

### 12.2 VCV 路径（INT8 Cube + Y 反量化）

```
GM(weight, INT8) ──MTE2──▶ UB ──V(反量化)──▶ UB(INT8) ──MTE3──▶ L1(BL1, INT8) ──MTE1──▶ L0B(INT8) ──┐
                                                                                                      ├──▶ MMAD ──▶ L0C(INT32)
GM(scale, FP16) ──MTE2──▶ UB ──────────────────────────────────────────────────────────────▶ V(反量化)  │
                                                                                                          ▼
GM(perTokenScale, FP32) ──MTE2──▶ UB ────────────────────────────────────────────────────▶ V(Y反量化) ──▶ UB(yF16) ──MTE3──▶ GM(y)
GM(perChannelScale, FP32) ──MTE2──▶ UB ──────────────────────────────────────────────────▶ V(Y反量化)
GM(bias, FP32) ──MTE2──▶ UB ─────────────────────────────────────────────────────────────▶ V(Y反量化)
```

1. AIV 将 INT8 weight 反量化为 INT8（KCG 路径，scale 为 FP16），MTE3 写入 L1（BL1）。
2. AIC `LaunchMatmul`：MTE1 将 AL1→L0A(FP16)、BL1→L0B(INT8)，MMAD 完成 `FP16 × INT8 → INT32`（S8S4 指令）。
3. AIC `GetTensorC(ubOutputS32Buffer_)` 触发 FIXP 将 L0C(INT32) 写入 UB。
4. AIV `AntiQuantYWithKc` 在 V 管道完成 INT32→FP32→FP16 的 Y 反量化。
5. AIV `CopyYUbToGm` 通过 MTE3 将 Y 写回 GM。

### 12.3 Custom Backward 路径（workspace 缓存）

```
GM(weight, INT4/8) ──MTE2──▶ UB ──V(反量化)──▶ UB(weightF16) ──MTE3──▶ workspace(缓存) ──MTE2──▶ L1(BL1)
```

1. AIV `ProcessVector` 多核并行反量化 weight，结果写入 workspace（`WEIGHT_CACHE_COUNT` 块轮询）。
2. AIC 从 workspace 读取反量化后 weight 到 L1，进行 MMAD。
3. AIV 通过 `NotifyCube` / `WaitForCube` 与 AIC 同步，确保 weight 就绪。

---

## 13. AIV 核路径选择与 tiling key

### 13.1 AIV 路径选择优先级

Host 侧 `op_host/op_tiling/arch35/` 下各路径注册了 `REGISTER_TILING_TEMPLATE_WITH_ARCH`，带优先级。AIV 参与的路径（浮点反量化）与不参与的路径（FixPipe 硬件反量化）通过 `ALGORITHM` 字段区分：

| `ALGORITHM` | 值 | AIV 参与 | 说明 |
|---|---|---|---|
| `WQBMMV2_ALGO_VECTOR_ANTIQUANT` | 0 | 是 | 矢量核反量化（AIV 做 Cast+Add+Mul，AIC 做浮点 MMAD） |
| `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` | 2 | 否 | FixPipe 硬件反量化（AIC 做定点 MMAD + 硬件反量化，AIV 不参与） |

### 13.2 AIV 反量化类型 tiling key

`weight_quant_batch_matmul_v2_arch35_tiling_key.h:111-115`：

```cpp
#define WQBMMV2_ANTIQUANT_TYPE_NONE 0
#define WQBMMV2_ANTIQUANT_TYPE_PER_TENSOR 1    // per-tensor：单一 scale/offset
#define WQBMMV2_ANTIQUANT_TYPE_PER_CHANNEL 2   // per-channel：N 维度 scale/offset
#define WQBMMV2_ANTIQUANT_TYPE_PER_GROUP 3     // per-group：K 维度分 group 的 scale/offset
#define WQBMMV2_ANTIQUANT_TYPE_MX 4            // MX：FP4+E8M0，每 32 元素一组 scale
```

- **PerTensor**：AIV 只读取 1 个 scale/offset 标量，`Duplicate` 广播到寄存器（`vec_compute.h:456-460`）。
- **PerChannel**：AIV 读取 `[1, N]` 的 scale/offset，`DIST_BRC_B16` 广播到寄存器。
- **PerGroup**：AIV 读取 `[CeilDiv(K, groupSize), N]` 的 scale/offset，按 group 遍历。
- **MX**：AIV 读取 `[CeilDiv(K, 32), N]` 的 E8M0 scale，先 cast 为 FP16 再用。

---

## 14. 总结

### 14.1 AIV 核使用的核心要点

1. **AIV 核专司元素级运算**：arch35 上每个 AI Core 含 1 个 AIC + 2 个 AIV（`MIX_AIC_1_2`），AIV 内部有 MTE2/V/MTE3 三条管道与 UB（248KB）/Vector Register（256B 宽）寄存器堆。
2. **三套任务比**：浮点反量化路径用 `MIX_AIC_1_2`（1 AIC : 2 AIV），310R6 用 `MIX_AIC_1_1`，定点 FixPipe 路径（ASW / IterBatch）用 `AIC_ONLY`（**AIV 不参与**，`if ASCEND_IS_AIV { return; }`）。
3. **双子核并行**：arch35 AIV 核含 2 个子核（`SUB_BLOCK_NUM = 2`），通过 `GetSubBlockIdx()` 区分，按 N 或 K 二切分协同搬运 weight。
4. **MicroAPI 编程模型**：AIV 使用 `AscendC::MicroAPI` 命名空间，核心是 `RegTensor<T>`（矢量寄存器）、`MaskReg`（掩码）、`AddrReg`（地址寄存器）三类抽象。
5. **5 种 UB 布局**：根据 weight 格式（ND/NZ）、反量化类型（PerChannel/PerGroup/MX）、数据类型（INT4/INT8/FP8/FP4），AIV UB 有 5 种布局（`GetBufferConfig`），输出 buffer 数为 2 或 4。
6. **四套 AIV 驱动**：`BasicBlockLibVectorAntiQuantCompute`（BasicBlock/VCV）、`WeightQuantBatchMatmulV2RegBaseCommonKernel` AIV 侧（RegBase）、`WeightQuantVcvMatmulBasicBlock` AIV 侧（VCV）、`ProcessVector`（Custom Backward），CMCT 路径用 `BlockPrologue` 库内托管。
7. **反量化公式**：`weightF16 = Cast(weightLowBit) + offset) * scale`，在寄存器中完成，支持 PerTensor/PerChannel/PerGroup/MX 四种反量化类型。
8. **AIV↔AIC 跨核同步**：通过 `CrossCoreSetFlag<SYNC_MODE4, PIPE_*>` / `CrossCoreWaitFlag` 与 `SYNC_AIV_AIC_FLAG=8` / `SYNC_AIC_AIV_FLAG=9` 等 flag 实现，双 flag 机制（`flag + FLAG_ID_MAX`）支持 ping-pong，四 flag 机制支持 4 buffer。
9. **VCV Y 反量化**：VCV 路径 AIC 输出 INT32 到 UB，AIV 在 V 管道完成 INT32→FP32→FP16 的 Y 反量化（`AntiQuantYB32`），是唯一由 AIV 完成输出反量化的路径。
10. **7 种 `VecAntiQuantConfig`**：由 `TEMPLATE_CUSTOM` 选择，控制 AIV MTE2 搬运粒度（256/512/1024）与 buffer 数（2/4），适配不同 batch/K 场景。
11. **AIV 核数对齐**：AIV 的 `curBlockIdx_` 需除以 `GetTaskRation()` 对齐到 AIC 核索引，因 1:2 任务比下 AIV 总数是 AIC 的 2 倍。
12. **GM→UB 2D 搬运**：AIV 所有 MTE2 搬运经 `DataCopyPad2D`（`tool_arch35.h:85-108`）封装 `DataCopyPad`，自动处理尾块 32B 对齐补 0 与 INT4/FP4 步长折半；`GetKBUnit<T>()` 提供 1KB 元素数换算（int4=2048，int8=1024，half=512，float=256）。
13. **L1 weight 双缓冲**：AIV 反量化后 weight 写入 L1 的 `weightF16L1_[(cvLoopIdx_ & 1) * weightF16L1DbOffset_]` 双缓冲（FP16 输出 512KB / INT8 输出 504KB 预留 quantScale），通过 `ComputeWeightHighBitL1Offset` 计算 ND/NZ 两种偏移，`l1SplitTwoVecExternalOffset` 实现双子核协同写入。
14. **MX scale 转换巧思**：E8M0 与 BF16 位级兼容（E8M0 = BF16 高 8 位），AIV 用 `Interleave`(插 0) + `ShiftRights`(右移 1) 两步完成 E8M0→BF16，再 cast 为 FP16（`MxScaleVf`），无需专用指令。
15. **FP8 奇偶拆分**：FP8→FP32 cast 会 4 倍扩展，AIV 用 `FP8_TO_FP32_TRAIT_0/ZERO`（偶数位）与 `TRAIT_2/TWO`（奇数位）分别 cast 到 2 个 FP32 寄存器，再 `FP32_TO_F16_ODD/EVEN` 转 FP16，最后 `Or` 合并（`AntiQuantFP8NdNkVf`）。
16. **S8S4/KCG 两步 cast**：VCV 路径 INT4 weight 需转 INT8 喂 S8S4 MMAD，AIV 用 INT4→FP16→INT8 两步 cast（`AntiQuantS8S4NzKnGroupVf`），scale 广播用预置 mask（`ubAntiQuantScaleMaskBuffer_` = `0x00000000ffffffff`）+ `Select` 拼接相邻两块。
17. **BF16 两步 cast**：硬件无 S8→BF16 / FP4→FP16 直转指令，AIV 统一走"低比特→FP16→BF16"或"FP4→BF16→FP16"两步 cast，由 `CastS8RegTensorToF16RegTensor` / `CastFp4ToF16` 封装。
18. **PerTensor 标量优化**：PerTensor 反量化只读 1 个 scale/offset 标量存入成员变量，用 `MicroAPI::Duplicate`（广播）+ `MicroAPI::Adds`（标量加）替代向量搬运与向量加，节省 UB 与搬运开销。

### 14.2 AIV 核与其他层级的协作

| 层级/单元 | 与 AIV 核的关系 |
|---|---|
| **AIC（立方体核）** | 1:2 配对，AIV 负责 weight 反量化与 Y 反量化，通过 L1 与 AIC 交接数据，跨核同步 |
| **L1（TSCM）** | AIC/AIV 共享，AIV 的 MTE3 写反量化 weight 到 L1（BL1），AIC 的 MTE1 从 L1 读 |
| **UB（LCM）** | AIV 私有（248KB），存放 weight 低比特输入、反量化后 weight、scale/offset、Y 反量化中间结果 |
| **Vector Register** | AIV 私有（256B 宽），反量化计算的核心载体，通过 MicroAPI 操作 |
| **GM（HBM）** | weight/scale/offset 的源、Y 的目的（VCV）；AIV 通过 MTE2 读 GM→UB，MTE3 写 UB→GM |
| **L0A/L0B/L0C** | AIC 私有，AIV 无法访问；VCV 路径 L0C(INT32) 通过 FIXP 写入 UB 后由 AIV 接管 Y 反量化 |

### 14.3 关键文件索引

| 关注点 | 文件:行号 |
|---|---|
| AIV 任务比 | `weight_quant_batch_matmul_v2.cpp:154`（`MIX_AIC_1_2`）、`:180`（`MIX_AIC_1_1`）、`arch35_tiling_key.h:591`（`AIC_ONLY`） |
| AIV 硬件常量 | `tool_arch35.h:45-59`（`L1_SIZE`、`VEC_MAX_ELEM_B16`、`SYNC_*`）、`reg_base_tiling.cpp:36`（`UB_SIZE_V100`） |
| AIV 双子核 | `cmct_convertor.h:389-393`（`SUB_BLOCK_NUM`）、`basic_block.h:140-142、194-195`（N/K 切分） |
| AIV 核索引对齐 | `basic_block_controller.h:52-54`（`GetTaskRation`）、`reg_base_common.h:560-564` |
| AIV MicroAPI 寄存器 | `vf.h:25-36`（`RegTensorActualT`）、`vec_compute.h:44-49`（`AddrReg`/`MaskReg`/`RegTensor`） |
| AIV UB 5 种布局 | `basic_block_config.h:91-196`（`GetNzBufferInfo`/`GetS8S4NzBufferInfo`/`GetNdBufferInfo`/`GetMxFp4NdBufferInfo`/`GetMxFp4NzBufferInfo`） |
| AIV UB 实际分配 | `vec_compute.h:207-243`（`Init`）、`:251-272`（`InitMX`）、`:284-322`（`InitKCG` VCV 复用） |
| AIV 管道与 HardEvent | `vec_compute.h:327-353`（`WaitVToMTE2`/`SetVToMTE2`）、`:378-380`（`MTE2_V`）、`:636-642`（`V_MTE3`/`MTE3_V`） |
| AIV BasicBlock 驱动 | `basic_block.h:117-169`（`ComputeBasicBlockAivNdNkNzKn`）、`:177-223`（`ComputeBasicBlockAivNdKn`）、`:255-264`（`ComputeBasicBlock` 分派） |
| AIV `BasicBlockLibVectorAntiQuantCompute` | `vec_compute.h:52-179`（类定义）、`:359-382`（`CopyGmToUb`）、`:597-646`（`WeightAntiQuantCompute`）、`:1514`（`WeightHighBitUbToL1`） |
| AIV RegBase 驱动 | `reg_base_common.h:713-801`（`InitUbBuffer`）、`:849-942`（`CopyInWeight`/`CopyInScaleOffset`）、`:1469-1586`（`AntiQuantCompute`/`CopyVecOut2L1`）、`:1599-1792`（`BL1Process*`）、`:2133-2138`（`VectorProcess`） |
| AIV VCV 驱动 | `vcv_basic_block.h:145-186`（`ComputeBasicBlockNzKn` AIV 侧）、`:191-226`（`IterateNzKnWithKAiv`）、`vec_compute.h:547-584`（`CopyKcScaleBiasGmToUb`） |
| AIV Y 反量化 | `anti_quant_y_vf.h:46-92`（`AntiQuantYB32`）、`vec_compute.h`（`AntiQuantYWithKc`/`CopyYUbToGm`） |
| AIV Custom Backward 驱动 | `custom_weight_nz.h:543-567`（`ProcessVector`）、`:593-639`（`AntiquantWeight`）、`:520-538`（`AntiQuantCompute`） |
| AIV W8 PerGroup 反量化微核 | `vf.h:258-343`（`AntiquantW8PerGroupNK`）、`:345-442`（`AntiquantPerGroupKN`） |
| AIV W4 PerGroup 反量化微核 | `vf.h:445-562`（`AntiquantW4Pergroup32NK`）、`:564-634`（`64NK`）、`:636-687`（`128NK`）、`:689-756`（`256NK`）、`:758-906`（`Gt128NKCase1/2`） |
| AIV NZ 反量化微核 | `basic_block_vf_nz.h:62-100`（`AntiQuantInt4NzKnVf`）、`:111-164`（`AntiQuantS8S4NzKnGroupVf`，S8S4/KCG INT4→FP16→INT8） |
| AIV ND 反量化微核 | `basic_block_vf_nd.h:104-155`（`AntiQuantFP8NdNkVf`/`AntiQuantFP8NdKnVf`，奇偶拆分）、`:365-412`（`AntiQuantB8CommonNdKn`）、`:414-456`（`AntiQuantB8CommonNdNk`）、`:458-507`（`AntiQuantInt4NdNk`）、`:509-559`（`AntiQuantInt4NdKn`）、`:255-268`（`CastS8RegTensorToF16RegTensor`） |
| AIV MX 反量化微核 | `basic_block_vf_mx.h:74-113`（`MxScaleVf`，E8M0→BF16/FP16）、`:131-187`（`MxNkScaleVf`/`MxKnScaleVf`）、`:189-276`（`MxNkWeightVf`/`MxKnWeightVf`）、`:278-316`（`AntiQuantFp4NzKnVf`/`Fp4Nz`）、`:115-129`（`CastFp4ToF16`）、`vec_compute.h:507-543`（`MxScaleProcess`）、`:714-768`（`AntiQuantProcessNdMx`） |
| AIV GM→UB 搬运机制 | `tool_arch35.h:85-108`（`DataCopyPad2D`，含 INT4/FP4 折半）、`:110-123`（`GetKBUnit<T>`，1KB 元素数） |
| AIV L1 weight 双缓冲 | `basic_block.h:79-88`（`weightF16L1DbOffset_`，504KB/512KB）、`vec_compute.h:650-672`（`ComputeWeightHighBitL1Offset`，ND/NZ 偏移公式） |
| AIV `UpdateGlobalAddr` | `vec_compute.h:181-202`（VCV vs 非 VCV 分支、`CACHE_MODE_DISABLE`） |
| AIV `CopyGmToUb` | `vec_compute.h:359-382`（MX 搬运顺序）、`:384-423`（`CopyWeightGmToUb`）、`:436-468`（`CopyAntiQuantParamsGmToUb` 4 路径） |
| AIV `WeightAntiQuantProcess` | `vec_compute.h:678-691`（外轴/内轴映射分派） |
| AIV 跨核同步常量 | `tool_arch35.h:53-59`（`SYNC_AIV_AIC_FLAG=8`、`SYNC_AIC_AIV_FLAG=9`、`SYNC_AIC_FIX_AIV_VF_FLAG=3`、`SYNC_AIV_MTE3_AIC_FIX_FLAG=4`、`FLAG_ID_MAX=16`） |
| AIV BasicBlock 跨核同步 | `basic_block.h:287-328`（`SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv`） |
| AIV RegBase 跨核同步 | `reg_base_common.h:225-316`（`NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube`） |
| AIV VCV 跨核同步 | `vcv_basic_block.h:54-86`（模板化 `SetAivToAic<pipe>`/`WaitAicToAiv<pipe>`） |
| AIV Custom 跨核同步 | `custom_weight_nz.h:717-720`（`NotifyCube`）、`:564`（`SYNC_AIV_ONLY_ALL_FLAG`） |
| AIV `VecAntiQuantConfig` | `weight_quant_batch_matmul_v2.cpp:74-85`（7 种配置）、`basic_block_config.h:58-61`（结构定义）、`arch35_tiling_key.h:102-109`（`TEMPLATE_CUSTOM` 值） |
| AIV `VfConfig` | `basic_block_config.h:198-221`（`GetVfConfig`） |
| AIV CMCT `BlockPrologue` | `cmct_convertor.h:418-421`（`BlockPrologue`）、`:273-384`（`ConfigBAntiquantScmc` 5 种特化）、`:467-491`（`InvokeKernel` 配置推导） |
| AIV 反量化类型 tiling key | `arch35_tiling_key.h:111-115`（`ANTIQUANT_TYPE`）、`:88-90`（`ALGORITHM`） |
| AIV UB 平台参数 | `basic_block_tiling.h:42-56`（`PlatformParam.ubSize`）、`reg_base_tiling.cpp:36`（`UB_SIZE_V100`）、`:98-101`（填充） |

---

> **配套文档**：
> - [`arch35_cube_core.md`](arch35_cube_core.md)：立方体核（AIC）详细介绍
> - [`arch35_l0.md`](arch35_l0.md)：Cube 核 L0A/L0B/L0C 缓存详细介绍
> - [`arch35_l1.md`](arch35_l1.md)：Cube/AIV 共享 L1（TSCM）缓存详细介绍
> - [`arch35_l2_cache.md`](arch35_l2_cache.md)：L2 Cache 详细介绍
> - [`arch35_registers.md`](arch35_registers.md)：寄存器详细介绍
> - [`arch35_tiling.md`](arch35_tiling.md)：Tiling 策略详细介绍
