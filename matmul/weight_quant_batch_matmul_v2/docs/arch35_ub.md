# arch35 平台 Unified Buffer（UB）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上对 **Unified Buffer（UB，统一缓冲）** 的使用方式，包括 UB 在 arch35 内存层级中的位置与容量、UB 的 `TPosition` 标识与对齐约束、AIV 三管道（MTE2/V/MTE3）与 UB 的关系及 HardEvent 同步、UB 缓冲配置结构（`UbBufferInfo`）与 5 种 UB 布局（`GetBufferConfig`）、UB 实际分配（BasicBlock `Init`/`InitMX`/`InitKCG`、RegBase `InitUbBuffer`、VCV `ubOutputS32Buffer_` 复用、Custom `TBuf`+Queue、CMCT 库内托管）、UB 多缓冲机制（2/4 buffer ping-pong 与按位与优化）、Host 侧 UB 预算求解（`UB_SIZE_V100`、`SetBubTiling`、`GetUbLoadSize`）、GM→UB 2D 搬运机制（`DataCopyPad2D` 与 `GetKBUnit`）、UB bank 冲突规避（`WEIGHT_F16_UB_NZ_STRIDE`）、UB 反量化计算与写回（含 MX NZ MTE3 对齐处理 `CopyWeightHighBitForAligned`/`Unaligned`）、VCV 路径 Y 反量化 V 管道实现（`AntiQuantYB32`）、UB 跨核同步双 flag 机制（`FLAG_ID_MAX`）、UB 生命周期收尾（`End`）、UB 与各层级的协作关系、端到端的 UB 数据流、RegBase 路径 UB 详细流水（`BL1ProcessNK1Vs1`/`VectorRegCompute`），以及 UB 性能调优要点与流水时序图。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`L1_SIZE=512`、`MX_GROUPSIZE=32`、`VEC_MAX_ELEM_B16`、`C0_SIZE_B8=32`、`FP32_BLOCK_SIZE=8`、`ONE_BLK_SIZE`、`DataCopyPad2D`、`GetKBUnit<T>`、`CeilAlign/CeilDiv`、同步 flag
> - `op_kernel/arch35/n_first/basic_block_config.h`：`UbBufferInfo` 结构、`WEIGHT_F16_UB_NZ_STRIDE=65`、`SHIFT_FOR_BF16=1`、`WqmmConfig`、`VecAntiQuantConfig`、`UbConsumeConfig`、`L1ConsumeConfig`、5 种 `GetBufferConfig` 特化（`GetNzBufferInfo`/`GetS8S4NzBufferInfo`/`GetNdBufferInfo`/`GetMxFp4NdBufferInfo`/`GetMxFp4NzBufferInfo`）、`VfConfig`/`GetVfConfig`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：`BasicBlockLibVectorAntiQuantCompute` 类（`UB_AVAILABLE_SIZE=248KB`、`Init`/`InitMX`/`InitKCG` UB 分配、`WaitVToMTE2`/`SetVToMTE2`、`CopyGmToUb`/`CopyWeightGmToUb`/`CopyAntiQuantParamsGmToUb`、`WeightAntiQuantCompute`/`WeightHighBitUbToL1`、`CopyWeightHighBitForAligned`/`Unaligned`（MX NZ MTE3 对齐）、`CopyKcScaleBiasGmToUb`/`AntiQuantYWithKc`/`CopyYUbToGm`、`CalLocalAddrForYVf`、`ComputeWeightHighBitL1Offset`、`End` 生命周期收尾）
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：Y 反量化 V 管道实现 `AntiQuantYB32`（`DIST_BRC_B32` 广播 perTokenScale、`DIST_PACK_B32` 打包 FP16 写回 UB、`C32_TO_FP32_TRAIT`/`FP32_TO_F16` CastTrait）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：L1 weight 双缓冲（`weightF16L1DbOffset_`，504KB/512KB）、`ComputeBasicBlockAivNdNkNzKn`/`ComputeBasicBlockAivNdKn` UB 流水驱动
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV `ubOutputS32Buffer_`（248KB，AIC/AIV 复用）、`InitKCG` 复用 UB 前 128KB、`SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv` 双 flag 跨核同步
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase `InitUbBuffer`（`TPosition::VECIN`/`VECOUT` 分配、`bubpingpong_`/`bl1pingpong_`）、`CopyInWeight`/`CopyInScaleOffset`、`CopyVecOut2L1`、`MAX_BL1_BUF_NUM`、`BL1ProcessNK1Vs1`/`BL1ProcessNK1VsN`/`VectorRegCompute` UB 流水、`NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube` 双 flag 跨核同步
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `ConfigBAntiquantScmc` 5 特化（`UB_OUT_BUF_NUM`/`UB_IN_SIZE`/`UB_OUT_SIZE`）、`InvokeKernel` 推导 `UB_MTE2_INNER_SIZE`/`UB_MTE2_BUF_NUM`、`BlockPrologue` 库内托管
> - `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h`：Custom Backward 路径 UB（`originWeightQueue_`/`weightOutputQueue_` TBuf+Queue 模型、`weight16Tbuf_`/`weight32Tbuf_`）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`UB_SIZE_V100=248KB`、`BLK_NUM_V100=32`、`SetBubTiling`、`GetBubTilingA16W8NDPerGroup`/`GetBubTilingA16W4NZ`/`GetBubTilingA16W4ND`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：`PlatformParam.ubSize`、`GetUbLoadSize`、UB 预算校验 `GetUbLoadSize() > platformParam_.ubSize * BITS_8`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：CMCT 路径 `UB_SIZE_V100=248KB` 校验

---

## 1. 概述

### 1.1 UB 在 arch35 内存层级中的位置

arch35 NPU 的内存层级呈「GM → L2 Cache → L1/TSCM → L0A/L0B/L0C（AIC 私有）/ UB（AIV 私有）」的多级结构。**Unified Buffer（UB，统一缓冲）是矢量核（AIV）私有的片上 SRAM**，位于 AIV 核内部，是 AIV 三管道流水（MTE2/V/MTE3）的核心数据中转站：

```
GM (HBM, GB 级) ──MTE2──▶ L2 Cache (MB 级, 全核共享) ──MTE2──▶ L1/TSCM (512KB, AIC/AIV 共享)
                                                                       │
                                            ┌──────────────────────────┼──────────────────────────┐
                                            │                          │                          │
                                       AIC 私有                   AIV 私有                  AIV 私有
                                   L0A/L0B/L0C (64/64/256KB)     UB (~192~248KB)        Vector Register (256B)
```

| 层级 | 容量 | 访问者 | 算子中的用途 |
|---|---|---|---|
| **GM** | GB 级 | AIC/AIV | 存放输入输出张量、workspace、tiling |
| **L2 Cache** | MB 级 | AIC/AIV | weight 缓存（`weightL2Cacheable` tiling 字段控制） |
| **L1 / TSCM** | 512KB | AIC/AIV 共享 | A 矩阵预加载、反量化后 weight 中转、A/B 进 L0 前暂存 |
| **L0A/L0B** | 64KB/64KB | AIC | MMAD 的 A/B 操作数 |
| **L0C** | 256KB | AIC | MMAD 累加结果 |
| **UB** | ~248KB（框架可用 ~240KB） | **AIV 私有** | **矢量核反量化工作区**（weight 低比特输入、反量化后 weight、scale/offset、Y 反量化中间结果） |

> **关键特征**：
> - UB 是 **AIV 私有**存储，AIC 无法直接访问。AIC 与 AIV 的数据交接点在 L1（TSCM）——AIV 的 MTE3 管道把 UB 中反量化后的 weight 写入 L1，AIC 的 MTE1 管道从 L1 读入 L0B。
> - VCV 路径例外：AIC 的 FIXP 管道可把 L0C(INT32) 写入 UB（`TPosition::LCM`），由 AIV 的 V 管道做 Y 反量化，此时 UB 是 AIC→AIV 的反向数据通路（见 §7）。
> - UB 容量在代码中体现为 `UB_SIZE_V100 = 248 * 1024`（`reg_base_tiling.cpp:36`、`adaptive_split_tiling.cpp:47`），注释明确「当前框架获取的 UB 空间为 240KB」——即硬件标称 248KB，框架管理后实际可用约 240KB。

### 1.2 UB 在算子中的角色

在 `WeightQuantBatchMatmulV2`（`y = x @ ANTIQUANT(weight) + bias`）中，UB 是**矢量核反量化路径**的核心工作区。weight 以低比特（INT4/INT8/FP4/FP8）存储于 GM，需先反量化为 FP16/BF16 才能与 FP16/BF16 的 $x$ 做矩阵乘。UB 承担以下职责：

| 职责 | 涉及 UB 区域 | 说明 |
|---|---|---|
| 低比特 weight 输入暂存 | `ubWeightInputLowBitTotalBuffer_` | MTE2 从 GM 搬入，供 V 管道 Cast |
| 反量化后 weight 输出暂存 | `ubHighBitTotalBuffer_` | V 管道 Cast+Add+Mul 结果写回，供 MTE3 搬到 L1 |
| scale/offset 暂存 | `ubAntiQuantScaleTotalBuffer_` / `ubAntiQuantOffsetTotalBuffer_` | MTE2 搬入，供 V 管道 Mul/Add |
| MX scale cast 后暂存 | `ubAntiQuantScaleAfterCastTotalBuffer_` | MX 场景 E8M0→FP16/BF16 的中间结果 |
| VCV Y 反量化 INT32 暂存 | `ubOutputS32Buffer_` | AIC FIXP 写入 L0C(INT32)，AIV V 管道做 Y 反量化 |
| VCV Y 反量化辅助参数 | `ubAntiQuantYPerTokenScaleTotalBuffer_` 等 | perTokenScale/perChannelScale/bias |
| VCV Select 掩码 | `ubAntiQuantScaleMaskBuffer_` | 预置 `0x00000000ffffffff` 用于 S8S4 scale 拼接 |

> **不使用 UB 的路径**：ASW（`adaptive_sliding_window.h`）与 IterBatch（`iterbatch.h`）走 **FixPipe 硬件反量化**（`AIC_ONLY`），AIV 不参与，`Process()` 中 `if ASCEND_IS_AIV { return; }` 直接退出，**完全不使用 UB**。

---

## 2. UB 硬件参数与对齐约束

### 2.1 UB 硬件建模常量

arch35 上与 UB 相关的硬件建模参数：

| 参数 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `UB_SIZE_V100` | 248 | KB | `reg_base_tiling.cpp:36`、`adaptive_split_tiling.cpp:47` | AIV UB 总容量（注释：框架实际可用 240KB） |
| `UB_AVAILABLE_SIZE` | 248 × 1024 | Byte | `vec_compute.h:156` | AIV UB 可用字节数（`248 * GetKBUnit<int8_t>()`） |
| `ONE_BLK_SIZE` | 32 | Byte | `AscendC::ONE_BLK_SIZE` | **UB 最小对齐单元**（32B），所有 UB 读写须按 32B 对齐 |
| `VECTOR_REG_WIDTH` | 256 | Byte | `AscendC::VECTOR_REG_WIDTH` | 矢量寄存器宽度（V 管道 UB↔RegTensor 一次搬运 256B） |
| `VEC_MAX_ELEM_B16` | 128 | 元素 | `tool_arch35.h:49` | B16 下单寄存器元素数（`VECTOR_REG_WIDTH / sizeof(half)`） |
| `BLOCK_CUBE` | 16 | 元素 | `AscendC::BLOCK_CUBE` | NZ 格式 C0（FP16/BF16/INT8），UB NZ 偏移对齐粒度 |
| `C0_SIZE_B8` | 32 | 元素 | `tool_arch35.h:51` | INT8 立方体路径（S8S4/KCG）的 C0 |
| `FP32_BLOCK_SIZE` | 8 | 元素 | `tool_arch35.h:50` | FP32 UB 对齐粒度（32B / 4B） |
| `MX_GROUPSIZE` | 32 | 元素 | `tool_arch35.h:48` | MX 反量化组大小（FP4+E8M0） |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | 元素 | `basic_block_config.h:29` | NZ 格式 weight F16 UB 跳写步长（避免 bank 冲突，见 §10） |
| `SHIFT_FOR_BF16` | 1 | bit | `basic_block_config.h:30` | MX E8M0→BF16 右移位数 |

### 2.2 UB 的 `TPosition` 标识

UB 在 AscendC 中通过 `TPosition` 枚举标识。本算子在不同路径使用不同的 `TPosition` 来分配 UB：

| `TPosition` | 含义 | 使用路径 | 典型用法 |
|---|---|---|---|
| `TPosition::LCM` | Local Cache Memory（UB 通用标识） | BasicBlock / VCV / MX | `LocalTensor<T>(TPosition::LCM, offset, size)` |
| `TPosition::VECIN` | Vector 输入缓冲（UB 子区） | RegBase | `weightInUb_` / `scaleInUb_` / `offsetInUb_` |
| `TPosition::VECOUT` | Vector 输出缓冲（UB 子区） | RegBase | `weightOutUb_`（反量化后 weight） |

> **`LCM` vs `VECIN/VECOUT`**：BasicBlock 路径用 `LCM` 统一标识 UB，通过 `offset` 参数手动划分各子区域；RegBase 路径用 `VECIN`/`VECOUT` 语义化区分输入/输出，由框架协助管理。二者物理上都是同一块 UB SRAM。
>
> **AIC 无法访问 UB**：AIC 的 `LocalTensor` 只能用 `TPosition::TSCM`（L1）、`TPosition::A1`/`B1`（L0A/L0B）、`TPosition::C1`（L0C）等，不能用 `LCM`/`VECIN`/`VECOUT`。VCV 路径 AIC 通过 `GetTensorC(ubOutputS32Buffer_)` 把 L0C 写入 UB 是硬件特殊通路（FIXP 管道直写 LCM）。

### 2.3 UB 对齐约束

UB 的所有读写必须遵循 **32 字节（`ONE_BLK_SIZE`）对齐**：

- **MTE2 搬运对齐**：`DataCopyPad2D`（`tool_arch35.h:85-108`）通过 `DataCopyPadExtParams.rightPadding` 自动对尾块补 0 到 32B 对齐：
  ```cpp
  if (blockLen % (32 / sizeof(T)) != 0) {
      padParams.isPad = true;
      padParams.rightPadding = CeilAlign(blockLen, 32/sizeof(T)) - blockLen;
  }
  ```
- **PerChannel scale 对齐**：scale/offset 搬运时按 `VECTOR_REG_WIDTH`（256B）对齐写入 UB（`vec_compute.h:449`：`CeilAlign(ubMte2NSize, VECTOR_REG_WIDTH)`）。
- **PerGroup scale 对齐**：按 `VEC_MAX_ELEM_B16`（128 元素，即 256B）对齐（`vec_compute.h:465`）。
- **FP32 对齐**：Y 反量化的 perTokenScale/perChannelScale/bias 按 `FP32_BLOCK_SIZE`（8 元素 = 32B）对齐（`vec_compute.h:564`：`CeilAlign(nRealL0Size, FP32_BLOCK_SIZE)`）。

### 2.4 `GetKBUnit<T>` 单位换算

UB 分配语句中，偏移以字节语义（`int8_t`）为单位、大小以目标类型为单位，`tool_arch35.h:110-123` 的 `GetKBUnit<T>()` 完成「1KB 对应的元素数」换算：

| `T` | `GetKBUnit<T>()` | 含义 |
|---|---|---|
| `int4b_t` | 2048 | 1KB = 2048 个 4-bit 元素 |
| `int8_t` | 1024 | 1KB = 1024 个 8-bit 元素 |
| `float` | 256 | 1KB = 256 个 32-bit 元素 |
| 其他（`half`/`bfloat16_t`） | 512 | 1KB = 512 个 16-bit 元素 |

> **典型用法**：`LocalTensor<half>(TPosition::LCM, 174 * GetKBUnit<int8_t>(), 66 * GetKBUnit<half>())` 表示「UB 偏移 174KB（以字节计）、大小 66KB（以 half 元素计 = 33792 个 half）」。

---

## 3. AIV 三管道与 UB 的关系

### 3.1 三管道流水

AIV 核内部有三条独立的执行管道，构成 `MTE2 → V → MTE3` 流水，UB 是三条管道的共享数据介质：

| 管道 | 全称 | 功能 | UB 角色 |
|---|---|---|---|
| **MTE2** | Memory Transfer Engine 2 | GM → UB 搬运 | UB 的**写入端**（weight/scale/offset 从 GM 搬入） |
| **V** | Vector | UB ↔ Vector Register 搬运 + 元素级运算 | UB 的**读写端**（Cast/Add/Mul 在寄存器完成，UB 作为中转） |
| **MTE3** | Memory Transfer Engine 3 | UB → L1 搬运 | UB 的**读取端**（反量化后 weight 从 UB 搬到 L1 供 AIC 读取） |

```
GM ──MTE2──▶ UB ──V(DataCopy→Reg→Cast/Add/Mul→Reg→DataCopy)──▶ UB ──MTE3──▶ L1
       (写)      (读+写)                                          (读)
```

> **流水并行**：三管道可并行——V 反量化第 N 块 weight 时，MTE2 可同时搬运第 N+1 块到 UB，MTE3 可同时将第 N-1 块结果写入 L1。UB 的多缓冲（2/4 buffer）是流水化的前提（见 §6）。

### 3.2 UB 相关的 HardEvent

AIV 核内通过 `HardEvent` 进行管道间同步，所有 HardEvent 都围绕 UB 的读写时序：

| HardEvent | 含义 | 典型用途 |
|---|---|---|
| `MTE2_V` | UB 写完（MTE2 完成）后 V 可读 | `vec_compute.h:378-380`：GM→UB 后 V 反量化前同步 |
| `V_MTE2` | V 计算完可覆盖 UB（MTE2 可写下一块） | `vec_compute.h:334、350`：`WaitVToMTE2`/`SetVToMTE2` 控制 UB weight 输入 buffer 覆盖 |
| `V_MTE3` | V 计算完（结果在 UB）后 MTE3 可搬走 | `vec_compute.h:636-638`：反量化后 weight 从 UB 搬到 L1 前同步 |
| `MTE3_V` | MTE3 搬完（L1 已写）后 V 可覆盖 UB | `vec_compute.h:623-624、641-642`：UB weight 输出 buffer 覆盖同步 |

### 3.3 UB 多缓冲覆盖同步（`WaitVToMTE2`/`SetVToMTE2`）

`vec_compute.h:327-353` 实现了 UB weight 输入 buffer 的多缓冲覆盖同步，是 UB 流水的核心：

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

> **按位与优化**：当 `ubMte2BufferNum` 为 2 或 4（2 的幂）时，取模运算 `%` 优化为按位与 `& (N-1)`，减少指令开销。这是 UB 多缓冲索引计算的通用优化手段。
>
> **`ubMte2LoopIdx_ > bufferNum - 1` 守卫**：首次循环（`ubMte2LoopIdx_ = 0`）时无需 wait，因为 UB buffer 还未被写过；从第 `bufferNum` 次开始才需要 wait 上一轮的 V 完成。

---

## 4. UB 缓冲配置结构（`UbBufferInfo`）

### 4.1 `UbBufferInfo` 结构定义

`basic_block_config.h:76-89` 定义了 AIV UB 缓冲配置结构，描述 UB 各子区域的总大小与单 buffer 大小：

```cpp
struct UbBufferInfo {
    uint64_t ubWeightOutputHighBitBufferNum;       // 反量化后 weight 输出 buffer 数（2 或 4）
    uint64_t weightInputLowbitUbTotalSize;         // 低比特 weight 输入 buffer 总大小
    uint64_t highBitDataUbTotalSize;               // 反量化后 weight 输出 buffer 总大小
    uint64_t antiQuantScaleUbTotalSize;            // scale buffer 总大小
    uint64_t antiQuantScaleAfterCastUbTotalSize;   // scale cast 后 buffer 总大小（MX 专用）
    uint64_t antiQuantOffsetUbTotalSize;           // offset buffer 总大小
    uint64_t weightInputLowBitUbSingleBufferSize;  // 低比特 weight 单 buffer 大小
    uint64_t antiQuantScaleUbSingleBufferSize;     // scale 单 buffer 大小
    uint64_t antiQuantScaleAfterCastUbSingleBufferSize;  // scale cast 后单 buffer 大小
    uint64_t antiQuantOffsetUbSingleBufferSize;    // offset 单 buffer 大小
    uint64_t highBitDataUbSingleBufferSize;        // 反量化后 weight 单 buffer 大小
    uint32_t antiQuantScaleMaskBufferSize;         // VCV Select 掩码大小（32B）
};
```

> **单 buffer 大小 = 总大小 / bufferNum**：输入侧（weight/scale/offset）按 `vecConfig.ubMte2BufferNum`（2 或 4）划分；输出侧（highBitData）按 `ubWeightOutputHighBitBufferNum`（2 或 4）划分。两者解耦，允许输入 4 buffer + 输出 2 buffer 等组合。

### 4.2 UB 子区域语义

| 子区域 | 存放内容 | 数据类型 | 流转 |
|---|---|---|---|
| `weightInputLowbit` | 低比特 weight（INT4/INT8/FP4/FP8） | `wType` / `int8_t` | GM → MTE2 → UB → V |
| `highBitData` | 反量化后 weight（FP16/BF16/INT8） | `xType` | V → UB → MTE3 → L1 |
| `antiQuantScale` | scale（FP16/BF16/E8M0） | `antiQuantScaleType` | GM → MTE2 → UB → V |
| `antiQuantScaleAfterCast` | MX scale cast 后（FP16/BF16） | `xType` | V（cast E8M0）→ UB → V（mul） |
| `antiQuantOffset` | offset（FP16/BF16） | `xType` | GM → MTE2 → UB → V |
| `antiQuantScaleMask` | VCV Select 掩码（`0x00000000ffffffff`） | `uint64_t` | 初始化预置 → V（Select） |

---

## 5. UB 的 5 种布局（`GetBufferConfig`）

`basic_block_config.h:91-196` 的 `GetBufferConfig` 根据 weight 格式（ND/NZ）、反量化类型（PerChannel/PerGroup/MX）、数据类型（INT4/INT8/FP8/FP4）选择 5 种 UB 布局之一。每种布局规定了 UB 各子区域的大小与 buffer 数。

### 5.1 布局选择逻辑

```cpp
template <typename xType, const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
__aicore__ constexpr UbBufferInfo GetBufferConfig()
{
    if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
        if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
            return GetMxFp4NdBufferInfo<vecConfig>();   // ④ MX + ND
        } else {
            return GetMxFp4NzBufferInfo<vecConfig>();   // ⑤ MX + NZ
        }
    }
    if constexpr (wqmmConfig.weightFormat == CubeFormat::ND) {
        return GetNdBufferInfo<vecConfig>();             // ③ ND 非 MX
    } else {
        if constexpr (IsSameType<xType, int8_t>::value) {
            return GetS8S4NzBufferInfo<vecConfig>();     // ② NZ + INT8（S8S4/KCG）
        } else {
            return GetNzBufferInfo<vecConfig>();         // ① NZ + FP16/BF16
        }
    }
}
```

### 5.2 5 种布局对照表

| 布局 | 选择条件 | weightInputLowbit | highBitData | scale | afterCast | offset | mask | 输出 buffer 数 | 输入 buffer 数 |
|---|---|---|---|---|---|---|---|---|---|
| **① `GetNzBufferInfo`** | NZ + PerChannel（FP16/BF16） | 112KB | 128KB | 4KB | 0 | 4KB | 0 | 4（QUADRUPLE） | 2/4（vecConfig） |
| **② `GetS8S4NzBufferInfo`** | NZ + INT8（S8S4/KCG） | 96KB | 128KB | 12KB | 0 | 0 | 32B | 4（QUADRUPLE） | 2/4（vecConfig） |
| **③ `GetNdBufferInfo`** | ND + PerChannel/PerTensor | 174KB | 66KB | 4KB | 0 | 4KB | 0 | 2（DOUBLE） | 2/4（vecConfig） |
| **④ `GetMxFp4NdBufferInfo`** | ND + MX（FP4+E8M0） | 128KB | 66KB | 8KB | 32KB | 0 | 0 | 2（DOUBLE） | 2/4（vecConfig） |
| **⑤ `GetMxFp4NzBufferInfo`** | NZ + MX（FP4+E8M0） | 64KB | 128KB | 8KB | 16KB | 0 | 0 | 4（QUADRUPLE） | 2/4（vecConfig） |

> **布局设计原理**：
> - **NZ vs ND 输出 buffer 数**：NZ 格式输出用 4 buffer（`QUADRUPLE_BUFFER_NUM`），因 NZ 的 C0=16 对齐使 4 块可交错流水；ND 格式只需 2 buffer（`DOUBLE_BUFFER_NUM`），因 ND 输出连续无 bank 冲突约束。
> - **MX 的 `afterCast` 区域**：MX 场景需先把 E8M0 scale cast 为 FP16/BF16 存入 `afterCast` 区域（32KB ND / 16KB NZ），再供 weight 反量化使用，故 MX 布局多一块 `antiQuantScaleAfterCast`。
> - **S8S4 的 12KB scale**：NZ INT8 路径（C0=32）的 per-channel scale 需按 32B 块广播，scale 区域扩大到 12KB（3 buffer × 4KB）。
> - **S8S4 的 32B mask**：`antiQuantScaleMaskBufferSize = 32 / sizeof(uint64_t) = 4` 个 `uint64_t`，预置 `0x00000000ffffffff` 用于 `Select` 拼接相邻两块 scale（见 §7.3、§13.1）。
> - **ND 的 174KB 输入**：ND 格式无 C0 对齐约束，输入 buffer 可放大到 174KB（占 UB 70%），最大化 MTE2 单次搬运量以掩盖延迟。

### 5.3 UB 布局与 248KB 容量的关系

5 种布局的 UB 总占用均不超过 248KB（`UB_AVAILABLE_SIZE`）：

| 布局 | 总占用 | 占 248KB 比例 | 余量 |
|---|---|---|---|
| ① NZ PerChannel | 112+128+4+4 = 248KB | 100% | 0 |
| ② NZ S8S4 | 96+128+12+0.032 ≈ 236KB | 95% | ~12KB |
| ③ ND | 174+66+4+4 = 248KB | 100% | 0 |
| ④ MX ND | 128+66+8+32 = 234KB | 94% | ~14KB |
| ⑤ MX NZ | 64+128+8+16 = 216KB | 87% | ~32KB |

> **NZ PerChannel / ND 布局用满 248KB**：这两种布局的 UB 占用恰好 248KB，是 UB 容量极限利用的体现。Host 侧 tiling 时须确保实际 tile 形状不超过这些预算（见 §12）。

---

## 6. UB 多缓冲机制

### 6.1 输入侧多缓冲（`ubMte2BufferNum`）

UB 输入侧（weight/scale/offset）的 buffer 数由 `VecAntiQuantConfig.ubMte2BufferNum` 控制（2 或 4），通过 `TEMPLATE_CUSTOM` tiling key 字段选择（见 §11）：

| `ubMte2BufferNum` | 含义 | 流水深度 |
|---|---|---|
| 2（`DOUBLE_BUFFER_NUM`） | ping-pong 双缓冲 | MTE2 写第 N+1 块时 V 读第 N 块 |
| 4（`QUADRUPLE_BUFFER_NUM`） | 4 路缓冲 | MTE2 写第 N+3 块时 V 读第 N 块，更深流水 |

```cpp
// 单 buffer 大小 = 总大小 / bufferNum
weightInputLowBitUbSingleBufferSize = 112 * GetKBUnit<int8_t>() / vecConfig.ubMte2BufferNum;
```

> **buffer 数选择依据**：大 K 或大 batch 场景用 4 buffer 加深流水；小 K 场景用 2 buffer 节省 UB（每块更小则更易触发尾块）。`TEMPLATE_CUSTOM` 7 种配置（见 §11）正是为不同 (batch, K) 场景定制 buffer 数与搬运粒度。

### 6.2 输出侧多缓冲（`ubWeightOutputHighBitBufferNum`）

UB 输出侧（反量化后 weight）的 buffer 数由 `UbBufferInfo.ubWeightOutputHighBitBufferNum` 控制（2 或 4），与输入侧解耦：

| 格式 | 输出 buffer 数 | 原因 |
|---|---|---|
| ND | 2（DOUBLE） | ND 连续写无 bank 冲突，2 buffer 足够 ping-pong |
| NZ | 4（QUADRUPLE） | NZ 跳写有 bank 冲突约束，4 buffer 可交错掩盖 |

### 6.3 RegBase 路径的 UB 多缓冲（`bubpingpong_`/`bl1pingpong_`）

RegBase 路径（`reg_base_common.h`）使用独立的 `bubpingpong_`（UB 输入 buffer 数）与 `bl1pingpong_`（L1 BL1 buffer 数），二者解耦：

```cpp
bubpingpong_ = tiling_->BL1Pingpong;  // UB 输入 buffer 数（1/2/4）
bl1pingpong_ = tiling_->BL1Pingpong;  // L1 BL1 buffer 数（1/2/4）
```

- **`bubpingpong_`**：UB 输入侧（weight/scale/offset）的 buffer 数，决定 UB 内 ping-pong 深度。
- **`bl1pingpong_`**：L1 上 BL1（反量化后 weight）的 buffer 数，决定 AIV→AIC 的流水深度。
- **A16W4 NZ 场景 `bl1pingpong_ = 4`**：配合 4 flag 同步机制（`EndWaitForCube` 连续 4 次 `WaitForCube()` 消耗遗留同步信号，`reg_base_common.h:290-294`）。

> **RegBase UB 分配特点**：RegBase 用 `TPosition::VECIN`/`VECOUT` 语义化分配，weight 输入与输出 buffer 数可不同（如 `bubpingpong_=2` 输入 + `bl1pingpong_=4` 输出），通过 `GetMaxBubOutBufNum<DTYPE_WEIGHT, bTrans, weightNz, antiQuantType>()`（`reg_base_common.h:444`）编译期推导。

---

## 7. UB 实际分配

### 7.1 BasicBlock 路径 UB 分配（`Init`）

`vec_compute.h:207-243` 的 `Init` 在 AIV 核上通过 `LocalTensor<T>(TPosition::LCM, offset, size)` 分配 UB。ND 与 NZ 两种格式的 UB 布局不同：

```cpp
__aicore__ inline void Init(TPipe* tPipe)
{
    if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
        InitMX();   // MX 单独分配
    } else {
        if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
            // ③ ND 格式（非 MX）
            ubWeightInputLowBitTotalBuffer_ = LocalTensor<int8_t>(TPosition::LCM, 0, 174*KB);       // [0, 174KB)
            ubHighBitTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 174*KB, 66*KB);              // [174, 240KB)
            ubAntiQuantScaleTotalBuffer_ = LocalTensor<antiQuantScaleType>(TPosition::LCM, 240*KB, 4*KB);  // [240, 244KB)
            ubAntiQuantOffsetTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 244*KB, 4*KB);       // [244, 248KB)
        } else {
            // ① NZ 格式（PerChannel FP16/BF16）
            ubWeightInputLowBitTotalBuffer_ = LocalTensor<int8_t>(TPosition::LCM, 0, 112*KB);       // [0, 112KB)
            ubHighBitTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 112*KB, 128*KB);             // [112, 240KB)
            ubAntiQuantScaleTotalBuffer_ = LocalTensor<antiQuantScaleType>(TPosition::LCM, 240*KB, 4*KB);  // [240, 244KB)
            ubAntiQuantOffsetTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 244*KB, 4*KB);       // [244, 248KB)
        }
    }
    // 分配 HardEvent ID
    for (i = 0; i < vecConfig.ubMte2BufferNum; ++i) { vecEventIdVToMte2_[i] = AllocEventID<V_MTE2>(); }
    for (i = 0; i < UB_BUFFER_INFO.ubWeightOutputHighBitBufferNum; ++i) { vecEventIdMte3ToV_[i] = AllocEventID<MTE3_V>(); }
}
```

**ND 格式 UB 内存图（布局③）**：
```
UB (0~248KB):
  ├── [0, 174KB):    weightInputLowbit（INT4/INT8/FP8 低比特输入，2/4 buffer）
  ├── [174, 240KB):  highBitData（反量化后 FP16/BF16，2 buffer）
  ├── [240, 244KB):  antiQuantScale（scale，2/4 buffer）
  └── [244, 248KB):  antiQuantOffset（offset，2/4 buffer）
```

**NZ 格式 UB 内存图（布局①）**：
```
UB (0~248KB):
  ├── [0, 112KB):    weightInputLowbit（INT4/INT8 低比特输入，2/4 buffer）
  ├── [112, 240KB):  highBitData（反量化后 FP16/BF16，4 buffer）
  ├── [240, 244KB):  antiQuantScale（scale，2/4 buffer）
  └── [244, 248KB):  antiQuantOffset（offset，2/4 buffer）
```

### 7.2 MX 路径 UB 分配（`InitMX`）

`vec_compute.h:251-272` 的 `InitMX` 为 MX（FP4+E8M0）场景分配 UB，多一块 `antiQuantScaleAfterCast` 区域：

```cpp
__aicore__ inline void InitMX()
{
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        // ④ MX ND
        ubWeightInputLowBitTotalBuffer_ = LocalTensor<int8_t>(TPosition::LCM, 0, 128*KB);          // [0, 128KB)
        ubHighBitTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 128*KB, 66*KB);                 // [128, 194KB)
        ubAntiQuantScaleTotalBuffer_ = LocalTensor<antiQuantScaleType>(TPosition::LCM, 194*KB, 8*KB);  // [194, 202KB)
        ubAntiQuantScaleAfterCastTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 202*KB, 32*KB);  // [202, 234KB)
    } else {
        // ⑤ MX NZ
        ubWeightInputLowBitTotalBuffer_ = LocalTensor<int8_t>(TPosition::LCM, 0, 64*KB);           // [0, 64KB)
        ubHighBitTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 64*KB, 128*KB);                 // [64, 192KB)
        ubAntiQuantScaleTotalBuffer_ = LocalTensor<antiQuantScaleType>(TPosition::LCM, 192*KB, 8*KB);  // [192, 200KB)
        ubAntiQuantScaleAfterCastTotalBuffer_ = LocalTensor<xType>(TPosition::LCM, 200*KB, 16*KB);  // [200, 216KB)
    }
}
```

> **MX `afterCast` 区域的作用**：MX 的 scale 为 E8M0（8-bit 浮点指数），需先在 V 管道 cast 为 FP16/BF16 存入 `afterCast` 区域，再供 weight 反量化使用。故 MX 布局比非 MX 多一块 `antiQuantScaleAfterCast`（ND 32KB / NZ 16KB）。这也是 MX 路径 `CopyGmToUb` 先搬 scale 后搬 weight 的原因（见 §8.4、§8.5）。

### 7.3 VCV 路径 UB 复用（`InitKCG`）

VCV 路径（`vec_compute.h:284-322` 的 `InitKCG`）复用 `ubOutputS32Buffer_`（248KB，AIC FIXP 写入的 INT32 结果）作为 AIV 的 weight 反量化 UB，是 **AIC/AIV UB 共享**的关键设计：

```cpp
// vcv_basic_block.h:114
ubOutputS32Buffer_ = LocalTensor<int32_t>(TPosition::LCM, 0, 248 * 1024 / sizeof(int32_t));  // 248KB

if ASCEND_IS_AIC {
    cubeCompute_.Init(512 * 1024, weightL1Space, ...);  // AIC 侧：L1 初始化
} else {
    // AIV 侧：复用 ubOutputS32Buffer_ 的前 128KB 作为 weightS8/cS32/cF16 反量化 UB
    LocalTensor<xType> ubWeightS8Buffer = ubOutputS32Buffer_.template ReinterpretCast<xType>();
    vecCompute_.InitKCG(antiQuantGroupSize, hasBias, ubWeightS8Buffer, 128 * 1024);
}
```

**VCV 路径 UB 布局（`InitKCG`，布局② S8S4）**：
```
UB (0~248KB), 被 AIC 与 AIV 复用:
  ├── [0, 128KB):    weightS8 / cS32 / cF16 复用区（AIV 反量化 weight + AIC FIXP 写 INT32）
  │   ├── [0, 96KB):   weightInputLowbit（32KB×3 buffer）
  │   ├── [96, 108KB): antiQuantScale（4KB×3 buffer）
  │   ├── [108, 110KB): perTokenScale（1KB×2 buffer）
  │   ├── [110, 112KB): perChannelScale（1KB×2 buffer）
  │   ├── [112, 114KB): bias（1KB×2 buffer）
  │   └── [114, 114KB): antiQuantScaleMask（32B，4 个 uint64_t）
  └── [128, 248KB):  Y 反量化用 UB（AIC FIXP 写入 INT32，AIV V 管道读 INT32 反量化）
```

> **AIC/AIV UB 共享机制**：
> - **时间复用**：`ubOutputS32Buffer_` 在不同阶段被 AIC 与 AIV 交替使用——AIV 先反量化 weight（用前 128KB），AIC 后做 MMAD 把 L0C(INT32) 写入 UB（用 128~248KB 区或全 248KB），AIV 再做 Y 反量化（读 INT32 写 FP16）。
> - **`ReinterpretCast`**：AIV 侧把 `int32_t` 的 UB 区域 `ReinterpretCast<xType>`（INT8），按 INT8 语义分配 weight 反量化子区域。
> - **跨核同步**：AIC 写入 INT32 后 `SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG=3)`，AIV `WaitAicToAiv<PIPE_V>` 后才读，确保不冲突。
>
> **`antiQuantScaleMaskBuffer_` 预置**（`vec_compute.h:304-309`）：VCV 路径在 UB 中预置 4 个 `uint64_t` 为 `0x00000000ffffffff`，作为 `Select` 的掩码，用于把两个 32B scale 块（各 16 个 FP16）拼成一个 256B 寄存器（前 128 元素取 scale0、后 128 取 scale1），实现 NZ INT8 路径（C0=32）的 per-channel scale 广播。

### 7.4 RegBase 路径 UB 分配（`InitUbBuffer`）

`reg_base_common.h:713-801` 的 `InitUbBuffer` 用 `TPosition::VECIN`/`VECOUT` 语义化分配 UB，按 weight dtype 与格式分 4 条路径：

```cpp
__aicore__ inline void InitUbBuffer()
{
    if ASCEND_IS_NOT_AIV { return; }   // RegBase: AIC 侧不分配 UB
    uint64_t offset = 0;

    if constexpr (IS_4BIT_WEIGHT && weightNz) {
        // A16W4 NZ PerGroup：weightIn/weightOut 用 bubpingpong_ buffer
        vecWeightInSize_ = CeilAlign(nBubSize, BLOCK_CUBE) * CeilAlign(kBubSize, BLOCK_CUBE);
        vecWeightOutSize_ = vecWeightInSize_;
        weightOutUb_ = LocalTensor<xType>(TPosition::VECOUT, 0, bubpingpong_ * vecWeightOutSize_);
        weightInUb_ = LocalTensor<wType>(TPosition::VECIN, ..., bubpingpong_ * vecWeightInSize_);
        offset += ...;
    } else if constexpr (IsSameType<wType, int4b_t>::value && !weightNz) {
        // A16W4 ND PerGroup：weightOut 用 bl1pingpong_，weightIn 用 bubpingpong_
        ...
    } else if constexpr (IsSameType<wType, int8_t>::value && !weightNz && PER_GROUP) {
        // A16W8 ND PerGroup
        ...
    } else {
        // A16W8（通用）
        ...
    }

    // 申请 scale 和 offset 在 UB 上的 buffer 空间（PerGroup 场景）
    if constexpr (antiQuantType == QuantType::PER_GROUP) {
        vecScaleOffsetSize_ = CeilDiv(kBubSize, groupSize) * nBubSize;
        scaleInUb_ = LocalTensor<xType>(TPosition::VECIN, offset, bubpingpong_ * vecScaleOffsetSize_);
        offset += bubpingpong_ * vecScaleOffsetSize_ * sizeof(xType);
        if constexpr (hasAntiQuantOffset) {
            offsetInUb_ = LocalTensor<xType>(TPosition::VECIN, offset, bubpingpong_ * vecScaleOffsetSize_);
        }
    }
}
```

> **RegBase UB 分配特点**：
> - **`TPosition::VECIN`**（weightInUb_、scaleInUb_、offsetInUb_）：UB 输入侧，存放低比特 weight 与 scale/offset。
> - **`TPosition::VECOUT`**（weightOutUb_）：UB 输出侧，存放反量化后 weight，供 `CopyVecOut2L1` 搬到 L1。
> - **`bubpingpong_`/`bl1pingpong_` 解耦**：weight 输入用 `bubpingpong_` buffer，输出用 `bl1pingpong_` buffer，二者可不同。
> - **`vecWeightOutSize_` 的 `+1` 技巧**：`(CeilAlign(kBubSize, BLOCK_CUBE) + 1) * nBubSize`——多预留一个 BLOCK_CUBE 行，因 `vsstb` 指令每次处理 32B 数据，为保证下一个 32B 不在同一个 bank（见 §10）。
> - **PerGroup scale/offset 共享 `VECIN`**：与 weight 输入同在 `VECIN` 区，按 `offset` 顺序排列。
> - **PerTensor/PerChannel 优化**：PerTensor 不分配 scale/offset 的 UB（标量存寄存器）；PerChannel 的 scale/offset 由其他路径处理。

### 7.5 Custom Backward 路径 UB（`TBuf`+Queue 模型）

`custom_weight_nz.h` 的 Custom Backward 路径使用 AscendC 的 `TBuf`+`Queue` 编程模型管理 UB，与 BasicBlock/RegBase 的手动 `LocalTensor` 分配不同：

```cpp
// weight16Tbuf_ / weight32Tbuf_：UB 上的类型转换中转 buffer
LocalTensor<half> weight16 = this->weight16Tbuf_.template Get<half>();
LocalTensor<float> weight32 = this->weight32Tbuf_.template Get<float>();

// originWeightQueue_ / weightOutputQueue_：UB 上的输入/输出 Queue
LocalTensor<wType> originWeight = this->originWeightQueue_.template AllocTensor<wType>();
this->originWeightQueue_.EnQue(originWeight);
LocalTensor<wType> originWeight = this->originWeightQueue_.template DeQue<wType>();
// ... Cast/AntiQuant ...
LocalTensor<xType> weightOutput = this->weightOutputQueue_.template AllocTensor<xType>();
this->weightOutputQueue_.EnQue(weightOutput);
```

> **Queue 模型**：`AllocTensor`/`EnQue`/`DeQue`/`FreeTensor` 是 AscendC 的 UB Queue 编程模型，框架自动管理 UB 的分配与同步（`TQue` 内部维护 ping-pong）。Custom Backward 路径用此模型简化 UB 管理，代价是灵活性不如手动 `LocalTensor`。
>
> **`weight16Tbuf_`/`weight32Tbuf_`**：UB 上的临时 buffer（`TBuf`），用于 INT4→FP16→FP32 的类型转换中转，不参与 Queue 流水。

### 7.6 CMCT 路径 UB（库内托管）

CMCT（Adaptive Split / N-first）路径的 UB 由 CMCT 库的 `BlockPrologue` 托管，`cmct_convertor.h:273-384` 的 `ConfigBAntiquantScmc` 5 种特化定义 UB 配置：

| 特化条件 | `UB_OUT_BUF_NUM` | `UB_IN_SIZE` | `UB_OUT_SIZE` | 说明 |
|---|---|---|---|---|
| NZ + PerChannel | 4 | 112KB | 128KB | 同布局① |
| NZ + PerGroup（INT4） | 2 | 128KB | 64KB | NZ PerGroup，输出 2 buffer |
| ND + PerChannel/PerTensor | 2 | 174KB | 66KB | 同布局③ |
| ND + MX | 2 | 128KB | 66KB | 同布局④ |
| NZ + MX | 4 | 64KB | 128KB | 同布局⑤ |

```cpp
// cmct_convertor.h:418-421
using DispatchPolicyPrologue = typename ConfigBAntiquantScmc<...>::Type;
using BlockPrologue = BlockPrologue<DispatchPolicyPrologue, BType, ScaleType, TileShapeL1>;
```

> **CMCT UB 托管**：`BlockPrologue` 内部管理 AIV 的 MTE2/V/MTE3 流水与 UB 多缓冲，开发者无需手动分配 UB。配置通过 `ConfigBAntiquantScmc` 的模板参数传入（`UB_OUT_BUF_NUM`/`UB_IN_SIZE`/`UB_OUT_SIZE`/`VF_N`/`VF_K` 等），与手写路径的 `UbBufferInfo` 等价但由库统一管理。

---

## 8. GM→UB 搬运机制

### 8.1 `DataCopyPad2D` 2D 搬运

AIV 所有 MTE2 搬运（`CopyWeightGmToUb`/`CopyAntiQuantParamsGmToUb`）均通过 `tool_arch35.h:85-108` 的 `DataCopyPad2D` 完成，它封装了 `AscendC::DataCopyPad` 并处理尾块对齐与 4-bit 折半：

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
    params.dstStride = (dstInnerLength - blockLen) * sizeof(T) / ONE_BLK_SIZE;  // UB 步长按 32B 对齐
    DataCopyPadExtParams<T> padParams;
    if (blockLen % (32 / sizeof(T)) != 0) {
        padParams.isPad = true;
        padParams.rightPadding = CeilAlign(blockLen, 32/sizeof(T)) - blockLen;  // 尾块补 0 到 32B
    }
    // INT4/FP4：步长与长度全部折半（1 字节存 2 个 4-bit 元素）
    if constexpr (IsSameType<T, int4b_t> || IsSameType<T, fp4x2_e2m1_t>) {
        params.blockLen >>= 1;  params.srcStride >>= 1;
        params.dstStride >>= 1; padParams.rightPadding >>= 1;
    }
    DataCopyPad(dst, src, params, padParams);
}
```

> **关键设计**：
> - **`dstStride` 按 `ONE_BLK_SIZE` 对齐**：UB 写入步长以 32B 为单位（`/ ONE_BLK_SIZE`），确保 UB 内跳写不破坏 32B 对齐。
> - **尾块补 0**：`blockLen` 非 32B 对齐时自动补 0（`rightPadding`），避免 UB 读到垃圾数据。
> - **4-bit 折半**：INT4/FP4 物理上 1 字节存 2 个元素，所有长度/步长/补齐均右移 1 位折半。

### 8.2 weight 搬运（`CopyWeightGmToUb`）

`vec_compute.h:384-423` 的 `CopyWeightGmToUb` 按 weight 格式与转置分 3 条路径搬运到 UB：

| 格式 | 转置 | GM 地址计算 | UB 写入 |
|---|---|---|---|
| ND | `!bTrans`（KN） | `wGlobal_[kOffset * nSize + nOffset]` | `(blockCount=kSize, blockLen=nSize, dstInner=ubMte2InnerSize)` |
| ND | `bTrans`（NK） | `wGlobal_[nOffset * kSize + kOffset]` | `(blockCount=nSize, blockLen=kSize, dstInner=ubMte2InnerSize)` |
| NZ | 任意 | `wGlobal_[nOffset * kAlign + kOffset * C0_SIZE]` | `(blockCount=CeilDiv(n, C0), blockLen=CeilAlign(k, BLOCK_CUBE)*C0, dstInner=ubMte2InnerSize*C0)` |

> **UB 写入跳写**：`dstInnerLength = vecConfig.ubMte2InnerSize`（256/512/1024），实际有效数据 `blockLen` 小于 `dstInnerLength`，UB 中按 `ubMte2InnerSize` 跳写，垃圾数据无需操作（搬出时只搬有效数据）。
>
> **NZ 格式的 C0 处理**：NZ 内轴是 C0（FP16/BF16=16，INT8=32），搬运时 `blockLen = CeilAlign(kSize, BLOCK_CUBE) * C0_SIZE`，`dstInnerLength = ubMte2InnerSize * C0_SIZE`。

### 8.3 scale/offset 搬运（`CopyAntiQuantParamsGmToUb`）

`vec_compute.h:436-468` 按 4 种反量化类型分路径搬运 scale/offset 到 UB：

| `antiQuantType` | 搬运内容 | 搬运形状 | UB 写入对齐 |
|---|---|---|---|
| `PER_CHANNEL` | scale（+ offset） | `[1, ubMte2NSize]` | `VECTOR_REG_WIDTH`（256B） |
| `PER_TENSOR` | 单个标量 `scaleValue_`（+ `offsetValue_`） | 1 个元素 | **不占 UB**（标量存成员变量） |
| `PER_GROUP` | scale | `[CeilDiv(ubMte2KSize, groupSize), ubMte2NSize]` | `VEC_MAX_ELEM_B16`（128 元素 = 256B） |
| `MX` | E8M0 scale | 转发 `CopyMxAntiQuantParamsGmToUb` | 见下 |

> **PerTensor 标量优化**：PerTensor 只读 1 个 scale/offset 标量（`GetValue(0)`），存入成员 `scaleValue_`/`offsetValue_`，反量化时用 `MicroAPI::Duplicate` 广播到寄存器、`MicroAPI::Adds` 做标量加，**完全不占 UB**，是重要的 UB 节省手段。

### 8.4 MX scale 搬运与转换（`CopyMxAntiQuantParamsGmToUb`）

MX 场景的 scale 搬运特殊：先搬 E8M0 scale 到 `ubAntiQuantScaleTotalBuffer_`，再在 V 管道 cast 为 FP16/BF16 存入 `ubAntiQuantScaleAfterCastTotalBuffer_`：

```cpp
__aicore__ inline void CopyMxAntiQuantParamsGmToUb(...)
{
    // 1. MTE2: 搬 E8M0 scale 到 ubAntiQuantScaleTotalBuffer_
    DataCopyPad2D(ubAntiQuantScaleBuffer, antiQuantScaleGlobal_[...], ...);
    // 2. MTE2→V 同步
    SetFlag<HardEvent::MTE2_V>(eventIdScaleMTE2ToV); WaitFlag<HardEvent::MTE2_V>(eventIdScaleMTE2ToV);
    // 3. V: E8M0 → FP16/BF16 cast，存入 ubAntiQuantScaleAfterCastTotalBuffer_
    MxScaleProcess(ubMte2NSize, ubMte2KSize);
}
```

> **MX 先搬 scale 的原因**：MX 的 `CopyGmToUb`（`vec_compute.h:370-372`）先搬 scale 后搬 weight，因 `MxScaleProcess` 必须在 weight 反量化前完成 E8M0→FP16/BF16 cast。这与非 MX 路径（先 weight 后 scale/offset）顺序相反。

### 8.5 `CopyGmToUb` 的搬运顺序

`vec_compute.h:359-382` 的 `CopyGmToUb` 在 MX 与非 MX 场景下搬运顺序相反：

```cpp
if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
    CopyAntiQuantParamsGmToUb(...);   // ① 先搬 scale（E8M0）并 cast
    CopyWeightGmToUb(...);            // ② 再搬 weight（FP4）
} else {
    CopyWeightGmToUb(...);            // ① 先搬 weight
    CopyAntiQuantParamsGmToUb(...);   // ② 再搬 scale/offset
}
// MTE2→V 同步
event_t eventIdMTE2ToV = FetchEventID<HardEvent::MTE2_V>();
SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
ubMte2LoopIdx_++;
```

> **`ubMte2NSize == 0` 守卫**：当某子核无任务时（如 K 切分后 v1 的 `mte2RealK = 0`），`ubMte2LoopIdx_++` 直接返回，避免对同一 flagID 重复 `SetFlag`。

---

## 9. UB 反量化计算与写回

### 9.1 `WeightAntiQuantCompute` 内部流水

`vec_compute.h:597-646` 的 `WeightAntiQuantCompute` 是 AIV 反量化主循环，按 `VF_CONFIG.vfNStandardLen × vfKStandardLen` 粒度遍历，每块经历 **Wait→Process→SetFlag→MTE3→SetFlag** 五步，全部围绕 UB：

```cpp
for (antiQuantKOffset = 0; ...; antiQuantKOffset += VF_CONFIG.vfKStandardLen) {
    for (antiQuantNOffset = 0; ...; antiQuantNOffset += VF_CONFIG.vfNStandardLen) {
        // ① 等 MTE3 释放 UB 输出 buffer（多缓冲覆盖同步）
        if (likely(ubComputeLoopIdx_ > bufNum - 1)) {
            WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (bufNum - 1)]);
        }
        // ② V 管道反量化（UB输入 → RegTensor → Cast/Add/Mul → RegTensor → UB输出）
        WeightAntiQuantProcess(nRealLen, kRealLen, antiQuantNOffset, antiQuantKOffset, ubConsumeConfig);
        // ③ V→MTE3 同步（UB 输出 buffer 可被 MTE3 读）
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3); WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        // ④ MTE3: UB输出 → L1
        WeightHighBitUbToL1(weightHighBitL1Offset, nRealLen, kRealLen, weightHighBitL1, l1RealExternalLen);
        // ⑤ MTE3→V 同步（释放 UB 输出 buffer）
        SetFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (bufNum - 1)]);
        ubComputeLoopIdx_++;
    }
}
```

### 9.2 反量化在 UB↔寄存器的数据流

反量化计算在 AIV 的寄存器中完成，UB 是中转：

```
UB(weightInputLowbit) ──DataCopy(DIST_UNPACK_B8/DIST_UNPACK4_B8)──▶ RegTensor
                                                                       │
                                                          Cast(低比特→FP16/BF16)
                                                          Add(offset)（可选）
                                                          Mul(scale)
                                                                       │
                                                                       ▼
UB(highBitData) ◀──DataCopy(DATA_BLOCK_COPY + POST_MODE_UPDATE)── RegTensor
```

> **UB↔RegTensor 的 DataCopy 模式**：
> - **载入**（UB→Reg）：`DIST_UNPACK_B8`（INT8/FP8 解包）、`DIST_UNPACK4_B8`（INT4/FP4 解包）、`DIST_BRC_B16`（scale 广播）、`DIST_BLK`（NZ scale 块广播）、`DIST_E2B_B16`（元素扩展）。
> - **写回**（Reg→UB）：`DATA_BLOCK_COPY + POST_MODE_UPDATE`（地址自增块写）、`DIST_PACK_B32`（Y 反量化 FP16 打包）、`DIST_NORM_B16`（NZ weight F16 跳写）。
> - **VAG 模式**：通过 `AddrReg` 实现 6 维地址寻址，避免编译器无法优化的地址计算（`vf.h:585`、`basic_block_vf_nd.h`）。

### 9.3 `VfConfig`（V 计算粒度）

`basic_block_config.h:198-221` 的 `GetVfConfig` 根据 weight 格式与转置决定 AIV 每次 V 计算的粒度（`vfNStandardLen × vfKStandardLen`），即 UB 输入→输出一次处理的 tile 大小：

| weight 格式 | bTrans | vfN | vfK | 说明 |
|---|---|---|---|---|
| ND | true | 64 | 256 | ND 转置，外轴 N 小内轴 K 大 |
| ND | false | 256 | 64 | ND 非转置，外轴 K 大内轴 N 小 |
| NZ | false（MX） | `32 * KB_ELEM<half> / ubMte2InnerSize` | `ubMte2InnerSize` | NZ MX，动态计算 |
| NZ | false（INT8） | 64 | 512 | NZ INT8（S8S4） |
| NZ | false（FP16） | 64 | 256 | NZ FP16/BF16 |

> **C:V 协同**：`vfN × vfK` 是 AIV 一次反量化产出的 weight tile 大小，须与 AIC 单次 MMAD 的 `baseN × baseK` 匹配（通过 `vecCubeNRatio`/`vecCubeKRatio` 调整，`arch35_tiling_data.h:126-129`）。

### 9.4 `WeightHighBitUbToL1`（UB→L1 搬运）

反量化后 weight 从 UB 搬到 L1（BL1），偏移由 `ComputeWeightHighBitL1Offset`（`vec_compute.h:650-672`）计算，ND 与 NZ 公式不同：

```cpp
if constexpr (weightFormat != NZ) {        // ND
    uint64_t l1RealExternalLenAlign = CeilAlign(l1RealExternalLen, BLOCK_CUBE);
    if constexpr (!bTrans) {   // KN: 外轴 K，内轴 N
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

> **`l1SplitTwoVecExternalOffset`**：即 `GetSubBlockIdx() * curVecCoreMte2RealN`（NK/NZ）或 `GetSubBlockIdx() * kMte2BaseSize`（KN），使两个 AIV 子核的反量化结果写入 L1 的不同 N（或 K）偏移，互不覆盖。

### 9.5 MX NZ 路径 MTE3 对齐处理（`CopyWeightHighBitForAligned`/`Unaligned`）

MX NZ 路径的 `WeightHighBitUbToL1`（`vec_compute.h:1023-1036`）根据 K 方向的对齐情况分两条 MTE3 搬运路径，是 MX 场景特有的对齐处理：

```cpp
if constexpr (wqmmConfig.weightFormat == CubeFormat::NZ &&
              wqmmConfig.antiQuantType == QuantType::MX) {
    if (antiQuantRealK < MX_GROUPSIZE ||
        CeilAlign(antiQuantRealK, BLOCK_CUBE) == CeilAlign(antiQuantRealK, MX_GROUPSIZE)) {
        CopyWeightHighBitForAligned(...);     // 对齐到 BLOCK_CUBE
    } else {
        CopyWeightHighBitForUnaligned(...);   // 对齐到 MX_GROUPSIZE
    }
}
```

**`CopyWeightHighBitForAligned`**（`vec_compute.h:1043-1059`，K 对齐到 BLOCK_CUBE）：

```cpp
params.blockCount = CeilAlign(k, BLOCK_CUBE) * CeilAlign(n, C0_SIZE) / VEC_MAX_ELEM_B16;
params.blockLen   = IsSameType<xType, int8_t>::value ? VEC_MAX_ELEM_B16 / ONE_BLK_SIZE
                                                       : VEC_MAX_ELEM_B16 / BLOCK_CUBE;
params.srcStride  = (ubWeightOutputHighBitBufferNum - 1) * params.blockLen;  // 4buffer 间跳读
params.dstStride  = 0;                                                       // L1 连续写
DataCopy(weightHighBitL1[offset], ubHighBitTotalBuffer_[(loop & 3) * VEC_MAX_ELEM_B16], params);
```

**`CopyWeightHighBitForUnaligned`**（`vec_compute.h:1065-1089`，K 对齐到 MX_GROUPSIZE=32）：

```cpp
uint64_t innerDstStride = VEC_MAX_ELEM_B16 * ubWeightOutputHighBitBufferNum;
uint64_t blockCubeAlignOfk = CeilAlign(k, BLOCK_CUBE);     // 16 对齐
uint64_t mxGroupSizeAlignOfk = CeilAlign(k, MX_GROUPSIZE); // 32 对齐
for (int i = 0; i < CeilDiv(n, C0_SIZE); i++) {
    params.blockCount = CeilAlign(k, BLOCK_CUBE) / (VEC_MAX_ELEM_B16 / BLOCK_CUBE);
    params.blockLen   = VEC_MAX_ELEM_B16 / BLOCK_CUBE;
    params.srcStride  = (ubWeightOutputHighBitBufferNum - 1) * params.blockLen;
    params.dstStride  = 0;
    weightHighBitL1Offset += i * blockCubeAlignOfk * BLOCK_CUBE;
    // UB 源地址按 MX_GROUPSIZE 对齐跳读，比 BLOCK_CUBE 多 1 倍粒度
    DataCopy(weightHighBitL1[weightHighBitL1Offset],
             ubHighBitTotalBuffer_[(loop & 3) * VEC_MAX_ELEM_B16 +
                                   i * (mxGroupSizeAlignOfk / (VEC_MAX_ELEM_B16/BLOCK_CUBE) * innerDstStride)],
             params);
}
```

> **为何需要两套对齐**：MX 反量化按 `MX_GROUPSIZE=32` 分组处理，UB 中 weight 的写回步长按 32 元素（512B）对齐；但 L0B/MMAD 要求按 `BLOCK_CUBE=16` 对齐。当 K 不是 32 的倍数但恰好满足 `CeilAlign(k,16) == CeilAlign(k,32)`（如 K=17~16 时两者都是 32）时，可用 BLOCK_CUBE 对齐一次搬完；否则需按 N 的 C0 块（16）逐块搬运，UB 源地址按 MX_GROUPSIZE 跳读以匹配 V 写回的步长。
>
> **`innerDstStride = VEC_MAX_ELEM_B16 * ubWeightOutputHighBitBufferNum`**：UB 中每 256B（`VEC_MAX_ELEM_B16=128` 个 FP16）weight 后留 `ubWeightOutputHighBitBufferNum - 1` 块空隙（4 buffer 时跳 1024B），与 §10.1 `WEIGHT_F16_UB_NZ_STRIDE` 同源——避免连续 32B 块落入同一 bank。

---

## 10. UB bank 冲突规避

### 10.1 `WEIGHT_F16_UB_NZ_STRIDE = 65`

NZ 格式反量化后 weight 写回 UB 时，若按自然步长（64）写，连续两个 32B 块会落入同一 bank，导致 bank 冲突。`basic_block_config.h:29` 定义 `WEIGHT_F16_UB_NZ_STRIDE = 65`，写回时跳 65 个元素（而非 64），错开 bank：

```cpp
constexpr static uint16_t WEIGHT_F16_UB_NZ_STRIDE = 65;
```

> **65 的由来**：NZ 内轴 C0=16（FP16/BF16），4 个 C0 块 = 64 元素 = 128B。UB bank 通常按 32B 交织，64 元素恰使下一块对齐到同一 bank。步长 +1（65）使下一块偏移 2B，错开 bank。代价是多 1 个元素的 UB 空间（`vecWeightOutSize_` 的 `+1` 技巧，见 §7.4）。

### 10.2 RegBase 的 `+1` 技巧

RegBase 路径 `InitUbBuffer` 中 `vecWeightOutSize_` 的计算统一带 `+1`：

```cpp
vecWeightOutSize_ = (CeilAlign(tiling_->kBubSize, BLOCK_CUBE) + 1) * tiling_->nBubSize;
//                                    ^^^                       ^^^
//                                    对齐到 BLOCK_CUBE          +1 错开 bank
```

> **`vsstb` 指令的 32B 约束**：`vsstb`（矢量存储带跨步）指令每次处理 32B 数据，为保证下一个 32B 不在同一个 bank，需多移动一个 32B 行。`+1` 即多预留一个 BLOCK_CUBE 行的空间。

### 10.3 FP8 双 RegTensor 并行写回

`basic_block_vf_nd.h` 的 `AntiQuantFP8NdNkVf` 一次载入 2 个 FP8 寄存器，分别处理并写回 2 个 FP16 输出地址（`weightF16PhyAddr0/1`，间隔 `WEIGHT_F16_UB_NZ_STRIDE * 128B`），吞吐翻倍的同时通过间隔步长规避 bank 冲突。

---

## 11. `VecAntiQuantConfig` 模板定制

### 11.1 7 种配置

`weight_quant_batch_matmul_v2.cpp:74-85` 定义了 7 种 `VecAntiQuantConfig`，由 tiling key 的 `TEMPLATE_CUSTOM` 字段选择，控制 AIV UB 的 MTE2 搬运粒度与 buffer 数量：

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

> **配置选择依据**：
> - **大 K**：用 `ubMte2InnerSize=1024`，单次搬更多 K 数据，减少 MTE2 次数。
> - **大 batch**：用 `ubMte2BufferNum=4`，加深流水掩盖 MTE2 延迟。
> - **小 K**：用 `ubMte2InnerSize=256`，避免单 buffer 过大尾块浪费。
> - **310R6**：单子核，用 `buf=2` 即可。

### 11.2 CMCT 路径的配置推导

CMCT 路径的 `InvokeKernel`（`cmct_convertor.h:467-491`）同样从 `TEMPLATE_CUSTOM` 推导 `UB_MTE2_INNER_SIZE` 与 `UB_MTE2_BUF_NUM`：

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

## 12. Host 侧 UB 预算求解

### 12.1 `UB_SIZE_V100` 常量

Host 侧 tiling 时用 `UB_SIZE_V100 = 248 * 1024`（字节）作为 UB 预算上限：

```cpp
// reg_base_tiling.cpp:36
constexpr int64_t UB_SIZE_V100 = 248 * 1024;  // 当前框架获取的UB空间为240KB，问题解决后删除
// adaptive_split_tiling.cpp:47
constexpr uint64_t UB_SIZE_V100 = 248UL * 1024UL;  // 当前框架获取的UB空间为240KB，问题解决后删除
```

> **注释含义**：硬件标称 248KB，但框架管理后实际可用约 240KB（8KB 被框架占用）。代码用 248KB 做预算偏保守，注释标注「问题解决后删除」表示未来会改用框架返回的实际可用大小。

### 12.2 RegBase 路径 `SetBubTiling`

`reg_base_tiling.cpp:183-196` 的 `SetBubTiling` 按 weight dtype 与格式选择 3 个 `GetBubTiling*` 之一，求解 UB 输入 tile 形状（`nBubSize`/`kBubSize`）：

```cpp
void WeightQuantBatchMatmulV2RegBase::SetBubTiling()
{
    int64_t nBubSize, kBubSize;
    if (bDtype == DT_INT8 && groupSize > 0) {
        GetBubTilingA16W8NDPerGroup(nBubSize, kBubSize);   // A16W8 ND PerGroup
    } else if ((bDtype == DT_INT4 || bDtype == DT_FLOAT4_E2M1) && bFormat == FORMAT_FRACTAL_NZ) {
        GetBubTilingA16W4NZ(nBubSize, kBubSize);            // A16W4 NZ
    } else if (bDtype == DT_INT4) {
        GetBubTilingA16W4ND(nBubSize, kBubSize);            // A16W4 ND
    }
    tilingData_->nBubSize = nBubSize;
    tilingData_->kBubSize = kBubSize;
}
```

| 求解函数 | 适用场景 | nBubSize | kBubSize |
|---|---|---|---|
| `GetBubTilingA16W8NDPerGroup` | A16W8 ND PerGroup | `CeilDiv(nBl1Size, 2)`（双缓冲减半） | `CeilAlign(kBl1Size, dtypeAlign)`；PerGroup 时按 group 对齐再减半 |
| `GetBubTilingA16W4NZ` | A16W4 NZ | `CeilAlign(CeilDiv(nBl1Size, 2), BLOCK_CUBE)` | `kBl1Size`；PerGroup 时按 group 对齐减半 |
| `GetBubTilingA16W4ND` | A16W4 ND | `CeilDiv(nBl1Size, 2)` | `CeilAlign(kBl1Size, dtypeAlign)`；PerGroup 大 group 时 `max(kBubSize, groupSize+96)` |

> **`nBubSize`/`kBubSize` 的含义**：UB 输入侧单次处理的 N×K tile 形状。RegBase 的 `InitUbBuffer`（§7.4）据此计算 `vecWeightInSize_`/`vecWeightOutSize_`，确保 UB 占用不超 248KB。
>
> **`groupSize + 96` 约束**：W4 NK 且 groupSize 非 64 对齐场景，跨 group 计算的长度为 96，因此至少保证内轴长度 ≥ groupSize + 96（`reg_base_tiling.cpp:310`）。

### 12.3 BasicBlock 路径 `GetUbLoadSize`

`basic_block_tiling.cpp:312-353` 的 `GetUbLoadSize` 计算 BasicBlock 路径的 UB 总载入量，用于校验是否超 `ubSize`：

```cpp
int64_t WeightQuantBatchMatmulV2BasicBlockTiling::GetUbLoadSize() const
{
    int64_t ubLoadSize = 0;
    if (!weightNzFlag && groupSize > 0) {  // 仅 ND PerGroup 场景需校验
        int64_t weightInnerDim = ...;      // 内轴对齐长度
        int64_t weightOuterDim = ...;      // 外轴长度（除以 BUFF_NUM_2）
        int64_t scaleSize = ...;           // scale 大小
        // ND 场景采用 4-buffer 方案，包含最多 4 份 weightIn/offset/scale，最多 2 份 weightOut
        ubLoadSize = B1BufferNum * weightOuterDim * weightInnerDim * bDtypeBits +            // weightIn
                     min(B1BufferNum, 2) * (CeilAlign(weightOuterDim, BLOCK_CUBE) + 1) *      // weightOut
                         weightInnerDim * aDtypeBits +
                     B1BufferNum * scaleSize * aDtypeBits * (hasOffset + 1);                  // scale + offset
    }
    return ubLoadSize;
}
```

**UB 预算校验**（`basic_block_tiling.cpp:398、440`）：

```cpp
invalidFlag = GetUbLoadSize() > platformParam_.ubSize * BITS_8;  // 超过 UB 容量则该 tile 无效
```

> **`ubSize * BITS_8`**：`ubSize` 单位是字节，`* 8` 转为 bit，与 `ubLoadSize`（bit 为单位）比较。
>
> **ND PerGroup 4-buffer 方案**：注释明确「ND 场景采用 4-buffer 方案，包含最多 4 份 weightIn/offset/scale，最多 2 份 weightOut」——即输入 4 buffer + 输出 2 buffer，与布局③ `GetNdBufferInfo` 一致。

### 12.4 `PlatformParam.ubSize`

`basic_block_tiling.h:42-56` 的 `PlatformParam` 结构包含 UB 容量，由 Host 侧从平台信息获取：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;
    int64_t ubSize;        // AIV UB（248KB）
    int64_t l1Size;        // L1 总容量（512KB）
    int64_t l0aSize;       // 64KB
    int64_t l0bSize;       // 64KB
    int64_t l0cSize;       // 256KB
    int64_t cacheLine;     // L2 cache line（256B）
    int64_t minCacheLine;  // 最小 cache line（128B）
    double frequency;      // Cube 核主频（1.6GHz）
    double hbmBW;          // HBM 带宽（1.6TB/s）
    double l2BW;           // L2 带宽（5.4TB/s）
};
```

> **UB 预算求解流程**：Host 侧 tiling 时，先从平台信息获取 `ubSize`（248KB），再根据 weight dtype/format/反量化类型选择 UB 布局，求解 `nBubSize`/`kBubSize`/`ubMte2InnerSize`/`ubMte2BufferNum`，最后用 `GetUbLoadSize` 校验不超 `ubSize`。若超限，则缩小 tile 形状或切换路径。

---

## 13. VCV 路径 UB 的特殊用法

### 13.1 AIC/AIV UB 共享（`ubOutputS32Buffer_`）

VCV 路径的 `ubOutputS32Buffer_`（248KB）是 arch35 上**唯一的 AIC→AIV UB 反向数据通路**：

```cpp
// vcv_basic_block.h:114, 180, 260
ubOutputS32Buffer_ = LocalTensor<int32_t>(TPosition::LCM, 0, 248 * 1024 / sizeof(int32_t));
cubeCompute_.GetTensorC(ubOutputS32Buffer_);   // AIC FIXP: L0C(INT32) → UB
```

- **AIC 侧**：`GetTensorC(ubOutputS32Buffer_)` 触发 FIXP 管道把 L0C(INT32) 累加结果写入 UB（`TPosition::LCM`）。
- **AIV 侧**：`AntiQuantYWithKc` 在 V 管道读 UB 的 INT32，做 Y 反量化（INT32→FP32→FP16/BF16）。
- **跨核同步**：`SYNC_AIC_FIX_AIV_VF_FLAG = 3`（AIC FIXP→AIV V），AIC 写完后 set flag，AIV wait flag 后才读。

> **UB 共享的物理基础**：虽然 UB 是 AIV 私有，但 AIC 的 FIXP 管道有直写 LCM（UB）的硬件通路（`GetTensorC` 触发）。这是 VCV 路径 INT8 Cube + Y 反量化的关键——AIC 输出 INT32 到 UB，AIV 接管反量化为 FP16/BF16。

### 13.2 VCV Y 反量化 UB 数据流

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

1. AIC `GetTensorC(ubOutputS32Buffer_)` 触发 FIXP 将 L0C(INT32) 写入 UB。
2. AIC `SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG)` 通知 AIV 可读取。
3. AIV `WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG)` 等待后，`AntiQuantYWithKc` 在 V 管道完成反量化。
4. AIV `CopyYUbToGm` 通过 MTE3 将 FP16/BF16 结果写回 GM。

### 13.3 VCV Y 反量化辅助参数 UB

VCV 路径的 Y 反量化需 perTokenScale、perChannelScale、bias 三个辅助参数，存于 UB（`InitKCG` 分配，见 §7.3）：

| UB 区域 | 大小 | buffer 数 | 内容 |
|---|---|---|---|
| `ubAntiQuantYPerTokenScaleTotalBuffer_` | 2KB | 2（DOUBLE） | perTokenScale（FP32，M 维度） |
| `ubAntiQuantYPerChannelScaleTotalBuffer_` | 2KB | 2（DOUBLE） | perChannelScale（FP32，N 维度） |
| `ubAntiQuantYBiasTotalBuffer_` | 2KB | 2（DOUBLE） | bias（FP32，N 维度） |

> **DOUBLE buffer**：Y 反量化辅助参数用 2 buffer（`UB_ANTI_QUANT_Y_BUFFER_NUM = DOUBLE_BUFFER_NUM`），ping-pong 掩盖 MTE2 搬运延迟。每个单 buffer 1KB（`2KB / 2`），对应 `ANTI_QUANT_Y_PER_TOKEN_SCALE_SINGLE_BUFFER_SIZE` 等常量（`vec_compute.h:158-171`）。

### 13.4 Y 反量化 V 管道实现（`AntiQuantYB32`）

`anti_quant_y_vf.h:46-92` 的 `AntiQuantYB32<yType, hasBias>` 是 VCV 路径 Y 反量化的核心 V 管道实现，所有数据均位于 UB：

```cpp
template <typename yType, bool hasBias>
__aicore__ inline void AntiQuantYB32(LocalAddressYParam<yType>& localAddressParam,
                                     uint64_t nRealL0Size, uint64_t nRealVRegSize,
                                     uint16_t ubLoopN, uint16_t ubLoopM)
{
    RegTensor<int32_t> yOriginVreg;       // INT32 Y（来自 UB）
    RegTensor<float>   yVreg;             // FP32 中间结果
    RegTensor<float>   antiQuantCScaleVreg; // perChannelScale（来自 UB）
    RegTensor<float>   antiQuantKScaleVreg; // perTokenScale（来自 UB）
    RegTensor<float>   biasVreg;          // bias（来自 UB）
    RegTensor<yType>   yF16Vreg;          // FP16/BF16 结果（写回 UB）

    for (uint16_t nId = 0; nId < ubLoopN; nId++) {
        // ① 从 UB 载入 cScale / bias（按 N 维度，每次 nRealVRegSize=64 个 FP32）
        DataCopy<float, DIST_NORM>(biasVreg, biasPhyAddr + nId * nRealVRegSize);
        DataCopy<float, DIST_NORM>(antiQuantCScaleVreg, cScalePhyAddr + nId * nRealVRegSize);
        for (uint16_t mId = 0; mId < ubLoopM; mId++) {
            // ② 从 UB 载入 INT32 Y（AIC FIXP 写入的结果）
            DataCopy<int32_t, DIST_NORM>(yOriginVreg, yOriginPhyAddr + yOffset);
            // ③ 从 UB 载入 perTokenScale（按 M 维度，每次广播 1 个 FP32 到 256B）
            DataCopy<float, DIST_BRC_B32>(antiQuantKScaleVreg, kScalePhyAddr + mId);
            // ④ V 管道五步计算：Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → Add(bias) → Cast(FP32→F16)
            Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);
            Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);
            Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);
            Add(yVreg, yVreg, biasVreg, maskAll);
            Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);
            // ⑤ 写回 UB（DIST_PACK_B32 打包 FP16）
            DataCopy<yType, DIST_PACK_B32>(yPhyAddr + ubYOffset * 2, yF16Vreg, yResultMask);
        }
    }
}
```

> **UB 地址复用**：`CalLocalAddrForYVf`（`vec_compute.h:1124-1140`）将 `ubHighBitTotalBuffer_` 的物理地址同时作为 `yOriginPhyAddr`（INT32 输入）与 `yPhyAddr`（FP16 输出）—— Y 反量化的输入（INT32，AIC FIXP 写入）与输出（FP16，AIV V 写入）共享同一 UB 区域，靠时序错开（FIXP 写完后 V 才读，V 读完后 MTE3 才搬走）。
>
> **`DIST_BRC_B32` 广播**：perTokenScale 是 M 维度的标量序列，每个 M 对应 1 个 FP32。`DIST_BRC_B32` 把 1 个 FP32 广播到整个 256B 寄存器（64 个 FP32），用于与整行 Y 做按元素乘。
>
> **`DIST_PACK_B32` 打包写回**：FP32→FP16 cast 后，结果需从 32-bit 寄存器打包为 16-bit 写回 UB。`DIST_PACK_B32` 把 256B FP32 寄存器（64 个 FP32）打包为 128B FP16（128 个 FP16），写回 UB 的 `yPhyAddr + ubYOffset * 2`（`*2` 是因为 FP16 占 FP32 一半空间）。
>
> **`ANTIQUANT_Y_STANDARD_N_SIZE`**（`vec_compute.h:178`）：`VECTOR_REG_WIDTH / sizeof(int32_t) = 64`，即 Y 反量化每次处理 64 个 N 元素（256B INT32），与单个寄存器宽度匹配。

---

## 14. UB 端到端数据流

### 14.1 BasicBlock / RegBase 路径（浮点反量化）

```
GM(weight, INT4/8/FP4/FP8) ──MTE2──▶ UB(weightInputLowbit) ──V(Cast+Add+Mul)──▶ UB(weightF16) ──MTE3──▶ L1(BL1)
GM(scale, FP16/BF16) ──MTE2──▶ UB(scale) ────────▲
GM(offset, FP16/BF16) ──MTE2──▶ UB(offset) ──────┘
                                                                    │
                                                          AIV↔AIC 跨核同步
                                                                    ▼
                                                          AIC MTE1: L1(BL1)→L0B
```

1. AIV `CopyGmToUb`（MTE2）：从 GM 读取低比特 weight、scale、offset 到 UB 各子区域。
2. AIV `WeightAntiQuantCompute`（V）：UB 输入→RegTensor→Cast+Add+Mul→RegTensor→UB 输出。
3. AIV `WeightHighBitUbToL1`（MTE3）：将反量化后 weight 从 UB 搬到 L1（BL1）。
4. AIV `SetAivToAic`：通知 AIC weight 就绪。
5. AIC `WaitAivToAic` 后 `LaunchMatmul`：MTE1 从 L1 读 weight 到 L0B，MMAD 计算。

### 14.2 VCV 路径（INT8 Cube + Y 反量化）

```
GM(weight, INT8) ──MTE2──▶ UB ──V(反量化)──▶ UB(INT8) ──MTE3──▶ L1(BL1, INT8) ──MTE1──▶ L0B(INT8) ──┐
                                                                                                    ├──▶ MMAD ──▶ L0C(INT32)
GM(scale, FP16) ──MTE2──▶ UB ──────────────────────────────────────────────────────▶ V(反量化)  │
                                                                                                    ▼
GM(perTokenScale, FP32) ──MTE2──▶ UB ────────────────────────────────────────────▶ V(Y反量化) ──▶ UB(yF16) ──MTE3──▶ GM(y)
GM(perChannelScale, FP32) ──MTE2──▶ UB ──────────────────────────────────────────▶ V(Y反量化)
GM(bias, FP32) ──MTE2──▶ UB ─────────────────────────────────────────────────────▶ V(Y反量化)
                                                                                                    ▲
                                                        AIC L0C(INT32) ──FIXP──▶ UB(ubOutputS32Buffer_)
```

1. AIV 将 INT8 weight 反量化为 INT8（KCG 路径），MTE3 写入 L1（BL1）。
2. AIC `LaunchMatmul`：MTE1 将 AL1→L0A(FP16)、BL1→L0B(INT8)，MMAD 完成 `FP16 × INT8 → INT32`。
3. AIC `GetTensorC(ubOutputS32Buffer_)` 触发 FIXP 将 L0C(INT32) 写入 UB。
4. AIV `AntiQuantYWithKc` 在 V 管道完成 INT32→FP32→FP16 的 Y 反量化。
5. AIV `CopyYUbToGm` 通过 MTE3 将 Y 写回 GM。

### 14.3 Custom Backward 路径（workspace 缓存）

```
GM(weight, INT4/8) ──MTE2──▶ UB(originWeightQueue) ──V(反量化)──▶ UB(weightOutputQueue) ──MTE3──▶ workspace(缓存) ──MTE2──▶ L1(BL1)
```

1. AIV `ProcessVector` 多核并行反量化 weight，结果写入 workspace（`WEIGHT_CACHE_COUNT` 块轮询）。
2. AIC 从 workspace 读取反量化后 weight 到 L1，进行 MMAD。
3. AIV 通过 `NotifyCube`/`WaitForCube` 与 AIC 同步，确保 weight 就绪。

### 14.4 RegBase 路径 UB 详细流水（`BL1ProcessNK1Vs1`）

RegBase 路径的 `BL1ProcessNK1Vs1`（`reg_base_common.h:1599-1633`）是 1:1 V:C 场景（一个 AIV 喂一个 AIC）下 UB 流水的最小完整单元，展示了 MTE2/V/MTE3 三管道如何围绕同一块 UB 协作：

```cpp
__aicore__ inline void BL1ProcessNK1Vs1(uint64_t curBL1BufIdx, ...)
{
    idx_ += 1;
    ubInBufIdx_  = idx_ % bubpingpong_;        // UB 输入 buffer 索引
    ubOutBufIdx_ = idx_ % bl1pingpong_;        // UB 输出 buffer 索引

    // ① 等 MTE2 释放 UB 输入 buffer（上一轮 V 已完成）
    WaitFlag<HardEvent::V_MTE2>(ubInBufIdx_);

    // ② MTE2: GM → UB(weightInUb_ + scaleInUb_/offsetInUb_)
    CopyInWeight(kBL1Offset, nBL1Offset, bubKLen, bubNLen);
    CopyInScaleOffset(nBL1Offset, bubNLen, 0, 0, kBL1Offset, 1);

    // ③ 通知 V：UB 输入可读
    SetFlag<HardEvent::MTE2_V>(ubInBufIdx_);

    // ④ V: UB 输入 → Reg → 反量化 → Reg → UB 输出
    //    WaitFlag<MTE2_V> + WaitFlag<MTE3_V> + AntiQuantCompute + SetFlag<V_MTE3>
    VectorRegCompute(kBL1Offset, bubKLen, bubNLen);

    // ⑤ 等 V 完成，释放 UB 输入 buffer 给下一轮 MTE2
    SetFlag<HardEvent::V_MTE2>(ubInBufIdx_);
    // ⑥ 等 MTE3 完成（UB 输出已被搬到 L1），释放 UB 输出 buffer 给下一轮 V
    WaitFlag<HardEvent::V_MTE3>(ubOutBufIdx_);

    // ⑦ MTE3: UB(weightOutUb_) → L1(bL1LocalBuf_)
    CopyVecOut2L1(l1Offset, weightOutUb_[ubOutBufIdx_ * vecWeightOutSize_], bubKLen, bubNLen);
    // ⑧ 通知 V：UB 输出 buffer 可覆盖
    SetFlag<HardEvent::MTE3_V>(ubOutBufIdx_);

    // ⑨ 跨核：通知 AIC weight 已在 L1 就绪
    NotifyVector(curBL1BufIdx);   // SetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG)
}
```

> **`VectorRegCompute`（`reg_base_common.h:1583-1590`）的精简四步**：
> ```cpp
> WaitFlag<MTE3_V>(ubOutBufIdx_);  // 等 MTE3 释放 UB 输出
> WaitFlag<MTE2_V>(ubInBufIdx_);   // 等 MTE2 写完 UB 输入
> AntiQuantCompute(bubKOffset, bubNLen, bubKLen);  // V 反量化
> SetFlag<V_MTE3>(ubOutBufIdx_);   // 通知 MTE3 可搬
> ```
>
> **输入/输出 buffer 索引解耦**：A16W4 ND PerGroup 与 A16W8 ND PerGroup 场景下，`ubInBufIdx_ = idx_ % bubpingpong_`（按 UB 输入 buffer 数取模），`ubOutBufIdx_ = idx_ % bl1pingpong_`（按 L1 BL1 buffer 数取模）——二者可不同（如 `bubpingpong_=2` + `bl1pingpong_=4`），实现输入侧浅流水、输出侧深流水。
>
> **`BL1ProcessNK1VsN`（`reg_base_common.h:1637-1690`）**：1:N 场景（一个 AIV 喂多个 AIC 任务）下，外层按 N 切分（`bubNFactor`）、内层按 K 切分（`bubKFactor`），每块 UB tile 都走完整 MTE2→V→MTE3 流程。`ubOutBufIdx_` 在 W4 ND 场景下内层循环里二次更新为 `idx_ % bl1pingpong_`，配合 `bubpingpong_/bl1pingpong_` 解耦。

---

## 15. UB 跨核同步：双 flag 机制

### 15.1 `FLAG_ID_MAX` 双 flag 扩展

arch35 的 AIC↔AIV 跨核同步通过 `CrossCoreSetFlag<SYNC_MODE4, pipe>(flagID)` 与 `CrossCoreWaitFlag<SYNC_MODE4, pipe>(flagID)` 完成。`FLAG_ID_MAX = 16`（`tool_arch35.h:59`）是 flag 通道扩展基数，用于构造「双 flag 同步对」：

```cpp
// reg_base_common.h:225-282
__aicore__ inline void NotifyCube() { CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(1); }

__aicore__ inline void NotifyVector(uint64_t bL1BufIdx) {
    // W4 / W8-PerGroup 路径：双 flag 同步
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);  // flag 1
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                // flag 2
}

__aicore__ inline void WaitForVector(uint64_t bL1BufIdx) {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // 等 flag 1
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                 // 等 flag 2
}
```

> **双 flag 的作用**：单个 flag 通道在 AIV 双子核（AIV0/AIV1）场景下无法区分两个 AIV 是否都已完成——AIC 收到一次 set 后无法判断是哪个 AIV 发的。双 flag 通过 `flagID` 与 `flagID + FLAG_ID_MAX` 两个通道同时 set/wait，使 AIC 能区分 AIV0 与 AIV1 的同步信号，确保两个子核都完成 MTE3 后 AIC 才开始 MTE1。
>
> **使用条件**：双 flag 仅在 `IS_4BIT_WEIGHT`（A16W4）或 `IsSameType<wType, int8_t> && (!bTrans || PER_GROUP)`（A16W8 PerGroup 或非转置）路径使用；其余路径（如 A16W8 转置 PerChannel）用单 flag。
>
> **`bl1pingpong_ == 1` 时的退化**：当 BL1 单 buffer（无 ping-pong）时，根据 `vecCoreParallel` 决定：
> - `vecCoreParallel == 0`（两子核不并行）：单 flag，仅 AIV0 同步；
> - `vecCoreParallel == 1`（两子核并行）：双 flag，两子核都同步。
>
> **`bl1pingpong_ == DOUBLE_BUFFER`（2）**：根据 `bL1BufIdx` 选 flag——`bL1BufIdx == 1` 用 `flag + FLAG_ID_MAX`，`bL1BufIdx == 0` 用 `flag`，实现两块 BL1 buffer 的独立同步。

### 15.2 VCV 路径的双 flag 同步

VCV 路径（`vcv_basic_block.h:55-86`）使用同样的双 flag 机制，但 flag ID 不同：

```cpp
template <const pipe_t pipe>
__aicore__ inline void SetAivToAic(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);  // flag 1
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);                // flag 2
}

template <const pipe_t pipe>
__aicore__ inline void WaitAivToAic(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);  // 等 flag 1
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);                // 等 flag 2
}
```

> **VCV 与 RegBase 的区别**：VCV 路径所有跨核同步都用双 flag（AIV0/AIV1 都参与），而 RegBase 路径根据 weight dtype/format 选择单/双 flag。VCV 用 `SYNC_AIV_MTE3_AIC_FIX_FLAG=4`（AIV MTE3→AIC FIXP）与 `SYNC_AIC_FIX_AIV_VF_FLAG=3`（AIC FIXP→AIV V）两个 flag 对，分别同步 weight 与 Y 反量化的 UB 共享。

### 15.3 `EndWaitForCube` 尾部清理

`reg_base_common.h:286-316` 的 `EndWaitForCube` 在反量化主循环结束后，消耗遗留的跨核同步信号，避免影响下一次调用：

```cpp
__aicore__ inline void EndWaitForCube() {
    if (bl1pingpong_ == QUADRUPLE_BUFFER) {
        WaitForCube(); WaitForCube(); WaitForCube(); WaitForCube();  // 消耗 4 个遗留 flag
    } else if (bl1pingpong_ == DOUBLE_BUFFER) {
        WaitForCube(); WaitForCube();                                 // 消耗 2 个遗留 flag
    } else {
        WaitForCube();                                                // 消耗 1 个遗留 flag
    }
}
```

> **遗留 flag 的来源**：主循环中 AIV 在 `SetFlag<V_MTE2>` 后立即进入下一轮，但 AIC 的 `WaitFlag` 可能尚未匹配——循环结束时 AIC 侧可能还有 `bl1pingpong_` 个未消耗的 `WaitFlag`。`EndWaitForCube` 按 `bl1pingpong_` 数量补齐 `WaitForCube()` 调用，使 AIC 的 `WaitFlag` 全部匹配，避免信号泄漏到下一个算子。

---

## 16. UB 生命周期收尾（`End`）

### 16.1 BasicBlock `End`（`vec_compute.h:1166-1201`）

AIV 反量化主循环结束后，须**消耗剩余的 HardEvent flag** 并**释放 EventID**，避免信号残留与资源泄漏：

```cpp
__aicore__ inline void End()
{
    // ① 消耗剩余的 MTE3_V flag（UB 输出 buffer 最后一轮的 MTE3 搬运完成信号）
    for (idx = 0; idx < ubComputeLoopIdx_ && idx < ubWeightOutputHighBitBufferNum; idx++) {
        WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[idx]);
    }
    // ② 消耗剩余的 V_MTE2 flag（UB 输入 buffer 最后一轮的 V 完成信号）
    for (idx = 0; idx < ubMte2LoopIdx_ && idx < ubMte2BufferNum; idx++) {
        WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[idx]);
    }
    // ③ VCV 路径：消耗 Y 反量化辅助参数的 V_MTE2 flag
    if constexpr (IsSameType<xType, int8_t>::value) {
        for (idx = 0; idx < ubMte2AntiquantYLoopIdx_ && idx < UB_ANTI_QUANT_Y_BUFFER_NUM; idx++) {
            WaitFlag<HardEvent::V_MTE2>(vecEventIdAntiQuantYVToMte2[idx]);
        }
    }
    // ④ 释放 EventID（归还给 TPipe）
    for (idx = 0; idx < ubMte2BufferNum; idx++) {
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(vecEventIdVToMte2[idx]);
    }
    for (idx = 0; idx < ubWeightOutputHighBitBufferNum; idx++) {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(vecEventIdMte3ToV[idx]);
    }
    if constexpr (IsSameType<xType, int8_t>::value) {
        for (idx = 0; idx < UB_ANTI_QUANT_Y_BUFFER_NUM; idx++) {
            GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(vecEventIdAntiQuantYVToMte2_[idx]);
        }
    }
}
```

> **`idx < ubComputeLoopIdx_` 守卫**：循环可能因尾块提前结束，实际产生的 flag 数量 ≤ bufferNum。守卫确保只 `WaitFlag` 实际 set 过的 flag，避免死等。
>
> **`ReleaseEventID` 的必要性**：`AllocEventID` 从 `TPipe` 的 EventID 池分配（arch35 AIV 每 pipe 类型 16 个 EventID），不释放会导致后续算子分配失败。`End` 是 AIV 生命周期的最后一步，必须归还所有 EventID。
>
> **VCV 路径的 `End`**（`vcv_basic_block.h:254-284`）：AIC 侧 `EndSync` 清除 A 全载遗留的同步标记；AIV 侧先 `SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG)` 通知 AIC 最后一轮 Y 反量化所需 weight 已搬完，再 `WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG)` 等 AIC 写完 L0C(INT32)，最后调 `vecCompute_.End()` 走上面的清理流程。

### 16.2 RegBase `End` 的尾部清理

RegBase 路径除调用 `vecCompute_.End()` 清理 AIV 内部 HardEvent 外，还须通过 `EndWaitForCube()`（§15.3）消耗跨核同步的遗留 flag，并调用 `cubeCompute_.EndSync()` 同步 AIC 侧的 MTE1/MTE2 流水。

---

## 17. UB 与各层级的协作

| 层级/单元 | 与 UB 的关系 |
|---|---|
| **GM（HBM）** | UB 的数据源（MTE2: GM→UB）与最终目的（VCV Y 反量化后 MTE3: UB→GM） |
| **L2 Cache** | UB 搬运的中间缓存层，`weightL2Cacheable` 控制 weight 是否经 L2（`SetL2CacheHint(CACHE_MODE_DISABLE)` 可旁路 L2） |
| **L1（TSCM）** | UB 的下游（MTE3: UB→L1），AIV 反量化后 weight 经 L1 交接给 AIC；AIC/AIV 共享 |
| **Vector Register** | UB 的计算端，V 管道 UB↔RegTensor 搬运 + Cast/Add/Mul 运算 |
| **AIC（立方体核）** | 通常不访问 UB；VCV 路径例外，AIC FIXP 可写 UB（`GetTensorC`） |
| **L0A/L0B** | AIC 私有，AIV 无法访问；UB 反量化结果经 L1→L0B 喂给 MMAD |
| **L0C** | AIC 私有；VCV 路径 L0C(INT32) 经 FIXP 写入 UB 供 AIV Y 反量化 |

---

## 18. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `UB_SIZE_V100` | 248KB | `reg_base_tiling.cpp:36`、`adaptive_split_tiling.cpp:47` | AIV UB 总容量（框架可用 240KB） |
| `UB_AVAILABLE_SIZE` | 248×1024 Byte | `vec_compute.h:156` | AIV UB 可用字节数 |
| `ONE_BLK_SIZE` | 32 Byte | `AscendC::ONE_BLK_SIZE` | UB 最小对齐单元 |
| `VECTOR_REG_WIDTH` | 256 Byte | `AscendC::VECTOR_REG_WIDTH` | 矢量寄存器宽度（UB↔Reg 一次搬运量） |
| `VEC_MAX_ELEM_B16` | 128 | `tool_arch35.h:49` | B16 单寄存器元素数 |
| `BLOCK_CUBE` | 16 | `AscendC::BLOCK_CUBE` | NZ C0（FP16/BF16/INT8） |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | INT8 立方体路径 C0 |
| `FP32_BLOCK_SIZE` | 8 | `tool_arch35.h:50` | FP32 UB 对齐粒度 |
| `MX_GROUPSIZE` | 32 | `tool_arch35.h:48` | MX 反量化组大小 |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | `basic_block_config.h:29` | NZ weight F16 UB 跳写步长（避 bank 冲突） |
| `SHIFT_FOR_BF16` | 1 | `basic_block_config.h:30` | MX E8M0→BF16 右移位数 |
| `QUADRUPLE_BUFFER_NUM` | 4 | `tool_arch35.h:42` | 4 buffer |
| `DOUBLE_BUFFER_NUM` | 2 | `tool_arch35.h:43` | 2 buffer |
| `SINGLE_BUFFER_NUM` | 1 | `tool_arch35.h:44` | 1 buffer |
| `L1_SIZE` | 512 KB | `tool_arch35.h:45` | L1/TSCM 容量（AIC/AIV 共享） |
| `BLK_NUM_V100` | 32 | `reg_base_tiling.cpp:33` | V100 block 数 |
| `MTE2_MIN_LOAD_SIZE_V100` | 32KB | `reg_base_tiling.cpp:37` | MTE2 最小搬运量（实测 16KB 带宽差） |
| `FLAG_ID_MAX` | 16 | `tool_arch35.h:59` | flag 通道扩展基数（双 flag 机制） |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | `tool_arch35.h:56` | AIC FIXP→AIV V（VCV Y 反量化 UB 共享同步） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | `tool_arch35.h:57` | AIV MTE3→AIC FIXP（VCV weight） |

---

## 19. 关键文件索引

| 关注点 | 文件:行号 |
|---|---|
| UB 硬件常量 | `tool_arch35.h:42-51`（`QUADRUPLE/DOUBLE/SINGLE_BUFFER_NUM`、`L1_SIZE`、`MX_GROUPSIZE`、`VEC_MAX_ELEM_B16`、`FP32_BLOCK_SIZE`、`C0_SIZE_B8`）、`reg_base_tiling.cpp:36`（`UB_SIZE_V100`）、`vec_compute.h:156`（`UB_AVAILABLE_SIZE`） |
| UB 同步常量 | `tool_arch35.h:53-59`（`SYNC_*`、`FLAG_ID_MAX`） |
| `DataCopyPad2D` 2D 搬运 | `tool_arch35.h:85-108`（含 INT4/FP4 折半、尾块补 0） |
| `GetKBUnit<T>` 单位换算 | `tool_arch35.h:110-123`（int4=2048，int8=1024，float=256，half=512） |
| `CeilAlign`/`CeilDiv` | `tool_arch35.h:62-82` |
| `UbBufferInfo` 结构 | `basic_block_config.h:76-89` |
| UB 5 种布局 | `basic_block_config.h:91-196`（`GetNzBufferInfo`/`GetS8S4NzBufferInfo`/`GetNdBufferInfo`/`GetMxFp4NdBufferInfo`/`GetMxFp4NzBufferInfo`）、`GetBufferConfig` 分派（`:176-196`） |
| `VfConfig`/`GetVfConfig` | `basic_block_config.h:198-221` |
| `WEIGHT_F16_UB_NZ_STRIDE` | `basic_block_config.h:29`（bank 冲突规避） |
| `SHIFT_FOR_BF16` | `basic_block_config.h:30`（MX E8M0→BF16） |
| `VecAntiQuantConfig` 结构 | `basic_block_config.h:58-61`、`weight_quant_batch_matmul_v2.cpp:74-85`（7 种配置） |
| UB 实际分配（BasicBlock） | `vec_compute.h:207-243`（`Init`，ND/NZ）、`:251-272`（`InitMX`，MX ND/NZ）、`:284-322`（`InitKCG`，VCV 复用） |
| UB 多缓冲同步 | `vec_compute.h:327-353`（`WaitVToMTE2`/`SetVToMTE2`，按位与优化）、`:636-642`（`V_MTE3`/`MTE3_V`） |
| GM→UB 搬运 | `vec_compute.h:359-382`（`CopyGmToUb`，MX 顺序）、`:384-423`（`CopyWeightGmToUb`，ND/NZ）、`:436-468`（`CopyAntiQuantParamsGmToUb`，4 路径）、`:471-503`（`CopyMxAntiQuantParamsGmToUb`）、`:507-543`（`MxScaleProcess`） |
| UB 反量化主循环 | `vec_compute.h:597-646`（`WeightAntiQuantCompute`，五步流水）、`:678-691`（`WeightAntiQuantProcess`，外轴/内轴映射） |
| UB→L1 搬运 | `vec_compute.h:650-672`（`ComputeWeightHighBitL1Offset`，ND/NZ 偏移公式） |
| VCV Y 反量化 UB | `vec_compute.h:547-584`（`CopyKcScaleBiasGmToUb`）、`anti_quant_y_vf.h:46-92`（`AntiQuantYB32`） |
| VCV `ubOutputS32Buffer_` | `vcv_basic_block.h:100、114、119-120、180、260`（AIC/AIV 共享 248KB UB） |
| VCV `antiQuantScaleMaskBuffer_` | `vec_compute.h:304-309`（预置 `0x00000000ffffffff`） |
| RegBase UB 分配 | `reg_base_common.h:713-801`（`InitUbBuffer`，`VECIN`/`VECOUT`，4 条路径）、`:411-414`（`weightInUb_`/`scaleInUb_`/`offsetInUb_`/`weightOutUb_`）、`:444`（`MAX_BL1_BUF_NUM`）、`:327`（`bubpingpong_`）、`:553、557`（`bubpingpong_`/`bl1pingpong_` 赋值） |
| RegBase UB 搬运 | `reg_base_common.h:849-899`（`CopyInWeight`）、`:901-942`（`CopyInScaleOffset`）、`:1514-1586`（`CopyVecOut2L1`） |
| Custom Backward UB | `weight_quant_batch_matmul_v2_custom_weight_nz.h`（`originWeightQueue_`/`weightOutputQueue_`/`weight16Tbuf_`/`weight32Tbuf_`，TBuf+Queue 模型） |
| CMCT UB 托管 | `cmct_convertor.h:273-384`（`ConfigBAntiquantScmc` 5 特化，`UB_OUT_BUF_NUM`/`UB_IN_SIZE`/`UB_OUT_SIZE`）、`:418-421`（`BlockPrologue`）、`:467-491`（`InvokeKernel` 配置推导） |
| Host UB 预算（RegBase） | `reg_base_tiling.cpp:36`（`UB_SIZE_V100`）、`:119`（`SetBubTiling` 调用）、`:183-196`（`SetBubTiling`）、`:260-278`（`GetBubTilingA16W8NDPerGroup`）、`:279-297`（`GetBubTilingA16W4NZ`）、`:299-320`（`GetBubTilingA16W4ND`） |
| Host UB 预算（BasicBlock） | `basic_block_tiling.h:42-56`（`PlatformParam.ubSize`）、`basic_block_tiling.cpp:312-353`（`GetUbLoadSize`）、`:398、440`（`GetUbLoadSize() > ubSize * BITS_8` 校验） |
| Host UB 预算（CMCT） | `adaptive_split_tiling.cpp:47`（`UB_SIZE_V100`）、`:773`（`weightLowBitBufferSize + ... > UB_SIZE_V100` 校验） |
| L1 weight 双缓冲（与 UB 协同） | `basic_block.h:79-88`（`weightF16L1DbOffset_`，504KB/512KB）、`vcv_basic_block.h:111-112`（`weightS8L1DbOffset_`） |
| L0C→UB（VCV） | `vcv_basic_block.h:180、260`（`cubeCompute_.GetTensorC(ubOutputS32Buffer_)`） |
| RegBase UB 流水（1:1 V:C） | `reg_base_common.h:1599-1633`（`BL1ProcessNK1Vs1`）、`:1637-1690`（`BL1ProcessNK1VsN`）、`:1583-1590`（`VectorRegCompute`） |
| UB 双 flag 跨核同步 | `reg_base_common.h:225-316`（`NotifyCube`/`WaitForVector`/`NotifyVector`/`WaitForCube`/`EndWaitForCube`）、`vcv_basic_block.h:55-86`（VCV `SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv`） |
| UB 生命周期收尾 | `vec_compute.h:1166-1201`（BasicBlock `End`，消耗剩余 flag + 释放 EventID）、`vcv_basic_block.h:254-284`（VCV `End`） |
| MX NZ MTE3 对齐 | `vec_compute.h:1023-1089`（`CopyWeightHighBitForAligned`/`CopyWeightHighBitForUnaligned`） |
| Y 反量化 V 管道 | `anti_quant_y_vf.h:46-92`（`AntiQuantYB32`，`DIST_BRC_B32`/`DIST_PACK_B32`）、`vec_compute.h:1093-1140`（`AntiQuantYWithKc`/`CalLocalAddrForYVf`） |

---

## 20. UB 性能调优要点

### 20.1 UB 容量极限利用

| 布局 | 总占用 | 利用率 | 调优建议 |
|---|---|---|---|
| NZ PerChannel | 248KB | 100% | 已用满，tile 形状不可再放大 |
| ND PerChannel | 248KB | 100% | 已用满，输入 buffer 占 70%（174KB） |
| NZ S8S4 | ~236KB | 95% | 余量 12KB，可适度放大 scale buffer |
| MX ND | 234KB | 94% | 余量 14KB，afterCast 占 32KB 较大 |
| MX NZ | 216KB | 87% | 余量 32KB，可适度放大输入或输出 buffer |

> **NZ PerChannel 与 ND 布局用满 248KB**：这两种布局的 UB 占用恰好等于 `UB_AVAILABLE_SIZE`，是 UB 容量极限利用的体现。Host 侧 tiling 须确保实际 tile 形状不超过这些预算（`GetUbLoadSize() > ubSize * BITS_8` 校验，见 §12.3），否则该 tile 无效。

### 20.2 多缓冲深度选择

| 场景 | 推荐 `ubMte2BufferNum` | 推荐 `ubMte2InnerSize` | 原因 |
|---|---|---|---|
| 大 batch + 大 K | 4（QUADRUPLE） | 1024 | 加深流水 + 单次大块搬运，掩盖 HBM 延迟 |
| 大 batch + 中 K | 4（QUADRUPLE） | 512 | 加深流水，单 buffer 不过大 |
| 中 batch + 大 K | 2（DOUBLE） | 1024 | 单次大块搬运，buffer 数可少 |
| 小 batch + 小 K | 2（DOUBLE） | 256 | 避免单 buffer 过大尾块浪费 |
| 310R6（单子核） | 2（DOUBLE） | 256/512 | 单子核无需 4 buffer |
| W8（INT8 weight） | 4（QUADRUPLE） | 512 | INT8 单 buffer 较小，可加深流水 |

> **配置选择入口**：`weight_quant_batch_matmul_v2.cpp:74-85` 的 7 种 `VecAntiQuantConfig`，由 Host 侧 `TEMPLATE_CUSTOM` tiling key 字段选择（见 §11）。
>
> **`MTE2_MIN_LOAD_SIZE_V100 = 32KB`**（`reg_base_tiling.cpp:37`）：实测 16KB MTE2 搬运带宽较差，故单次 MTE2 搬运量至少 32KB。`ubMte2InnerSize=256` 对应单 buffer 较小，须确保总搬运量满足此约束。

### 20.3 bank 冲突规避清单

| 场景 | 规避手段 | 代价 |
|---|---|---|
| NZ weight F16 写回 UB | `WEIGHT_F16_UB_NZ_STRIDE=65`（步长 +1） | 多 1 个元素/行 UB 空间 |
| RegBase `vecWeightOutSize_` | `(CeilAlign(k, BLOCK_CUBE) + 1) * n`（行数 +1） | 多 1 个 BLOCK_CUBE 行 UB 空间 |
| FP8 双 RegTensor 并行写回 | 间隔 `WEIGHT_F16_UB_NZ_STRIDE * 128B` 写两地址 | UB 空间翻倍但吞吐翻倍 |
| RegBase `CopyVecOut2L1` srcStride | `1 + CeilAlign(n, BLOCK_CUBE) - n`（+1 错开） | MTE3 多读 1 个块 |
| MX NZ `innerDstStride` | `VEC_MAX_ELEM_B16 * bufNum`（4 buffer 跳 1024B） | UB 占用 ×bufNum |

### 20.4 跨核同步优化

| 优化 | 说明 |
|---|---|
| **双 flag 区分 AIV0/AIV1** | `flagID + FLAG_ID_MAX` 双通道同步，AIC 能区分两个子核的完成信号 |
| **`bl1pingpong_` 选 flag** | 2 buffer 时根据 `bL1BufIdx` 选 `flag` 或 `flag + FLAG_ID_MAX`，实现两块 BL1 独立同步 |
| **`vecCoreParallel` 控制** | `bl1pingpong_==1` 时根据 `vecCoreParallel` 决定单/双 flag、是否仅 AIV0 同步 |
| **`EndWaitForCube` 清理** | 主循环后按 `bl1pingpong_` 数量补齐 `WaitForCube()`，避免信号泄漏 |

### 20.5 PerTensor 标量优化

PerTensor 反量化只读 1 个 scale/offset 标量（`GetValue(0)`），存入成员变量 `scaleValue_`/`offsetValue_`（`vec_compute.h:129-130`），**完全不占 UB**：

```cpp
} else if constexpr (wqmmConfig.antiQuantType == QuantType::PER_TENSOR) {
    scaleValue_ = antiQuantScaleGlobal_.GetValue(0);
    if constexpr (wqmmConfig.hasAntiQuantOffset) {
        offsetValue_ = antiQuantOffsetGlobal_.GetValue(0);
    }
}
```

反量化时用 `MicroAPI::Duplicate` 把标量广播到寄存器、`MicroAPI::Adds` 做标量加（在 `basic_block_vf_nd.h`/`basic_block_vf_nz.h` 中），避免 MTE2 搬运 scale/offset 与 V 管道读 UB 的开销。

> **适用条件**：仅 `QuantType::PER_TENSOR` 路径生效。`PER_CHANNEL`/`PER_GROUP`/`MX` 均需在 UB 中分配 scale/offset 区域。

### 20.6 L2 Cache 与 UB 协同

```cpp
// vec_compute.h:199-201
if (!weightL2Cacheable) {
    wGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
}
```

- **`weightL2Cacheable = true`（默认）**：weight 经 L2 Cache 缓存，重复读取（如多次 K 迭代）命中 L2，减少 HBM 带宽消耗。
- **`weightL2Cacheable = false`**：`CACHE_MODE_DISABLE` 旁路 L2，直接 HBM→UB。适用于 weight 仅读一次的场景，避免 L2 Cache 污染（挤占其他数据的缓存）。
- **Host 侧控制**：`weightL2Cacheable` 由 tiling 字段设置（`basic_block_tiling` / `reg_base_tiling`），Host 根据访问模式决定。

### 20.7 UB 流水时序图

以 BasicBlock 路径 2-buffer ping-pong 为例，UB 三管道流水的时序如下：

```
时刻:    t0      t1      t2      t3      t4      t5      t6      t7
        ├───────┼───────┼───────┼───────┼───────┼───────┼───────┤
MTE2:   │GM→UB0 │       │GM→UB1 │       │GM→UB0 │       │GM→UB1 │
        ├───────┼───────┼───────┼───────┼───────┼───────┼───────┤
V:              │V(UB0) │       │V(UB1) │       │V(UB0) │       │
                ├───────┼───────┼───────┼───────┼───────┼───────┤
MTE3:                   │UB0→L1 │       │UB1→L1 │       │UB0→L1 │
                        └───────┴───────┴───────┴───────┴───────┘
同步:    MTE2_V↓ V_MTE2↓ V_MTE3↓ MTE3_V↓
         (t0→t1)(t1→t2)(t2→t3)(t3→t4)
```

- **t0**：MTE2 把第 0 块 weight 从 GM 搬到 `UB[0]`，完成后 `SetFlag<MTE2_V>` 通知 V。
- **t1**：V `WaitFlag<MTE2_V>` 后读 `UB[0]` 做反量化，写结果到 `UB_out[0]`；同时 MTE2 搬第 1 块到 `UB[1]`。V 完成后 `SetFlag<V_MTE2>` 释放 `UB[0]`、`SetFlag<V_MTE3>` 通知 MTE3。
- **t2**：MTE3 `WaitFlag<V_MTE3>` 后把 `UB_out[0]` 搬到 L1，完成后 `SetFlag<MTE3_V>` 释放 `UB_out[0]`。
- **t3 起**：循环往复，三管道完全并行。

> **2 的幂 buffer 的优势**：buffer 数为 2 或 4 时，索引计算 `loopIdx & (bufNum - 1)` 替代 `loopIdx % bufNum`，减少指令开销（见 §3.3）。
>
> **AIC↔AIV 跨核同步叠加**：MTE3 完成后 AIV `SetAivToAic`（`CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIC_AIV_FLAG)`），AIC `WaitAivToAic`（`CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>`）后从 L1 读 weight 进 L0B 做 MMAD。AIC 完成后 `SetAicToAiv` 通知 AIV 可覆盖 L1（下一轮 BL1 buffer）。

---

## 21. 总结

### 21.1 UB 使用的核心要点

1. **UB 是 AIV 私有存储**：arch35 上 UB（~248KB）是矢量核（AIV）私有的片上 SRAM，AIC 无法直接访问。AIV 与 AIC 通过 L1（TSCM）交接数据；VCV 路径例外，AIC FIXP 可写 UB（`GetTensorC`）。
2. **三管道流水**：AIV 的 MTE2（GM→UB）/ V（UB↔Reg 计算反量化）/ MTE3（UB→L1）三管道围绕 UB 流水，通过 `MTE2_V`/`V_MTE2`/`V_MTE3`/`MTE3_V` 四类 HardEvent 同步。
3. **`TPosition` 标识**：UB 用 `TPosition::LCM`（BasicBlock/VCV/MX）、`TPosition::VECIN`/`VECOUT`（RegBase）标识，物理上是同一块 SRAM。
4. **32B 对齐**：UB 所有读写须按 `ONE_BLK_SIZE`（32B）对齐，`DataCopyPad2D` 自动对尾块补 0。
5. **5 种 UB 布局**：根据 weight 格式（ND/NZ）、反量化类型（PerChannel/PerGroup/MX）、dtype（INT4/INT8/FP8/FP4）选择 5 种布局，UB 总占用 216~248KB，部分布局用满 248KB。
6. **多缓冲机制**：输入侧 `ubMte2BufferNum`（2/4）+ 输出侧 `ubWeightOutputHighBitBufferNum`（2/4）解耦，2 的幂时用按位与 `& (N-1)` 优化取模。
7. **`VecAntiQuantConfig` 7 种配置**：由 `TEMPLATE_CUSTOM` 选择，控制 `ubMte2InnerSize`（256/512/1024）与 `ubMte2BufferNum`（2/4），适配不同 (batch, K) 场景。
8. **VCV UB 共享**：VCV 路径 `ubOutputS32Buffer_`（248KB）被 AIC（FIXP 写 INT32）与 AIV（V 读 INT32 做 Y 反量化）时间复用，是唯一的 AIC→AIV UB 反向通路，通过 `SYNC_AIC_FIX_AIV_VF_FLAG=3` 同步。
9. **RegBase `bubpingpong_`/`bl1pingpong_`**：UB 输入 buffer 数与 L1 BL1 buffer 数解耦，A16W4 NZ 场景 `bl1pingpong_=4` 配合 4 flag 同步。
10. **PerTensor 标量优化**：PerTensor 反量化只读 1 个 scale/offset 标量存成员变量，不占 UB，用 `Duplicate`+`Adds` 替代向量搬运。
11. **bank 冲突规避**：NZ 格式 weight F16 写回 UB 用 `WEIGHT_F16_UB_NZ_STRIDE=65` 跳写；RegBase `vecWeightOutSize_` 带 `+1` 错开 bank。
12. **MX `afterCast` 区域**：MX 场景多一块 `antiQuantScaleAfterCast`（ND 32KB / NZ 16KB），存放 E8M0→FP16/BF16 的 cast 结果，故 MX 先搬 scale 后搬 weight。
13. **Host UB 预算求解**：`UB_SIZE_V100=248KB` 作上限，RegBase 用 `SetBubTiling` 求 `nBubSize`/`kBubSize`，BasicBlock 用 `GetUbLoadSize` 校验 `> ubSize * 8` 是否超限。
14. **CMCT 库内托管**：CMCT 路径的 UB 由 `BlockPrologue` 库内管理，配置通过 `ConfigBAntiquantScmc` 5 特化传入，与手写路径的 `UbBufferInfo` 等价。
15. **Custom TBuf+Queue**：Custom Backward 路径用 AscendC Queue 模型（`AllocTensor`/`EnQue`/`DeQue`/`FreeTensor`）管理 UB，框架自动管理 ping-pong。
16. **双 flag 跨核同步**：`FLAG_ID_MAX=16` 作扩展基数，`flagID + FLAG_ID_MAX` 双通道同步区分 AIV0/AIV1，A16W4/A16W8-PerGroup 路径必用，其余路径可选单/双 flag。
17. **UB 生命周期收尾**：`End()` 消耗剩余的 `MTE3_V`/`V_MTE2` flag 并 `ReleaseEventID` 归还 TPipe；RegBase 额外用 `EndWaitForCube()` 按 `bl1pingpong_` 数量补齐跨核 `WaitForCube()`，避免信号泄漏。
18. **MX NZ MTE3 对齐**：MX NZ 路径 `CopyWeightHighBitForAligned`/`Unaligned` 根据 K 是否对齐 `MX_GROUPSIZE=32` 分两路搬运，UB 源地址按 `innerDstStride = VEC_MAX_ELEM_B16 * bufNum` 跳读。
19. **Y 反量化 V 管道**：`AntiQuantYB32` 用 `DIST_BRC_B32` 广播 perTokenScale、`DIST_PACK_B32` 打包 FP16 写回，输入输出共享同一 UB 区域靠时序错开。
20. **RegBase 1:1 V:C 流水**：`BL1ProcessNK1Vs1` 展示 MTE2→V→MTE3 八步完整流水，`ubInBufIdx_`/`ubOutBufIdx_` 按 `bubpingpong_`/`bl1pingpong_` 独立取模实现输入/输出 buffer 数解耦。

### 21.2 UB 不参与的路径

| 路径 | AIV 参与 | UB 使用 | 反量化方式 |
|---|---|---|---|
| ASW（`adaptive_sliding_window`） | 否 | **不使用** | FixPipe 硬件反量化（AIC L0C→GM） |
| IterBatch（`iterbatch`） | 否 | **不使用** | FixPipe 硬件反量化（AIC L0C→GM） |

> ASW/IterBatch 走 `AIC_ONLY` + `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`，AIV 在 `Process()` 开头 `if ASCEND_IS_AIV { return; }` 直接退出，**完全不分配、不使用 UB**。weight 保持低比特进 L0B，MMAD 做 INT8×FP16→INT32，FixPipe 硬件在 L0C→GM 阶段乘 scale 反量化。

---

> **配套文档**：
> - [`arch35_overview.md`](arch35_overview.md)：arch35 平台算子总览
> - [`arch35_vector_core.md`](arch35_vector_core.md)：矢量核（AIV）详细介绍（含 UB 与 AIV 管道的关系）
> - [`arch35_cube_core.md`](arch35_cube_core.md)：立方体核（AIC）详细介绍
> - [`arch35_l0.md`](arch35_l0.md)：Cube 核 L0A/L0B/L0C 缓存详细介绍
> - [`arch35_l1.md`](arch35_l1.md)：Cube/AIV 共享 L1（TSCM）缓存详细介绍
> - [`arch35_l2_cache.md`](arch35_l2_cache.md)：L2 Cache 详细介绍
> - [`arch35_registers.md`](arch35_registers.md)：寄存器详细介绍（UB↔RegTensor 的 DataCopy 模式）
> - [`arch35_antiquant.md`](arch35_antiquant.md)：反量化（AntiQuant）详细介绍
> - [`arch35_tiling.md`](arch35_tiling.md)：Tiling 策略详细介绍（含 UB 预算求解）
