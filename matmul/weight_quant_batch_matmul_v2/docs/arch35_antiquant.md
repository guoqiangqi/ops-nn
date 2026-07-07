# arch35 反量化（AntiQuant）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上的**反量化（AntiQuant / Dequant）**实现，包括反量化的数学公式、两大反量化算法（矢量核软件反量化 `WQBMMV2_ALGO_VECTOR_ANTIQUANT` 与 FixPipe 硬件反量化 `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）、四种反量化粒度（PerTensor / PerChannel / PerGroup / MX）、各 weight 数据类型（INT8 / INT4 / FP8 / FP4）的 cast 路径、五条 Tiling 路径（RegBase / N-first BasicBlock / CMCT / ASW / IterBatch / VCV）的反量化数据流与关键 API、scale/offset 的 GM/UB 布局与广播模式、寄存器级指令编排、MX 的 E8M0→BF16 位级转换巧思、FP8 奇偶拆分、INT4 的 S8S4 两步 cast、VCV 路径的 Y 反量化、FixPipe 的 `SetQuantScalar` / `SetQuantVector` 配置、跨核同步机制，以及端到端的反量化数据流。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：算子主入口，`ALGORITHM` / `SUB_ALGORITHM` 路径分派（`WQBMMV2_ALGO_VECTOR_ANTIQUANT` / `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）、`VecAntiQuantConfig` 7 种配置
> - `op_kernel/arch35/tool_arch35.h`：`MX_GROUPSIZE = 32`、`C0_SIZE_B8 = 32`、`DataCopyPad2D`、`GetKBUnit`、`CeilAlign/CeilDiv`、同步 flag 常量
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径反量化主逻辑（`AntiQuantCompute`、`AntiQuantComputeKNGroupWeightNz`、`AntiquantComputeW4/W8NKPerGroup`、`CopyInWeight`、`CopyInScaleOffset`、`CopyVecOut2L1`、`BL1Process*`、`VectorRegCompute`、`InitUbBuffer`、`NotifyCube/WaitForCube/NotifyVector/WaitForVector`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase 主循环 `Process`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`：RegBase 路径 PerGroup 反量化微核（`AntiquantW8PerGroupNK`、`AntiquantPerGroupKN`、`AntiquantW4Pergroup32/64/128/256NK`、`AntiquantW4PergroupGt128NKCase1/2`、`AntiquantW4Pergroup32OddNK`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：BasicBlock/VCV 路径 AIV 反量化驱动（`BasicBlockLibVectorAntiQuantCompute`：`CopyGmToUb`、`CopyWeightGmToUb`、`CopyAntiQuantParamsGmToUb`、`WeightAntiQuantCompute`、`WeightAntiQuantProcess`、`AntiQuantProcess`、`WeightHighBitUbToL1`、`ComputeWeightHighBitL1Offset`、`AntiQuantYWithKc`、`CopyYUbToGm`、`CopyKcScaleBiasGmToUb`、`MxScaleProcess`、`Init`/`InitMX`/`InitKCG`）
> - `op_kernel/arch35/n_first/basic_block_vf_nd.h`：ND 格式反量化微核（FP8/INT8/INT4 NK/KN，`AntiQuantFP8NdKn/NkVf`、`AntiQuantB8CommonNdKn/Nk`、`AntiQuantInt4NdKn/Nk`、`AddMulWeightF16RegTensorNdKn/Nk`）
> - `op_kernel/arch35/n_first/basic_block_vf_nz.h`：NZ 格式反量化微核（`AntiQuantInt4NzKnVf`、`AntiQuantS8S4NzKnGroupVf`，`CAST_S4_TO_F16_TRAIT`、`CAST_F16_TO_S8_TRAIT`）
> - `op_kernel/arch35/n_first/basic_block_vf_mx.h`：MX（FP4+E8M0）反量化微核（`MxScaleVf`、`CastFp4ToF16`、`MxNkScaleVf`、`MxKnScaleVf`、`MxNkWeightVf`、`MxKnWeightVf`、`AntiQuantFp4NzKnVf`，`CAST_FP4_TO_BF16_TRAIT`、`CAST_BF16_TO_FP16_TRAIT`）
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：Y 输出反量化微核（`AntiQuantYB32`，VCV 路径 INT32→FP32→FP16/BF16）
> - `op_kernel/arch35/n_first/basic_block_config.h`：`VecAntiQuantConfig`、`VfConfig`、`UbBufferInfo`、`GetBufferConfig` 5 种、`GetVfConfig`、`SHIFT_FOR_BF16`、`WEIGHT_F16_UB_NZ_STRIDE = 65`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 AIV 侧（INT8 反量化 + Y 反量化），`IterateNzKnWithKAiv`、`ubOutputS32Buffer_`、模板化双 flag 同步
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：立方体侧 `LaunchMatmul`（`SetTensorA/B/Bias`、`SetQuantScalar/Vector`、`Iterate`、`GetTensorC`）
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `BlockPrologue`（AIV 反量化 prologue 库内托管）、`ConfigBAntiquantScmc` 5 种特化、`SUB_BLOCK_NUM = 2`、`InvokeKernel`、`ScaleOffsetStride/Shape`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW 路径 FixPipe 硬件反量化（`SetQuantScalar`/`SetQuantVector`、`scaleScalar`/`scaleGlobal_`、`AIC_ONLY`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`：ASW 块（`ASWOffsetParam`、`CalcGMOffset`、`WINDOW_LEN = 4` 滑动窗）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`：IterBatch 路径 FixPipe 硬件反量化（`CalcMmWithBatch`、`IterateBatch`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h`：IterBatch 块（广播逻辑、`L0C_SIZE_256K`、`nBatchOutNum`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：`WQBMMV2_ALGO_*`、`WQBMMV2_SUB_ALGO_*`、`WQBMMV2_ANTIQUANT_TYPE_*`、`WQBMMV2_SOC_SUPPORT_MMAD_S8S4`、FixPipe 反量化 tiling key 约束
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`WeightQuantBatchMatmulV2ASWTilingDataParams`（含 `groupSize`）、`WeightQuantBatchMatmulV2RegBaseTilingDataParams`、`WeightQuantBatchMatmulV2ASTilingDataParams`

---

## 1. 概述

### 1.1 反量化在算子中的位置

`WeightQuantBatchMatmulV2` 算子的核心计算公式为：

$$
y = x @ ANTIQUANT(weight) + bias
$$

其中 $weight$ 为伪量化场景的低比特输入（INT8/INT4/INT32/FP8/FP4 等），必须先经过**反量化**恢复为高精度浮点（FP16/BF16）才能与 $x$（FP16/BF16）做矩阵乘。反量化公式为：

$$
ANTIQUANT(weight) = (weight + antiquantOffset) \times antiquantScale
$$

反量化是本算子区别于普通 `BatchMatmul` 的关键步骤，其实现方式直接决定算子的性能与支持范围。arch35 上反量化由两个**完全不同的硬件路径**承担：

| 反量化算法 | Tiling Key | 执行单元 | B 矩阵进入 L0B 时的类型 | MMAD 累加类型 | 反量化发生位置 |
|---|---|---|---|---|---|
| **矢量核软件反量化** | `WQBMMV2_ALGO_VECTOR_ANTIQUANT` (0) | AIV（矢量核）V 管道 | FP16/BF16（已反量化） | FP32 | AIV 的 UB→寄存器，**在 B 进入 L0B 之前** |
| **FixPipe 硬件反量化** | `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2) | AIC（立方体核）FixPipe 管道 | INT8/INT4（保持低比特） | INT32 | AIC 的 L0C→GM 阶段，**在 MMAD 累加之后** |

> **核心差异**：矢量核路径把 weight 在 AIV 上"提前"反量化为 FP16/BF16 再送入 L0B，MMAD 做的是 FP16×FP16→FP32 的纯浮点乘累加；FixPipe 路径让 weight 保持低比特进入 L0B，MMAD 做的是 INT8×FP16 的混合精度乘累加（结果为 INT32），再由 FixPipe 硬件在 L0C→GM 输出阶段把 INT32 累加结果乘上 scale 反量化为 FP16/BF16。前者精度高、支持 PerGroup/MX，但需要 AIV 参与；后者无需 AIV、吞吐高，但仅支持 PerTensor/PerChannel 且不支持 offset。

### 1.2 arch35 内存层级中的反量化

```
                     【矢量核反量化路径】
GM(weight 低比特) ──MTE2──▶ AIV UB ──V(Cast/Add/Mul)──▶ AIV UB ──MTE3──▶ L1 ──MTE1──▶ L0B(FP16) ──MMAD──▶ L0C(FP32) ──FIXP──▶ GM(y)
                                                                                      ▲
GM(x FP16) ──────────────────────────────────────────MTE2──▶ L1 ──MTE1──▶ L0A(FP16) ─┘

                     【FixPipe 硬件反量化路径】
GM(weight INT8/INT4) ──MTE2──▶ L1 ──MTE1──▶ L0B(INT8/INT4) ──┐
                                                              ├──MMAD──▶ L0C(INT32) ──FIXP(×scale 反量化)──▶ GM(y FP16)
GM(x FP16) ────────────MTE2──▶ L1 ──MTE1──▶ L0A(FP16) ───────┘
```

### 1.3 五条 Tiling 路径与反量化方式

| 路径 | `SUB_ALGORITHM` | 反量化算法 | 反量化执行 | AIV 是否参与 | 任务比 |
|---|---|---|---|---|---|
| **RegBase** | `ANTI_REG_SCSC` (5) | 矢量核反量化 | AIV UB 内反量化 → MTE3 → L1 → L0B | 是（双子核 N/K 切分） | `MIX_AIC_1_2` |
| **N-first BasicBlock** | `N_FIRST_BASIC_BLOCK` (3) | 矢量核反量化 | AIV UB 内反量化 → MTE3 → L1 → L0B | 是 | `MIX_AIC_1_2` / `MIX_AIC_1_1` |
| **N-first TailResplit** | `N_FIRST_TAIL_RESPLIT` (2) | 矢量核反量化（CMCT 库托管） | AIV UB 内反量化 prologue | 是（`SUB_BLOCK_NUM=2`） | `MIX_AIC_1_2` |
| **VCV** | （BasicBlock 变体） | 矢量核反量化 + Y 反量化 | AIV UB 内 INT8 反量化 + Y 反量化 | 是（切 N + 切 M） | `MIX_AIC_1_2` |
| **Custom Backward** | `CUSTOM_BACKWARD_COMPATIBLE` (7) | 矢量核反量化 | AIV UB 内反量化 + workspace 缓存 | 是 | `MIX_AIC_1_2` |
| **ASW** | `ASW` (4) | FixPipe 硬件反量化 | FixPipe 在 L0C→GM 阶段反量化 | **否**（`if ASCEND_IS_AIV { return; }`） | `AIC_ONLY` |
| **IterBatch** | `ITERATE_BATCH` (6) / `ITERATE_BATCH_NO_BATCH_OUT` (8) | FixPipe 硬件反量化 | FixPipe 在 L0C→GM 阶段反量化 | **否** | `AIC_ONLY` |

---

## 2. 反量化公式与数据类型

### 2.1 反量化公式

arch35 上所有反量化路径统一遵循以下公式（MX 除外，MX 无 offset）：

$$
w_{fp} = \text{cast\_to\_fp16/bf16}(w_{lowbit})
$$

$$
w_{dequant} = (w_{fp} + antiquantOffset) \times antiquantScale
$$

在矢量核寄存器级即三步：

```cpp
MicroAPI::Cast<xType, wType, ...>(weightF16, weightLow, mask);   // 1) 低比特 → FP16/BF16
if constexpr (hasAntiQuantOffset) {
    MicroAPI::Add(weightF16, weightF16, offset, mask);            // 2) + offset
}
MicroAPI::Mul(weightF16, weightF16, scale, mask);                 // 3) × scale
```

> 参见 `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h:294-297`（`AntiquantW8PerGroupNK`）、`op_kernel/arch35/n_first/basic_block_vf_nd.h:271-290`（`AddMulWeightF16RegTensorNdKn`）、`op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h:1040-1043`（`AntiQuantComputeKNGroupWeightNz`）。

### 2.2 支持的 weight 数据类型

| weight 类型 | Tiling 宏 | 比特数 | cast 目标 | cast 路径 |
|---|---|---|---|---|
| INT8 | `WQBMMV2_S8` | 8 | FP16 / BF16 | INT8→FP16（直接）；INT8→FP16→BF16（两步，无直接 INT8→BF16 指令） |
| INT4 | `WQBMMV2_S4` | 4 | FP16 / BF16 | INT4→FP16（`CAST_S4_TO_F16_TRAIT`，`DIST_UNPACK4_B8` 拆包） |
| FP8 (E4M3) | `WEIGHT_F8_INPUT` | 8 | FP16 / BF16 | FP8→FP32→FP16（奇偶位置拆分 + `Or` 合并） |
| FP4 (E2M1) | `F4` / `MICROSCALING` | 4 | FP16 / BF16 | FP4→BF16（`CAST_FP4_TO_BF16_TRAIT`）；FP4→BF16→FP16（两步，无直接 FP4→FP16 指令） |
| INT32 | — | 32 | FP16 / BF16 | 仅 FixPipe 路径，无 cast |

`Is4BitWeight<DtypeWeight>()`（`reg_base_common.h:65-69`）对 `int4b_t` 与 `fp4x2_e2m1_t` 均返回 true。4-bit 类型在寄存器中以 `int4x2_t`（打包，1 字节存 2 个 4-bit 元素）形式加载（`RegTensorActualT<int4b_t>::T = int4x2_t`，`vf.h:33-36`）。

### 2.3 反量化粒度（`QuantType`）

`QuantType` 枚举定义于 `op_kernel/weight_quant_batch_matmul_v2_constant.h`，对应 tiling key `WQBMMV2_ANTIQUANT_TYPE_*`（`arch35_tiling_key.h:111-115`）：

| `QuantType` | Tiling Key | scale/offset 形状 | 适用算法 | 说明 |
|---|---|---|---|---|
| `PER_TENSOR` (1) | `WQBMMV2_ANTIQUANT_TYPE_PER_TENSOR` | 标量 `(1,)` | 矢量核 / FixPipe | 整个 weight 张量共用 1 个 scale/offset |
| `PER_CHANNEL` (2) | `WQBMMV2_ANTIQUANT_TYPE_PER_CHANNEL` | `(N,)` 沿 N 轴每通道 1 个 | 矢量核 / FixPipe | 每 N 列 1 个 scale/offset |
| `PER_GROUP` (3) | `WQBMMV2_ANTIQUANT_TYPE_PER_GROUP` | `(N, K/groupSize)` | **仅矢量核** | 每 (N 通道, K 分组) 1 个 scale/offset，`groupSize` 由 tiling 下发 |
| `MX` (4) | `WQBMMV2_ANTIQUANT_TYPE_MX` | `(N, K/32)` scale 为 E8M0，**无 offset** | **仅矢量核** | Microscaling，`MX_GROUPSIZE = 32`（`tool_arch35.h:48`），scale 为 `fp8_e8m0_t` |

> **FixPipe 反量化的约束**（`arch35_tiling_key.h:588-607`）：仅支持 `PER_TENSOR` / `PER_CHANNEL`，`HAS_ANTIQUANT_OFFSET` 恒为 0，`IS_WEIGHT_NZ` 恒为 0，SOC 须为 `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`。PerGroup / MX 因需要逐 K 组切换 scale，FixPipe 硬件无法支持，只能走矢量核路径。

### 2.4 antiquantScale 的数据类型

`antiquant_scale` 输入支持 FLOAT16、BF16、UINT64、INT64、FLOAT8_E8M0（见 `README.md`）。其中：
- **UINT64/INT64**：用于 FixPipe 路径，将 FP16/BF16 scale 的位模式按 64 位整数读取（type-punning），便于直接写入 FixPipe 硬件寄存器（`adaptive_sliding_window.h:118`：`block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale)`）。
- **FLOAT8_E8M0**：仅 MX 场景，8 位纯指数格式，需在 AIV 上位级转换为 BF16/FP16（见 §5.7）。

---

## 3. 矢量核软件反量化（`WQBMMV2_ALGO_VECTOR_ANTIQUANT`）

### 3.1 总体数据流

矢量核反量化的端到端数据流（AIV 与 AIC 协同）：

```
GM(weight 低比特, antiquantScale, antiquantOffset)
   │  AIV MTE2 管道 (DataCopyPad2D)
   ▼
AIV UB (weightInputLowBitUb / antiQuantScaleUb / antiQuantOffsetUb)
   │  AIV V 管道 (MicroAPI: DataCopy→Cast→Add→Mul→DataCopy)
   ▼
AIV UB (highBitDataUb，FP16/BF16 反量化结果)
   │  AIV MTE3 管道 (DataCopy)
   ▼
L1 (TSCM，AIV 与 AIC 共享，weightHighBitL1)
   │  AIC MTE1 管道 (mmObj_.SetTensorB)
   ▼
L0B (FP16/BF16)
   │  AIC MMAD (L0A × L0B → L0C)
   ▼
L0C (FP32) ──FIXP──▶ GM(y)
```

**三管道流水**（AIV）：MTE2（GM→UB 搬运）∥ V（反量化计算）∥ MTE3（UB→L1 搬运）。通过 UB 多缓冲（2/4 buffer）与 HardEvent 同步实现流水掩盖延迟。

### 3.2 AIV 三管道与 HardEvent 同步

AIV 反量化使用四类 HardEvent（`vec_compute.h`）：

| HardEvent | 方向 | 用途 | 典型位置 |
|---|---|---|---|
| `MTE2_V` | MTE2→V | MTE2 写完输入 UB，V 可读 | `CopyGmToUb` 后 `SetFlag`+`WaitFlag`（`vec_compute.h:378-380`） |
| `V_MTE3` | V→MTE3 | V 写完输出 UB，MTE3 可搬走 | `WeightAntiQuantCompute` 中 `SetFlag`+`WaitFlag`（`vec_compute.h:636-638`） |
| `V_MTE2` | V→MTE2 | V 读完输入 UB，MTE2 可覆盖（循环缓冲） | `SetVToMTE2`（`vec_compute.h:341-354`），事件 ID 数组 `vecEventIdVToMte2_[]` |
| `MTE3_V` | MTE3→V | MTE3 读完输出 UB，V 可覆盖（循环缓冲） | `WeightAntiQuantCompute` 开头 `WaitFlag`（`vec_compute.h:602`），事件 ID 数组 `vecEventIdMte3ToV_[]` |

> **循环缓冲模式**：输入侧用 `V_MTE2`（V 通知 MTE2 可重填），输出侧用 `MTE3_V`（MTE3 通知 V 可重写），事件 ID 按 buffer 数（2 或 4）轮转，实现 ping-pong / quad-buffer 流水。

### 3.3 AIV↔AIC 跨核同步

AIV 反量化完成后需通知 AIC 取 L1 中的反量化结果，AIC 消费完需通知 AIV 可写下一块。arch35 使用 `CrossCoreSetFlag` / `CrossCoreWaitFlag`（`tool_arch35.h:54-57`）：

| 同步常量 | 值 | 含义 |
|---|---|---|
| `SYNC_AIV_AIC_FLAG` | 8 | AIV→AIC 通用 flag（BasicBlock/Custom 路径） |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC→AIV 通用 flag（BasicBlock/Custom 路径） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3→AIC FIXP（VCV 路径 weight 反量化完成） |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP→AIV V（VCV 路径 L0C INT32 写完，可做 Y 反量化） |

- **BasicBlock 路径**（`basic_block.h:287-328`）：AIV `SetAivToAic()`（flag 9，`PIPE_MTE3`）通知 AIC 反量化结果已写入 L1；AIC `WaitAivToAic()` 后 `LaunchMatmul`。
- **RegBase 路径**（`reg_base_common.h:225-316`）：使用 flag 1/2/17/18（`+FLAG_ID_MAX=16` 扩展通道），`NotifyCube`（flag 1，`PIPE_MTE3`）、`WaitForCube`（flag 2）、`NotifyVector`/`WaitForVector`（flag 2/18，`PIPE_MTE1`）。`InitSync` 预先通知所有 BL1 buffer，`EndWaitForCube` 排空多余 flag。
- **VCV 路径**（`vcv_basic_block.h:54-86`）：使用 4 套 flag（3/4/8/9），分别同步 weight 搬运（8/9）与 Y 反量化移交（3/4），实现 weight 反量化与 Y 反量化解耦流水。

---

## 4. RegBase 路径反量化（`ANTI_REG_SCSC`）

### 4.1 路径定位

RegBase（`ANTI_REG_SCSC`）是 arch35 上**完全自管 L0/L1 驱动**的矢量核反量化路径，适用于 INT4/INT8/FP4 的 ND/NZ 格式 + PerGroup 反量化。模板参数：

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans, bool hasAntiQuantOffset, QuantType antiQuantType, bool weightNz>
class WeightQuantBatchMatmulV2RegBaseCommonKernel;
```

> RegBase 的反量化计算函数**仅处理 `PER_GROUP`**。`CopyInScaleOffset` 对 `PER_TENSOR` 直接 return（`reg_base_common.h:904-906`），`AntiQuantCompute` 对非 PerGroup 走 no-op 分支并注释 `"this template only supports pergroup mode."`。PerTensor/PerChannel/MX 由 `basic_block_vf_nz.h` / `basic_block_vf_mx.h` 中的微核承担（通过 `n_first` 头文件 include）。

### 4.2 主循环 `Process`（`reg_base.h:36-60`）

```cpp
__aicore__ inline void Process() {
    ...
    InitSync(eventIdsMte1ToMte2, biasEventIds);          // 预通知 AIV 所有 BL1 slot
    while (IterMatmulOut()) {                            // 外层 M/N 块循环
        for (kFactorIdx = 0; kFactorIdx < kSingleCoreIterNum_; kFactorIdx++) {
            GetAL1(kFactorIdx, ...);                     // AIC: GM→AL1 (MTE2 ND→NZ)
            GetBL1(kFactorIdx);                          // AIV: 反量化→BL1; AIC: WaitForVector
            GetBiasL1(kFactorIdx, ...);
            IterateMatmul(kFactorIdx);                   // AIC: SetTensorA/B + Iterate
            PostProcess(kFactorIdx, ...);                // ping-pong 推进 + NotifyVector
        }
        GetTensorC();                                    // AIC: L0C→GM
    }
    EndSync(...);                                        // 排空 flag
}
```

- **AIV 侧**：`GetBL1` → `CopyUb2L1` → `VectorProcess`（`WaitForCube(); BL1Process(...); NotifyCube();`，`reg_base_common.h:2131-2138`）。
- **AIC 侧**：`GetBL1` → `WaitForVector`（等 AIV 写完 BL1）；`IterateMatmul` → `SetOrgShape` + `SetTensorA` + `SetTensorB` + `SetBias` + `SetTail` + `mmObj_.Iterate`。

### 4.3 `BL1Process` 反量化流水（`reg_base_common.h:1596-1794`）

以 `BL1ProcessNK1Vs1`（单 UB tile 路径）为例，一个 UB tile 的完整反量化流水：

```cpp
WaitFlag<HardEvent::V_MTE2>(ubInBufIdx_);     // 等 V 释放输入 slot
CopyInWeight(bubKOffset, bubNOffset, bubKLen, bubNLen);    // MTE2: GM weight → UB
CopyInScaleOffset(bubNOffset, bubNLen, ...);                // MTE2: GM scale/offset → UB
SetFlag<HardEvent::MTE2_V>(ubInBufIdx_);      // 通知 V 输入就绪
VectorRegCompute(bubKOffset, bubKLen, bubNLen);             // V: Cast+Add+Mul
SetFlag<HardEvent::V_MTE2>(ubInBufIdx_);      // 释放输入 slot
WaitFlag<HardEvent::V_MTE3>(ubOutBufIdx_);    // 等 MTE3 释放输出 slot
CopyVecOut2L1(l1Offset, ubLocal, bubKLen, bubNLen);         // MTE3: UB → L1
SetFlag<HardEvent::MTE3_V>(ubOutBufIdx_);     // 释放输出 slot
```

`VectorRegCompute`（`reg_base_common.h:1580-1590`）内部：

```cpp
WaitFlag<HardEvent::MTE3_V>(ubOutBufIdx_);    // 等输出 slot 空闲
WaitFlag<HardEvent::MTE2_V>(ubInBufIdx_);     // 等输入 slot 就绪
AntiQuantCompute(bubKOffset, bubNLen, bubKLen);   // 反量化计算（见 §4.4）
SetFlag<HardEvent::V_MTE3>(ubOutBufIdx_);     // 通知 MTE3 可搬走
```

### 4.4 `AntiQuantCompute` 反派发（`reg_base_common.h:1466-1510`）

`AntiQuantCompute` 是 RegBase 反量化的中央派发器，按 `bTrans × weightNz × dtype × PER_GROUP` 选择微核：

| 条件 | 调用函数 | 场景 |
|---|---|---|
| `bTrans && int4b_t && PER_GROUP && !weightNz` | `AntiquantComputeW4NKPerGroup` | W4 ND 转置 PerGroup |
| `bTrans && int8_t && PER_GROUP && !weightNz` | `AntiquantComputeW8NKPerGroup` | W8 ND 转置 PerGroup |
| `!bTrans && IS_4BIT_WEIGHT && PER_GROUP && weightNz` | `AntiQuantComputeKNGroupWeightNz` | W4/W4FP NZ PerGroup |
| `!bTrans && PER_GROUP && !weightNz` | `AntiquantComputeKNPerGroup` | W4/W8 ND 非转置 PerGroup |

### 4.5 scale/offset 的 GM 布局

- **`!bTrans && PER_GROUP`**（ND 非转置，常见场景）：scale/offset 形状 `(groupNum_K, N)`，即**沿 K 分组、沿 N 逐通道**。GM offset = `bubKOffset/groupSize * nSize + bubNOffset`（`reg_base_common.h:930`）。
- **`bTrans && PER_GROUP`**（ND 转置）：scale/offset 形状 `(N, groupNum_K)`，即 N 在外、K 分组在内。GM offset = `bubNOffset * CeilDiv(kSize, groupSize) + bubKOffset/groupSize`（`reg_base_common.h:922`）。仅首个 K 循环（`bubKLoopIdx == 0`）加载，因为一行 N 覆盖所有分组。

### 4.6 PerGroup 微核（`vf.h`）

RegBase 路径的反量化微核共 9 个，均通过 `AscendC::VF_CALL<Microkernel>(params)` 调用。按 groupSize 与 dtype 分派：

| 微核 | groupSize | 场景 | 关键技巧 |
|---|---|---|---|
| `AntiquantW8PerGroupNK` | 任意（运行时参数） | W8 ND 转置 | `DIST_BRC_B16` scale 广播；INT8→FP16 或 INT8→FP16→BF16 两步 cast |
| `AntiquantPerGroupKN` | 任意 | W4/W8 ND 非转置 | `DIST_NORM` scale 加载（每个寄存器 lane 对应不同 N） |
| `AntiquantW4Pergroup32NK` | 32 | W4 ND 转置 | `DIST_E2B_B16` scale 广播（8 标量→128 lane）+ `Interleave` 拆分两组 |
| `AntiquantW4Pergroup64NK` | 64 | W4 ND 转置 | 两个 `DIST_BRC_B16` scale + `Select`（`MaskPattern::H` 奇偶选择）合并 |
| `AntiquantW4Pergroup128NK` | 128 | W4 ND 转置 | 单寄存器，`DIST_BRC_B16` scale 广播 |
| `AntiquantW4Pergroup256NK` | 256 | W4 ND 转置 | 两个 128-元素半块，双输出地址 |
| `AntiquantW4PergroupGt128NKCase1` | >128 且 ≠256 | W4 ND 转置 | 4 种 `tailInMainGroup × tailInTailGroup` 模板组合 |
| `AntiquantW4PergroupGt128NKCase2` | >128（`kBubSize < groupSize`） | W4 ND 转置 | 整个 UB tile 为单个不完整组 |
| `AntiquantW4Pergroup32OddNK` | `groupSize % 64 > 0`（如 96） | W4 ND 转置 | 奇偶组配对 + 跨界（`crossBorder`）96 元素处理，`MaskPattern::Q`+`MaskNot` |

> **scale 广播模式**：
> - `DIST_BRC_B16`（block broadcast）：1 个 scale 标量广播填满整个 256B 寄存器（128 个 B16），适用于 1 个 scale 对应同一 N 的多个 K 元素（W8 NK、W4 group 64/128/256）。
> - `DIST_E2B_B16`（element-to-block）：8 个标量 lane 各广播为 16 lane，共 128 lane，适用于 group=32（一寄存器装 4 组 × 32 元素）。
> - `DIST_NORM`：普通连续加载（无广播），用于 `AntiquantPerGroupKN`（每 lane 对应不同 N）。
> - `DIST_BLK`：block 加载，用于 NZ 路径 `AntiQuantComputeKNGroupWeightNz`。

### 4.7 `AntiQuantComputeKNGroupWeightNz`（W4 NZ PerGroup，`reg_base_common.h:941-1146`）

NZ 格式（`(n1, k1, k0, n0)`）的 W4 PerGroup 反量化。每次内层迭代处理 128 元素（256B），输出按 `VEC_MAX_ELEM_B16 * bubpingpong_`（4 buffer 时 1024B）跨步避免 bank conflict。内层计算体（`:1119-1140`）：

```cpp
MicroAPI::DataCopy<..., DIST_UNPACK4_B8>(wNz4Bit, ...);          // 加载 4-bit 打包
if constexpr (IsSameType<wType, fp4x2_e2m1_t>::value) {
    // FP4 → BF16 [→ FP16]
} else {
    MicroAPI::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(wNzF16, wNz4Bit, preg);
}
if constexpr (hasAntiQuantOffset) MicroAPI::Add(wNzF16, wNzF16, offset, preg);
MicroAPI::Mul(wNzF16, wNzF16, scale, preg);
MicroAPI::DataCopy<xType, DIST_NORM_B16>(weightOutBase, wNzF16, aregWeightOut, preg);
```

### 4.8 多缓冲方案

`MAX_BL1_BUF_NUM`（`reg_base_common.h:84-105`）按场景取值：

| weight dtype | 格式/转置 | `MAX_BL1_BUF_NUM` |
|---|---|---|
| int4b_t / fp4 | NZ | 4 |
| int4b_t / fp4 | ND | 2 |
| int8_t | ND + PER_GROUP | 2 |
| int8_t | bTrans | 2 |
| int8_t | !bTrans（其他） | 4 |

`MAX_AL1_BUF_NUM`：`IS_4BIT_WEIGHT && weightNz` 时为 4，否则 2。运行时 `Init`（`:550-558`）对非 `L1_4BUFFER` 场景 clamp 到 2。

---

## 5. BasicBlock / N-first 路径反量化（AIV 手写驱动）

### 5.1 `BasicBlockLibVectorAntiQuantCompute` 类（`vec_compute.h`）

BasicBlock / VCV 路径的 AIV 反量化由 `BasicBlockLibVectorAntiQuantCompute` 驱动，模板参数：

```cpp
template <typename xType, typename wType, typename antiQuantScaleType, typename yType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
class BasicBlockLibVectorAntiQuantCompute;
```

其中 `WqmmConfig`（`basic_block_config.h`）携带 `aTrans / bTrans / antiQuantType / hasAntiQuantOffset / quantType / weightFormat`；`VecAntiQuantConfig` 携带 `ubMte2BufferNum`（2 或 4）与 `ubMte2InnerSize`（256/512/1024）。

### 5.2 `VecAntiQuantConfig` 7 种配置（`weight_quant_batch_matmul_v2.cpp:74-82`）

```cpp
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIGS[] = {
    {2, 512},  // idx 0
    {4, 512},  // idx 1
    {2, 1024}, // idx 2
    {4, 256},  // idx 3
    {2, 512},  // idx 4, int8 {2, 512}, int4 {4, 512}
    {2, 256},  // idx 5
    {4, 1024}, // idx 6
};
```

由 `TEMPLATE_CUSTOM` tiling key 映射（`cmct_convertor.h:473-480`）：
- 0（512_BUF_NUM_2）、1（512_BUF_NUM_4）、2（1024_BUF_NUM_2）、3（256_BUF_NUM_4）、4（512_BUF_DEFAULT，B8 时 buf=2 否则 4）、5（256_BUF_NUM_2）、6（1024_BUF_NUM_4）。

### 5.3 UB 缓冲布局（5 种，`basic_block_config.h`）

`GetBufferConfig<xType, wqmmConfig, vecConfig>()`（`:176-196`）按格式 × 反量化类型 × dtype 选择 5 种 UB 布局之一：

| # | Builder | 场景 | 输出 buffer 数 | weightInputLowbit | highBitData | scale | scaleAfterCast | offset |
|---|---|---|---|---|---|---|---|---|
| 1 | `GetNdBufferInfo` | ND（FP8/INT8/INT4，PerTensor/Channel/Group） | 2 | 174 KB | 66 KB | 4 KB | 0 | 4 KB |
| 2 | `GetNzBufferInfo` | NZ + INT4/FP4（非 KCG）+ `xType != int8_t` | 4 | 112 KB | 128 KB | 4 KB | 0 | 4 KB |
| 3 | `GetS8S4NzBufferInfo` | NZ + `xType == int8_t`（S8S4/KCG） | 4 | 96 KB | 128 KB | 12 KB | 0 | 0 |
| 4 | `GetMxFp4NdBufferInfo` | MX（FP4+E8M0），ND | 2 | 128 KB | 66 KB | 8 KB | 32 KB | 0 |
| 5 | `GetMxFp4NzBufferInfo` | MX（FP4+E8M0），NZ | 4 | 64 KB | 128 KB | 8 KB | 16 KB | 0 |

> **MX 专属 `antiQuantScaleAfterCastUb`**：MX 的 E8M0 scale 必须先在 V 管道 cast 为 BF16/FP16 存入此 buffer，才能用于后续 weight 乘法，故 MX 场景 scale 搬运优先于 weight（`vec_compute.h:370-376`）。MX 无 offset（`OFFSET_SIZE = 0`）。

### 5.4 `VfConfig` 7 种配置（`basic_block_config.h:198-221`）

`GetVfConfig` 按 `weightFormat × bTrans × antiQuantType × xType` 选择反量化微核 tile 形状 `(vfNStandardLen, vfKStandardLen)`：

| # | 格式 | bTrans | antiQuantType | xType | vfN | vfK |
|---|---|---|---|---|---|---|
| 1 | ND | true | 任意 | half/bf16 | 64 | 256 |
| 2 | ND | false | 任意 | half/bf16 | 256 | 64 |
| 3 | NZ | false | MX | half/bf16 | `32*512/ubMte2InnerSize` | `ubMte2InnerSize` |
| 4 | NZ | false | Group/Channel/Tensor | int8_t | 64 | 512 |
| 5 | NZ | false | Group/Channel/Tensor | half/bf16 | 64 | 256 |

### 5.5 反量化主循环 `WeightAntiQuantCompute`（`vec_compute.h:595-646`）

按 `(vfKStandardLen, vfNStandardLen)` 粒度遍历 L1 块，每块经历 **Wait→Process→SetFlag→MTE3→SetFlag** 五步：

```cpp
for (antiQuantKOffset ...; antiQuantKOffset < kRealLen; antiQuantKOffset += vfKStandardLen) {
    for (antiQuantNOffset ...; antiQuantNOffset < nRealLen; antiQuantNOffset += vfNStandardLen) {
        WaitFlag<HardEvent::MTE3_V>(...);                    // 等输出 slot 空闲
        WeightAntiQuantProcess(nRealLen, kRealLen, antiQuantNOffset, antiQuantKOffset, ...);  // V 反量化
        SetFlag<HardEvent::V_MTE3>(...); WaitFlag<HardEvent::V_MTE3>(...);  // V→MTE3 同步
        WeightHighBitUbToL1(weightHighBitL1Offset, ...);     // MTE3: UB→L1
        SetFlag<HardEvent::MTE3_V>(...);                     // 释放输出 slot
    }
}
```

`WeightAntiQuantProcess`（`:674-691`）按格式与转置决定外轴/内轴映射，派发到 `AntiQuantProcess`（`:693-712`），再按 MX/ND/NZ 派发到具体微核。

### 5.6 各 dtype 的 cast 路径

#### 5.6.1 INT8（`basic_block_vf_nd.h:255-268, 364-456`）

`CastS8RegTensorToF16RegTensor`：FP16 目标直接 `S8→FP16`；BF16 目标两步 `S8→FP16→BF16`（`CAST_RINT` 舍入）。`DIST_UNPACK_B8` 加载（1 字节→1 lane）。

#### 5.6.2 INT4（`basic_block_vf_nd.h:458-559`、`basic_block_vf_nz.h:60-109`）

`DIST_UNPACK4_B8` 加载（1 字节→2 个 4-bit），`CAST_S4_TO_F16_TRAIT`（`RegLayout::ZERO`）将每个 4-bit 复制为 4 个 16-bit lane。NZ 路径 `AntiQuantInt4NzKnVf` 用 `DIST_BLK` scale 广播，`loopN1 > 1` 时启用 `useVag`（`AddrReg` 跨步存储）。

#### 5.6.3 FP8 奇偶位置拆分（`basic_block_vf_nd.h:210-253`）

FP8（E4M3）→ FP16 无直接打包 cast 指令，采用**奇偶位置拆分 + `Or` 合并**：

```cpp
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_0>(weightF32Vreg0, weightF8Vreg0, maskAll);  // 偶
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_2>(weightF32Vreg1, weightF8Vreg0, maskAll);  // 奇
MicroAPI::Cast<xType, float, FP32_TO_F16_EVEN>(weightF16Vreg0, weightF32Vreg0, maskAll);
MicroAPI::Cast<xType, float, FP32_TO_F16_ODD>(weightF16Vreg1, weightF32Vreg1, maskAll);
MicroAPI::Or<uint16_t, MaskMergeMode::ZEROING>(
    (RegTensor<uint16_t>&)weightF16Vreg0,
    (RegTensor<uint16_t>&)weightF16Vreg0,
    (RegTensor<uint16_t>&)weightF16Vreg1, maskAll);   // 位或合并两个半满寄存器
```

`FP8_TO_FP32_TRAIT_0`（`RegLayout::ZERO`）取偶位置，`FP8_TO_FP32_TRAIT_2`（`RegLayout::TWO`）取奇位置。`Or` 利用 `ZEROING` 模式下空 lane 为 0 的特性，位或重建满寄存器。

#### 5.6.4 S8S4/KCG 两步 cast（`basic_block_vf_nz.h:111-164`）

VCV 路径 `xType == int8_t` 的 NZ INT4 PerGroup 场景，输出为 INT8（非 FP16），采用**两步 cast INT4→FP16→INT8**：

```cpp
MicroAPI::Cast<half, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);  // INT4→FP16
MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);                    // × scale (FP16)
MicroAPI::Cast<xType, half, CAST_F16_TO_S8_TRAIT>(weightS8Vreg, weightF16Vreg, maskAll);     // FP16→INT8 (CAST_RINT, NO_SAT)
```

因硬件无直接 INT4→INT8 cast，只能 INT4→FP16（unpack）→ FP16 乘 scale → FP16→INT8（舍入）。`Select` + 预加载 mask（`0x00000000ffffffff` ×4，`vec_compute.h:306-309`）用于在相邻 16 元素组间选择正确的 scale 寄存器。

### 5.7 MX（FP4+E8M0）反量化（`basic_block_vf_mx.h`）

MX 是 Microscaling 量化，scale 为 `fp8_e8m0_t`（8 位纯指数，值 = `2^e`），weight 为 `fp4x2_e2m1_t`，`MX_GROUPSIZE = 32`，**无 offset**。公式：`w_fp16 = cast(FP4) * cast(E8M0)`。

#### 5.7.1 E8M0 → BF16/FP16 位级转换巧思（`MxScaleVf`，`:74-113`）

利用 **E8M0 字节恰好是 BF16 的高字节**这一巧合：

- E8M0 是 8 位无符号指数 `e`，值 = `2^e`。
- BF16 布局 `{sign(1)|exp(8)|mantissa(7)}` = 16 bit。把 E8M0 字节 `0xAB` 放入 BF16 高字节得 `0xAB00` = `{sign=0, exp=0xAB, mantissa=0}` = `2^(0xAB-127)`，正是 MX scale 应有的值。

实现（`SHIFT_FOR_BF16 = 1`，`basic_block_config.h:30`）：

```cpp
RegTensor<uint8_t> zeroVreg;
MicroAPI::Duplicate(zeroVreg, 0);
// Interleave [s1,...,s128] 与 0 → [s1,0,s2,0,...,s128,0]，使每个 scale 字节落 16-bit 半字高字节
MicroAPI::Interleave(antiQuantScaleE8m0Vreg0, antiQuantScaleE8m0Vreg1, zeroVreg, antiQuantScaleE8m0Vreg0);
// 逻辑右移 1 位对齐到 BF16 指数域
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleF16Vreg0,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg0, SHIFT_FOR_BF16, maskAll);
```

FP16 目标需再 `BF16→FP16`（`CAST_BF16_TO_FP16_TRAIT`）。两个 scale 预处理微核：
- `MxNkScaleVf`（`:131-158`）：NK 方向，`DIST_US_B8` 2 倍上采样（`s1 s1 s2 s2 ...`）。
- `MxKnScaleVf`（`:160-187`）：KN 方向，`DIST_NORM` 普通加载。

#### 5.7.2 FP4 weight cast（`CastFp4ToF16`，`:115-129`）

```cpp
if constexpr (!IsSameType<T, vector_f16>::value) {
    MicroAPI::Cast<xType, wType, CAST_FP4_TO_BF16_TRAIT>(f16Vreg, fp4Vreg, maskAll);   // FP4→BF16 直接
} else {
    RegTensor<bfloat16_t> bF16Vreg;
    MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(bF16Vreg, fp4Vreg, maskAll);  // FP4→BF16
    MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(f16Vreg, bF16Vreg, maskAll); // BF16→FP16
}
```

`CAST_FP4_TO_BF16_TRAIT`（`RegLayout::ZERO`）将 4-bit 复制为 16-bit。

#### 5.7.3 MX weight 微核

- `MxNkWeightVf`（`:189-234`）：NK 方向，1 个 FP16 scale 经 `DIST_E2B_B16` 广播 16 倍，乘 256 个 FP4 weight。
- `MxKnWeightVf`（`:236-276`）：KN 方向，内层 `MX_GROUPSIZE=32` 次循环复用同一 scale 寄存器，摊销 scale 加载。
- `AntiQuantFp4NzKnVf`（`:278-316`）：NZ 方向，三重循环 `loopN1 × loopGroupNum × loopInnerNum`，`DIST_BLK` scale 广播，`CreateAddrReg` 6 维寻址（FP4 偏移除 2）。

### 5.8 双子核（AIV sub-block）N/K 切分

`MIX_AIC_1_2` 任务比下 1 个 AIC 配 2 个 AIV 子核（`GetSubBlockIdx() ∈ {0, 1}`）。`l1SplitTwoVecExternalOffset`（`vec_compute.h:650-672`）使两个子核的反量化结果写入 L1 的不同 N（NK/NZ）或 K（KN）偏移，互不覆盖，拼成完整 weight L1 tile：

- NK/NZ：`GetSubBlockIdx() * curVecCoreMte2RealN`
- KN：`GetSubBlockIdx() * kMte2BaseSize`

### 5.9 反量化后 weight 写入 L1 的偏移（`ComputeWeightHighBitL1Offset`，`:648-672`）

- **ND 非转置**：`l1RealExternalLenAlign * antiQuantNOffset + (antiQuantKOffset + l1SplitTwoVecExternalOffset) * BLOCK_CUBE`
- **ND 转置**：N/K 角色互换
- **NZ**：`kRealLenAlign * (antiQuantNOffset + l1SplitTwoVecExternalOffset) + antiQuantKOffset * C0_SIZE`

L1 上反量化后 weight 的双缓冲由 `weightF16L1DbOffset_`（`basic_block.h:79-88`）管理。

---

## 6. CMCT 库托管反量化路径（N-first TailResplit / BasicBlock CMCT）

### 6.1 `BlockPrologue` 库内托管（`cmct_convertor.h:418-421`）

Adaptive Split / N-first 路径的 AIV 反量化由 CMCT（CANN Matmul Compute Template）库的 `BlockPrologue` 托管：

```cpp
using Kernel = KernelMatmulAPrefetchBAntiquant<ProblemShape, BlockMmad, BlockPrologue,
                                               BlockSchedulerTailResplitExpanded>;
```

`KernelMatmulAPrefetchBAntiquant`（来自 `cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h`）编排：A 预取 + B 反量化 prologue（AIV）+ MMAD（AIC）。`BlockPrologue::Arguments`（`cmct_convertor.h:444-455`）接收 `ptrB`（weight）、`ptrScale`、`ptrOffset`、B/scale 布局与 `antiQuantGroupSize`。

### 6.2 `ConfigBAntiquantScmc` 5 种特化（`cmct_convertor.h:273-384`）

按 `IsWeightNz × AntiquantType × dtype` 选择 prologue 配置（UB 缓冲大小）：

| # | 格式 | AntiquantType | dtype | UB_OUT_BUF | UB_IN | UB_OUT | SCALE | OFFSET | SCALE_AFTER_CAST | VF_N | VF_K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | NZ | PER_CHANNEL | A16 | 4 | 112 | 128 | 4 | 4 | 0 | 64 | 256 |
| 2 | NZ | PER_GROUP | int4b_t | 2 | 128 | 64 | 16 | 16 | 0 | 32 | 512 |
| 3 | ND | PER_CHANNEL/TENSOR | A16 | 2 | 174 | 66 | 4 | 4 | 0 | bTrans?64:256 | bTrans?256:64 |
| 4 | ND | MX | A16 | 2 | 128 | 66 | 8 | 0 | 32 | bTrans?64:256 | bTrans?256:64 |
| 5 | NZ | MX | A16 | 4 | 64 | 128 | 8 | 0 | 16 | `32*KB_ELEM/inner` | `inner` |

> `ANTIQUANT_SCALE_AFTER_CAST_SIZE` 仅 MX 非零（E8M0→FP16 cast 缓冲）；`OFFSET_SIZE` 仅 MX 为 0。NZ 用 4 buffer 提升写 L1 吞吐，ND 用 2 buffer。

### 6.3 `SUB_BLOCK_NUM`（`cmct_convertor.h:386-393`）

```cpp
static constexpr int SUB_BLOCK_NUM = 2;   // arch35 标准（1 AIC : 2 AIV）
// __DAV_310R6__ 下为 1（1 AIC : 1 AIV）
```

作为 `AIV_NUM` 传入 `ConfigBAntiquantScmc` 与 `MmadAPrefetchBAntiquantScmc` 调度策略。

### 6.4 TileShape

```cpp
using TileShapeL1 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;  // m, n, ka, kb
using TileShapeL0 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t>;            // m, n, k
```

`TileShapeL1` 有 4 元素（A/B 的 K tile 可不同，因 B 低比特更小）；`TileShapeL0` 3 元素（L0 中 A/B 均为高比特，单一 k）。

### 6.5 scale/offset stride/shape 辅助结构

- `ScaleOffsetStride<Trans, AntiquantType>`（`:95-133`）：运行时 stride。PerTensor→`(1,)`；PerChannel→`(1, n)`；PerGroup/MX 非转置→`(1, n)`、转置→`(ceildiv(k,groupSize), 1)`。
- `ScaleOffsetShape<trans, AntiquantType>`（`:253-271`）：编译时 shape 类型。

---

## 7. VCV 路径反量化与 Y 反量化

### 7.1 VCV 路径定位

VCV（int8 cube + Y 反量化）路径是 BasicBlock 的变体，用于 NZ + INT8 输出场景。AIV 侧承担两类反量化：
1. **weight 反量化**：INT4 NZ → INT8（S8S4/KCG 两步 cast），写入 L1 供 AIC 读取。
2. **Y 反量化**：AIC 的 L0C INT32 输出 → FP16/BF16。

### 7.2 Y 反量化公式

$$
y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)
$$

其中：
- `cScale` = `perChannelScale`（FP32），沿 N 轴每通道 1 个，`DIST_NORM` 加载，沿 M 广播。
- `kScale` = `perTokenScale`（FP32），沿 M 轴每 token 1 个，`DIST_BRC_B32` 加载，沿 N 广播。
- `bias`（可选，FP32），`DIST_NORM` 加载。

### 7.3 `AntiQuantYB32` 微核（`anti_quant_y_vf.h:46-92`）

```cpp
template <typename yType, bool hasBias>
__aicore__ inline void AntiQuantYB32(LocalAddressYParam<yType>& localAddressParam,
                                     uint64_t nRealL0Size, uint64_t nRealVRegSize,
                                     uint16_t ubLoopN, uint16_t ubLoopM) {
    __VEC_SCOPE__ {
        // ...
        for (nId = 0; nId < ubLoopN; nId++) {
            DataCopy<float, DIST_NORM>(antiQuantCScaleVreg, cScalePhyAddr + nId * nRealVRegSize);
            MaskReg yResultMask = UpdateMask<float>(nRealL0Temp);
            for (mId = 0; mId < ubLoopM; mId++) {
                DataCopy<int32_t, DIST_NORM>(yOriginVreg, yOriginPhyAddr + yOffset);
                DataCopy<float, DIST_BRC_B32>(antiQuantKScaleVreg, kScalePhyAddr + mId);
                Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);  // INT32→FP32
                Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                        // × cScale
                Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                        // × kScale
                if constexpr (hasBias) Add(yVreg, yVreg, biasVreg, maskAll);            // + bias
                Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);              // FP32→FP16/BF16
                DataCopy<yType, DIST_PACK_B32>(yPhyAddr + ubYOffset * 2, yF16Vreg, yResultMask);
            }
        }
    }
}
```

- `C32_TO_FP32_TRAIT`（`:39-41`）：`RoundMode::CAST_RINT`。
- `FP32_TO_F16`（`:43-44`）：`SatMode::NO_SAT`，`RoundMode::CAST_RINT`。
- `ANTIQUANT_Y_STANDARD_N_SIZE = VECTOR_REG_WIDTH / sizeof(int32_t) = 64`（`vec_compute.h:178`）。
- `DIST_PACK_B32` 存储：4 个 FP16 lane 打包入 1 个 32-bit slot，故 `ubYOffset * 2`（FP16 占 INT32 一半字节）。

### 7.4 VCV 的 UB 共享与 4 套 flag

VCV 路径 `ubOutputS32Buffer_`（248KB，`vcv_basic_block.h:114`）同时被 AIC FIXP 写入（INT32）与 AIV V 读取（Y 反量化），通过 4 套 flag 同步：

| flag | 值 | 方向 | 含义 |
|---|---|---|---|
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3→AIC FIXP | AIV 完成 weight INT8 反量化写入 L1 |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP→AIV V | AIC 完成 L0C→UB(INT32) 写入，可做 Y 反量化 |
| `SYNC_AIV_AIC_FLAG` | 8 | AIV→AIC | weight 搬运同步 |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC→AIV | weight 搬运同步 |

实现 weight 反量化与 Y 反量化的解耦流水。AIV 在 Y 反量化阶段按 M 方向二切分（`vcv_basic_block.h:159-162, 171-173`），两个子核各处理一半 M。

### 7.5 VCV AIV 侧流程（`vcv_basic_block.h`）

```cpp
// weight 反量化（切 N）
vecCompute_.WeightAntiQuantCompute(...);    // V: INT4→FP16→INT8 反量化
// Y 反量化（切 M）
vecCompute_.CopyKcScaleBiasGmToUb(...);     // MTE2: 搬 cScale/kScale/bias
vecCompute_.AntiQuantYWithKc(...);          // V: Y 反量化 INT32→FP16
vecCompute_.CopyYUbToGm(...);               // MTE3: Y 写回 GM
```

---

## 8. FixPipe 硬件反量化（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）

### 8.1 原理

FixPipe 硬件反量化让 weight **保持低比特**进入 L0B，MMAD 做 INT8×FP16 混合精度乘累加（结果 INT32 存 L0C），再由 FixPipe 硬件在 L0C→GM 输出阶段把 INT32 累加结果乘上 scale 反量化为 FP16/BF16：

```
GM(weight INT8/INT4) ──MTE2──▶ L1B ──MTE1──▶ L0B(INT8/INT4) ──┐
                                                                ├──MMAD──▶ L0C(INT32) ──FIXP(×scale)──▶ GM(y FP16)
GM(x FP16) ─────────────MTE2──▶ L1A ──MTE1──▶ L0A(FP16) ───────┘
```

> **与矢量核反量化的对比**：矢量核路径 B 在 L0B 为 FP16，MMAD 为 FP16×FP16→FP32；FixPipe 路径 B 在 L0B 为 INT8/INT4，MMAD 为 INT8×FP16→INT32。前者反量化在 B 进 L0B 前（AIV），后者反量化在 L0C 出 GM 时（FixPipe 硬件）。

### 8.2 约束（`arch35_tiling_key.h:588-607`）

- 仅 `ANTIQUANT_TYPE_PER_TENSOR` / `PER_CHANNEL`（无 PerGroup / MX）
- `HAS_ANTIQUANT_OFFSET` 恒为 0（FixPipe 硬件不支持 offset）
- `IS_WEIGHT_NZ` 恒为 0（weight 须 ND）
- SOC 须 `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`（支持 INT8/INT4 MMAD）
- 任务比 `AIC_ONLY`（AIV 不参与，`if ASCEND_IS_AIV { return; }`）
- 编译宏 `__CUBE_S8S4_S4S4__`

### 8.3 `SetQuantScalar` / `SetQuantVector` 配置

FixPipe 反量化的核心是 `MatmulImpl` 的两个 API（`adaptive_sliding_window.h:207-223`）：

```cpp
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    mm_.SetQuantScalar(block_.offset_.scaleScalar);          // 标量 scale：整个 L0C 乘同一 scale
} else {
    mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]);  // 向量 scale：每 N 列乘对应 scale
}
mm_.SetBias(...);
mm_.SetTensorA(aGlobal_[offsetA], aTrans);
mm_.SetTensorB(bGlobal_[offsetB], bTrans);                   // B 为 wType（INT8/INT4），未反量化
mm_.Iterate();
mm_.GetTensorC(cGlobal_[offsetC]);                           // 触发 FixPipe L0C→GM，硬件反量化
```

- **`SetQuantScalar`**：配置 FixPipe 单标量 scale，L0C 每个元素乘此 scale。
- **`SetQuantVector`**：配置 FixPipe 向量 scale（每 N 列 1 个），`offsetScale = nOffset`（`asw_block.h:184`）。
- **scale 的 uint64 位模式**：`block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale)`（`adaptive_sliding_window.h:118`），将 FP16/BF16 scale 的位模式按 64 位整数读取（type-punning），直接写入 FixPipe 硬件寄存器。

> **`SetQuantScalar/SetQuantVector` 的双重语义**：同一 API 在 FixPipe 反量化路径配置**输入反量化**（scale 来自 `antiquantScale`，B 为低比特），在 N-first BasicBlock 路径配置**输出量化**（scale 来自 `quantScale`，B 已反量化，y 为 INT8，见 `cube_compute.h:153-155`）。硬件单元相同，配置语义不同。

### 8.4 ASW 路径（`weight_quant_batch_matmul_v2_adaptive_sliding_window.h`）

ASW（Adaptive Sliding Window）用于非 batch（或 batch=1）的 FixPipe 反量化。

- **AIC_ONLY**：`Init`（`:96-108`）与 `Process`（`:132-146`）开头 `if ASCEND_IS_AIV { return; }`。
- **scale 加载**（`UpdateGlobalAddr`，`:111-130`）：PerTensor 读标量到 `block_.offset_.scaleScalar`；PerChannel 设 `scaleGlobal_`（`GlobalTensor<uint64_t>`）。
- **滑动窗**（`asw_block.h`）：`WINDOW_LEN = 4`（`:77`），`UpdateBasicIndex`（`:102-120`）实现 zig-zag 滑动窗，奇数行 N 反转（`if (rowIdx & 1) nIndex = nCnt - 1 - nIndex`）提升 L2 cache 局部性。
- **MatmulConfig**：`MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG`（`:59,92`），最后一参数 `true` 打开 unit flag，FixPipe 反量化所需。
- **batch>1**：`ComputeBmmOptiLoop`（`:167-205`）4D 嵌套循环，每 batch 调 `ComputeBasicOptiLoop`。

### 8.5 IterBatch 路径（`weight_quant_batch_matmul_v2_iterbatch.h`）

IterBatch 用于 batch matmul 的 FixPipe 反量化，用 `mm_.IterateBatch()` 替代 `mm_.Iterate()`+`GetTensorC()`。

- **AIC_ONLY**：`Init`（`:74-86`）与 `Process`（`:111-118`）开头 `if ASCEND_IS_AIV { return; }`。
- **`CalcMmWithBatch`**（`:134-154`）：每次循环 `SetQuantScalar/SetQuantVector` + `SetTensorA/B` + `SetBatchNum` + `IterateBatch`。一次 `IterateBatch` 处理多 batch，结果直写 GM。
- **batch 数受 L0C 容量约束**（`iterbatch_block.h:104-106`）：
  ```cpp
  nBatchOutNum = Min(L0C_SIZE_256K / (baseM * baseN * dbL0C * sizeof(int32_t)), BatchNum);
  ```
- **广播**（`iterbatch_block.h:123-164`）：`UpdateBatchInfo` 比较 batchA/batchB 各维，确定广播轴（`A_NEED_BROADCAST` / `B_NEED_BROADCAST`），`iterBatch1/2/3` 为三重循环界。
- **MatmulConfig**：`MM_CFG_MULTI_BATCH`（`MULTI_BATCH`）或 `MM_CFG_MULTI_BATCH_NO_BATCH_OUT`（`SINGLE_BATCH`），由 tiling key `ITERATE_BATCH` / `ITERATE_BATCH_NO_BATCH_OUT` 决定。

### 8.6 FixPipe 路径的 tiling data

`WeightQuantBatchMatmulV2ASWTilingDataParams`（`arch35_tiling_data.h:86-95`，ASW 与 IterBatch 共用）：

```cpp
struct WeightQuantBatchMatmulV2ASWTilingDataParams {
    uint32_t hasBias = 0;
    uint32_t mTailTile = 0;
    uint32_t nTailTile = 0;
    uint32_t reserved1 = 0;
    AscendC::tiling::TCubeTiling matmulTiling;
    WeightQuantBatchMatmulV2BatchParams params;   // batch 维度
};
```

`WeightQuantBatchMatmulV2BatchParams`（`:66-84`）含 `batchA/B/C` 及其 4D 分解 `batchA1..4 / batchB1..4 / batchC1..4` 与 `biasWithBatch`。

---

## 9. Tiling Key 与 Tiling Data

### 9.1 反量化相关 Tiling Key（`arch35_tiling_key.h`）

#### 算法大类（`ALGORITHM`，4-bit）

| Key | 值 | 含义 |
|---|---|---|
| `WQBMMV2_ALGO_VECTOR_ANTIQUANT` | 0 | 矢量核软件反量化 |
| `WQBMMV2_ALGO_MULTI_SCALE_DEQUANT` | 1 | 多 scale 反量化 |
| `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` | 2 | FixPipe 硬件反量化 |

#### 算法小类（`SUB_ALGORITHM`，4-bit）

| Key | 值 | 含义 | 反量化算法 |
|---|---|---|---|
| `WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT` | 2 | N-first 尾块重切分 | 矢量核（CMCT） |
| `WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK` | 3 | N-first 基本块 | 矢量核 |
| `WQBMMV2_SUB_ALGO_ASW` | 4 | 自适应滑动窗 | FixPipe |
| `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC` | 5 | RegBase SCSC | 矢量核 |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH` | 6 | IterBatch（多 batch 输出） | FixPipe |
| `WQBMMV2_SUB_ALGO_CUSTOM_BACKWARD_COMPATIBLE` | 7 | Custom 向后兼容 | 矢量核 |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH_NO_BATCH_OUT` | 8 | IterBatch（单 batch 输出） | FixPipe |

#### 反量化类型（`ANTIQUANT_TYPE`，4-bit）

| Key | 值 | `QuantType` |
|---|---|---|
| `WQBMMV2_ANTIQUANT_TYPE_NONE` | 0 | `NONE` |
| `WQBMMV2_ANTIQUANT_TYPE_PER_TENSOR` | 1 | `PER_TENSOR` |
| `WQBMMV2_ANTIQUANT_TYPE_PER_CHANNEL` | 2 | `PER_CHANNEL` |
| `WQBMMV2_ANTIQUANT_TYPE_PER_GROUP` | 3 | `PER_GROUP` |
| `WQBMMV2_ANTIQUANT_TYPE_MX` | 4 | `MX` |

#### SOC 版本（`SOC_VERSION_TYPE`，4-bit）

| Key | 值 | 含义 |
|---|---|---|
| `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16` | 2 | 矢量核反量化所需（L1→BF16 类型转换） |
| `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` | 3 | FixPipe 反量化所需（INT8/INT4 MMAD 支持） |
| `WQBMMV2_SOC_ASCEND910_55` | 5 | Ascend 910-55（310R6） |

#### 模板定制（`TEMPLATE_CUSTOM`，4-bit）

| Key | 值 | `ubMte2InnerSize` | `ubMte2BufferNum` |
|---|---|---|---|
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2` | 0 | 512 | 2 |
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_4` | 1 | 512 | 4 |
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_1024_BUF_NUM_2` | 2 | 1024 | 2 |
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_256_BUF_NUM_4` | 3 | 256 | 4 |
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 4 | 512 | B8→2，否则 4 |
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_256_BUF_NUM_2` | 5 | 256 | 2 |
| `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_1024_BUF_NUM_4` | 6 | 1024 | 4 |

#### Tiling Key 16 字段布局（`arch35_tiling_key.h:124-167`）

`SOC_VERSION_TYPE`(4b) | `SUB_SOC_VERSION_TYPE`(2b) | `ANTIQUANT_SCENARIO`(2b) | `ALGORITHM`(4b) | `SUB_ALGORITHM`(4b) | `TEMPLATE_CUSTOM`(4b) | `API_CONSTEXPR`(2b) | `TRANS_A`(1b) | `TRANS_B`(1b) | `ANTIQUANT_TYPE`(4b) | `QUANT_TYPE`(4b) | `HAS_ANTIQUANT_OFFSET`(1b) | `HAS_BIAS`(1b) | `IS_BIAS_FP32`(1b) | `IS_WEIGHT_NZ`(1b)。

### 9.2 反量化相关 Tiling Data

| Tiling 结构 | 路径 | 反量化相关字段 |
|---|---|---|
| `WeightQuantBatchMatmulV2RegBaseTilingDataParams` | RegBase | `groupSize`、`AL1Pingpong`、`BL1Pingpong`、`nBubSize`、`kBubSize`、`vecCoreParallel` |
| `WeightQuantBatchMatmulV2ASTilingDataParams` | CMCT / BasicBlock | `groupSize`、`weightL2Cacheable`、`mainBlockL1Size`、`aPreloadSize` |
| `WeightQuantBatchMatmulV2ASWTilingDataParams` | ASW / IterBatch | `mTailTile`、`nTailTile`、`WeightQuantBatchMatmulV2BatchParams`（batch 维度） |
| `WeightQuantBatchMatmulV2TilingData` | Custom Backward | `wInQueueSize`、`offsetInQueueSize`、`scaleInQueueSize`、`wOutQueueSize`、`antiQuantTmpBufferSize`、`groupSize`、`nBubSize`、`kBubSize` |

`groupSize` 字段为 PerGroup 反量化的分组大小（沿 K 轴），由 Host 侧 tiling 求解下发，传入 `BlockPrologue::Arguments::antiQuantGroupSize`（`cmct_convertor.h:455`）或 RegBase 的 `tiling_->groupSize`。

---

## 10. 矢量核反量化寄存器级指令总览

### 10.1 寄存器类型与宽度

| 寄存器 | 命名空间 | 宽度 | 用途 |
|---|---|---|---|
| `RegTensor<T>` | `MicroAPI` | 256B（`VECTOR_REG_WIDTH`） | 承载计算数据，B16 下 128 元素/寄存器 |
| `MaskReg` | `MicroAPI` | — | 掩码，控制逐元素运算有效位 |
| `AddrReg` | `MicroAPI` | — | 多维寻址（VAG 模式） |

**关键常量**（`tool_arch35.h:49`、`reg_base_common.h:441-443`）：

```cpp
VECTOR_REG_WIDTH = 256;                       // 矢量寄存器宽度（字节）
VEC_MAX_ELEM_B16 = VECTOR_REG_WIDTH / sizeof(half);  // = 128
BLOCK_NUM_REG = VECTOR_REG_WIDTH / ONE_BLK_SIZE;     // = 8
BLOCK_CUBE = 16;                              // NZ C0（FP16/BF16/INT8）
BLOCK_CUBE_INT4 = BLOCK_CUBE >> 1;            // = 8，4-bit C0
C0_SIZE_B8 = 32;                              // int8 立方体路径 C0
MX_GROUPSIZE = 32;                            // MX 分组大小
```

### 10.2 LoadDist / StoreDist 加载存储模式

| 模式 | 用途 | 典型场景 |
|---|---|---|
| `DIST_NORM` | 普通连续加载 | `AntiquantPerGroupKN`（每 lane 不同 N） |
| `DIST_BLK` | block 加载（32B→256B 广播） | NZ 路径 scale 广播 |
| `DIST_BRC_B16` | block 广播（1 标量→128 B16 lane） | 1 scale 对应多 K 元素 |
| `DIST_BRC_B32` | block 广播（1 标量→64 FP32 lane） | Y 反量化 kScale 沿 N 广播 |
| `DIST_E2B_B16` | element-to-block（8 标量→128 lane） | group=32 scale 广播 |
| `DIST_US_B8` | 2 倍上采样（`s1 s1 s2 s2 ...`） | MX NK scale 预处理 |
| `DIST_UNPACK_B8` | 1 字节→1 lane 解包 | INT8/FP8 weight 加载 |
| `DIST_UNPACK4_B8` | 1 字节→2 个 4-bit lane 解包 | INT4/FP4 weight 加载 |
| `DIST_NORM_B16` | 普通连续存储（B16） | 反量化结果写 UB |
| `DIST_PACK_B16` | 2 个 int8 打包入 1 int16 | S8S4 INT8 输出存储 |
| `DIST_PACK_B32` | 4 个 FP16 打包入 1 32-bit | Y 反量化 FP16 存储 |

### 10.3 CastTrait 常量

| CastTrait | 定义位置 | 用途 |
|---|---|---|
| `castTraitNorm` | `vf.h:38-39` | 通用 cast |
| `castTraitF162Bf16` | `vf.h:42-44` | FP16→BF16（`CAST_RINT`） |
| `CAST_S4_TO_F16_TRAIT` | `basic_block_vf_nz.h:50` | INT4→FP16（`RegLayout::ZERO`） |
| `CAST_F16_TO_S8_TRAIT` | `basic_block_vf_nz.h:54-56` | FP16→INT8（`CAST_RINT`，`NO_SAT`） |
| `CAST_FP4_TO_BF16_TRAIT` | `basic_block_vf_mx.h:70` | FP4→BF16（`RegLayout::ZERO`） |
| `CAST_BF16_TO_FP16_TRAIT` | `basic_block_vf_mx.h:66` | BF16→FP16 |
| `FP8_TO_FP32_TRAIT_0` | `basic_block_vf_nd.h:52` | FP8→FP32 偶位置（`RegLayout::ZERO`） |
| `FP8_TO_FP32_TRAIT_2` | `basic_block_vf_nd.h:54` | FP8→FP32 奇位置（`RegLayout::TWO`） |
| `FP32_TO_F16_EVEN` | `basic_block_vf_nd.h:58` | FP32→FP16 偶位置（`RegLayout::ONE`） |
| `FP32_TO_F16_ODD` | `basic_block_vf_nd.h:56` | FP32→FP16 奇位置（`RegLayout::ZERO`） |
| `C32_TO_FP32_TRAIT` | `anti_quant_y_vf.h:39-41` | INT32→FP32（`CAST_RINT`） |
| `FP32_TO_F16` | `anti_quant_y_vf.h:43-44` | FP32→FP16/BF16（`NO_SAT`，`CAST_RINT`） |

### 10.4 关键寄存器指令

| 指令 | 用途 | 示例位置 |
|---|---|---|
| `MicroAPI::Cast<DstT, SrcT, Trait>` | 类型转换 | `vf.h:285-291` |
| `MicroAPI::Add` / `Adds` | 向量加 / 标量加（offset） | `vf.h:295`、`basic_block_vf_nd.h:274` |
| `MicroAPI::Mul` | 向量乘（scale） | `vf.h:297` |
| `MicroAPI::Duplicate` | 标量广播填寄存器 | PerTensor scale/offset |
| `MicroAPI::Interleave` | 交错两寄存器（group=32 scale 拆分） | `vf.h:490` |
| `MicroAPI::Select` | 按 mask 选择（group=64 scale 合并） | `vf.h:596` |
| `MicroAPI::ShiftRights` | 逻辑右移（E8M0→BF16 对齐） | `basic_block_vf_mx.h:107` |
| `MicroAPI::Or` | 位或（FP8 奇偶合并） | `basic_block_vf_nd.h:240` |
| `MicroAPI::MaskNot` | 掩码取反（odd group 跨界） | `vf.h:928` |
| `MicroAPI::CreateAddrReg` | 构建跨步地址（VAG） | `vf.h:269` |
| `AscendC::VF_CALL<Microkernel>` | 调用 `__aicore__` 微核 | `reg_base_common.h:1192` |
| `__VEC_SCOPE__` | V 管道内联汇编写作用域 | `anti_quant_y_vf.h:50` |

---

## 11. 端到端反量化数据流总结

### 11.1 矢量核反量化路径（RegBase / BasicBlock / CMCT / VCV weight 反量化）

```
1. MTE2: GM(weight 低比特, scale, offset) ──DataCopyPad2D──▶ AIV UB
2. V:    RegTensor ← DataCopy(DIST_UNPACK_B8 / DIST_UNPACK4_B8)
         Cast(低比特 → FP16/BF16)   // 含 FP8 奇偶拆分 / MX E8M0 位级转换 / S8S4 两步 cast
         Add(offset)                // hasAntiQuantOffset 且非 MX
         Mul(scale)                 // scale 经 DIST_BRC_B16 / DIST_E2B_B16 / DIST_NORM 广播
         DataCopy → UB(highBit, FP16/BF16)
3. MTE3: UB(highBit) ──DataCopy──▶ L1(weightHighBitL1)
4. [跨核同步] AIV NotifyCube(flag) → AIC WaitForVector
5. AIC MTE1: L1 → L0B(FP16)
6. AIC MMAD: L0A(FP16) × L0B(FP16) → L0C(FP32)
7. AIC FIXP: L0C(FP32) → GM(y FP16/BF16)   // 或输出量化 INT8
```

### 11.2 VCV 路径 Y 反量化（AIC L0C INT32 → AIV Y 反量化 → GM）

```
1. AIC MMAD: L0A(FP16) × L0B(INT8) → L0C(INT32)
2. AIC FIXP: L0C(INT32) ──GetTensorC(yUb)──▶ AIV UB(ubOutputS32Buffer_)
3. [跨核同步] AIC SetFlag(SYNC_AIC_FIX_AIV_VF_FLAG=3) → AIV WaitFlag
4. AIV MTE2: GM(cScale, kScale, bias) ──▶ UB
5. AIV V:    Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → [Add(bias)] → Cast(FP32→FP16/BF16)
6. AIV MTE3: UB(FP16) ──DataCopyPad2D──▶ GM(y FP16/BF16)
```

### 11.3 FixPipe 硬件反量化路径（ASW / IterBatch）

```
1. AIC MTE2: GM(weight INT8/INT4) ──▶ L1B
2. AIC MTE1: L1B ──▶ L0B(INT8/INT4)
3. AIC MTE2/MTE1: GM(x FP16) ──▶ L1A ──▶ L0A(FP16)
4. AIC 配置: SetQuantScalar(scaleScalar) 或 SetQuantVector(scaleGlobal_[nOffset])
5. AIC MMAD: L0A(FP16) × L0B(INT8/INT4) → L0C(INT32)
6. AIC FIXP: L0C(INT32) × scale → GM(y FP16/BF16)   // 硬件反量化在 L0C→GM 阶段
   [IterBatch]: mm_.IterateBatch() 一次处理多 batch，直写 GM
```

---

## 12. 各路径反量化能力对照表

| 能力 | RegBase | BasicBlock | CMCT | VCV | Custom Backward | ASW | IterBatch |
|---|---|---|---|---|---|---|---|
| 反量化算法 | 矢量核 | 矢量核 | 矢量核（库托管） | 矢量核 + Y 反量化 | 矢量核 | FixPipe 硬件 | FixPipe 硬件 |
| PerTensor | ✓（委托） | ✓ | ✓ | — | ✓ | ✓ | ✓ |
| PerChannel | ✓（委托） | ✓ | ✓ | — | ✓ | ✓ | ✓ |
| PerGroup | ✓ | ✓ | ✓ | ✓（S8S4） | ✓ | ✗ | ✗ |
| MX | ✓（委托） | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| offset 支持 | ✓ | ✓ | ✓ | ✓（weight）/ ✓（Y bias） | ✓ | ✗ | ✗ |
| INT8 weight | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| INT4 weight | ✓ | ✓ | ✓ | ✓（S8S4） | ✓ | ✓ | ✓ |
| FP8 weight | — | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| FP4 weight | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| ND 格式 | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| NZ 格式 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| AIV 参与 | 是 | 是 | 是 | 是 | 是 | 否 | 否 |
| 任务比 | MIX_AIC_1_2 | MIX_AIC_1_2 / 1_1 | MIX_AIC_1_2 | MIX_AIC_1_2 | MIX_AIC_1_2 | AIC_ONLY | AIC_ONLY |
| SOC 要求 | L1_TO_BT_BF16 | L1_TO_BT_BF16 | L1_TO_BT_BF16 | L1_TO_BT_BF16 | L1_TO_BT_BF16 | MMAD_S8S4 | MMAD_S8S4 |

> "委托"指 RegBase 的 `AntiQuantCompute` 仅处理 PerGroup，PerTensor/PerChannel/MX 通过 include `n_first/basic_block_vf_*.h` 微核处理。

---

## 13. 关键函数索引

### RegBase 路径（`reg_base_common.h`）

| 函数 | 行号 | 作用 |
|---|---|---|
| `UpdateGlobalAddr` | `:458-474` | 绑定 GM：AIV 绑 `wGlobal_`/`mulGlobal_`(scale)/`addGlobal_`(offset) |
| `InitUbBuffer` | `:711-801` | AIV 分配 UB（4 分支：W4 NZ / W4 ND / W8 ND PerGroup / 通用 W8） |
| `CopyInWeight` | `:846-896` | MTE2: GM weight → UB |
| `CopyInScaleOffset` | `:898-939` | MTE2: GM scale/offset → UB |
| `AntiQuantCompute` | `:1466-1510` | 反量化中央派发器 |
| `AntiQuantComputeKNGroupWeightNz` | `:941-1146` | W4 NZ PerGroup 反量化 |
| `AntiquantComputeKNPerGroup` | `:1148-1193` | W4/W8 ND 非转置 PerGroup 派发 |
| `AntiquantComputeW4NKPerGroup` | `:1195-1423` | W4 ND 转置 PerGroup 派发（group 32/64/128/256/odd/gt128） |
| `AntiquantComputeW8NKPerGroup` | `:1425-1464` | W8 ND 转置 PerGroup 派发 |
| `VectorRegCompute` | `:1580-1590` | V 管道反量化（Wait→AntiQuantCompute→Set） |
| `CopyVecOut2L1` | `:1511-1578` | MTE3: UB → L1 |
| `BL1ProcessNK1Vs1` | `:1596-1633` | 单 UB tile 反量化流水 |
| `BL1ProcessKN1Vs1` | `:1706-1769` | KN 序反量化流水 |
| `NotifyCube` / `WaitForCube` | `:225` / `:284` | AIV→AIC 跨核同步 |
| `NotifyVector` / `WaitForVector` | `:255-282` / `:227-253` | AIC→AIV 跨核同步 |

### RegBase 微核（`vf.h`）

| 微核 | 行号 | 场景 |
|---|---|---|
| `AntiquantW8PerGroupNK` | `:257-343` | W8 ND 转置 PerGroup |
| `AntiquantPerGroupKN` | `:345-442` | W4/W8 ND 非转置 PerGroup |
| `AntiquantW4Pergroup32NK` | `:444-562` | W4 ND 转置 group=32 |
| `AntiquantW4Pergroup64NK` | `:564-634` | W4 ND 转置 group=64 |
| `AntiquantW4Pergroup128NK` | `:636-687` | W4 ND 转置 group=128 |
| `AntiquantW4Pergroup256NK` | `:689-756` | W4 ND 转置 group=256 |
| `AntiquantW4PergroupGt128NKCase1` | `:758-860` | W4 ND 转置 group>128 且 ≠256 |
| `AntiquantW4PergroupGt128NKCase2` | `:862-912` | W4 ND 转置 group>128（kBub<group） |
| `AntiquantW4Pergroup32OddNK` | `:914-1024` | W4 ND 转置 group%64>0（odd） |

### BasicBlock/VCV AIV 驱动（`vec_compute.h`）

| 函数 | 行号 | 作用 |
|---|---|---|
| `Init` / `InitMX` / `InitKCG` | `:207-243` / `:248-272` / `:281-322` | UB 分配（5 布局） |
| `CopyGmToUb` | `:356-382` | MTE2 入口（weight + scale/offset） |
| `CopyWeightGmToUb` | `:393-423` | MTE2 weight 加载（ND/NZ 三模式） |
| `CopyAntiQuantParamsGmToUb` | `:436-469` | MTE2 scale/offset 加载（PerTensor/Channel/Group/MX） |
| `CopyMxAntiQuantParamsGmToUb` | `:471-503` | MTE2 MX E8M0 scale 加载 |
| `MxScaleProcess` | `:505-543` | MX E8M0→BF16/FP16 cast |
| `WeightAntiQuantCompute` | `:595-646` | 反量化主循环（V + MTE3 流水） |
| `WeightAntiQuantProcess` | `:674-691` | 外轴/内轴映射派发 |
| `AntiQuantProcess` | `:693-712` | MX/ND/NZ 派发 |
| `AntiQuantProcessNd` | `:821-866` | ND 按 dtype 派发（INT8/FP8/INT4） |
| `AntiQuantProcessNz` | `:868-907` | NZ 按 PerGroup/其他派发 |
| `AntiQuantProcessNdMx` / `NzMx` | `:714-769` / `:771-819` | MX weight 反量化 |
| `WeightHighBitUbToL1` | `:999-1037` | MTE3: UB→L1 |
| `ComputeWeightHighBitL1Offset` | `:648-672` | L1 目标偏移（双子核） |
| `CopyKcScaleBiasGmToUb` | `:545-584` | VCV: cScale/kScale/bias 加载 |
| `AntiQuantYWithKc` | `:1091-1120` | VCV: Y 反量化派发 |
| `CopyYUbToGm` | `:1142-1161` | VCV: Y 写回 GM |

### BasicBlock 微核

| 微核 | 文件:行号 | 场景 |
|---|---|---|
| `AntiQuantFP8NdNkVf` / `NdKnVf` | `basic_block_vf_nd.h:104-155` / `:210-253` | FP8 ND NK/KN（奇偶拆分） |
| `AntiQuantB8CommonNdNk` / `NdKn` | `basic_block_vf_nd.h:414-456` / `:364-412` | INT8/HIFLOAT8 ND NK/KN |
| `AntiQuantInt4NdNk` / `NdKn` | `basic_block_vf_nd.h:458-507` / `:509-559` | INT4 ND NK/KN |
| `AntiQuantInt4NzKnVf` | `basic_block_vf_nz.h:60-109` | NZ INT4（非 KCG） |
| `AntiQuantS8S4NzKnGroupVf` | `basic_block_vf_nz.h:111-164` | NZ INT4 PerGroup S8 输出（两步 cast） |
| `MxScaleVf` | `basic_block_vf_mx.h:74-113` | E8M0→BF16/FP16 位级转换 |
| `MxNkScaleVf` / `MxKnScaleVf` | `basic_block_vf_mx.h:131-158` / `:160-187` | MX scale 预处理 NK/KN |
| `MxNkWeightVf` / `MxKnWeightVf` | `basic_block_vf_mx.h:189-234` / `:236-276` | MX weight 反量化 NK/KN |
| `AntiQuantFp4NzKnVf` | `basic_block_vf_mx.h:278-316` | NZ MX FP4 反量化 |
| `AntiQuantYB32` | `anti_quant_y_vf.h:46-92` | Y 反量化 INT32→FP16/BF16 |

### FixPipe 路径

| 函数 | 文件:行号 | 作用 |
|---|---|---|
| `UpdateGlobalAddr` | `adaptive_sliding_window.h:111-130` | ASW: 加载 scaleScalar/scaleGlobal_ |
| `SetMMParaAndCompute` | `adaptive_sliding_window.h:207-223` | ASW: SetQuantScalar/Vector + Iterate + GetTensorC |
| `CalcMmWithBatch` | `iterbatch.h:134-154` | IterBatch: SetQuantScalar/Vector + IterateBatch |
| `CalcGMOffset` | `asw_block.h:160-188` | ASW: `offsetScale = nOffset` |

### CMCT 路径（`cmct_convertor.h`）

| 函数/结构 | 行号 | 作用 |
|---|---|---|
| `InvokeKernel` | `:467-491` | 入口：TemplateCustom→UB 参数映射，派发 ScmcKernel |
| `ScmcKernel::operator()` | `:426-464` | 构造 BlockMmad/BlockPrologue 参数 |
| `ConfigBAntiquantScmc` 5 特化 | `:273-384` | prologue 配置（UB 缓冲大小） |
| `ScaleOffsetStride` | `:95-133` | scale/offset 运行时 stride |
| `ScaleOffsetShape` | `:253-271` | scale/offset 编译时 shape |

---

## 14. 相关文档

- [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 核硬件、UB 布局、AIV 驱动类、跨核同步
- [arch35 寄存器详细介绍](arch35_registers.md)：寄存器类型、LoadDist/StoreDist、CastTrait、各 dtype 寄存器编排
- [arch35 L0 详细介绍](arch35_l0.md)：L0A/L0B/L0C 驱动、FixPipe、L0C→GM/UB
- [arch35 L1 详细介绍](arch35_l1.md)：L1 缓冲布局、weight L1 双缓冲
- [arch35 Tiling 详细介绍](arch35_tiling.md)：五条 Tiling 路径、TilingData/TilingKey、Host 侧求解
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)：L2 cache、weightL2Cacheable
- [arch35 Cube Core 详细介绍](arch35_cube_core.md)：AIC 核、MMAD、FixPipe 管道
