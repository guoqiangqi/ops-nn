# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（总览）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的**总览介绍**，旨在为读者建立从「算子公式 → 反量化原理 → 硬件层级 → Tiling 路径 → 端到端数据流」的完整认知框架。
>
> 反量化（AntiQuant / Dequant）是本算子区别于普通 `BatchMatmul` 的核心步骤，本文档对其做**重点详细介绍**。各子模块的深入分析见文末「相关文档」所列的专题文档。
>
> 相关源码位置（`op_kernel/arch35/`）：
> - `weight_quant_batch_matmul_v2.cpp`：算子主入口，`ALGORITHM` / `SUB_ALGORITHM` 路径分派
> - `tool_arch35.h`：平台常量（`MX_GROUPSIZE=32`、`C0_SIZE_B8=32`、同步 flag、`DataCopyPad2D`、`CeilAlign/CeilDiv`）
> - `weight_quant_batch_matmul_v2_arch35_tiling_key.h`：Tiling Key 16 字段定义与路径约束
> - `weight_quant_batch_matmul_v2_arch35_tiling_data.h`：4 种 TilingData 结构
> - `weight_quant_batch_matmul_v2_reg_base_common.h` / `weight_quant_batch_matmul_v2_reg_base.h` / `weight_quant_batch_matmul_v2_vf.h`：RegBase 路径
> - `n_first/`：BasicBlock / VCV / CMCT 路径（AIV 驱动、反量化微核、Y 反量化、cube 计算）
> - `cmct_convertor.h`：CMCT 库托管路径
> - `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` / `weight_quant_batch_matmul_v2_asw_block.h`：ASW 路径
> - `weight_quant_batch_matmul_v2_iterbatch.h` / `weight_quant_batch_matmul_v2_iterbatch_block.h`：IterBatch 路径

---

## 1. 算子定位与计算公式

### 1.1 算子功能

`WeightQuantBatchMatmulV2` 完成**伪量化（Weight-Quant）场景的批量矩阵乘**：左矩阵 $x$ 为高精度浮点（FP16/BF16），右矩阵 $weight$ 为低比特量化整数/浮点（INT8/INT4/INT32/FP8/FP4），需先将 $weight$ **反量化**为高精度浮点后再做矩阵乘，可选地对输出做量化。

### 1.2 计算公式

$$
y = x @ ANTIQUANT(weight) + bias
$$

**反量化公式**（将低比特 weight 恢复为高精度）：

$$
ANTIQUANT(weight) = (weight + antiquantOffset) \times antiquantScale
$$

**输出量化公式**（可选，将输出转为 INT8）：

$$
y = (x @ ANTIQUANT(weight) + bias) \times quantScale + quantOffset
$$

> 反量化是「低比特 → 高精度」的恢复过程（dequant），输出量化是「高精度 → 低比特」的压缩过程（quant）。本算子的核心难点与性能瓶颈均在**反量化**。

### 1.3 输入输出与数据类型

| 张量 | 角色 | 支持数据类型 | 格式 |
|---|---|---|---|
| `x` | 左矩阵 | FP16, BF16 | ND |
| `weight` | 右矩阵（待反量化） | INT8, INT4, INT32, FP8_E4M3FN, HIFLOAT8, FP4_E2M1 | ND, FRACTAL_NZ |
| `antiquant_scale` | 反量化缩放因子 | FP16, BF16, UINT64, INT64, FP8_E8M0 | ND |
| `antiquant_offset` | 反量化偏置因子 | FP16, BF16, INT32 | ND |
| `quant_scale` / `quant_offset` | 输出量化参数 | FP32, UINT64 / FP32 | ND |
| `bias` | 累加偏置 | FP16, FP32, BF16 | ND |
| `y` | 输出 | FP16, BF16, INT8 | ND |

> **数据类型说明**：
> - `antiquant_scale` 为 UINT64/INT64 时用于 **FixPipe 硬件反量化**路径——将 FP16/BF16 scale 的位模式按 64 位整数读取（type-punning），直接写入 FixPipe 硬件寄存器（`adaptive_sliding_window.h:118`：`block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale)`）。
> - `antiquant_scale` 为 FP8_E8M0 时仅用于 **MX（Microscaling）**场景，8 位纯指数格式，需在 AIV 上位级转换为 BF16/FP16。

---

## 2. arch35 硬件架构概览

arch35 是华为昇腾 NPU 的第 35 代架构，本算子运行于其上时涉及以下硬件资源：

### 2.1 两类计算核

| 核 | 全称 | 职责 | 算子中的角色 |
|---|---|---|---|
| **AIC**（Cube Core） | 立方体核 | 矩阵乘累加（MMAD）、FixPipe 输出 | 做 $x \times weight$ 的 MMAD，可选在 FixPipe 阶段做硬件反量化 |
| **AIV**（Vector Core） | 矢量核 | 向量运算（Cast/Add/Mul）、数据搬运 | 在矢量核反量化路径中，把低比特 weight 反量化为 FP16/BF16 |

arch35 标准 1:2 配比（`KERNEL_TYPE_MIX_AIC_1_2`）：1 个 AIC 配 2 个 AIV 子核；`__DAV_310R6__`（910-55）为 1:1（`KERNEL_TYPE_MIX_AIC_1_1`，`SUB_BLOCK_NUM=1`，`cmct_convertor.h:389-393`）。FixPipe 路径为 `AIC_ONLY`（AIV 不参与，`if ASCEND_IS_AIV { return; }`）。

### 2.2 内存层级

```
GM (Global Memory, HBM)
 ├─ L2 Cache (统一缓存, weightL2Cacheable 可控)
 ├─ L1 / TSCM (AIC 与 AIV 共享, 512KB)
 │   ├─ L0A (A 专用) ──┐
 │   ├─ L0B (B 专用) ──┤── MMAD ──▶ L0C
 │   └─ L0C (累加结果)──┘
 └─ UB / Unified Buffer (AIV 专用, ~192KB)
```

| 层级 | 容量 | 访问者 | 算子中的用途 |
|---|---|---|---|
| **GM** | GB 级 | AIC/AIV | 存放输入输出张量、workspace、tiling |
| **L2 Cache** | MB 级 | AIC/AIV | weight 缓存（`weightL2Cacheable` tiling 字段控制） |
| **L1 / TSCM** | 512KB | AIC/AIV 共享 | A 矩阵预加载、weight 反量化后中转、A/B 进入 L0 前的暂存 |
| **L0A/L0B** | 64KB/64KB | AIC | MMAD 的 A/B 操作数 |
| **L0C** | 256KB | AIC | MMAD 累加结果（FP32 或 INT32） |
| **UB** | ~192KB | AIV | 矢量核反量化工作区（weight、scale、offset、输出） |

> 详见专题文档：[arch35 L1 详细介绍](arch35_l1.md)、[arch35 L0 详细介绍](arch35_l0.md)、[arch35 L2 Cache 详细介绍](arch35_l2_cache.md)。

### 2.3 管道（Pipe）与同步

arch35 的计算核内部按**管道（Pipe）**组织，不同管道可并行执行，通过 **HardEvent** 同步：

- **AIV 管道**：`MTE2`（GM→UB 搬运）→ `V`（向量计算）→ `MTE3`（UB→L1/GM 搬运）。三管道通过 `MTE2_V`、`V_MTE3`、`V_MTE2`、`MTE3_V` 四类 HardEvent 同步，配合 UB 多缓冲（2/4 buffer）实现流水掩盖延迟。
- **AIC 管道**：`MTE2`（GM→L1）→ `MTE1`（L1→L0）→ `MMAD`（L0A×L0B→L0C）→ `FIXP`（FixPipe，L0C→GM）。
- **AIV↔AIC 跨核同步**：`CrossCoreSetFlag` / `CrossCoreWaitFlag`（`tool_arch35.h:54-57`），核心 flag 常量：

| flag 常量 | 值 | 含义 |
|---|---|---|
| `SYNC_AIV_AIC_FLAG` | 8 | AIV→AIC 通用同步 |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC→AIV 通用同步 |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3→AIC FIXP（VCV weight 反量化完成） |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP→AIV V（VCV L0C 写完，可做 Y 反量化） |

> 详见专题文档：[arch35 矢量核详细介绍](arch35_vector_core.md)、[arch35 立方体核详细介绍](arch35_cube_core.md)。

---

## 3. 反量化（AntiQuant）核心原理 —— 重点详细介绍

反量化是本算子的灵魂。$weight$ 以低比特存储（节省显存与带宽），计算时需恢复为高精度浮点才能与 $x$ 做矩阵乘。arch35 上有**两条截然不同的反量化硬件路径**，理解它们的差异是理解整个算子的关键。

### 3.1 两大反量化算法

| 反量化算法 | Tiling Key | 执行单元 | B 进 L0B 时类型 | MMAD 累加类型 | 反量化发生位置 |
|---|---|---|---|---|---|
| **矢量核软件反量化** | `WQBMMV2_ALGO_VECTOR_ANTIQUANT` (0) | AIV（V 管道） | FP16/BF16（已反量化） | FP32 | AIV 的 UB→寄存器，**在 B 进 L0B 之前** |
| **FixPipe 硬件反量化** | `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2) | AIC（FixPipe 管道） | INT8/INT4（保持低比特） | INT32 | AIC 的 L0C→GM 阶段，**在 MMAD 累加之后** |

#### 3.1.1 矢量核软件反量化路径

```
GM(weight 低比特) ──MTE2──▶ AIV UB ──V(Cast+Add+Mul)──▶ AIV UB ──MTE3──▶ L1 ──MTE1──▶ L0B(FP16) ──MMAD──▶ L0C(FP32) ──FIXP──▶ GM(y)
```

- **原理**：AIV 把 weight 在 UB 内「提前」反量化为 FP16/BF16，再经 L1 送入 L0B。MMAD 做的是 **FP16×FP16→FP32** 的纯浮点乘累加。
- **优势**：精度高；支持所有反量化粒度（PerTensor/PerChannel/PerGroup/MX）；支持 offset。
- **代价**：需要 AIV 参与，占用 UB 与 AIV 算力；weight 反量化后从低比特膨胀为 FP16（带宽翻倍）。

#### 3.1.2 FixPipe 硬件反量化路径

```
GM(weight INT8/INT4) ──MTE2──▶ L1 ──MTE1──▶ L0B(INT8/INT4) ──┐
                                                               ├──MMAD──▶ L0C(INT32) ──FIXP(×scale)──▶ GM(y FP16)
GM(x FP16) ────────────MTE2──▶ L1 ──MTE1──▶ L0A(FP16) ───────┘
```

- **原理**：weight **保持低比特**进入 L0B，MMAD 做 **INT8×FP16→INT32** 的混合精度乘累加，再由 FixPipe 硬件在 L0C→GM 输出阶段把 INT32 累加结果乘上 scale 反量化为 FP16/BF16。
- **优势**：无需 AIV（`AIC_ONLY`），weight 保持低比特不膨胀，吞吐高。
- **约束**：仅支持 PerTensor/PerChannel（无法逐 K 组切换 scale）；**不支持 offset**（`HAS_ANTIQUANT_OFFSET` 恒为 0）；weight 须 ND（`IS_WEIGHT_NZ` 恒为 0）；SOC 须 `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`。

> **核心差异总结**：矢量核路径「先反量化再乘」（B 为 FP16，精度高、灵活）；FixPipe 路径「先乘再反量化」（B 为 INT8/INT4，吞吐高、受限）。

### 3.2 反量化公式与三步寄存器实现

所有矢量核反量化路径统一遵循（MX 除外，MX 无 offset）：

$$
w_{fp} = \text{cast\_to\_fp16/bf16}(w_{lowbit})
$$

$$
w_{dequant} = (w_{fp} + antiquantOffset) \times antiquantScale
$$

在 AIV 寄存器级即三步（参见 `weight_quant_batch_matmul_v2_vf.h:294-297`）：

```cpp
MicroAPI::Cast<xType, wType, ...>(weightF16, weightLow, mask);   // 1) 低比特 → FP16/BF16
if constexpr (hasAntiQuantOffset) {
    MicroAPI::Add(weightF16, weightF16, offset, mask);            // 2) + offset
}
MicroAPI::Mul(weightF16, weightF16, scale, mask);                 // 3) × scale
```

### 3.3 四种反量化粒度（QuantType）

`QuantType` 枚举（`weight_quant_batch_matmul_v2_constant.h`）对应 tiling key `WQBMMV2_ANTIQUANT_TYPE_*`（`arch35_tiling_key.h:111-115`）：

| `QuantType` | Tiling Key | scale/offset 形状 | 适用算法 | 说明 |
|---|---|---|---|---|
| `PER_TENSOR` (1) | `WQBMMV2_ANTIQUANT_TYPE_PER_TENSOR` | 标量 `(1,)` | 矢量核 / FixPipe | 整个 weight 张量共用 1 个 scale/offset |
| `PER_CHANNEL` (2) | `WQBMMV2_ANTIQUANT_TYPE_PER_CHANNEL` | `(N,)` 沿 N 轴每通道 1 个 | 矢量核 / FixPipe | 每 N 列 1 个 scale/offset |
| `PER_GROUP` (3) | `WQBMMV2_ANTIQUANT_TYPE_PER_GROUP` | `(N, K/groupSize)` | **仅矢量核** | 每 (N 通道, K 分组) 1 个，`groupSize` 由 tiling 下发 |
| `MX` (4) | `WQBMMV2_ANTIQUANT_TYPE_MX` | `(N, K/32)` scale 为 E8M0，**无 offset** | **仅矢量核** | Microscaling，`MX_GROUPSIZE=32`（`tool_arch35.h:48`） |

> **为什么 FixPipe 不支持 PerGroup/MX？** PerGroup 需要逐 K 组切换 scale，FixPipe 硬件在 L0C→GM 阶段只能配置一个标量或沿 N 的向量 scale，无法沿 K 维切换。故 PerGroup/MX 只能走矢量核路径，在 weight 进 L0B 前逐组反量化。

### 3.4 各 weight 数据类型的 cast 路径

反量化的第一步「低比特→FP16/BF16」因 dtype 不同而有不同实现：

| weight 类型 | 比特 | cast 目标 | cast 路径 | 关键技巧 |
|---|---|---|---|---|
| **INT8** | 8 | FP16 / BF16 | INT8→FP16（直接）；INT8→FP16→BF16（两步，无直接 INT8→BF16 指令） | `DIST_UNPACK_B8` 加载 |
| **INT4** | 4 | FP16 / BF16 | INT4→FP16（`CAST_S4_TO_F16_TRAIT`） | `DIST_UNPACK4_B8` 拆包（1 字节→2 个 4-bit） |
| **FP8 (E4M3)** | 8 | FP16 / BF16 | FP8→FP32→FP16（奇偶位置拆分 + `Or` 合并） | 无直接打包 cast 指令，拆奇偶位再位或合并 |
| **FP4 (E2M1)** | 4 | FP16 / BF16 | FP4→BF16（`CAST_FP4_TO_BF16_TRAIT`）；FP4→BF16→FP16（两步） | MX 场景，配合 E8M0 scale |
| **INT32** | 32 | — | 仅 FixPipe 路径，无 cast | — |

#### 3.4.1 FP8 奇偶位置拆分巧思

FP8（E4M3）→ FP16 无直接打包 cast 指令。实现采用**奇偶位置拆分 + `Or` 合并**（`basic_block_vf_nd.h:210-253`）：

```cpp
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_0>(weightF32Vreg0, weightF8Vreg0, maskAll);  // 取偶位置
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_2>(weightF32Vreg1, weightF8Vreg0, maskAll);  // 取奇位置
MicroAPI::Cast<xType, float, FP32_TO_F16_EVEN>(weightF16Vreg0, weightF32Vreg0, maskAll);
MicroAPI::Cast<xType, float, FP32_TO_F16_ODD>(weightF16Vreg1, weightF32Vreg1, maskAll);
MicroAPI::Or<uint16_t, MaskMergeMode::ZEROING>(...);  // 位或合并两个半满寄存器
```

`Or` 利用 `ZEROING` 模式下空 lane 为 0 的特性，位或重建满寄存器。

#### 3.4.2 MX 的 E8M0→BF16 位级转换巧思

MX（Microscaling）的 scale 为 `fp8_e8m0_t`（8 位无符号指数，值 = $2^e$），weight 为 `fp4x2_e2m1_t`，`MX_GROUPSIZE=32`，**无 offset**。公式：$w_{fp16} = \text{cast}(FP4) \times \text{cast}(E8M0)$。

E8M0→BF16 的转换利用了一个**位级巧合**（`basic_block_vf_mx.h:74-113`）：
- E8M0 是 8 位无符号指数 $e$，值 = $2^e$。
- BF16 布局 `{sign(1)|exp(8)|mantissa(7)}` = 16 bit。把 E8M0 字节 `0xAB` 放入 BF16 高字节得 `0xAB00` = `{sign=0, exp=0xAB, mantissa=0}` = $2^{(0xAB-127)}$，正是 MX scale 应有的值。

实现（`SHIFT_FOR_BF16=1`，`basic_block_config.h:30`）：先用 `Interleave` 将 scale 字节与 0 交错（`[s1,0,s2,0,...]`），再逻辑右移 1 位对齐到 BF16 指数域。

### 3.5 VCV 路径的 Y 反量化

VCV 路径（BasicBlock 变体）特殊之处：AIV 不仅做 weight 反量化（INT4→INT8），还做 **Y 输出反量化**。AIC 的 MMAD 做 INT8×FP16→INT32，L0C 存 INT32，由 AIV 把 INT32 反量化为 FP16/BF16：

$$
y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)
$$

其中 `cScale`（perChannelScale，沿 N）+ `kScale`（perTokenScale，沿 M）。实现见 `anti_quant_y_vf.h:46-92` 的 `AntiQuantYB32` 微核。

> 反量化的完整专题分析（含 RegBase 9 个 PerGroup 微核、BasicBlock 微核、CMCT 库托管、FixPipe `SetQuantScalar/SetQuantVector` 配置、寄存器级指令总览、各路径能力对照表）见 [arch35 反量化详细介绍](arch35_antiquant.md)。

---

## 4. 五条 Tiling 路径

arch35 上算子按 `ALGORITHM` × `SUB_ALGORITHM` 两个 tiling key 字段分派到 5+ 条路径，每条路径对应不同的反量化方式与硬件协同模式：

| 路径 | `SUB_ALGORITHM` | 反量化算法 | 反量化执行 | AIV 参与 | 任务比 | 适用场景 |
|---|---|---|---|---|---|---|
| **RegBase** | `ANTI_REG_SCSC` (5) | 矢量核 | AIV UB 反量化→L1→L0B | 是（双子核 N/K 切分） | `MIX_AIC_1_2` | INT4/INT8/FP4 的 ND/NZ + PerGroup |
| **N-first BasicBlock** | `N_FIRST_BASIC_BLOCK` (3) | 矢量核 | AIV UB 反量化→L1→L0B | 是 | `MIX_AIC_1_2` / `1_1` | 通用矢量核反量化 |
| **N-first TailResplit** | `N_FIRST_TAIL_RESPLIT` (2) | 矢量核（CMCT 库托管） | AIV UB 反量化 prologue | 是（`SUB_BLOCK_NUM=2`） | `MIX_AIC_1_2` | CMCT 库托管的尾块重切分 |
| **VCV** | BasicBlock 变体 | 矢量核 + Y 反量化 | AIV INT8 反量化 + Y 反量化 | 是（切 N + 切 M） | `MIX_AIC_1_2` | NZ + INT8 输出 |
| **Custom Backward** | `CUSTOM_BACKWARD_COMPATIBLE` (7) | 矢量核 | AIV UB 反量化 + workspace 缓存 | 是 | `MIX_AIC_1_2` | 向后兼容 |
| **ASW** | `ASW` (4) | FixPipe 硬件 | FixPipe 在 L0C→GM 反量化 | **否** | `AIC_ONLY` | 非 batch 的 FixPipe 反量化 |
| **IterBatch** | `ITERATE_BATCH` (6) / `NO_BATCH_OUT` (8) | FixPipe 硬件 | FixPipe 在 L0C→GM 反量化 | **否** | `AIC_ONLY` | batch matmul 的 FixPipe 反量化 |

### 4.1 路径选择逻辑

Host 侧 tiling（`op_host/op_tiling/arch35/`）根据以下因素选择路径：
- **反量化粒度**：PerGroup/MX → 必须矢量核；PerTensor/PerChannel → 矢量核或 FixPipe。
- **是否有 offset**：有 offset → 必须矢量核（FixPipe 不支持 offset）。
- **weight 格式**：NZ → 矢量核（FixPipe 要求 ND）；ND → 两者皆可。
- **SOC 版本**：FixPipe 需 `WQBMMV2_SOC_SUPPORT_MMAD_S8S4`；矢量核需 `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`。
- **batch 维度**：batch>1 且 FixPipe → IterBatch；batch=1 且 FixPipe → ASW。

### 4.2 Tiling Key 16 字段布局

`arch35_tiling_key.h:124-167` 定义了 16 个字段的 tiling key（编译期模板参数）：

```
SOC_VERSION_TYPE(4b) | SUB_SOC_VERSION_TYPE(2b) | ANTIQUANT_SCENARIO(2b) | ALGORITHM(4b) |
SUB_ALGORITHM(4b) | TEMPLATE_CUSTOM(4b) | API_CONSTEXPR(2b) | TRANS_A(1b) | TRANS_B(1b) |
ANTIQUANT_TYPE(4b) | QUANT_TYPE(4b) | HAS_ANTIQUANT_OFFSET(1b) | HAS_BIAS(1b) |
IS_BIAS_FP32(1b) | IS_WEIGHT_NZ(1b)
```

`TEMPLATE_CUSTOM`（7 种，`weight_quant_batch_matmul_v2.cpp:74-82`）控制 AIV UB 的 `ubMte2InnerSize`（256/512/1024）与 `ubMte2BufferNum`（2/4）组合，影响反量化流水深度。

> 详见专题文档：[arch35 Tiling 详细介绍](arch35_tiling.md)。

---

## 5. 端到端数据流

### 5.1 矢量核反量化路径（RegBase / BasicBlock / CMCT / VCV weight 反量化）

```
1. MTE2:  GM(weight 低比特, scale, offset) ──DataCopyPad2D──▶ AIV UB
2. V:     RegTensor ← DataCopy(DIST_UNPACK_B8 / DIST_UNPACK4_B8)
          Cast(低比特 → FP16/BF16)   // FP8 奇偶拆分 / MX E8M0 位级转换 / S8S4 两步 cast
          Add(offset)                // hasAntiQuantOffset 且非 MX
          Mul(scale)                 // scale 经 DIST_BRC_B16 / DIST_E2B_B16 / DIST_NORM 广播
          DataCopy → UB(highBit, FP16/BF16)
3. MTE3:  UB(highBit) ──DataCopy──▶ L1(weightHighBitL1)
4. [跨核同步] AIV NotifyCube(flag) → AIC WaitForVector
5. AIC MTE1: L1 → L0B(FP16)
6. AIC MMAD: L0A(FP16) × L0B(FP16) → L0C(FP32)
7. AIC FIXP: L0C(FP32) → GM(y FP16/BF16)   // 或输出量化 INT8
```

**AIV 三管道流水**：MTE2（GM→UB）∥ V（反量化计算）∥ MTE3（UB→L1），通过 UB 多缓冲（2/4 buffer）与 HardEvent 同步实现流水掩盖延迟。

### 5.2 FixPipe 硬件反量化路径（ASW / IterBatch）

```
1. AIC MTE2: GM(weight INT8/INT4) ──▶ L1B
2. AIC MTE1: L1B ──▶ L0B(INT8/INT4)
3. AIC MTE2/MTE1: GM(x FP16) ──▶ L1A ──▶ L0A(FP16)
4. AIC 配置: SetQuantScalar(scaleScalar) 或 SetQuantVector(scaleGlobal_[nOffset])
5. AIC MMAD: L0A(FP16) × L0B(INT8/INT4) → L0C(INT32)
6. AIC FIXP: L0C(INT32) × scale → GM(y FP16/BF16)   // 硬件反量化在 L0C→GM 阶段
   [IterBatch]: mm_.IterateBatch() 一次处理多 batch，直写 GM
```

### 5.3 VCV 路径 Y 反量化（AIC L0C INT32 → AIV Y 反量化 → GM）

```
1. AIC MMAD: L0A(FP16) × L0B(INT8) → L0C(INT32)
2. AIC FIXP: L0C(INT32) ──GetTensorC(yUb)──▶ AIV UB(ubOutputS32Buffer_)
3. [跨核同步] AIC SetFlag(SYNC_AIC_FIX_AIV_VF_FLAG=3) → AIV WaitFlag
4. AIV MTE2: GM(cScale, kScale, bias) ──▶ UB
5. AIV V:    Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → [Add(bias)] → Cast(FP32→FP16/BF16)
6. AIV MTE3: UB(FP16) ──DataCopyPad2D──▶ GM(y FP16/BF16)
```

---

## 6. 反量化各路径能力对照

| 能力 | RegBase | BasicBlock | CMCT | VCV | Custom | ASW | IterBatch |
|---|---|---|---|---|---|---|---|
| 反量化算法 | 矢量核 | 矢量核 | 矢量核（库托管） | 矢量核+Y反量化 | 矢量核 | FixPipe | FixPipe |
| PerTensor | ✓(委托) | ✓ | ✓ | — | ✓ | ✓ | ✓ |
| PerChannel | ✓(委托) | ✓ | ✓ | — | ✓ | ✓ | ✓ |
| PerGroup | ✓ | ✓ | ✓ | ✓(S8S4) | ✓ | ✗ | ✗ |
| MX | ✓(委托) | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| offset 支持 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| INT8 weight | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| INT4 weight | ✓ | ✓ | ✓ | ✓(S8S4) | ✓ | ✓ | ✓ |
| FP8 weight | — | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| FP4 weight | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| ND 格式 | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| NZ 格式 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| AIV 参与 | 是 | 是 | 是 | 是 | 是 | 否 | 否 |

> "委托"指 RegBase 的 `AntiQuantCompute` 仅处理 PerGroup，PerTensor/PerChannel/MX 通过 include `n_first/basic_block_vf_*.h` 微核处理。

---

## 7. 关键源码索引

### 7.1 算子主入口与路径分派

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | 主入口，`ALGORITHM`/`SUB_ALGORITHM` 分派，`VEC_ANTIQUANT_CONFIGS` 7 种配置（`:74-82`） |
| `op_kernel/arch35/tool_arch35.h` | `MX_GROUPSIZE=32`、`C0_SIZE_B8=32`、同步 flag、`DataCopyPad2D`、`CeilAlign/CeilDiv` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | Tiling Key 16 字段、路径约束（FixPipe 约束 `:588-607`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | 4 种 TilingData 结构（RegBase/AS/ASW/Custom） |

### 7.2 矢量核反量化路径

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | RegBase 反量化主逻辑：`AntiQuantCompute`（`:1466-1510`）、`CopyInWeight`、`CopyInScaleOffset`、`BL1Process*`、`VectorRegCompute`、跨核同步 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h` | RegBase 主循环 `Process` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h` | RegBase PerGroup 反量化 9 个微核（W8/W4，group 32/64/128/256/odd/gt128） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | BasicBlock/VCV AIV 反量化驱动 `BasicBlockLibVectorAntiQuantCompute` |
| `op_kernel/arch35/n_first/basic_block_vf_nd.h` | ND 格式反量化微核（FP8/INT8/INT4） |
| `op_kernel/arch35/n_first/basic_block_vf_nz.h` | NZ 格式反量化微核（INT4、S8S4 两步 cast） |
| `op_kernel/arch35/n_first/basic_block_vf_mx.h` | MX（FP4+E8M0）反量化微核（E8M0→BF16 位级转换） |
| `op_kernel/arch35/n_first/anti_quant_y_vf.h` | Y 输出反量化 `AntiQuantYB32`（INT32→FP16/BF16） |
| `op_kernel/arch35/n_first/basic_block_config.h` | `VecAntiQuantConfig`、`VfConfig`、5 种 `UbBufferInfo` |
| `op_kernel/arch35/cmct_convertor.h` | CMCT 库托管，`ConfigBAntiquantScmc` 5 特化、`SUB_BLOCK_NUM`、`InvokeKernel` |

### 7.3 FixPipe 硬件反量化路径

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | ASW 路径，`SetQuantScalar`/`SetQuantVector`（`:207-223`）、`scaleScalar` uint64 位模式（`:118`）、`AIC_ONLY` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h` | ASW 块，`WINDOW_LEN=4` 滑动窗、zig-zag N 反转 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | IterBatch 路径，`CalcMmWithBatch`、`IterateBatch` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | IterBatch 块，`L0C_SIZE_256K` batch 约束、广播逻辑 |

### 7.4 Host 侧 Tiling

| 文件 | 关键内容 |
|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | RegBase tiling 求解 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | BasicBlock tiling 求解 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | CMCT/AdaptiveSplit tiling 求解 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | ASW tiling 求解 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | IterBatch tiling 求解 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | BasicBlock tile 形状表、带宽建模常量 |

---

## 8. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `MX_GROUPSIZE` | 32 | `tool_arch35.h:48` | MX 分组大小 |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | int8 立方体路径 C0 |
| `VECTOR_REG_WIDTH` | 256 | AscendC | 矢量寄存器宽度（字节） |
| `VEC_MAX_ELEM_B16` | 128 | `tool_arch35.h:49` | B16 寄存器元素数 |
| `BLOCK_CUBE` | 16 | RegBase | NZ C0（FP16/BF16/INT8） |
| `SHIFT_FOR_BF16` | 1 | `basic_block_config.h:30` | E8M0→BF16 右移位数 |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | `basic_block_config.h:29` | NZ weight F16 UB 步长 |
| `L0C_SIZE_256K` | 256KB | IterBatch | L0C 容量 |
| `L1_SIZE` | 512 | `tool_arch35.h:45` | L1/TSCM 容量（KB） |
| `SUB_BLOCK_NUM` | 2 (1 for 310R6) | `cmct_convertor.h:390-392` | AIV 子核数 |
| `SYNC_AIV_AIC_FLAG` | 8 | `tool_arch35.h:54` | AIV→AIC 通用 flag |
| `SYNC_AIC_AIV_FLAG` | 9 | `tool_arch35.h:55` | AIC→AIV 通用 flag |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | `tool_arch35.h:56` | AIC FIXP→AIV V（VCV Y 反量化） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | `tool_arch35.h:57` | AIV MTE3→AIC FIXP（VCV weight） |
| `FLAG_ID_MAX` | 16 | `tool_arch35.h:59` | flag 通道扩展基数（RegBase） |

---

## 9. 阅读建议

1. **先读本总览**：建立算子公式、反量化原理、硬件层级、Tiling 路径的整体认知。
2. **再读反量化专题**：[arch35 反量化详细介绍](arch35_antiquant.md)——深入两条反量化算法、各 dtype cast 路径、9 个 PerGroup 微核、FixPipe 配置。
3. **按需读组件专题**：
   - [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 硬件、UB 布局、AIV 驱动类、跨核同步。
   - [arch35 立方体核详细介绍](arch35_cube_core.md)：AIC 硬件、MMAD、FixPipe 管道。
   - [arch35 L0 详细介绍](arch35_l0.md)：L0A/L0B/L0C 驱动、FixPipe、L0C→GM/UB。
   - [arch35 L1 详细介绍](arch35_l1.md)：L1 缓冲布局、weight L1 双缓冲、bank 冲突规避。
   - [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)：L2 cache、`weightL2Cacheable`、带宽建模。
   - [arch35 ND2NZ 详细介绍](arch35_nd2nz.md)：ND→NZ 格式转换硬件指令、各路径调用模式、软件 TransNd2Nz 对比。
   - [arch35 寄存器详细介绍](arch35_registers.md)：寄存器类型、LoadDist/StoreDist、CastTrait。
   - [arch35 双缓冲详细介绍](arch35_double_buffer.md)：四层（L0/L1/UB/跨核）双缓冲、ping-pong 同步、缓冲数决策。
   - [arch35 Tiling 详细介绍](arch35_tiling.md)：五条 Tiling 路径、TilingData/TilingKey、Host 求解。
   - [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)：Tiling Key 字段布局、Host 注册表/IsCapable 派发、Kernel 编译期特化表与 `if constexpr` 链。
   - [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)：N-first 路径族的策略分层与数据流。
4. **API 调用参考**：[aclnnWeightQuantBatchMatmulV2](aclnnWeightQuantBatchMatmulV2.md)、[aclnnWeightQuantBatchMatmulV3](aclnnWeightQuantBatchMatmulV3.md)、[aclnnWeightQuantBatchMatmulNz](aclnnWeightQuantBatchMatmulNz.md)。

---

## 10. 相关文档

- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)
- [arch35 ND2NZ（ND→NZ 格式转换）详细介绍](arch35_nd2nz.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)
- [arch35 自适应滑窗（ASW）详细介绍](arch35_adaptive_sliding_window.md)
- [arch35 IterBatch 多批量路径详细介绍](arch35_iterbatch.md)
