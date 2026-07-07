# arch35 平台 Microscaling（MX）反量化详细介绍

> 本文档专门介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上的 **Microscaling（简称 MX）反量化**实现。MX 是 OCP（Open Compute Project）Microscaling 量化格式在本算子中的落地，采用 **FP4（E2M1）weight + FP8（E8M0）scale**、固定分组大小 32，是四种反量化粒度（PerTensor / PerChannel / PerGroup / MX）中最特殊的一种。
>
> 本文聚焦 MX 的数据格式、位级转换巧思、寄存器级微核、UB 缓冲布局、Tiling 派发与端到端数据流。其他反量化粒度与通用反量化原理见 [arch35 反量化详细介绍](arch35_antiquant.md)，本文与之互补、不重复通用内容。
>
> 相关源码位置：
> - `op_kernel/arch35/n_first/basic_block_vf_mx.h`：MX 反量化全部 7 个寄存器级微核（`MxScaleVf`、`CastFp4ToF16`、`MxNkScaleVf`、`MxKnScaleVf`、`MxNkWeightVf`、`MxKnWeightVf`、`AntiQuantFp4NzKnVf`）
> - `op_kernel/arch35/n_first/basic_block_config.h`：MX 专属 UB 缓冲布局（`GetMxFp4NdBufferInfo` / `GetMxFp4NzBufferInfo`）、`SHIFT_FOR_BF16`、`VfConfig` MX 分支
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：MX 派发驱动（`CopyMxAntiQuantParamsGmToUb`、`MxScaleProcess`、`AntiQuantProcessNdMx`、`AntiQuantProcessNzMx`）、NZ MTE3 对齐处理（`CopyWeightHighBitForAligned` / `CopyWeightHighBitForUnaligned`）
> - `op_kernel/arch35/cmct_convertor.h`：CMCT 库 MX 专属特化（`ConfigBAntiquantScmc` ND-MX / NZ-MX）
> - `op_kernel/arch35/tool_arch35.h`：`MX_GROUPSIZE = 32`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：3 个 MX 编译期特化块、`MICROSCALING` 守卫宏
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 反量化驱动（仅 PerGroup，不含 MX）
> - `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.cpp`：MX 识别（`antiquantScaleDtype == DT_FLOAT8_E8M0` → `QuantType::MX`）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`CheckWeightMicroscalingFp4Scene`、MX 高性能场景判定
> - `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp`：`microScalingFlag` 入参校验

---

## 1. Microscaling 概述

### 1.1 什么是 Microscaling

Microscaling（MX）是 OCP 提出的一种**分组共享指数（block-scaled exponent）量化格式**：把 weight 沿 K 轴按固定大小 `MX_GROUPSIZE = 32`（`tool_arch35.h:48`）分组，每组 32 个 weight 共享一个 **8 位纯指数 scale**（E8M0）。weight 自身用 4 位浮点（FP4 E2M1）存储。

与其它三种反量化粒度相比，MX 的核心特征：

| 特征 | PerTensor | PerChannel | PerGroup | **MX** |
|---|---|---|---|---|
| scale 形状 | `(1,)` 标量 | `(N,)` 沿 N | `(N, K/groupSize)` | `(N, K/32)` |
| scale dtype | FP16/BF16/UINT64 | FP16/BF16/UINT64 | FP16/BF16 | **FP8_E8M0** |
| weight dtype | INT8/INT4 | INT8/INT4 | INT8/INT4 | **FP4_E2M1** |
| 分组大小 | — | — | 64/128/256（可配） | **固定 32** |
| offset | 可选 | 可选 | 可选 | **无（恒 0）** |
| 执行路径 | 矢量核 / FixPipe | 矢量核 / FixPipe | 仅矢量核 | **仅矢量核** |

> **MX 三大特殊性**：① scale 为 8 位纯指数 E8M0（非浮点）；② weight 为 4 位浮点 FP4（非整数）；③ 无 offset。这三点决定了 MX 必须走矢量核软件反量化路径，且需要专属的位级转换微核。

### 1.2 MX 反量化公式

$$
w_{fp} = \text{cast\_to\_fp16/bf16}(w_{fp4}) \times \text{cast\_to\_fp16/bf16}(\text{scale}_{e8m0})
$$

对比通用反量化公式 $w = (\text{cast}(w_{lowbit}) + \text{offset}) \times \text{scale}$，MX **去掉了 offset 项**——因为 FP4 浮点格式本身已含符号位，无需 offset 做零点对齐。

### 1.3 为什么 MX 只能走矢量核路径

FixPipe 硬件反量化在 L0C→GM 阶段只能配置一个标量或沿 N 的向量 scale，无法沿 K 维逐组（每 32 个）切换 scale。而 MX 的 scale 沿 `(N, K/32)` 二维分布，每个 K 分组都要换 scale，故只能由 AIV 在 weight 进 L0B 之前逐组反量化。这与 PerGroup 的约束一致（`arch35_tiling_key.h:588-607` 的 FixPipe 特化只含 `PER_TENSOR`/`PER_CHANNEL`）。

### 1.4 命名辨析：MX 与 MSD 的区别

本算子中存在两个容易混淆的概念，务必区分：

| 概念 | 全称 | 标识 | 含义 |
|---|---|---|---|
| **MX** | Microscaling | `QuantType::MX`（反量化类型 4） | OCP 标准的 FP4+E8M0 量化格式，本文主题 |
| **MSD** | Multi-Scale Dequant | `WQBMMV2_ALGO_MULTI_SCALE_DEQUANT`（算法大类 1） | 一种把 A 矩阵展开为 INT8、用 INT8×INT8 矩阵乘替代 FP16 乘累加的**性能优化算法**（`weight_quant_batch_matmul_v2_tiling_msd.cpp`、`weight_quant_batch_matmul_v2_msd_group.h`） |

二者共享「多 scale」之名但完全不同：MX 是**数据格式**（FP4+E8M0），MSD 是**计算优化算法**（A 矩阵展开）。MSD 处理的是 INT4/INT8 weight 的 PerChannel/PerGroup 场景，与 E8M0/FP4 无关。本文只讨论 MX。

---

## 2. MX 数据类型与位级表示

### 2.1 FP4（E2M1）—— weight

`fp4x2_e2m1_t` 是 4 位浮点，布局 `{sign(1)|exp(2)|mantissa(1)}`，两个 FP4 打包在 1 字节内：

```
  bit:  7  6  5  4 | 3  2  1  0
       └──FP4 高──┘ └──FP4 低──┘
        s e e m       s e e m
```

- 指数偏置 bias = 1（2 位指数，偏置 1），可表示值域 ±{0, 1, 2, 3}（含 subnormal）。
- 打包存储：1 字节存 2 个 FP4，故 weight 字节总数 = `K * N / 2`。

### 2.2 E8M0 —— scale

`fp8_e8m0_t` 是 8 位**纯指数**格式，无符号位、无尾数位：

```
  bit:  7  6  6  5  4  3  2  1  0
       └───── e（8 位无符号指数）────┘
```

- 数值 = $2^e$，其中 $e$ 为 8 位无符号整数（0~255）。
- 即 scale 只能是 2 的幂：$2^0, 2^1, \ldots, 2^{255}$。
- scale 形状 `(N, K/32)`：每 32 个 weight（沿 K）共享 1 个 E8M0 字节。

### 2.3 目标精度：BF16 与 FP16

反量化后 weight 须转为 `xType`（FP16 或 BF16，与左矩阵 $x$ 一致）：

| xType | E8M0 转换路径 | FP4 转换路径 |
|---|---|---|
| **BF16** | E8M0 → BF16（位级，1 步） | FP4 → BF16（1 步，`CAST_FP4_TO_BF16_TRAIT`） |
| **FP16** | E8M0 → BF16 → FP16（2 步） | FP4 → BF16 → FP16（2 步，无直接 FP4→FP16 指令） |

> arch35 无直接 FP4→FP16、E8M0→FP16 指令，FP16 场景均需经 BF16 中转。

---

## 3. 核心巧思：E8M0 → BF16 位级转换

这是整个 MX 实现最精妙之处，利用了 E8M0 与 BF16 在位布局上的**巧合对齐**，仅需 `Interleave` + `ShiftRights` 两条指令即可完成纯指数格式到浮点格式的转换，无需任何查找表或浮点运算。

### 3.1 位布局对齐分析

先回顾两种格式的位布局：

- **E8M0**：8 位无符号指数 $e$，值 = $2^e$，无符号位、无尾数位。
- **BF16**：16 位 `{sign(1)|exp(8)|mantissa(7)}`，值 = $(-1)^s \times 2^{(e_{bf16}-127)} \times (1+m)$，指数偏置 bias = 127。

核心观察：E8M0 的 8 位指数与 BF16 的 8 位指数域**宽度完全一致**，如果能把 E8M0 的指数字节对齐到 BF16 的指数域（bit 14~7），同时保证符号位（bit 15）为 0、尾数位（bit 6~0）为 0，就得到了一个合法的 BF16 值。

### 3.2 两步转换的精确位级推导

转换分两步寄存器操作，以下用 E8M0 字节 `0xAB`（即 $e = 171$，E8M0 值 = $2^{171}$）为例逐步推导。

**第 1 步：`Interleave` —— E8M0 与零交错（2 倍上采样）**

```cpp
RegTensor<uint8_t> zeroVreg;
MicroAPI::Duplicate(zeroVreg, 0);
// 交错后：[s1, 0, s2, 0, s3, 0, ..., s128, 0]
MicroAPI::Interleave(antiQuantScaleE8m0Vreg0, antiQuantScaleE8m0Vreg1, zeroVreg, antiQuantScaleE8m0Vreg0);
```

`Interleave` 按 8 位粒度交织两路源寄存器（zeroVreg 与 scaleVreg），结果中每个 scale 字节后跟一个 0 字节，组成 16 位半字。对 `0xAB` 而言，得到的 16 位半字为 `0xAB00`：

```
  E8M0 字节 0xAB:  [1 0 1 0 1 0 1 1]
  与 0 交错后 16bit: [1 0 1 0 1 0 1 1 | 0 0 0 0 0 0 0 0]  = 0xAB00
                     └─── scale(8b) ──┘└─── zero(8b) ────┘
```

但 **`0xAB00` 直接重解释为 BF16 是错误的**！BF16 的位域划分为：

```
  0xAB00 = [1] [01010110] [0000000]
            ↑     ↑           ↑
          sign=1  exp=0x56    mantissa=0
```

sign=1 意味着负数，exp=0x56=86 而非 0xAB=171——E8M0 的最高位（bit 7 = 1）被错误地解读为 BF16 的符号位，指数也发生了错位。因此**必须右移 1 位**来修正对齐。

**第 2 步：`ShiftRights` —— 逻辑右移 1 位，将指数对齐到 BF16 指数域**

```cpp
// SHIFT_FOR_BF16 = 1（basic_block_config.h:30）
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleF16Vreg0,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg0, SHIFT_FOR_BF16, maskAll);
```

`0xAB00` 逻辑右移 1 位 → `0x5580`：

```
  0xAB00 = [1 0 1 0 1 0 1 1 | 0 0 0 0 0 0 0 0]
       >> 1
  0x5580 = [0 1 0 1 0 1 0 1 | 1 0 0 0 0 0 0 0]
             ↑   ↑             ↑
           sign=0 exp=10101011   mantissa=0000000
                   = 0xAB = 171
```

右移 1 位后：
- **bit 15（符号位）= 0** ✓（因为 0xAB00 的 bit 0 = 0，移入后 sign 为 0）
- **bit 14~7（指数域）= `10101011` = `0xAB` = 171** ✓（E8M0 的 8 位指数精确落入 BF16 指数域）
- **bit 6~0（尾数位）= `0000000`** ✓（E8M0 无尾数，BF16 尾数恰为 0）

如此得到的 BF16 值：

$$
\text{BF16}(0x5580) = (-1)^0 \times 2^{171-127} \times (1+0) = 2^{44}
$$

而 E8M0 的原始值 = $2^{171}$。两者相差一个常数因子 $2^{-127}$：

$$
\text{BF16\_scale} = \text{E8M0\_scale} \times 2^{-127}
$$

这个 $2^{-127}$ 是**对所有 scale 一视同仁的常数因子**，不影响不同分组之间的相对缩放关系。在 MX 反量化 `cast(FP4) × scale` 中，该常数因子被所有 weight 元素均匀吸收，等价于对整个 weight 矩阵做一次全局缩放，可由上层模型训练/校准时补偿。

> **为何右移恰好是 1 位？** 因为 E8M0 是 8 位、BF16 指数域也是 8 位，但 BF16 在指数域之前多了一个 1 位的符号位。`Interleave` 产生的 16 位半字 `[e7..e0 | 00000000]` 中，e7 位于 bit 15（BF16 符号位位置）。右移 1 位将 `[e7..e0]` 从 bit 15~8 移到 bit 14~7（BF16 指数域），同时 bit 15 补 0（符号位清零）。这是一次「8 位指数→8 位指数+1 位符号」的精确位域重映射。

### 3.3 完整数值示例

以 E8M0 scale = `0x80`（$e = 128$，E8M0 值 = $2^{128}$）和 FP4 weight = `+2.0`（E2M1 编码 `0110`）为例：

| 步骤 | 操作 | 数值 | 说明 |
|---|---|---|---|
| 1 | E8M0 字节 `0x80` | $2^{128}$ | 原始 scale |
| 2 | Interleave → `0x8000` | `[10000000\|00000000]` | scale 在高字节 |
| 3 | ShiftRight 1 → `0x4000` | `[01000000\|0000000]` | sign=0, exp=0x80=128, mantissa=0 |
| 4 | BF16 重解释 | $2^{128-127} = 2^1 = 2.0$ | BF16 scale = E8M0 × $2^{-127}$ |
| 5 | FP4 `+2.0` cast → BF16 | $+2.0$ | FP4 E2M1 的 `0110` = $+1.0 \times 2^1$ |
| 6 | Mul: weight × scale | $2.0 \times 2.0 = 4.0$ | 反量化结果 |

> 注意步骤 4 中 BF16 scale = 2.0，而 E8M0 原始值 = $2^{128}$。两者差 $2^{-127}$ 倍。此常数因子在所有分组一致，不影响反量化后 weight 的相对大小关系。

### 3.4 寄存器级实现（`MxScaleVf`，`basic_block_vf_mx.h:74-113`）

`MxScaleVf` 是 E8M0→BF16/FP16 转换的核心微核，被 `MxNkScaleVf` 和 `MxKnScaleVf` 调用。其 BF16 路径（`xType = bfloat16_t`）和 FP16 路径（`xType = half`）通过 `if constexpr` 分支：

**BF16 路径**（`basic_block_vf_mx.h:89-99`）：

```cpp
// 第 1 步：Interleave（E8M0 与零交错，2 倍上采样）
MicroAPI::Interleave(antiQuantScaleE8m0Vreg0, antiQuantScaleE8m0Vreg1, zeroVreg, antiQuantScaleE8m0Vreg0);
// 第 2 步：ShiftRights（逻辑右移 1 位，指数对齐到 BF16 指数域）
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleF16Vreg0,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg0, SHIFT_FOR_BF16, maskAll);
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleF16Vreg1,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg1, SHIFT_FOR_BF16, maskAll);
```

**FP16 路径**（`basic_block_vf_mx.h:101-111`）：arch35 无直接 E8M0→FP16 指令，需经 BF16 中转：

```cpp
// 第 1 步：Interleave（同上）
// 第 2 步：ShiftRights → 得到 BF16 中转寄存器
MicroAPI::ShiftRights(... antiQuantScaleBF16Vreg0 ..., SHIFT_FOR_BF16, maskAll);
MicroAPI::ShiftRights(... antiQuantScaleBF16Vreg1 ..., SHIFT_FOR_BF16, maskAll);
// 第 3 步：Cast BF16 → FP16
MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(antiQuantScaleF16Vreg0, ...);
MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(antiQuantScaleF16Vreg1, ...);
```

`CAST_BF16_TO_FP16_TRAIT`（`:66-68`）配置为 `RoundMode::CAST_RINT`（最近偶数舍入）。

### 3.5 寄存器吞吐

一次 `MxScaleVf` 处理 **128 个 E8M0**（输入寄存器满载 256 字节 / 1 字节 = 256 个 E8M0，但 `Interleave` 2 倍上采样后数据量翻倍，拆成两路输出寄存器，每路 128 个 16 位值），产出 **256 个 BF16/FP16 scale**。寄存器用量：BF16 路径 5 个（2 入参 E8M0 + zeroVreg + 2 出参 F16），FP16 路径 7 个（额外 2 个 BF16 中转寄存器）。

---

## 4. FP4 weight 的 cast（`CastFp4ToF16`，`basic_block_vf_mx.h:115-129`）

FP4 → BF16/FP16 的 cast 利用 `CAST_FP4_TO_BF16_TRAIT`（`:70-72`），其 `RegLayout::ZERO` 表示按「每个 FP4 扩展为 1 个 BF16，空位填 0」的模式处理：

```
  输入 FP4（4bit）: 1 2 0 0 0 0 0 0 | 3 4 0 0 0 0 0 0 | ...
  输出 BF16:        1 1 1 1 2 2 2 2 | 3 3 3 3 4 4 4 4 | ...   （每个 FP4 重复 4 次填满 16 位粒度）
```

实际是 `MicroAPI::Cast<xType, wType, CAST_FP4_TO_BF16_TRAIT>(f16Vreg, fp4Vreg, maskAll)`。

FP16 场景无直接 FP4→FP16 指令，需两步：

```cpp
MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(bF16Vreg, fp4Vreg, maskAll);  // FP4 → BF16
MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(f16Vreg, bF16Vreg, maskAll); // BF16 → FP16
```

---

## 5. MX 反量化微核总览（`basic_block_vf_mx.h`）

MX 反量化分**两阶段**：先预处理 scale（E8M0→BF16/FP16），再反量化 weight（FP4 cast × scale）。共 7 个微核：

| 微核 | 行号 | 阶段 | 转置 | 格式 | 职责 |
|---|---|---|---|---|---|
| `MxScaleVf` | `:74-113` | scale 预处理 | — | — | E8M0→BF16/FP16 位级转换核心（`Interleave`+`ShiftRights`） |
| `CastFp4ToF16` | `:115-129` | weight 反量化 | — | — | FP4→BF16/FP16 cast 辅助 |
| `MxNkScaleVf` | `:131-158` | scale 预处理 | NK（transB=true） | ND | 128 个 E8M0 → 2 倍上采样 → 256 个 F16 |
| `MxKnScaleVf` | `:160-187` | scale 预处理 | KN（transB=false） | ND | 256 个 E8M0 → 256 个 F16（普通加载） |
| `MxNkWeightVf` | `:190-234` | weight 反量化 | NK | ND | scale 经 `DIST_E2B_B16` 广播，FP4 拆包 cast 后相乘 |
| `MxKnWeightVf` | `:236-276` | weight 反量化 | KN | ND | 内层 `MX_GROUPSIZE=32` 次循环复用同一 scale |
| `AntiQuantFp4NzKnVf` | `:279-316` | weight 反量化 | KN | NZ | scale 经 `DIST_BLK` 广播，NZ 格式 FP4 反量化 |

### 5.1 scale 预处理微核

scale 预处理把 E8M0 原始字节转为可参与浮点乘的 BF16/FP16，存入 `antiQuantScaleAfterCastUb` 缓冲。

#### 5.1.1 `MxNkScaleVf`（NK，`:131-158`）

NK（transB=true）场景 scale 布局为 `(N, K/32)`，外轴是 N。按 4 行（共 128 个 E8M0）粒度处理：

```cpp
// DIST_US_B8：2 倍上采样 s1 s1 s2 s2 ...（每个字节重复 2 次）
MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_US_B8>(
    antiQuantScaleE8m0Vreg0, antiQuantScaleBasePhyAddr + ubLoopNIdx * 128);
MxScaleVf(...);  // 128 E8M0 → 256 F16
// DIST_NORM_B16：普通 B16 存储
MicroAPI::DataCopy<xType, MicroAPI::StoreDist::DIST_NORM_B16>(
    antiQuantScaleF16PhyAddr0 + ubLoopNIdx * VECTOR_REG_WIDTH, antiQuantScaleF16Vreg0, maskAll);
```

> NK 用 `DIST_US_B8` 上采样是因为 NK 的 scale 沿 N 排布，需在 K 方向扩展以匹配 weight 的 K 维度。

#### 5.1.2 `MxKnScaleVf`（KN，`:160-187`）

KN（transB=false）场景 scale 布局为 `(K/32, N)`，外轴是 K/32。按一行（256 个 E8M0）粒度处理，普通加载：

```cpp
// DIST_NORM：普通加载，无重排
MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_NORM>(
    antiQuantScaleE8m0Vreg0, antiQuantScaleBasePhyAddr + ubLoopKIdx * VECTOR_REG_WIDTH);
MxScaleVf(...);
```

### 5.2 weight 反量化微核

weight 反量化读取已 cast 好的 BF16/FP16 scale 与原始 FP4 weight，做 `cast(FP4) × scale`。

#### 5.2.1 `MxNkWeightVf`（NK ND，`:190-234`）

NK 场景 weight 布局 `(N, K)`，每次处理一行 256 个 FP4（分两条指令各 128 个）。scale 经 `DIST_E2B_B16` 广播——把 1 个 B16 扩展成 16 个：

```cpp
// DIST_E2B_B16：1 个 F16 → 16 个（每个重复 16 次），匹配 MX_GROUPSIZE=32 的一半
MicroAPI::DataCopy<xType, MicroAPI::LoadDist::DIST_E2B_B16>(
    antiQuantScaleF16Vreg0, antiQuantScaleF16PhyAddr0 + ubLoopNIdx * (VECTOR_REG_WIDTH >> 2));
// DIST_UNPACK4_B8：4bit 拆包加载
MicroAPI::DataCopy<wType, MicroAPI::LoadDist::DIST_UNPACK4_B8>(weightFp4Vreg0, ...);
CastFp4ToF16(weightF16Vreg0, weightFp4Vreg0, maskAll);
MicroAPI::Mul(weightF16Vreg0, weightF16Vreg0, antiQuantScaleF16Vreg0, maskAll);
// DATA_BLOCK_COPY + POST_MODE_UPDATE：带地址自增的块拷贝写回
MicroAPI::DataCopy<xType, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
    weightF16PhyAddr0, weightF16Vreg0, WEIGHT_F16_UB_NZ_STRIDE, 1, maskAll);
```

> **NK scale 双路地址偏移**：在 `AntiQuantProcessNdMx`（`vec_compute.h:757-761`）中，NK 路径的 `antiQuantScaleF16PhyAddr1` 被设为 `antiQuantScaleF16PhyAddr0 + 8`（B16 元素单位，即 16 字节偏移）。这是因为 `DIST_E2B_B16` 的 1→16 广播使每路寄存器（128 B16）消费 128/16 = 8 个独立 scale 值，第二路从第 9 个 scale 开始读取。两路共 16 个 scale × 16 广播 = 256 个 B16，覆盖 256 个 FP4 weight（16 个 scale × `MX_GROUPSIZE=32` / 2 路 = 256）。每路处理 `MX_GROUPSIZE/2 = 16` 个 weight per scale，两路合起来恰好覆盖完整的 32 元素 MX 分组。

#### 5.2.2 `MxKnWeightVf`（KN ND，`:236-276`）—— scale 复用优化

KN 场景的关键优化：scale 沿 K 每 32 个一组，故**内层循环 `MX_GROUPSIZE=32` 次复用同一 scale 寄存器**，摊销 scale 加载开销：

```cpp
for (uint16_t ubLoopKIdx = 0; ubLoopKIdx < ubLoopExternalAxis; ubLoopKIdx++) {
    // 加载一次 scale（256 个 F16）
    MicroAPI::DataCopy<xType, MicroAPI::LoadDist::DIST_NORM>(antiQuantScaleF16Vreg0, ...);
    for (uint16_t groupIdx = 0; groupIdx < MX_GROUPSIZE; groupIdx++) {
        // 32 次 weight 反量化复用上面的 scale
        MicroAPI::DataCopy<wType, MicroAPI::LoadDist::DIST_UNPACK4_B8>(weightFp4Vreg0, ...);
        CastFp4ToF16(weightF16Vreg0, weightFp4Vreg0, maskAll);
        MicroAPI::Mul(weightF16Vreg0, weightF16Vreg0, antiQuantScaleF16Vreg0, maskAll);
        MicroAPI::DataCopy<...>(weightF16PhyAddr0, weightF16Vreg0, ...);  // 写回
    }
}
```

这是 MX 性能的关键：1 次 scale 加载服务 32 次 weight 乘法，scale 加载开销被摊薄到 1/32。

#### 5.2.3 `AntiQuantFp4NzKnVf`（KN NZ，`:279-316`）

NZ 格式 weight 布局为 `(n1, k1, k0=32, n0=16)`，KN 不转置。三层循环：`loopN1`（外轴 N 块）× `loopGroupNum`（K 分组）× `loopInnerNum`（组内块）。

scale 用 `DIST_BLK` 广播：读取 32B（16 个数）广播到 256B（128 个数），匹配 NZ 的 C0=16 结构：

```cpp
// DIST_BLK：16 个 B16 → 广播到 128 个
MicroAPI::DataCopy<xType, MicroAPI::LoadDist::DIST_BLK>(antiQuantScaleVreg, antiQuantScaleBasePhyAddr);
// 用 AddrReg 计算 NZ 复杂寻址
AddrReg weightFp4AddrReg = MicroAPI::CreateAddrReg<wType>(
    loopN1Idx, BLOCK_CUBE * ubMte2KSize >> 1,
    loopGroupIdx, MX_GROUPSIZE * BLOCK_CUBE >> 1,
    loopGroupInnerIdx, VEC_MAX_ELEM_B16 >> 1);
MicroAPI::DataCopy<wType, MicroAPI::LoadDist::DIST_UNPACK4_B8>(weightFp4Vreg, ...);
CastFp4ToF16(weightF16Vreg, weightFp4Vreg, maskAll);
MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);
```

---

## 6. MX 参数结构与 UB 缓冲布局

### 6.1 三个参数结构（`basic_block_vf_mx.h:34-64`）

```cpp
template <typename xType> struct MxFp4NdScaleParams {        // ND scale 预处理入参
    uint64_t ubLoopExternalAxis;                              // 外轴循环次数
    __local_mem__ uint8_t* antiQuantScaleBasePhyAddr;         // E8M0 原始
    __local_mem__ xType* antiQuantScaleF16PhyAddr0;           // cast 后（路 0）
    __local_mem__ xType* antiQuantScaleF16PhyAddr1;           // cast 后（路 1）
};

template <typename xType, typename wType> struct MxFp4NdWeightParams {  // ND weight 反量化入参
    uint64_t ubLoopExternalAxis;
    __local_mem__ wType* weightLowBitPhyAddr0/1;              // FP4 原始（双路）
    __local_mem__ xType* weightF16PhyAddr0/1;                 // 反量化后 F16（双路）
    __local_mem__ xType* antiQuantScaleF16PhyAddr0/1;         // cast 后 scale（双路）
};

template <typename xType, typename wType> struct Fp4NzParams {  // NZ weight 反量化入参
    uint64_t loopN1, loopGroupNum, loopInnerNum;              // NZ 三层循环次数
    uint64_t innerDstStride, groupDstStride, loopN1DstStride; // 写回步长
    __local_mem__ xType* antiQuantScaleBasePhyAddr;           // cast 后 scale
    __local_mem__ wType* weightLowBitPhyAddr;                 // FP4 原始
    __local_mem__ xType* weightHighBitPhyAddr;                // 反量化后 F16
};
```

### 6.2 MX 专属 UB 缓冲（`basic_block_config.h:142-174`）

MX 与非 MX 的关键区别：MX 多一个 `antiQuantScaleAfterCastUb`（E8M0→F16 cast 结果缓冲），且**无 offset 缓冲**。

| 缓冲 | ND MX (`GetMxFp4NdBufferInfo`) | NZ MX (`GetMxFp4NzBufferInfo`) | 非 MX ND/NZ |
|---|---|---|---|
| weight 低比特 | 128 KB | 64 KB | 174/112 KB |
| weight 反量化后（highBit） | 66 KB | 128 KB | 66/128 KB |
| scale 原始（E8M0） | 8 KB（int8） | 8 KB（int8） | 4 KB（half） |
| **scale cast 后** | **32 KB（half）** | **16 KB（half）** | **0** |
| offset | 0 | 0 | 4 KB |
| highBit buffer 数 | 2（DOUBLE_BUFFER） | 4（QUADRUPLE_BUFFER） | 2/4 |

> **为何 MX scale 原始缓冲用 int8 单位？** E8M0 是 8 位，用 `GetKBUnit<int8_t>()` 计量（8KB = 1024 个 int8）。非 MX 的 scale 是 FP16，用 `GetKBUnit<half>()`（4KB = 2048 个 half）。
>
> **为何 NZ 的 after-cast 缓冲只有 16KB（ND 为 32KB）？** NZ 场景 scale 内轴固定对齐到 128（`vec_compute.h:491-493`），单次驻留量更小。

### 6.3 `VfConfig` 的 MX 分支（`basic_block_config.h:203-221`）

```cpp
if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
    return {.vfNStandardLen = 32 * GetKBUnit<half>() / vecConfig.ubMte2InnerSize,  // = 32*512/inner
            .vfKStandardLen = vecConfig.ubMte2InnerSize};
}
```

NZ MX 的 `vfNStandardLen` 随 `ubMte2InnerSize` 动态变化（inner=512 时 N=32，inner=256 时 N=64），其余场景固定 64。

---

## 7. MX 派发驱动（`vec_compute.h`）

`BasicBlockLibVectorAntiQuantCompute` 类是 BasicBlock/CMCT 路径的 AIV 反量化驱动，对 MX 有 4 个专属派发点：

### 7.1 scale 搬运与预处理（`CopyMxAntiQuantParamsGmToUb`，`:471-503`）

```cpp
// 1. GM → UB：E8M0 scale 搬运（DataCopyPad2D）
LocalTensor<fp8_e8m0_t> ubAntiQuantScaleBuffer = ...ReinterpretCast<fp8_e8m0_t>();
if constexpr (wqmmConfig.bTrans) {  // NK: scale 形状 (N, K/32)
    DataCopyPad2D(ubAntiQuantScaleBuffer, antiQuantScaleGlobal_[nOffset * mxGroupNum + kOffset/32], ...);
} else {                            // KN: scale 形状 (K/32, N)
    DataCopyPad2D(ubAntiQuantScaleBuffer, antiQuantScaleGlobal_[kOffset/32 * nSize + nOffset], ...);
}
// 2. MTE2→V 同步
SetFlag<HardEvent::MTE2_V>(...); WaitFlag<HardEvent::MTE2_V>(...);
// 3. 派发 scale 预处理微核
MxScaleProcess(ubMte2NSize, ubMte2KSize);
```

> **MX scale 搬运优先于 weight**：因 scale 须先 cast 才能用于 weight 乘法，故 `CopyAntiQuantParamsGmToUb`（`:466-468`）对 MX 单独走 `CopyMxAntiQuantParamsGmToUb`，在搬运完成后立即触发 `MxScaleProcess`。

### 7.2 scale 预处理派发（`MxScaleProcess`，`:505-543`）

```cpp
MxFp4NdScaleParams<xType> mxFp4NdScaleParams;
mxFp4NdScaleParams.antiQuantScaleBasePhyAddr = ...;       // E8M0 原始
mxFp4NdScaleParams.antiQuantScaleF16PhyAddr0 = ...;       // cast 后路 0
mxFp4NdScaleParams.antiQuantScaleF16PhyAddr1 = ... + (VECTOR_REG_WIDTH >> 1);  // 路 1
if constexpr (wqmmConfig.bTrans) {
    mxFp4NdScaleParams.ubLoopExternalAxis = CeilDiv(ubMte2NSize, 4);  // NK：按 4 行
    AscendC::VF_CALL<MxNkScaleVf<xType>>(mxFp4NdScaleParams);
} else {
    mxFp4NdScaleParams.ubLoopExternalAxis = CeilDiv(ubMte2KSize, MX_GROUPSIZE);  // KN：按 K/32 行
    AscendC::VF_CALL<MxKnScaleVf<xType>>(mxFp4NdScaleParams);
}
```

### 7.3 weight 反量化派发（`AntiQuantProcess`，`:693-712`）

```cpp
if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        AntiQuantProcessNdMx(...);   // ND: MxNkWeightVf / MxKnWeightVf
    } else {
        AntiQuantProcessNzMx(...);   // NZ: AntiQuantFp4NzKnVf
    }
}
```

#### 7.3.1 ND MX（`AntiQuantProcessNdMx`，`:714-769`）

```cpp
MxFp4NdWeightParams<xType, wType> mxFp4NdWeightParams;
// 填充 scale cast 后地址、weight 低比特地址、weight F16 输出地址
if constexpr (wqmmConfig.bTrans) {
    mxFp4NdWeightParams.ubLoopExternalAxis = vfExternalRealLen;
    AscendC::VF_CALL<MxNkWeightVf<xType, wType, vecConfig>>(mxFp4NdWeightParams);
} else {
    mxFp4NdWeightParams.ubLoopExternalAxis = CeilDiv(vfExternalRealLen, MX_GROUPSIZE);
    AscendC::VF_CALL<MxKnWeightVf<xType, wType, vecConfig>>(mxFp4NdWeightParams);
}
```

#### 7.3.2 NZ MX（`AntiQuantProcessNzMx`，`:771-819`）

仅支持 KN（`!wqmmConfig.bTrans`），派发 `AntiQuantFp4NzKnVf`：

```cpp
Fp4NzParams<xType, wType> fp4NzParams;
fp4NzParams.loopN1 = CeilDiv(vfExternalRealLen, C0_SIZE);
fp4NzParams.loopGroupNum = CeilDiv(vfInnerRealLen, MX_GROUPSIZE);
// NZ 写回步长：跳写避免 bank 冲突
fp4NzParams.innerDstStride = VEC_MAX_ELEM_B16 * UB_BUFFER_INFO.ubWeightOutputHighBitBufferNum;
AscendC::VF_CALL<AntiQuantFp4NzKnVf<xType, wType, vecConfig.ubMte2InnerSize>>(fp4NzParams);
```

---

## 8. MX 的 Tiling Key 编译期特化

### 8.1 `MICROSCALING` 守卫宏（`arch35_tiling_key.h:39-41`）

```cpp
#if defined(ORIG_DTYPE_ANTIQUANT_SCALE) && (ORIG_DTYPE_ANTIQUANT_SCALE == DT_FLOAT8_E8M0)
#define MICROSCALING
#endif
```

当 `antiquant_scale` dtype 为 `DT_FLOAT8_E8M0` 时定义 `MICROSCALING` 宏，控制编译期只编译 MX 相关特化块。

### 8.2 三个 MX 特化块（`arch35_tiling_key.h:170-218`）

| 块 | 守卫条件 | SUB_ALGORITHM | TEMPLATE_CUSTOM | TRANS_B | IS_WEIGHT_NZ | 说明 |
|---|---|---|---|---|---|---|
| 1 (`:170-187`) | `MICROSCALING && !WEIGHT_ND` | `N_FIRST_TAIL_RESPLIT` | `512_BUF_4` / `256_BUF_4` | 0 | 1 | MX + NZ + CMCT 尾块重切分 |
| 2 (`:188-203`) | `MICROSCALING && WEIGHT_ND` | `N_FIRST_TAIL_RESPLIT` | `1024_BUF_2` | 1 | 0 | MX + ND + transB + CMCT 尾块重切分 |
| 3 (`:204-218`) | `MICROSCALING && WEIGHT_ND` | `N_FIRST_BASIC_BLOCK` | `256_BUF_4` | 0 | 0 | MX + ND + BasicBlock |

三者共同点：
- `ALGORITHM = WQBMMV2_ALGO_VECTOR_ANTIQUANT`（矢量核反量化）
- `ANTIQUANT_TYPE = WQBMMV2_ANTIQUANT_TYPE_MX`
- `HAS_ANTIQUANT_OFFSET = 0`（MX 无 offset）
- `QUANT_TYPE = WQBMMV2_QUANT_TYPE_PER_TENSOR`
- `SOC_VERSION_TYPE = WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`
- `KERNEL_TYPE = ASCENDC_TPL_MIX_AIC_1_2`（1 立方体 + 2 矢量）
- `TILING_STRUCT = WeightQuantBatchMatmulV2ASTilingDataParams`

> **块 1（NZ）用 4 buffer**：NZ 写 L1 需更高吞吐，故 `ubMte2BufferNum=4`。**块 2（ND transB）用 1024 inner + 2 buffer**：transB 场景 inner 轴是 K，更大 inner 提升 MTE2 带宽利用。**块 3（ND BasicBlock）用 256 inner + 4 buffer**：BasicBlock 路径 inner 轴是 N，小 inner 配 4 buffer 平衡延迟。

---

## 9. Host 侧 MX 识别与 Tiling

### 9.1 MX 识别（`weight_quant_batch_matmul_v2_tiling.cpp:208-209`）

```cpp
if (matmulInfo.antiQuantScaleDtype == ge::DT_FLOAT8_E8M0) {
    matmulInfo.antiQuantType = QuantType::MX;
}
```

只要 `antiquant_scale` 的 dtype 是 `DT_FLOAT8_E8M0`，即判定为 MX 场景（无需看 shape）。

### 9.2 MX 约束校验

| 约束 | 位置 | 说明 |
|---|---|---|
| groupSize 必须为 32 | `tiling.cpp:632-635` | `antiQuantScaleDtype == E8M0 && groupSize != 32` 报错 |
| 不能 batch 合轴 | `tiling.cpp:271-273` | `antiQuantType == MX` 时 `CheckFusionBatchA` 返回 false |
| weight 须 FP4 | `aclnn_...:326-327, 735-755` | `weight==FP4 && scale==E8M0` 才是合法 MX；FP4 weight 须配 E8M0 scale |
| 不支持 offset | `aclnn_...:329-338, 944-952` | MX 场景 `antiquantOffsetOptional` 须为 null；FP4 weight 不支持 offset |
| WeightNZ 须不转置 | `tiling.cpp:988-990`, `aclnn_...:724-730` | FP4 NZ 仅支持 transA=transB=false |

### 9.3 MX FP4 场景检测（`adaptive_split_tiling.cpp:533-540`）

```cpp
bool CheckWeightMicroscalingFp4Scene() const {
    if (matmulInfoPtr_->antiQuantScaleDtype == ge::DT_FLOAT8_E8M0 &&
        matmulInfoPtr_->bDtype == ge::DT_FLOAT4_E2M1) {
        return true;  // 命中 MX FP4 高性能场景
    }
    return false;
}
```

`weightMxFp4Flag_`（`adaptive_split_tiling.cpp:151`，声明于 `adaptive_split_tiling.h:59`）置位后，影响 tiling 层的高性能场景判定与 CMCT 库的 `ConfigBAntiquantScmc` 特化选择。

**MX 高性能场景判定**（`adaptive_split_tiling.cpp:519-520, 524-528`）：

```cpp
bool a16MxFp4NdHighPerfScene = weightMxFp4Flag_ && matmulInfoPtr_->transB &&
                               matmulInfoPtr_->bFormat != ge::FORMAT_FRACTAL_NZ;
// 命中后走 Adaptive（TailResplit/CMCT）路径，对应特化块 2
if (... && (a16MxFp4NdHighPerfScene || ...)) {
    return true;  // 命中高性能场景
}
```

MX 的高性能路径分两种：
- **ND transB=true** → `a16MxFp4NdHighPerfScene` 命中 → Adaptive/TailResplit 路径（特化块 2，`1024_BUF_2`）
- **ND transB=false** → BasicBlock 路径（特化块 3，`256_BUF_4`）
- **NZ transB=false** → Adaptive/TailResplit 路径（特化块 1，`512_BUF_4` 或 `256_BUF_4`）

CMCT（Cube-MTE2-Compute-TailResplit）库为 MX 提供了两个专属特化：

#### 9.3.1 特化 #4：ND-MX（`cmct_convertor.h:348-363`）

```cpp
template <..., bool bTrans, ...>
struct ConfigBAntiquantScmc<HighBitType, ScaleType, false /*IsWeightNz*/, bTrans, ...,
                            Cmct::Gemm::QuantType::MX> {
    static constexpr uint64_t UB_OUT_BUF_NUM = DOUBLE_BUFFER_NUM;       // 2
    static constexpr uint64_t UB_IN_SIZE = 128;                          // KB（FP4 weight 输入）
    static constexpr uint64_t UB_OUT_SIZE = 66;                          // KB（反量化后 F16 输出）
    static constexpr uint64_t SCALE_SIZE = 8;                            // KB（E8M0 原始）
    static constexpr uint64_t OFFSET_SIZE = 0;                           // MX 无 offset
    static constexpr uint64_t ANTIQUANT_SCALE_AFTER_CAST_SIZE = 32;      // KB（E8M0→F16 cast 结果）
    static constexpr uint64_t VF_N = bTrans ? 64 : 256;
    static constexpr uint64_t VF_K = bTrans ? 256 : 64;
};
```

#### 9.3.2 特化 #5：NZ-MX（`cmct_convertor.h:369-384`）

```cpp
template <..., bool bTrans, ...>
struct ConfigBAntiquantScmc<HighBitType, ScaleType, true /*IsWeightNz*/, bTrans, ...,
                            Cmct::Gemm::QuantType::MX> {
    static constexpr uint64_t UB_OUT_BUF_NUM = QUADRUPLE_BUFFER_NUM;     // 4
    static constexpr uint64_t UB_IN_SIZE = 64;                           // KB
    static constexpr uint64_t UB_OUT_SIZE = 128;                         // KB
    static constexpr uint64_t SCALE_SIZE = 8;                            // KB
    static constexpr uint64_t OFFSET_SIZE = 0;                           // MX 无 offset
    static constexpr uint64_t ANTIQUANT_SCALE_AFTER_CAST_SIZE = 16;      // KB
    static constexpr uint64_t VF_N = 32 * KB_ELEM<HighBitType> / ubMte2InnerSize; // 动态
    static constexpr uint64_t VF_K = ubMte2InnerSize;
};
```

两个特化与 `basic_block_config.h` 中的 `GetMxFp4NdBufferInfo` / `GetMxFp4NzBufferInfo` **完全对应**，保证 CMCT 库（TailResplit 路径）与 BasicBlock 路径使用一致的 UB 布局。关键差异：

| 配置项 | ND-MX | NZ-MX | 说明 |
|---|---|---|---|
| `UB_OUT_BUF_NUM` | 2（双缓冲） | 4（四缓冲） | NZ 写 L1 需更高吞吐 |
| `UB_IN_SIZE` | 128 KB | 64 KB | ND 内轴大（K），NZ 内轴固定 C0=16 |
| `UB_OUT_SIZE` | 66 KB | 128 KB | ND 输出按行排，NZ 输出按块排更紧凑 |
| `AFTER_CAST_SIZE` | 32 KB | 16 KB | NZ scale 内轴对齐到 128，驻留量更小 |
| `VF_N / VF_K` | 固定（随 bTrans） | 动态（随 `ubMte2InnerSize`） | NZ 的 VF_N 随 inner size 变化 |

> `KB_ELEM<HighBitType>` 是 B16 类型的每 KB 元素数（=512），故 NZ-MX 的 `VF_N = 32 × 512 / ubMte2InnerSize`：inner=512 时 VF_N=32，inner=256 时 VF_N=64。这与 `basic_block_config.h:213` 的 `GetVfConfig` MX 分支完全一致。

CMCT 库通过 `Cmct::Prologue::BAntiquantScmc` 模板接收上述配置，在其 `BlockPrologue` 阶段自动完成 E8M0→F16 scale 预处理与 FP4 weight 反量化，复用 `basic_block_vf_mx.h` 中的 7 个微核。

### 9.4 dtype 修正

PTA 图模式下 FP4 weight 可能以 `DT_FLOAT` 传入（NZ 的 C0=2 打包），tiling 侧修正：

```cpp
if (matmulInfoPtr_->bDtype == ge::DT_FLOAT) {
    matmulInfoPtr_->bDtype = ge::DT_FLOAT4_E2M1;  // tiling.cpp:244-247
}
```

Kernel 侧 `arch35_tiling_key.h:74-77` 同步把 `DTYPE_WEIGHT` 重定义为 `fp4x2_e2m1_t`。

---

## 10. MX 端到端数据流

### 10.1 ND KN（transB=false）—— 最常见路径

```
┌──────────────────────────────── AIV（矢量核）─────────────────────────────────┐
│                                                                                │
│  ① MTE2: GM(E8M0 scale, K/32 × N) ─DataCopyPad2D─▶ UB(scaleE8m0, 8KB)        │
│  ② MTE2→V 同步                                                                 │
│  ③ V:    MxKnScaleVf                                                           │
│         DataCopy(DIST_NORM, 256 E8M0) → MxScaleVf(Interleave+ShiftRights)     │
│         → DataCopy(DIST_NORM_B16) → UB(scaleAfterCast, 16/32KB BF16/FP16)     │
│  ④ MTE2: GM(FP4 weight, K × N/2 字节) ─DataCopyPad2D─▶ UB(weightLowBit,128KB)│
│  ⑤ V:    MxKnWeightVf                                                          │
│         for groupIdx in 0..31:  ← MX_GROUPSIZE=32 次复用 scale                │
│           DataCopy(DIST_UNPACK4_B8, FP4) → CastFp4ToF16                        │
│           Mul(weightF16, cast(FP4), scaleF16)                                   │
│           DataCopy(DATA_BLOCK_COPY+UPDATE) → UB(weightHighBit, 66KB)           │
│  ⑥ MTE3: UB(weightHighBit) ─DataCopy─▶ L1(weightHighBitL1)                    │
│  ⑦ AIV→AIC 跨核同步 (SYNC_AIV_AIC_FLAG=8)                                     │
│                                                                                │
└────────────────────────────────────────────────────────────────────────────────┘
┌──────────────────────────────── AIC（立方体核）────────────────────────────────┐
│  ⑧ MTE1: L1 → L0B(FP16/BF16)                                                  │
│  ⑨ MMAD:  L0A(x FP16) × L0B(weight FP16) → L0C(FP32)                         │
│  ⑩ FIXP:  L0C(FP32) → GM(y FP16/BF16)                                        │
└────────────────────────────────────────────────────────────────────────────────┘
```

### 10.2 ND NK（transB=true）

与 KN 对称：scale 布局 `(N, K/32)`，`MxNkScaleVf` 用 `DIST_US_B8` 2 倍上采样；weight `MxNkWeightVf` 用 `DIST_E2B_B16` 广播 scale（1→16），无内层 32 次复用（因 scale 沿 N 变化）。

### 10.3 NZ KN（transB=false）

NZ 格式 weight `(n1, k1, k0=32, n0=16)`，走 `AntiQuantFp4NzKnVf`：scale 经 `DIST_BLK`（16→128 广播）匹配 NZ C0=16 结构，三层循环 `loopN1 × loopGroupNum × loopInnerNum` 覆盖 NZ 块。写回用 `DIST_NORM_B16` + `AddrReg` 计算 NZ 寻址。

### 10.4 NZ MX 的 MTE3 对齐特殊处理

NZ MX 路径在 weight 反量化写回 UB 后、MTE3 搬运至 L1 时，存在一段**对齐特殊处理**（`vec_compute.h:1024-1036`），非 MX 路径无此逻辑：

```cpp
if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
    if (antiQuantRealK < MX_GROUPSIZE ||
        CeilAlign(antiQuantRealK, BLOCK_CUBE) == CeilAlign(antiQuantRealK, MX_GROUPSIZE)) {
        CopyWeightHighBitForAligned(...);   // 对齐到 BLOCK_CUBE(16)
    } else {
        CopyWeightHighBitForUnaligned(...); // 对齐到 MX_GROUPSIZE(32)
    }
}
```

**背景**：NZ MX 的 `AntiQuantFp4NzKnVf` 按 `MX_GROUPSIZE=32` 分组处理 weight，写回 UB 时每组占据 `VEC_MAX_ELEM_B16 × ubWeightOutputHighBitBufferNum` 的跳写步长（避免 bank 冲突）。当 K 不对齐到 32 时，最后一组不满 32，UB 中的数据布局在组间存在 padding。MTE3 搬运至 L1 时需正确跳过这些 padding，否则 L1 中的 weight 布局将错乱。

**分支条件**：

| 条件 | MTE3 策略 | 说明 |
|---|---|---|
| `antiQuantRealK < 32` | `CopyWeightHighBitForAligned` | K 小于一个 MX 分组，直接按 BLOCK_CUBE 对齐搬运 |
| `CeilAlign(K, 16) == CeilAlign(K, 32)` | `CopyWeightHighBitForAligned` | K 对齐 16 后已隐含对齐 32，无 padding，正常搬运 |
| 其他 | `CopyWeightHighBitForUnaligned` | K 不对齐 32，组间有 padding，需逐 N0 块跳写搬运 |

`CopyWeightHighBitForUnaligned`（`vec_compute.h:1061-1089`）逐 `C0_SIZE=16` 的 N0 块循环搬运，源地址按 `mxGroupSizeAlignOfk`（K 向上对齐到 32）计算偏移，跳过组间 padding：

```cpp
uint64_t blockCubeAlignOfk = CeilAlign(antiQuantRealK, BLOCK_CUBE);   // L1 侧 K 对齐到 16
uint64_t mxGroupSizeAlignOfk = CeilAlign(antiQuantRealK, MX_GROUPSIZE); // UB 侧 K 对齐到 32
for (int i = 0; i < CeilDiv(antiQuantRealN, C0_SIZE); i++) {
    // src 偏移用 mxGroupSizeAlignOfk（含 padding），dst 偏移用 blockCubeAlignOfk（无 padding）
    DataCopy(weightHighBitL1[dst + i * blockCubeAlignOfk * BLOCK_CUBE],
             ubHighBitTotalBuffer_[src + i * (mxGroupSizeAlignOfk / ... * innerDstStride)], params);
}
```

> 这是 MX 与 PerGroup NZ 的关键差异之一：PerGroup 的 `groupSize` 可配（64/128/256），其 NZ 反量化微核（`AntiQuantS8S4NzKnGroupVf`）在写回时已处理对齐；MX 的 `MX_GROUPSIZE=32` 与 `BLOCK_CUBE=16` 不一致，且 MX 微核写回时按 32 粒度跳写，故需在 MTE3 阶段额外修正。

### 10.5 两阶段流水

MX 反量化的两阶段（scale 预处理 → weight 反量化）在 UB 多缓冲下流水：

```
  buffer 0:  [scale预处理][weight反量化]
  buffer 1:              [scale预处理][weight反量化]
  buffer 2:                          [scale预处理][weight反量化]
```

scale 预处理结果写入 `antiQuantScaleAfterCastUb`，weight 反量化读取它，二者通过 `MTE2_V` HardEvent 串行（同一 buffer 内），不同 buffer 间流水并行。

---

## 11. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `MX_GROUPSIZE` | 32 | `tool_arch35.h:48` | MX 固定分组大小（OCP 标准） |
| `SHIFT_FOR_BF16` | 1 | `basic_block_config.h:30` | E8M0→BF16 逻辑右移位数 |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | `basic_block_config.h:29` | NZ weight F16 UB 写回步长 |
| `VECTOR_REG_WIDTH` | 256 | AscendC | 矢量寄存器宽度（字节） |
| `VEC_MAX_ELEM_B16` | 128 | `tool_arch35.h:49` | B16 寄存器元素数 |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | int8 NZ C0 |
| `MICROSCALING_GROUP_SIZE` | 32 | `tiling.cpp:35` | Host 侧 MX group 校验值 |
| `CAST_FP4_TO_BF16_TRAIT` | `RegLayout::ZERO` | `basic_block_vf_mx.h:70-72` | FP4→BF16 cast 特征 |
| `CAST_BF16_TO_FP16_TRAIT` | `CAST_RINT` | `basic_block_vf_mx.h:66-68` | BF16→FP16 cast 特征 |

---

## 12. MX 与各 Tiling 路径的关系

| 路径 | 是否支持 MX | MX 微核来源 | 说明 |
|---|---|---|---|
| **N-first TailResplit（CMCT）** | ✓ | `basic_block_vf_mx.h`（经 CMCT 库 `BlockPrologue` 调度） | MX 主力路径，特化块 1/2 |
| **N-first BasicBlock** | ✓ | `basic_block_vf_mx.h`（经 `vec_compute.h` 派发） | MX ND 不转置路径，特化块 3 |
| RegBase | ✗ | —（include 但未调用） | RegBase 的 `AntiQuantCompute`（`reg_base_common.h:1466-1510`）仅处理 PerGroup，无 MX 特化块，`basic_block_vf_mx.h` 仅被 include 共享常量定义 |
| VCV | ✗ | — | VCV 是 INT8 输出 + Y 反量化，不支持 FP4 |
| ASW / IterBatch | ✗ | — | FixPipe 路径，不支持 PerGroup/MX |
| Custom Backward | ✗ | — | 向后兼容路径，不含 MX 特化 |

> **RegBase 不支持 MX**：`reg_base_common.h:29` 虽 include 了 `n_first/basic_block_vf_mx.h`，但其 `AntiQuantCompute`（`:1466-1510`）的 `if constexpr` 分支仅覆盖 `PER_GROUP`（`:1493, 1495, 1501, 1503`），`else` 分支标注 "this template only supports pergroup mode"。tiling key 中 RegBase（`SUB_ALGO_ANTI_REG_SCSC`）的特化块也仅含 `PER_GROUP`（`arch35_tiling_key.h:220-252`），无 `ANTIQUANT_TYPE_MX` 选项。MX 场景由 tiling 层路由至 BasicBlock 或 CMCT 路径。

---

## 13. 寄存器级指令索引

| 指令 | 用途 | MX 场景使用位置 |
|---|---|---|
| `Interleave(dst0, dst1, src0, src1)` | 16bit 粒度交织两路源 | E8M0 与零交错（`:87`） |
| `ShiftRights(dst, src, shift, mask)` | 逻辑右移 | E8M0→BF16 对齐（`:96-99`） |
| `Duplicate(reg, value)` | 标量广播填充 | 生成全 0 寄存器（`:80`） |
| `Cast<dst, src, trait>` | dtype 转换 | FP4→BF16、BF16→FP16（`:108-111, 122-127`） |
| `Mul(dst, src0, src1, mask)` | 逐元素乘 | cast(FP4) × cast(scale)（`:227-228, 268-269, 306`） |
| `DataCopy<...,LoadDist>` | 寄存器加载 | `DIST_US_B8`/`DIST_NORM`/`DIST_E2B_B16`/`DIST_UNPACK4_B8`/`DIST_BLK` |
| `DataCopy<...,StoreDist>` | 寄存器存储 | `DIST_NORM_B16`、`DATA_BLOCK_COPY+POST_MODE_UPDATE` |
| `CreateAddrReg` | 多维寻址 | NZ FP4 三维偏移（`:299-301, 308-310`） |
| `CreateMask<T, Pattern::ALL>` | 全 1 掩码 | 所有 MX 微核（`:139, 168, 200, 247, 284`） |
| `VF_CALL<Kernel>` | 矢量核微核调用 | `vec_compute.h:539, 541, 761, 767, 817` |

### 13.1 LoadDist 模式在 MX 中的使用

| LoadDist | 模式 | MX 用途 |
|---|---|---|
| `DIST_US_B8` | 2 倍上采样 `s1 s1 s2 s2 ...` | NK scale E8M0 加载（`:145`） |
| `DIST_NORM` | 普通加载 | KN scale E8M0 加载（`:174`）、KN scale F16 加载（`:250-253`） |
| `DIST_E2B_B16` | 1→16 广播 | NK weight 的 scale F16 广播（`:207-212`） |
| `DIST_UNPACK4_B8` | 4bit 拆包 | FP4 weight 加载（`:217-223, 256-264, 302-303`） |
| `DIST_BLK` | 32B→256B 广播 | NZ scale F16 广播（`:292`） |

---

## 14. 阅读建议

1. **先读本文 §1-3**：建立 MX 格式、E8M0/FP4 位布局、位级转换巧思的认知。
2. **再读本文 §5-7**：对照源码理解 7 个微核与派发驱动。
3. **结合专题文档**：
   - [arch35 反量化详细介绍](arch35_antiquant.md) §5.7：MX 在反量化全景中的位置。
   - [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 硬件、UB 布局、三管道流水。
   - [arch35 寄存器详细介绍](arch35_registers.md)：`LoadDist`/`StoreDist`/`CastTrait` 详解。
   - [arch35 CMCT 转换器详细介绍](arch35_cmct_convertor.md)：CMCT 库特化 #4/#5 的 MX 托管。
   - [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)：`MICROSCALING` 守卫与编译期特化。
   - [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)：MX 在 N-first 路径族中的策略。
4. **API 调用**：[aclnnWeightQuantBatchMatmulV2](aclnnWeightQuantBatchMatmulV2.md) 中 FP4+E8M0 的入参约束。

---

## 15. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 CMCT 转换器详细介绍](arch35_cmct_convertor.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)
- [arch35 UB 详细介绍](arch35_ub.md)
- [arch35 VF 微核详细介绍](arch35_vf.md)
