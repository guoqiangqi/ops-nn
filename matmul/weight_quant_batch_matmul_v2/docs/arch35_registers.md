# arch35 寄存器详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上矢量核（AIV）反量化路径中所使用的**寄存器体系**，包括寄存器类型、数据搬运模式、Cast Trait 常量、寄存器级指令与作用域、各类数据格式（ND/NZ/MX）与数据类型（INT4/INT8/FP8/FP4）下的寄存器编排、以及 Y 输出反量化的寄存器使用。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径的反量化主逻辑
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`：PerGroup 反量化微核（W8/W4 ND/NZ）
> - `op_kernel/arch35/n_first/basic_block_vf_nd.h`：BasicBlock 路径 ND 格式反量化微核（FP8/INT8/INT4 NK/KN）
> - `op_kernel/arch35/n_first/basic_block_vf_nz.h`：BasicBlock 路径 NZ 格式反量化微核（INT4/S8S4）
> - `op_kernel/arch35/n_first/basic_block_vf_mx.h`：BasicBlock 路径 MX（FP4+E8M0）反量化微核
> - `op_kernel/arch35/n_first/basic_block_config.h`：BasicBlock 常量与 UB 缓冲配置
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：Y 输出反量化微核（int8 立方体路径）

---

## 1. 概述

### 1.1 arch35 寄存器背景

arch35（V100）的矢量核（AIV）使用 **MicroAPI** 编程模型，通过 `AscendC::MicroAPI` 命名空间暴露三类核心寄存器抽象：

| 寄存器类型 | 命名空间 | 说明 |
|---|---|---|
| `RegTensor<T>` | `AscendC::MicroAPI` | 矢量寄存器（Vector Register），承载计算数据，宽度为 `VECTOR_REG_WIDTH = 256B` |
| `MaskReg` | `AscendC::MicroAPI` | 掩码寄存器，控制逐元素运算的有效位 |
| `AddrReg` | `AscendC::MicroAPI` | 地址寄存器，用于 `DataCopy` 时的多维度寻址（VAG 模式） |

**关键常量**（定义于 `tool_arch35.h:49`、`reg_base_common.h:441-443`）：

```cpp
static constexpr uint64_t VECTOR_REG_WIDTH = 256;              // 矢量寄存器宽度（字节）
static constexpr int32_t VEC_MAX_ELEM_B16 = VECTOR_REG_WIDTH / sizeof(half);  // = 128，B16 下单个寄存器可放 128 个元素
static constexpr int32_t BLOCK_NUM_REG = VECTOR_REG_WIDTH / ONE_BLK_SIZE;     // = 8，一个寄存器包含 8 个 32B block
static constexpr int32_t BLOCK_CUBE = 16;                      // NZ 格式 C0（FP16/BF16/INT8）
static constexpr int32_t BLOCK_CUBE_INT4 = BLOCK_CUBE >> 1;    // = 8，4-bit 类型的 C0
```

### 1.2 寄存器在反量化中的作用

arch35 反量化的核心计算公式：

```
weightF16 = Cast(weightLowBit)           // INT4/INT8/FP4/FP8 → FP16/BF16
weightF16 = weightF16 + offset           // 可选，per-channel/per-group offset
weightF16 = weightF16 * scale            // per-tensor/per-channel/per-group scale
```

整个反量化过程在矢量核的寄存器中完成，数据流为：

```
GM ──MTE2──▶ UB ──DataCopy──▶ RegTensor ──Cast/Add/Mul──▶ RegTensor ──DataCopy──▶ UB ──MTE3──▶ L1
                            (Load)        (Compute)                 (Store)
```

---

## 2. 寄存器类型详解

### 2.1 RegTensor<T>（矢量寄存器）

`RegTensor<T>` 是矢量核最核心的寄存器抽象，代表一个 `VECTOR_REG_WIDTH`（256B）宽的寄存器，可承载若干个类型为 `T` 的元素。

**声明方式**：

```cpp
MicroAPI::RegTensor<xType> scale;                                    // scale 寄存器
MicroAPI::RegTensor<typename RegTensorActualT<wType>::T> weightIn;   // 低比特 weight 输入寄存器
MicroAPI::RegTensor<xType> weightOut;                                // 反量化后 weight 输出寄存器
```

**类型映射**（`vf.h:29-36`）：

由于 INT4 在硬件上以 `int4x2_t`（即 `uint8_t`）形式存储，需通过 `RegTensorActualT` 模板做类型萃取：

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

**容量说明**：

| 数据类型 | 单寄存器元素数 | 说明 |
|---|---|---|
| `half` / `bfloat16_t` | 128 | `VEC_MAX_ELEM_B16 = 256/2` |
| `int8_t` / `int4x2_t` | 256 | `VECTOR_REG_WIDTH / 1` |
| `float` | 64 | `VECTOR_REG_WIDTH / 4` |
| `int32_t` | 64 | `VECTOR_REG_WIDTH / 4` |

### 2.2 MaskReg（掩码寄存器）

`MaskReg` 用于控制 `Cast`/`Add`/`Mul` 等逐元素运算的有效位，处理尾块时尤为重要。

**创建方式**：

```cpp
// 全 1 掩码（所有元素有效）
MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

// 按指定元素数更新掩码（处理尾块）
MicroAPI::MaskReg maskWeight = MicroAPI::UpdateMask<XType>(maskWeightValue);

// 半掩码（低半部分有效）
MicroAPI::MaskReg maskRegSelect = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::H>();

// 四分之一掩码（用于跨 group 边界计算）
MicroAPI::MaskReg maskWeightBorder = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::Q>();
MicroAPI::MaskNot(maskWeightBorder, maskWeightBorder, maskAll);  // 取反：低 32 位为 0，高 96 位为 1
```

**MaskPattern 枚举**（见 `basic_block_vf_nd.h`、`vf.h`）：

| Pattern | 含义 | 典型用途 |
|---|---|---|
| `ALL` | 全 1 | 常规全寄存器运算 |
| `H` | 低半部分有效 | `Select` 指令中拼接两个 scale（group_size=64 场景） |
| `Q` | 低四分之一有效 | 跨 group 边界计算时区分 odd/even 部分 |

### 2.3 AddrReg（地址寄存器）

`AddrReg` 用于 `DataCopy` 的 **VAG（Vector Address Generator）模式**，可声明多维度的地址偏移，避免手动计算指针。相比直接传指针，VAG 模式能让编译器更好地优化地址生成。

**创建方式**：

```cpp
// 二维地址：(base, stride0, idx0, stride1)
MicroAPI::AddrReg aregScale = MicroAPI::CreateAddrReg<xType>(n1Idx, BLOCK_CUBE, groupIdx, nbubAlign);

// 三维地址：(base, stride0, idx0, stride1, idx1, stride2)
MicroAPI::AddrReg aregWeight = MicroAPI::CreateAddrReg<typename RegTensorActualT<wType>::T>(
    nIdx, param.wNStride, gIdx, param.wGroupStride, kIdx, param.wKStride);
```

**参数语义**：`CreateAddrReg<T>(idx0, stride0, idx1, stride1, idx2, stride2, ...)` 生成的有效地址为：
```
base + idx0 * stride0 + idx1 * stride1 + idx2 * stride2 + ...
```

**何时使用 VAG vs 直接指针**：
- **useVag=true**：循环维度固定且编译器可优化时，手写 areg 避免编译器无法优化（见 `vf.h:468`、`basic_block_vf_nz.h:96`）
- **useVag=false**：直接传 `baseAddr + offset`，避免 areg 数量限制导致编译失败（见 `vf.h:506`、`basic_block_vf_nz.h:101`）

---

## 3. 数据搬运模式（Load/Store Distribution）

寄存器与 UB 之间的数据搬运通过 `MicroAPI::DataCopy` 完成，其 `LoadDist`/`StoreDist` 模板参数控制搬运模式。

### 3.1 LoadDist（UB → RegTensor）

| LoadDist | 含义 | 典型场景 |
|---|---|---|
| `DIST_NORM` | 普通连续搬运 | scale/offset 的 ND 格式加载（`basic_block_vf_nd.h:361`）；MX KN scale 加载（`basic_block_vf_mx.h:174`） |
| `DIST_BRC_B16` | 读取 32B（16 个 B16 元素）并广播到 256B | per-channel/per-group scale 广播 |
| `DIST_BRC_B32` | 读取 32B（8 个 FP32 元素）并广播到 256B | Y 反量化中 kScale 广播 |
| `DIST_BLK` | 读取一个 32B block 并广播到 256B | NZ 格式 scale 广播（`reg_base_common.h:1011`） |
| `DIST_E2B_B16` | 元素扩展：8 个 B16 → 128 个 B16（每个重复 16 次） | group_size=32 场景的 scale 扩展（`vf.h:484`）；MX NK scale 扩展（`basic_block_vf_mx.h:207`） |
| `DIST_US_B8` | 2 倍上采样：每个 8bit 元素重复 2 次 | MX NK 路径 E8M0 scale 上采样（`basic_block_vf_mx.h:145`） |
| `DIST_UNPACK_B8` | 8-bit 解包：每 byte 间隔填 0 | INT8/FP8 weight 加载 |
| `DIST_UNPACK4_B8` | 4-bit 解包：每 4bit 展开为独立 byte | INT4/FP4 weight 加载 |

**DIST_US_B8 示意**（`basic_block_vf_mx.h:143-145`）：用于把 128 个 E8M0 上采样成 256 个，配合后续 `Interleave` 形成 16bit 排列。
```
SRC:  s1 s2 s3 s4 ... s127 s128
DST:  s1 s1 s2 s2 s3 s3 s4 s4 ... s127 s127 s128 s128
```

**DIST_UNPACK4_B8 示意**（`reg_base_common.h:1017-1019`、`vf.h:524-526`）：
```
Vn (4bit 紧凑): 0 1 | 2 3 | 4 5 | 6 7 | 8 9 | a b | c d | e f | ...
Vd (展开后):    0 1   x x   x x   x x   x x   2 3   x x   x x   x x   4 5 ...
                 ↑                                            ↑
              第 0、1 号 4bit 数据                              第 2、3 号 4bit 数据
```

**DIST_E2B_B16 示意**（`vf.h:480-489`）：
```
SRC:          0 1 2 3 4 5 6 7
DST:          0000000000000000 1111111111111111 2222222222222222 3333333333333333 ... 7777777777777777
              ↑ 每个 16bit 元素被重复 16 次填满一个 32B block
```

### 3.2 StoreDist（RegTensor → UB）

| StoreDist | 含义 | 典型场景 |
|---|---|---|
| `DIST_NORM_B16` | B16 普通存储 | NZ 格式反量化结果存储；MX scale 存储 |
| `DIST_NORM_B32` | B32 普通存储 | — |
| `DIST_PACK_B16` | B16 打包存储（2 个 B16 元素打包进 1 个 B8 slot） | S8S4 NZ 路径存储 INT8 结果（`basic_block_vf_nz.h:159`） |
| `DIST_PACK_B32` | B32 打包存储 | Y 反量化结果（FP16→GM） |
| `DATA_BLOCK_COPY` + `POST_MODE_UPDATE` | 块拷贝并自动更新地址 | ND 格式反量化结果存储（vsstb 指令） |

**`DATA_BLOCK_COPY` 模式**（`vf.h:298-300`）：
```cpp
MicroAPI::DataCopy<XType, MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                   MicroAPI::PostLiteral::POST_MODE_UPDATE>(
    param.weightOutBaseAddr, weightOut, param.dataBlockStride, param.repeatStride, maskWeight);
```
- `dataBlockStride`：相邻 32B 块间的跨度（解决 bank 冲突，通常 = `CeilAlign(nBub, BLOCK_CUBE) + 1`）
- `repeatStride`：同一 32B 块内重复存储的步长
- `POST_MODE_UPDATE`：存储后自动更新 `weightOutBaseAddr`

---

## 4. CastTrait 常量

`CastTrait` 控制 `Cast` 指令的布局、饱和、掩码合并与舍入模式。

### 4.1 CastTrait 结构

```cpp
struct CastTrait {
    RegLayout regLayout;        // 输入寄存器布局（ZERO/ONE/TWO/UNKNOWN）
    SatMode satMode;            // 饱和模式（UNKNOWN/NO_SAT）
    MaskMergeMode maskMergeMode;// 掩码合并（ZEROING）
    RoundMode roundMode;        // 舍入模式（UNKNOWN/CAST_RINT/CAST_ROUND）
};
```

### 4.2 arch35 中定义的 CastTrait

| 常量名 | 定义位置 | 用途 | RegLayout | RoundMode |
|---|---|---|---|---|
| `castTraitNorm` | `vf.h:38` | 常规 INT8→FP16/BF16、INT4→FP16 | `ZERO` | `UNKNOWN` |
| `castTraitF162Bf16` | `vf.h:42` | FP16→BF16（间接路径） | `UNKNOWN` | `CAST_RINT` |
| `CAST_S4_TO_F16_TRAIT` | `basic_block_vf_nz.h:50` | INT4→FP16/BF16（NZ 路径） | `ZERO` | `UNKNOWN` |
| `CAST_FP4_TO_BF16_TRAIT` | `basic_block_vf_mx.h:70` | FP4→BF16 | `ZERO` | `UNKNOWN` |
| `CAST_BF16_TO_FP16_TRAIT` | `basic_block_vf_mx.h:66` | BF16→FP16 | `ZERO` | `CAST_RINT` |
| `CAST_F16_TO_S8_TRAIT` | `basic_block_vf_nz.h:54` | FP16→INT8 | `ZERO` | `CAST_RINT` |
| `FP8_TO_FP32_TRAIT_0` | `basic_block_vf_nd.h:52` | FP8→FP32（偶数位） | `ZERO` | `UNKNOWN` |
| `FP8_TO_FP32_TRAIT_2` | `basic_block_vf_nd.h:55` | FP8→FP32（奇数位） | `TWO` | `UNKNOWN` |
| `FP32_TO_F16_ODD` | `basic_block_vf_nd.h:59` | FP32→FP16（奇数位） | `ZERO` | `CAST_ROUND` |
| `FP32_TO_F16_EVEN` | `basic_block_vf_nd.h:62` | FP32→FP16（偶数位） | `ONE` | `CAST_ROUND` |
| `S8_TO_FP16_TRAIT_ODD` | `basic_block_vf_nd.h:66` | INT8→FP16（奇数位） | `ZERO` | `UNKNOWN` |
| `FP16_TO_BF16_TRAIT` | `basic_block_vf_nd.h:69` | FP16→BF16 | `UNKNOWN` | `CAST_RINT` |
| `C32_TO_FP32_TRAIT` | `anti_quant_y_vf.h:39` | INT32→FP32 | `UNKNOWN` | `CAST_RINT` |
| `FP32_TO_F16` | `anti_quant_y_vf.h:43` | FP32→FP16（Y 输出） | `ZERO` | `CAST_RINT` |

### 4.3 RegLayout 含义

`RegLayout` 描述源寄存器中有效数据的排布，主要影响 Cast 指令如何抽取元素：

- **`ZERO`**：从第 0 个位置开始取（奇数位元素）
- **`ONE`**：从第 1 个位置开始取（偶数位元素）
- **`TWO`**：从第 2 个位置开始取
- **`UNKNOWN`**：不指定，由编译器决定

**FP8→FP16 间接路径示例**（`basic_block_vf_nd.h:120-135`）：FP8 先拆成 FP32（偶数位用 `FP8_TO_FP32_TRAIT_0`，奇数位用 `FP8_TO_FP32_TRAIT_2`），再分别用 `FP32_TO_F16_ODD`/`FP32_TO_F16_EVEN` 转回 FP16，最后用 `Or` 指令合并。

---

## 5. 寄存器级指令与作用域

除了 `DataCopy`/`Cast`/`Add`/`Mul` 等基础指令外，arch35 反量化还广泛使用以下寄存器级指令来完成数据重排、标量广播与掩码运算。

### 5.1 数据重排指令

| 指令 | 签名语义 | 作用 | 典型用途 |
|---|---|---|---|
| `Interleave(dst0, dst1, src0, src1)` | 交织两个源寄存器 | 把 `src0`/`src1` 的元素按 16bit 粒度交织拆成两路 | group_size=32 的 scale 拆双路（`vf.h:490`）；MX E8M0 与零交织（`basic_block_vf_mx.h:87`） |
| `Select(dst, src0, src1, mask)` | 按掩码选择 | 低半部分选 `src0`、高半部分选 `src1`（由 mask 的 H pattern 决定） | group_size=64 拼接两个 scale（`vf.h:600`）；S8S4 选 scale（`basic_block_vf_nz.h:134`） |
| `Or(dst, src0, src1, mask)` | 按位或 | 两个寄存器按位或 | FP8 路径合并偶数位+奇数位 FP16 结果（`basic_block_vf_nd.h:130-135`） |
| `ShiftRights(dst, src, shift, mask)` | 逻辑右移 | 整个寄存器右移指定位数 | E8M0 → BF16 转换（右移 1 位，`basic_block_vf_mx.h:96`） |
| `MaskNot(dst, src, maskAll)` | 掩码取反 | 对掩码寄存器取反 | 跨 group 边界生成高 96 位有效掩码（`vf.h:928`） |

### 5.2 标量广播指令

| 指令 | 作用 | 典型用途 |
|---|---|---|
| `Duplicate(reg, value)` | 用标量填充整个寄存器 | per-tensor scale（`basic_block_vf_nd.h:84`）；生成全 0 寄存器（`basic_block_vf_mx.h:80`） |
| `Adds(dst, src, scalar, mask)` | 寄存器与标量相加 | per-tensor offset（`basic_block_vf_nd.h:139`） |

**per-tensor vs per-channel/per-group 的 scale/offset 加载差异**（`basic_block_vf_nd.h:80-88`、`324-340`）：

```cpp
// per-tensor: 标量广播到整个寄存器（无需访问 UB）
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    MicroAPI::Duplicate(antiQuantScaleVreg, calculateParam.scaleValue);   // 标量 → reg
    // offset 用 Adds（标量加）
    MicroAPI::Adds(weightF16Vreg, weightF16Vreg, offsetValue, maskAll);
}
// per-channel/per-group: 从 UB 广播加载
else {
    MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_BRC_B16>(antiQuantScaleVreg, ... + nIdx);
    MicroAPI::Add(weightF16Vreg, weightF16Vreg, antiQuantOffsetVreg, maskAll);  // 寄存器加
}
```

### 5.3 `__VEC_SCOPE__` 作用域标记

`__VEC_SCOPE__` 是 arch35 矢量核的**编译作用域标记**，包裹寄存器声明与计算逻辑（`basic_block_vf_nd.h:376`、`anti_quant_y_vf.h:50`、`reg_base_common.h:999`）。其作用：

1. 告知编译器该作用域内为矢量计算（V pipe），便于寄存器分配与流水线调度；
2. 限制 `RegTensor<T>` 等矢量资源的生命周期，作用域结束时自动释放寄存器；
3. 与 `__aicore__ inline` 配合，确保 MicroAPI 指令正确 lowering 到硬件。

```cpp
__VEC_SCOPE__
{
    RegTensor<xType> antiQuantScaleVreg;          // 寄存器在此作用域内有效
    RegTensor<wType> weightS8Vreg0;
    MicroAPI::MaskReg maskAll = ...;
    // ... Cast / Add / Mul / DataCopy ...
}   // 作用域结束，寄存器释放
```

### 5.4 关键常量（BasicBlock 路径）

定义于 `n_first/basic_block_config.h`：

| 常量 | 值 | 含义 |
|---|---|---|
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | ND→NZ 转换时 `DATA_BLOCK_COPY` 的 `dataBlockStride`（= `CeilAlign(64, 16) + 1`），64 元素 + 1 解决 bank 冲突 |
| `SHIFT_FOR_BF16` | 1 | E8M0→BF16 的右移位数（E8M0 8bit → BF16 高 8bit） |
| `ONE_BLK_ELEM_B16` | 16 | 一个 32B block 的 B16 元素数（= `ONE_BLK_SIZE / sizeof(half)`） |

---

## 6. RegBase 路径的寄存器使用

`weight_quant_batch_matmul_v2_reg_base_common.h` 实现了 **A16W4-NZ-perGroup**、**A16W4-ND-perGroup**、**A16W8-ND-perGroup** 三种场景的反量化。本节聚焦其中寄存器编排。

### 6.1 A16W4 NZ PerGroup 反量化（`AntiQuantComputeKNGroupWeightNz`）

**数据格式**：`(n1, k1, k0, n0)`，每次处理 128 个数（256B）。

**寄存器声明**（`reg_base_common.h:1001-1003`）：
```cpp
MicroAPI::RegTensor<xType> wNzF16Part0, scale, offset;
MicroAPI::RegTensor<typename RegTensorActualT<wType>::T> wNz4BitPart0;
MaskReg preg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
```

**计算流程**（每个 128 元素块）：

1. **加载 scale/offset**（广播）：通过 `AddrReg` 寻址，`DIST_BLK` 模式读取 32B 广播到 256B
   ```cpp
   MicroAPI::AddrReg aregScale = MicroAPI::CreateAddrReg<xType>(n1Idx, BLOCK_CUBE, groupIdx, nbubAlign);
   MicroAPI::DataCopy<xType, MicroAPI::LoadDist::DIST_BLK>(scale, scaleBaseAddr, aregScale);
   ```
2. **加载 weight**（4bit 解包）：
   ```cpp
   MicroAPI::DataCopy<typename RegTensorActualT<wType>::T, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
       wNz4BitPart0, (__local_mem__ ...*)(weightInUbBaseAddr + ...));
   ```
3. **Cast INT4→FP16**（FP4 走 BF16 中转）：
   ```cpp
   if constexpr (IsSameType<wType, fp4x2_e2m1_t>::value) {
       RegTensor<bfloat16_t> weightBF16Vreg0;
       MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(weightBF16Vreg0, wNz4BitPart0, preg);
       MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(wNzF16Part0, weightBF16Vreg0, preg);
   } else {
       MicroAPI::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(wNzF16Part0, wNz4BitPart0, preg);
   }
   ```
4. **Add offset + Mul scale**：
   ```cpp
   if constexpr (hasAntiQuantOffset) { MicroAPI::Add(wNzF16Part0, wNzF16Part0, offset, preg); }
   MicroAPI::Mul(wNzF16Part0, wNzF16Part0, scale, preg);
   ```
5. **存储结果**：`DIST_NORM_B16` 模式，间隔 1024B（4 buffer）或 512B（2 buffer）避免 bank 冲突
   ```cpp
   MicroAPI::DataCopy<xType, MicroAPI::StoreDist::DIST_NORM_B16>(
       weightOutUbBaseAddr + n1Idx * n1DstExtend + groupIdx * mainGroupNumDstExtend + innerIdx * innerDstExtend,
       wNzF16Part0, preg);
   ```

**bank 冲突规避**（`reg_base_common.h:971-973`）：
```cpp
constexpr uint32_t innerSrcExtend = VECTOR_REG_WIDTH >> 2;       // 单次处理后 src 偏移 64B
uint32_t innerDstExtend = VEC_MAX_ELEM_B16 * bubpingpong_;       // 单次处理后 dst 偏移 128*bufNum（256B*bufNum）
```
当 `bubpingpong_ = 4` 时，`innerDstExtend = 512` 元素 = 1024B，使相邻 256B 写入间隔 1024B，避开 4 bank 冲突。

### 6.2 A16W4/A16W8 ND PerGroup 反量化（`AntiquantComputeKNPerGroup`）

委托给 `vf.h` 中的 `AntiquantPerGroupKN`，其寄存器声明（`vf.h:348-353`）：
```cpp
MicroAPI::RegTensor<XType> offset;
MicroAPI::RegTensor<XType> scale;
MicroAPI::RegTensor<typename RegTensorActualT<WType>::T> weightIn;
MicroAPI::RegTensor<XType> weightOut;
MicroAPI::MaskReg maskWeight = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::ALL>();
```

**INT8 路径**（`vf.h:366-380`）：先 `Cast<half, int8_t>` 再 `Cast<XType, half>`（当 xType=BF16 时需中转）。
**INT4 路径**（`vf.h:382-389`）：直接 `Cast<XType, int4x2_t>`。

### 6.3 A16W4 ND PerGroup（W4 NK 专用，`AntiquantComputeW4NKPerGroup`）

按 group_size 分派到不同微核，每个微核的寄存器数量不同：

| group_size | 微核函数 | 主要 RegTensor 数 | 说明 |
|---|---|---|---|
| 32 | `AntiquantW4Pergroup32NK` | 8 个（offset0/1, scale0/1, weightB4Vl0/1, weightB16Vl0/1） | 双路并行，Interleave 拼接 scale |
| 64 | `AntiquantW4Pergroup64NK` | 7 个（oriOffset00/01, offset0, oriScale00/01, scale0, weight0B4/B16） | Select 指令拼接两个 scale |
| 128 | `AntiquantW4Pergroup128NK` | 4 个（offset, scale, weightB4, weightB16） | 单路 |
| 256 | `AntiquantW4Pergroup256NK` | 6 个（offset, scale, weightB4/1B4, weightB16/1B16） | 双路并行 |
| >128 且 ≠256 | `AntiquantW4PergroupGt128NKCase1/2` | 4 个 | 通用模板 |
| 非 64 对齐 | `AntiquantW4Pergroup32OddNK` | 7 个 | 跨 group 边界处理 |

**group_size=32 的 Interleave 技巧**（`vf.h:490`）：
```cpp
MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_E2B_B16>(scale0, p.scaleBaseAddr0, addrRegScale);
// scale0: 00000000000000001111111111111111...3333333333333333
//         44444444444444445555555555555555...7777777777777777
MicroAPI::Interleave(scale0, scale1, scale0, scale0);
// scale0: 0000...0000 1111...1111 2222...2222 3333...3333  （前 8 个 block 的 scale）
// scale1: 4444...4444 5555...5555 6666...6666 7777...7777  （后 8 个 block 的 scale）
```
之后 `weightB16Vl0` 用 `scale0` 乘，`weightB16Vl1` 用 `scale1` 乘，实现双路并行反量化。

**group_size=64 的 Select 技巧**（`vf.h:596-600`）：
```cpp
MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_BRC_B16>(oriOffset00, p.offsetBaseAddr00, aregScale);
MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_BRC_B16>(oriOffset01, p.offsetBaseAddr01, aregScale);
MicroAPI::Select(offset0, oriOffset00, oriOffset01, maskRegSelect);  // maskRegSelect = H（低半）
```
`Select` 在低半部分选 `oriOffset00`、高半部分选 `oriOffset01`，拼接成一个完整寄存器。

### 6.4 A16W8 NK PerGroup（`AntiquantComputeW8NKPerGroup`）

委托给 `vf.h` 中的 `AntiquantW8PerGroupNK`，寄存器声明（`vf.h:260-265`）：
```cpp
MicroAPI::RegTensor<XType> offset;
MicroAPI::RegTensor<XType> scale;
MicroAPI::RegTensor<typename RegTensorActualT<WType>::T> weightIn;   // int8_t
MicroAPI::RegTensor<XType> weightOut;
uint32_t maskWeightValue;
MicroAPI::MaskReg maskWeight;
```

**INT8→FP16/BF16 路径**（`vf.h:284-292`）：
```cpp
if constexpr (AscendC::IsSameType<XType, half>::value) {
    MicroAPI::Cast<XType, int8_t, castTraitNorm>(weightOut, weightIn, maskWeight);
} else {
    MicroAPI::RegTensor<half> weightF16;
    MicroAPI::Cast<half, int8_t, castTraitNorm>(weightF16, weightIn, maskWeight);    // int8 → fp16
    MicroAPI::Cast<XType, half, castTraitF162Bf16>(weightOut, weightF16, maskWeight); // fp16 → bf16
}
```

---

## 7. BasicBlock 路径的寄存器使用（n_first/）

`n_first/` 下的 BasicBlock 路径支持更丰富的数据类型（FP8、FP4+MX、INT8+S8S4）和格式（ND/NZ）。

### 7.1 ND 格式反量化（`basic_block_vf_nd.h`）

#### 7.1.1 FP8 ND 反量化

**寄存器声明**（`basic_block_vf_nd.h:108-112`）：
```cpp
RegTensor<xType> antiQuantScaleVreg, antiQuantOffsetVreg;
RegTensor<wType> weightF8Vreg0, weightF8Vreg1;
RegTensor<xType> weightF16Vreg0, weightF16Vreg1, weightF16Vreg2, weightF16Vreg3;
RegTensor<float> weightF32Vreg0, weightF32Vreg1, weightF32Vreg2, weightF32Vreg3;
MaskReg maskAll = MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
```

**FP8→FP16 间接转换流程**（`basic_block_vf_nd.h:120-135`）：
```
FP8 (2 个寄存器: vreg0, vreg1)
   │
   ├─ Cast<FP32, FP8, TRAIT_0>(f32vreg0, f8vreg0)   # 偶数位
   ├─ Cast<FP32, FP8, TRAIT_2>(f32vreg1, f8vreg0)   # 奇数位
   ├─ Cast<FP32, FP8, TRAIT_0>(f32vreg2, f8vreg1)   # 偶数位
   └─ Cast<FP32, FP8, TRAIT_2>(f32vreg3, f8vreg1)   # 奇数位
       │
       ├─ Cast<FP16, FP32, ODD>(f16vreg0, f32vreg0)
       ├─ Cast<FP16, FP32, EVEN>(f16vreg1, f32vreg1)
       ├─ Cast<FP16, FP32, ODD>(f16vreg2, f32vreg2)
       └─ Cast<FP16, FP32, EVEN>(f16vreg3, f32vreg3)
           │
           ├─ Or(f16vreg0, f16vreg0, f16vreg1)   # 合并偶数+奇数
           └─ Or(f16vreg2, f16vreg2, f16vreg3)   # 合并偶数+奇数
```

#### 7.1.2 INT8 ND 反量化

通过 `CastS8RegTensorToF16RegTensor`（`basic_block_vf_nd.h:256-267`）封装：
```cpp
if constexpr (!IsSameType<typename MicroAPI::TypeGet<xType>::T, vector_f16>::value) {
    MicroAPI::Cast<half, wType, S8_TO_FP16_TRAIT_ODD>(weightFp16Vreg, weightS8Vreg, maskAll);
    MicroAPI::Cast<xType, half, FP16_TO_BF16_TRAIT>(weightF16Vreg, weightFp16Vreg, maskAll);  // fp16 → bf16
} else {
    MicroAPI::Cast<xType, wType, S8_TO_FP16_TRAIT_ODD>(weightF16Vreg, weightS8Vreg, maskAll);  // 直接 fp16
}
```

#### 7.1.3 INT8/INT4 ND 通用反量化（NK/KN 双路）

`AntiQuantB8CommonNdNk`（`basic_block_vf_nd.h:414`）与 `AntiQuantB8CommonNdKn`（`basic_block_vf_nd.h:364`）是 BasicBlock ND 路径的**双路并行**通用微核，scale/offset 只加载一次、weight 循环加载。两者寄存器声明一致：

```cpp
RegTensor<xType> antiQuantScaleVreg, antiQuantScaleVreg1;      // KN 多一组 scale1
RegTensor<xType> antiQuantOffsetVreg, antiQuantOffsetVreg1;    // KN 多一组 offset1
RegTensor<half>  weightFp16Vreg0, weightFp16Vreg1;             // BF16 中转用
RegTensor<wType> weightS8Vreg0, weightS8Vreg1;                 // INT8 输入双路
RegTensor<xType> weightF16Vreg0, weightF16Vreg1;               // 反量化输出双路
MicroAPI::MaskReg maskAll = ...;
```

`AntiQuantInt4NdNk`（`basic_block_vf_nd.h:458`）/ `AntiQuantInt4NdKn`（`basic_block_vf_nd.h:509`）为 INT4 版本，将 `weightS8Vreg` 换成 `RegTensor<int4x2_t> weightS4Vreg0/1`，并省去 `weightFp16Vreg`（INT4 直接 Cast 到 xType）。ND 路径统一通过 `WeightF16NdRegTensorToNzUb` 以 `DATA_BLOCK_COPY` + `WEIGHT_F16_UB_NZ_STRIDE=65` 把 ND 排列的结果重排为 NZ 写回 UB。

### 7.2 NZ 格式反量化（`basic_block_vf_nz.h`）

#### 7.2.1 INT4 NZ 反量化（`AntiQuantInt4NzKnVf`）

**寄存器声明**（`basic_block_vf_nz.h:64-68`）：
```cpp
RegTensor<antiQuantScaleType> antiQuantScaleVreg;
RegTensor<xType> antiQuantOffsetVreg;
RegTensor<int4x2_t> weightS4Vreg;
RegTensor<xType> weightF16Vreg;
MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
```

**计算流程**（`basic_block_vf_nz.h:70-107`）：
1. `DIST_BLK` 加载 scale（32B 广播到 256B）
2. `DIST_UNPACK4_B8` 加载 INT4 weight
3. `Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>` INT4→FP16
4. 可选 `Add` offset
5. `Mul` scale
6. `DIST_NORM_B16` 存储到 UB

#### 7.2.2 INT8 S8S4 NZ 反量化（`AntiQuantS8S4NzKnGroupVf`）

**寄存器声明**（`basic_block_vf_nz.h:115-121`）：
```cpp
RegTensor<antiQuantScaleType> antiQuantScaleVreg;
RegTensor<antiQuantScaleType> antiQuantScaleVreg1;
RegTensor<int4x2_t> weightS4Vreg;
RegTensor<half> weightF16Vreg;
RegTensor<xType> weightS8Vreg;
MicroAPI::MaskReg maskSelect = MicroAPI::CreateMask<uint8_t>();
MicroAPI::DataCopy(maskSelect, int4NzParams.antiQuantScaleMaskPhyAddr);  // 从 UB 加载掩码
```
此路径用于 S8S4 立方体乘加，需先将 INT4 weight 反量化为 INT8，再送入立方体核做 `int8 × int8` MMAD。因此多了一步 `Cast<xType, half, CAST_F16_TO_S8_TRAIT>`（FP16→INT8）。

**maskSelect 模式**（`basic_block_vf_nz.h:121-134`）：S8S4 路径的 scale 为 INT8 类型（`antiQuantScaleType`），且一个 group 内 scale 需按 32 元素粒度选择两段。代码先加载两个 scale 寄存器（`Vreg`/`Vreg1`，相距 `ONE_BLK_ELEM_B16=16`），再用从 UB 加载的 `maskSelect` 调用 `Select` 拼接：
```cpp
MicroAPI::DataCopy<antiQuantScaleType, DIST_BLK>(antiQuantScaleVreg,  antiQuantScaleBasePhyAddr);
MicroAPI::DataCopy<antiQuantScaleType, DIST_BLK>(antiQuantScaleVreg1, antiQuantScaleBasePhyAddr + ONE_BLK_ELEM_B16);
MicroAPI::Select(antiQuantScaleVreg, antiQuantScaleVreg, antiQuantScaleVreg1, maskSelect);
```
这是 arch35 中**唯一从 UB 加载掩码寄存器**的场景（其余 `MaskReg` 均由 `CreateMask`/`UpdateMask`/`MaskNot` 生成）。

**计算流程**（`basic_block_vf_nz.h:135-161`）：
1. `DIST_UNPACK4_B8` 加载 INT4 weight
2. `Cast<half, int4x2_t, CAST_S4_TO_F16_TRAIT>` INT4→FP16
3. `Mul` scale（已由 Select 拼接好）
4. `Cast<xType, half, CAST_F16_TO_S8_TRAIT>` FP16→INT8
5. `DIST_PACK_B16` + 6 维 `AddrReg` 存储到 UB

### 7.3 MX 格式反量化（`basic_block_vf_mx.h`）

MX（Microscaling）使用 **FP4 weight + E8M0 scale**，需特殊处理。

#### 7.3.1 E8M0 Scale 转换（`MxScaleVf`）

**寄存器声明**（`basic_block_vf_mx.h:75-79`）：
```cpp
RegTensor<uint8_t>& antiQuantScaleE8m0Vreg0;
RegTensor<uint8_t>& antiQuantScaleE8m0Vreg1;
RegTensor<xType>& antiQuantScaleF16Vreg0;
RegTensor<xType>& antiQuantScaleF16Vreg1;
MicroAPI::MaskReg& maskAll;
RegTensor<uint8_t> zeroVreg;
```

**E8M0→BF16/FP16 转换流程**（`basic_block_vf_mx.h:80-112`）：
1. `Duplicate(zeroVreg, 0)` 生成全 0 寄存器
2. `Interleave(e8m0vreg0, e8m0vreg1, zeroVreg, e8m0vreg0)`：将 E8M0（8bit）与 0 交织，得到 `{s1, 0, s2, 0, ...}` 的 16bit 排列
3. `ShiftRights(bf16vreg, e8m0vreg, SHIFT_FOR_BF16=1)`：逻辑右移 1 位，得到 BF16 `{S1, S2, ...}`
4. 若需 FP16：再 `Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>`

#### 7.3.2 FP4 Weight 反量化（`CastFp4ToF16`）

**寄存器声明**（`basic_block_vf_mx.h:116`）：
```cpp
RegTensor<xType>& f16Vreg;
RegTensor<wType>& fp4Vreg;
MicroAPI::MaskReg& maskAll;
```

**FP4→FP16/BF16 转换**（`basic_block_vf_mx.h:118-135`）：
```cpp
if constexpr (!IsSameType<typename MicroAPI::TypeGet<xType>::T, vector_f16>::value) {
    RegTensor<bfloat16_t> weightBF16Vreg0;
    MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(weightBF16Vreg0, fp4Vreg, maskAll);
    MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(f16Vreg, weightBF16Vreg0, maskAll);
} else {
    MicroAPI::Cast<xType, wType, CAST_FP4_TO_BF16_TRAIT>(f16Vreg, fp4Vreg, maskAll);  // 直接 BF16
}
```

---

## 8. Y 输出反量化的寄存器使用（`anti_quant_y_vf.h`）

当立方体输出为 INT32（S8S4 路径），需在矢量核对 Y 做反量化：`y = y_int32 * cScale * kScale + bias`。

**寄存器声明**（`anti_quant_y_vf.h:52-58`）：
```cpp
RegTensor<int32_t> yOriginVreg;
RegTensor<float> yVreg;
RegTensor<float> antiQuantCScaleVreg;
RegTensor<float> antiQuantKScaleVreg;
RegTensor<float> biasVreg;
RegTensor<yType> yF16Vreg;
MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();
```

**计算流程**（`anti_quant_y_vf.h:78-88`）：
```cpp
MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);   // int32 → fp32
MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                          // * cScale (per-channel)
MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                          // * kScale (per-token, 广播)
if constexpr (hasBias) {
    MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll);                                 // + bias
}
MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);                // fp32 → fp16
MicroAPI::DataCopy<yType, MicroAPI::StoreDist::DIST_PACK_B32>(...);                 // 存储到 GM
```

**注意**：`antiQuantKScaleVreg` 通过 `DIST_BRC_B32` 加载（8 个 FP32 广播到 256B），因为 kScale 是 per-token 标量。

---

## 9. 寄存器数量与分配策略

### 9.1 各微核的寄存器用量

| 微核函数 | RegTensor 数 | MaskReg 数 | AddrReg 数 | 说明 |
|---|---|---|---|---|
| `AntiQuantComputeKNGroupWeightNz`（尾块路径） | 3（wNzF16Part0, scale, offset）+ 1（wNz4BitPart0） | 1（preg） | 1-3（aregScale/WeightIn/WeightOut） | A16W4 NZ |
| `AntiQuantComputeKNGroupWeightNz`（主路径） | 3（wNzF16, scale, offset）+ 1（wNz4Bit） | 1（preg） | 3 | A16W4 NZ |
| `AntiquantW8PerGroupNK` | 4（offset, scale, weightIn, weightOut） | 1（maskWeight） | 2 | A16W8 ND |
| `AntiquantPerGroupKN` | 4（offset, scale, weightIn, weightOut） | 1（maskWeight） | 2 | A16W4/W8 ND |
| `AntiquantW4Pergroup32NK` | 8（offset0/1, scale0/1, weightB4Vl0/1, weightB16Vl0/1） | 3（maskRegB4, maskRegB16, maskWeight/1） | 2 | group=32，双路并行 |
| `AntiquantW4Pergroup64NK` | 7（oriOffset00/01, offset0, oriScale00/01, scale0, weight0B4/B16） | 3（maskRegB4, maskWeight, maskRegSelect） | 2 | group=64，Select 拼接 |
| `AntiquantW4Pergroup128NK` | 4（offset, scale, weightB4, weightB16） | 2（maskAll, maskWeight） | 2 | group=128 |
| `AntiquantW4Pergroup256NK` | 6（offset, scale, weightB4/1B4, weightB16/1B16） | 3（maskAll, maskWeight/1） | 2 | group=256，双路并行 |
| `AntiquantW4PergroupGt128NKCase1/2` | 4（offset, scale, weightB4, weightB16） | 3（maskAll, maskGrpMod128, maskRemainGrpMod128） | 0 | group>128 通用 |
| `AntiquantW4Pergroup32OddNK` | 6（offsetOdd/Even, scaleOdd/Even, weightB4, weightB16） | 4（maskAll, maskWeightBorder, maskWeightOdd/Even） | 2 | 跨 group 边界 |
| `AntiQuantFP8NdNkVf` | 9（scale, offset, f8vreg0/1, f16vreg0/2, f32vreg0-3） | 1（maskAll） | 0 | FP8 ND NK |
| `AntiQuantFP8NdKnVf` | 10（多一组 scale1/offset1） | 1（maskAll） | 0 | FP8 ND KN |
| `AntiQuantB8CommonNdNk` | 8（scale, offset, s8vreg0/1, fp16vreg0/1, f16vreg0/1） | 1（maskAll） | 0 | INT8 ND NK 双路 |
| `AntiQuantB8CommonNdKn` | 10（多 scale1/offset1） | 1（maskAll） | 0 | INT8 ND KN 双路 |
| `AntiQuantInt4NdNk` | 6（scale, offset, s4vreg0/1, f16vreg0/1） | 1（maskAll） | 0 | INT4 ND NK 双路 |
| `AntiQuantInt4NdKn` | 8（多 scale1/offset1） | 1（maskAll） | 0 | INT4 ND KN 双路 |
| `AntiQuantInt4NzKnVf` | 4（scale, offset, weightS4, weightF16） | 1（maskAll） | 1（可选 useVag） | INT4 NZ |
| `AntiQuantS8S4NzKnGroupVf` | 5（scale, scale1, weightS4, weightF16, weightS8） | 2（maskAll, maskSelect） | 1（6 维 areg） | S8S4 NZ |
| `MxScaleVf` | 5（e8m0vreg0/1, f16vreg0/1, zeroVreg） | 1（maskAll） | 0 | MX scale |
| `MxNkWeightVf`/`MxKnWeightVf` | 6（scaleF16 0/1, fp4vreg0/1, f16vreg0/1） | 1（maskAll） | 0 | MX FP4 weight |
| `AntiQuantFp4NzKnVf` | 3（scale, weightFp4, weightF16） | 1（maskAll） | 2（6 维 areg） | FP4 NZ |
| `AntiQuantYB32` | 6（yOrigin, y, cScale, kScale, bias, yF16） | 2（maskAll, yResultMask） | 0 | Y 输出反量化 |

### 9.2 编译期缓冲与寄存器协作

寄存器与 UB 多缓冲配合实现流水线（`reg_base_common.h:411-431`）：

```cpp
LocalTensor<wType> weightInUb_;       // UB 输入缓冲（反量化前 weight）
LocalTensor<xType> weightOutUb_;      // UB 输出缓冲（反量化后 weight）
LocalTensor<xType> scaleInUb_;        // UB scale 缓冲
LocalTensor<xType> offsetInUb_;       // UB offset 缓冲

__local_mem__ int8_t* weightInUbBaseAddr_;   // 直接物理地址，传给寄存器搬运
__local_mem__ xType* scaleBaseAddr1_;
__local_mem__ xType* offsetBaseAddr1_;
__local_mem__ xType* weightOutUbAddr_;
```

**ping-pong 缓冲与寄存器映射**（`reg_base_common.h:1477-1490`）：
```cpp
weightInUbBaseAddr_ = (__local_mem__ int8_t*)weightInUb_[weightInUbOffset].GetPhyAddr();
scaleBaseAddr1_ = (__local_mem__ xType*)scaleInUb_[scaleUbOffset].GetPhyAddr();
weightOutUbAddr_ = (__local_mem__ xType*)weightOutUb_[weightOutUbOffset].GetPhyAddr();
```
`ubInBufIdx_`/`ubOutBufIdx_` 控制当前使用的 buffer 索引，寄存器从对应物理地址加载/存储。

### 9.3 UB 布局与寄存器搬运的 bank 冲突规避

**ND 格式（vsstb 指令）**（`reg_base_common.h:1520-1528`）：
```cpp
params.srcStride = 1 + CeilAlign(bubNLen, BLOCK_CUBE) - bubNLen;  // +1 解决 bank 冲突
params.dstStride = CeilAlign(nBL1Len_, BLOCK_CUBE) - bubNLen;
```

**NZ 格式**（`reg_base_common.h:1568-1572`）：
```cpp
params.srcStride = (bubpingpong_ - 1) * BLOCK_NUM_REG;  // 4 buffer 时每 256B 跳 1024B
params.dstStride = 0;                                    // dst 连续
```

---

## 10. 跨核同步与寄存器可见性

寄存器是**核内私有**的，跨核数据交换通过 UB/L1 + 事件同步完成。

### 10.1 AIV↔AIC 同步（`reg_base_common.h:225-284`）

```cpp
// AIV 通知 AIC：weight tile 已就绪
__aicore__ inline void NotifyCube() { CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(1); }

// AIC 等待 AIV：weight tile 可用
__aicore__ inline void WaitForVector(uint64_t bL1BufIdx) {
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // pong
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                // ping
}

// AIC 通知 AIV：weight tile 已消费
__aicore__ inline void NotifyVector(uint64_t bL1BufIdx) {
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
}

// AIV 等待 AIC：weight tile 已消费
__aicore__ inline void WaitForCube() { CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG); }
```

### 10.2 管道内同步（寄存器与 MTE2/MTE3）

寄存器计算前需等待 MTE2（UB 加载完成），计算后需通知 MTE3（可写回 L1）：

```cpp
// 等待 UB 输入数据就绪
WaitFlag<HardEvent::MTE2_V>(ubInBufIdx_);
// 等待 UB 输出缓冲可写（上一轮已写回）
WaitFlag<HardEvent::MTE3_V>(ubOutBufIdx_);

AntiQuantCompute(bubKOffset, bubNLen, bubKLen);  // 寄存器计算

// 通知 MTE3 可以写回 L1
SetFlag<HardEvent::V_MTE3>(ubOutBufIdx_);
// 通知 MTE2 可以复用输入缓冲
SetFlag<HardEvent::V_MTE2>(ubInBufIdx_);
```

**HardEvent 类型**（见 `reg_base_common.h:1586-1590`）：
- `MTE2_V`：MTE2→V，UB 加载完成，寄存器可读
- `V_MTE3`：V→MTE3，寄存器计算完成，可写回 L1
- `V_MTE2`：V→MTE2，寄存器已读完，输入缓冲可复用
- `MTE3_V`：MTE3→V，输出缓冲已写回，可复用

---

## 11. 寄存器使用模式总结

### 11.1 通用反量化模式

```
┌─────────────────────────────────────────────────────────────────┐
│  for each (n, k, group) tile:                                   │
│    1. DataCopy(scale,   UB, DIST_BRC_B16 / DIST_BLK)  ← 广播   │
│    2. DataCopy(offset,  UB, DIST_BRC_B16 / DIST_BLK)  ← 广播   │
│    3. DataCopy(weight,  UB, DIST_UNPACK_B8 / DIST_UNPACK4_B8)  │
│    4. Cast(weightF16, weightLowBit, castTrait)                  │
│    5. Add(weightF16, weightF16, offset)           ← 可选       │
│    6. Mul(weightF16, weightF16, scale)                          │
│    7. DataCopy(UB, weightF16, DATA_BLOCK_COPY / DIST_NORM_B16)  │
└─────────────────────────────────────────────────────────────────┘
```

### 11.2 双路并行模式（group_size=32/256）

```
┌─────────────────────────────────────────────────────────────────┐
│  通过 Interleave 或双 DataCopy 将数据分为两路:                   │
│    路 A: weightB4Vl0 → Cast → Add(offset0) → Mul(scale0) → Store│
│    路 B: weightB4Vl1 → Cast → Add(offset1) → Mul(scale1) → Store│
│  两路使用不同的 scale/offset 寄存器，并行处理 2×128=256 个元素  │
└─────────────────────────────────────────────────────────────────┘
```

### 11.3 间接 Cast 模式（FP8/FP4 → FP16 via FP32/BF16）

```
FP8  → FP32 (拆偶/奇位) → FP16 (合并偶/奇位) → Add/Mul
FP4  → BF16 → FP16 (当 xType=FP16) → Add/Mul
INT8 → FP16 → BF16 (当 xType=BF16) → Add/Mul
E8M0 → Interleave+ShiftRight → BF16 → FP16 (当 xType=FP16)
```

### 11.4 尾块处理模式

通过 `UpdateMask` 动态调整掩码，处理不足 128 元素的尾块：
```cpp
maskWeightValue = param.groupTail;  // 尾块实际元素数
maskWeight = MicroAPI::UpdateMask<XType>(maskWeightValue);
// 后续 Cast/Add/Mul/DataCopy 均使用此 mask
```

---

## 12. 文件索引

| 文件 | 主要寄存器用途 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | A16W4-NZ/ND、A16W8-ND PerGroup 反量化主逻辑，含 `AntiQuantComputeKNGroupWeightNz`、`AntiQuantComputeKNPerGroup`、`AntiquantComputeW4NKPerGroup`、`AntiquantComputeW8NKPerGroup` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h` | PerGroup 反量化微核：`AntiquantW8PerGroupNK`、`AntiquantPerGroupKN`、`AntiquantW4Pergroup32/64/128/256NK`、`AntiquantW4PergroupGt128NKCase1/2`、`AntiquantW4Pergroup32OddNK` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h` | RegBase kernel 入口（`Process`），驱动 AL1/BL1/Bias 多缓冲与寄存器计算交替 |
| `op_kernel/arch35/n_first/basic_block_vf_nd.h` | ND 格式反量化微核：FP8 NK/KN、INT8 NK/KN（`AntiQuantB8CommonNdNk/NdKn`）、INT4 NK/KN（`AntiQuantInt4NdNk/NdKn`） |
| `op_kernel/arch35/n_first/basic_block_vf_nz.h` | NZ 格式反量化微核：INT4 NZ KN、INT8 S8S4 NZ KN Group（含 `maskSelect` 从 UB 加载） |
| `op_kernel/arch35/n_first/basic_block_vf_mx.h` | MX 格式反量化微核：`MxScaleVf`（E8M0→BF16/FP16，含 `Interleave`+`ShiftRights`）、`CastFp4ToF16`、FP4 ND/NZ |
| `op_kernel/arch35/n_first/basic_block_config.h` | BasicBlock 常量与 UB 缓冲配置（`WEIGHT_F16_UB_NZ_STRIDE=65`、`SHIFT_FOR_BF16=1`、`WqmmConfig`、`VecAntiQuantConfig`、各格式 `UbBufferInfo`） |
| `op_kernel/arch35/n_first/anti_quant_y_vf.h` | Y 输出反量化微核：`AntiQuantYB32`（INT32→FP16/BF16） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | BasicBlock 矢量引擎封装，协调 UB 多缓冲与 VF 微核调用 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | BasicBlock 立方体引擎封装（MatmulImpl），不直接使用矢量寄存器 |
| `op_kernel/arch35/tool_arch35.h` | arch35 公共常量与工具函数（`VECTOR_REG_WIDTH`、`BLOCK_CUBE`、同步标志等） |

---

## 13. 总结

arch35 的寄存器体系围绕 **MicroAPI** 构建，核心要点：

1. **三类寄存器**：`RegTensor<T>`（矢量计算）、`MaskReg`（尾块控制）、`AddrReg`（VAG 寻址，支持 2~6 维地址合成）。
2. **256B 寄存器宽度**：B16 下 128 元素，B8 下 256 元素，FP32 下 64 元素。
3. **数据搬运模式**：`DIST_BRC_B16`（广播）、`DIST_UNPACK4_B8`（4bit 解包）、`DIST_E2B_B16`（元素扩展）、`DIST_US_B8`（2 倍上采样）、`DATA_BLOCK_COPY`（块拷贝+地址自增）、`DIST_PACK_B16`（B16 打包存储）等，每种模式对应特定硬件指令。
4. **CastTrait 驱动的类型转换**：通过 `RegLayout`（ZERO/ONE/TWO）控制源数据抽取位置，实现 FP8/FP4 的奇偶位分离转换。
5. **寄存器级重排指令**：`Interleave`（交织拆双路）、`Select`（掩码选择拼接）、`Or`（按位或合并）、`ShiftRights`（右移）、`MaskNot`（掩码取反）、`Duplicate`（标量广播）、`Adds`（标量加），配合 `__VEC_SCOPE__` 作用域管理寄存器生命周期。
6. **双路并行**：group_size=32/256 场景通过 `Interleave`/`Select`/双 `DataCopy` 将数据分两路并行处理，提升寄存器利用率。
7. **间接转换路径**：FP8→FP32→FP16、FP4→BF16→FP16、INT8→FP16→BF16、E8M0→BF16→FP16，通过中间类型规避硬件不支持直接转换的限制。
8. **per-tensor 优化**：`PER_TENSOR` 量化时用 `Duplicate`/`Adds` 直接以标量参与运算，省去 scale/offset 的 UB 加载。
9. **bank 冲突规避**：NZ 格式通过 `dataBlockStride = CeilAlign(n, 16) + 1`（BasicBlock ND 路径为 `WEIGHT_F16_UB_NZ_STRIDE=65`）、ND 格式通过 `srcStride` 加 1 避免写 UB 时的 bank 冲突。
10. **ping-pong 缓冲与寄存器协作**：UB 多缓冲（2/4 buffer）与寄存器通过 `HardEvent` 同步，实现 MTE2→V→MTE3 流水线。
11. **跨核同步**：寄存器核内私有，跨核数据交换通过 `CrossCoreSetFlag`/`CrossCoreWaitFlag` + UB/L1 完成。
12. **特殊掩码来源**：S8S4 NZ 路径的 `maskSelect` 是唯一从 UB 加载的 `MaskReg`，用于 `Select` 拼接两段 INT8 scale。
