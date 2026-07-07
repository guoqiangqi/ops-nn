# arch35 VF 向量函数（Vector Function）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上的**VF 向量函数（Vector Function，简称 VF 微核）**体系，包括 VF 的编程模型（MicroAPI）、VF 微核调用机制（`VF_CALL` / `__VEC_SCOPE__`）、寄存器抽象（`RegTensor` / `MaskReg` / `AddrReg`）、数据搬运模式（`LoadDist` / `StoreDist`）、`CastTrait` 类型转换体系、数据重排指令（`Interleave` / `Select` / `Or` / `ShiftRights`）、掩码处理、VAG 多维寻址、各 weight 数据类型（INT8 / INT4 / FP8 / FP4）与反量化粒度（PerTensor / PerChannel / PerGroup / MX）下的 VF 微核实现、RegBase 与 BasicBlock 两条路径的 VF 微核全索引，以及 VF 在 AIV 三管道流水中的性能优化技术。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`：RegBase 路径 PerGroup 反量化 VF 微核（`AntiquantW8PerGroupNK`、`AntiquantPerGroupKN`、`AntiquantW4Pergroup32/64/128/256NK`、`AntiquantW4PergroupGt128NKCase1/2`、`AntiquantW4Pergroup32OddNK`），`RegTensorActualT`、`castTraitNorm`、`castTraitF162Bf16`、`ParamsW8NK` / `ParamsKN` / `ParamsGroupSize*` 参数结构
> - `op_kernel/arch35/n_first/basic_block_vf_nd.h`：BasicBlock ND 格式反量化 VF 微核（`AntiQuantFP8NdNk/NdKnVf`、`AntiQuantB8CommonNdNk/NdKn`、`AntiQuantInt4NdNk/NdKn`、`CastS8RegTensorToF16RegTensor`、`AddMulWeightF16RegTensorNdKn/NdNk`、`WeightF16NdRegTensorToNzUb`、`NdNkLoadScaleOffset`、`NdKnLoadScaleOffset`）
> - `op_kernel/arch35/n_first/basic_block_vf_nz.h`：BasicBlock NZ 格式反量化 VF 微核（`AntiQuantInt4NzKnVf`、`AntiQuantS8S4NzKnGroupVf`，`CAST_S4_TO_F16_TRAIT`、`CAST_F16_TO_S8_TRAIT`，`Int4NzParams` 参数结构）
> - `op_kernel/arch35/n_first/basic_block_vf_mx.h`：MX（FP4+E8M0）反量化 VF 微核（`MxScaleVf`、`CastFp4ToF16`、`MxNkScaleVf`、`MxKnScaleVf`、`MxNkWeightVf`、`MxKnWeightVf`、`AntiQuantFp4NzKnVf`，`CAST_FP4_TO_BF16_TRAIT`、`CAST_BF16_TO_FP16_TRAIT`，`MxFp4NdScaleParams` / `MxFp4NdWeightParams` / `Fp4NzParams` 参数结构）
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：Y 输出反量化 VF 微核（`AntiQuantYB32`，`C32_TO_FP32_TRAIT`、`FP32_TO_F16`，`LocalAddressYParam` 参数结构）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：BasicBlock AIV 反量化驱动类 `BasicBlockLibVectorAntiQuantCompute`（`WeightAntiQuantCompute`、`AntiQuantProcess`、`AntiQuantProcessNd/Nz/NdMx/NzMx`、`CalLocalAddrForVf`、`CalInt4NzKnLocalAddrForVf`、`MxScaleProcess`、`AntiQuantYWithKc`）
> - `op_kernel/arch35/n_first/basic_block_config.h`：`WqmmConfig`、`VecAntiQuantConfig`、`VfConfig`、`UbBufferInfo`、`GetBufferConfig` 5 种、`GetVfConfig`、`WEIGHT_F16_UB_NZ_STRIDE = 65`、`SHIFT_FOR_BF16 = 1`
> - `op_kernel/arch35/tool_arch35.h`：`VECTOR_REG_WIDTH`、`VEC_MAX_ELEM_B16`、`MX_GROUPSIZE`、`C0_SIZE_B8`、`FP32_BLOCK_SIZE`、`CeilAlign/CeilDiv`、同步常量
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径反量化驱动（`AntiQuantCompute`、`AntiQuantComputeKNGroupWeightNz`、`AntiquantComputeW4/W8NKPerGroup`、`VectorRegCompute`、`BL1Process*`）

---

## 1. 概述

### 1.1 VF 向量函数的定义

在 arch35 的矢量核（AIV）上，**VF 向量函数（Vector Function）**是指以 `__aicore__ inline` 修饰、通过 `AscendC::MicroAPI` 寄存器级指令编写的**反量化微核函数**。这些函数在 AIV 的 V 管道（Vector Pipe）中执行，负责将低比特 weight（INT8/INT4/FP8/FP4）反量化为高精度浮点（FP16/BF16），是算子矢量核反量化路径（`WQBMMV2_ALGO_VECTOR_ANTIQUANT`）的核心计算单元。

VF 微核的命名约定为 `*Vf` 或 `Antiquant*NK/KN`，统一通过 `AscendC::VF_CALL<Microkernel>(params)` 调用，函数签名以 `Params*` 结构体接收所有计算参数（地址、stride、循环次数、mask 值等），实现参数与逻辑解耦。

### 1.2 VF 在算子中的位置

```
GM(weight 低比特, scale, offset)
   │  AIV MTE2 管道 (DataCopyPad2D)
   ▼
AIV UB (weightInputLowBitUb / antiQuantScaleUb / antiQuantOffsetUb)
   │  AIV V 管道 ── 【VF 向量函数在此执行】
   │     ┌──────────────────────────────────────────┐
   │     │  DataCopy(UB → RegTensor)                 │
   │     │  Cast(低比特 → FP16/BF16)                 │
   │     │  Add(offset)  [可选]                      │
   │     │  Mul(scale)                               │
   │     │  DataCopy(RegTensor → UB)                 │
   │     └──────────────────────────────────────────┘
   ▼
AIV UB (highBitDataUb，FP16/BF16 反量化结果)
   │  AIV MTE3 管道 (DataCopy)
   ▼
L1 ──MTE1──▶ L0B(FP16) ──MMAD──▶ L0C(FP32) ──FIXP──▶ GM(y)
```

VF 微核的职责是 **UB→寄存器→UB** 的反量化计算，不涉及 GM 访问与 L1 搬运（由 MTE2/MTE3 管道承担）。

### 1.3 VF 微核的分类

arch35 的 VF 微核按路径、格式、数据类型、反量化粒度分为 **4 大类、24+ 个微核/辅助函数**：

| 路径 | 文件 | 格式 | 微核数量 | 核心职责 |
|---|---|---|---|---|
| **RegBase** | `weight_quant_batch_matmul_v2_vf.h` | ND | 9 | PerGroup 反量化（W8/W4，group 32/64/128/256/>128/odd） |
| **BasicBlock ND** | `n_first/basic_block_vf_nd.h` | ND | 12（含 FP8 Load/Store 辅助函数） | PerTensor/Channel/Group 反量化（FP8/INT8/INT4 NK/KN） |
| **BasicBlock NZ** | `n_first/basic_block_vf_nz.h` | NZ | 2 | INT4 NZ + S8S4 两步 cast |
| **BasicBlock MX** | `n_first/basic_block_vf_mx.h` | ND/NZ | 7 | MX（FP4+E8M0）scale 转换 + weight 反量化 |
| **Y 反量化** | `n_first/anti_quant_y_vf.h` | — | 1 | VCV 路径 L0C INT32→FP16/BF16 |

---

## 2. VF 编程模型（MicroAPI）

### 2.1 MicroAPI 命名空间

所有 VF 微核通过 `AscendC::MicroAPI`（别名 `MicroAPI`）命名空间暴露的寄存器级 API 编写：

```cpp
namespace MicroAPI = AscendC::MicroAPI;
```

MicroAPI 提供：
- **寄存器类型**：`RegTensor<T>`、`MaskReg`、`AddrReg`
- **数据搬运**：`DataCopy`（支持多种 `LoadDist` / `StoreDist` 模式）
- **计算指令**：`Cast`、`Add` / `Adds`、`Mul`、`Sub` / `Subs`、`Or`、`And`
- **数据重排**：`Interleave`、`Select`、`ShiftRights`、`MaskNot`
- **掩码管理**：`CreateMask`、`UpdateMask`
- **标量操作**：`Duplicate`（标量广播填寄存器）
- **地址生成**：`CreateAddrReg`（VAG 多维寻址）

### 2.2 三类寄存器抽象

| 寄存器 | 类型 | 宽度 | 用途 |
|---|---|---|---|
| `RegTensor<T>` | 数据寄存器 | 256B（`VECTOR_REG_WIDTH`） | 承载计算数据 |
| `MaskReg` | 掩码寄存器 | — | 控制逐元素运算有效位 |
| `AddrReg` | 地址寄存器 | — | `DataCopy` 的 VAG 多维寻址 |

**`RegTensor<T>` 容量**：

| 数据类型 `T` | 单寄存器元素数 | 计算 |
|---|---|---|
| `half` / `bfloat16_t` | 128 | `VECTOR_REG_WIDTH / sizeof(half) = 256/2` |
| `int8_t` / `int4x2_t` | 256 | `VECTOR_REG_WIDTH / 1` |
| `float` / `int32_t` | 64 | `VECTOR_REG_WIDTH / 4` |
| `uint8_t` | 256 | `VECTOR_REG_WIDTH / 1` |
| `uint16_t` | 128 | `VECTOR_REG_WIDTH / 2` |

**关键常量**（`tool_arch35.h:42-51`、`basic_block_config.h:29-30`）：

```cpp
static constexpr uint64_t VECTOR_REG_WIDTH = 256;                    // 矢量寄存器宽度（字节）
static constexpr uint64_t VEC_MAX_ELEM_B16 = VECTOR_REG_WIDTH / sizeof(half);  // = 128
static constexpr uint64_t MX_GROUPSIZE = 32;                          // MX 分组大小
static constexpr uint32_t C0_SIZE_B8 = 32;                            // int8 立方体路径 C0
static constexpr uint32_t FP32_BLOCK_SIZE = 8;                        // FP32 的 32B block 元素数
static constexpr uint16_t WEIGHT_F16_UB_NZ_STRIDE = 65;               // ND→NZ 转换的 dataBlockStride
static constexpr int16_t SHIFT_FOR_BF16 = 1;                          // E8M0→BF16 右移位数
```

### 2.3 `RegTensorActualT` 类型萃取

INT4 在硬件上以 `int4x2_t`（1 字节存 2 个 4-bit 元素）形式存储，需通过 `RegTensorActualT` 模板将 `int4b_t` 映射为 `int4x2_t`（`vf.h:29-36`）：

```cpp
template <typename TIN>
struct RegTensorActualT {
    using T = TIN;                    // 默认透传
};
template <>
struct RegTensorActualT<AscendC::int4b_t> {
    using T = int4x2_t;               // int4b_t → int4x2_t
};
```

使用方式：`MicroAPI::RegTensor<typename RegTensorActualT<WType>::T> weightIn;`，确保 INT4 weight 以 `int4x2_t` 类型加载到寄存器。

### 2.4 `__local_mem__` 地址限定符

VF 微核的参数结构中，所有 UB 地址均使用 `__local_mem__` 限定符（`vf.h:64-72`），表示指向 AIV 的 Unified Buffer：

```cpp
template <typename XType>
struct ParamsW8NK {
    uint32_t groupNum;
    uint32_t groupSize;
    // ...
    __local_mem__ XType* offsetBaseAddr;
    __local_mem__ XType* scaleBaseAddr;
    __local_mem__ int8_t* weightInBaseAddr;
    __local_mem__ XType* weightOutBaseAddr;
};
```

---

## 3. VF 微核调用机制

### 3.1 `AscendC::VF_CALL` 调用

VF 微核通过 `AscendC::VF_CALL<Microkernel>(params)` 调用（`vec_compute.h:761`、`reg_base_common.h:1192`）：

```cpp
// BasicBlock 路径调用示例（vec_compute.h:831-834）
AscendC::VF_CALL<AntiQuantB8CommonNdNk<xType, wType, wqmmConfig, vecConfig>>(
    addressParam.antiQuantScaleBasePhyAddr,
    addressParam.antiQuantOffsetBasePhyAddr,
    addressParam.weightLowBitPhyAddr0,
    addressParam.weightF16PhyAddr0,
    scaleValue_, offsetValue_, vfExternalRealLen);

// RegBase 路径调用示例（reg_base_common.h:1192）
AscendC::VF_CALL<AntiquantPerGroupKN<XType, WType, hasAntiquantOffset>>(param);
```

`VF_CALL` 是 arch35 编译器提供的微核调用原语，作用：
1. 将微核函数标记为 V 管道计算单元，编译器据此进行 V 管道指令调度；
2. 确保微核内的 `RegTensor` 声明与 `MicroAPI` 指令正确 lowering 到硬件；
3. 支持微核的模板参数在编译期特化。

### 3.2 `__aicore__ inline` 修饰

所有 VF 微核均以 `__aicore__ inline` 修饰（`vf.h:257`、`basic_block_vf_nd.h:105`）：

```cpp
template <typename XType, typename WType, bool hasAntiquantOffset>
__aicore__ inline void AntiquantW8PerGroupNK(ParamsW8NK<XType>& param)
```

- `__aicore__`：标记为 AI Core 内核函数，运行在 NPU 上
- `inline`：内联展开，避免函数调用开销

### 3.3 `__VEC_SCOPE__` 作用域标记

部分 VF 微核使用 `__VEC_SCOPE__` 包裹寄存器声明与计算逻辑（`basic_block_vf_nd.h:376`、`anti_quant_y_vf.h:50`）：

```cpp
__VEC_SCOPE__
{
    RegTensor<xType> antiQuantScaleVreg;
    RegTensor<wType> weightS8Vreg0;
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    // ... Cast / Add / Mul / DataCopy ...
}   // 作用域结束，寄存器释放
```

作用：
1. 告知编译器该作用域内为矢量计算（V pipe），便于寄存器分配与流水线调度；
2. 限制 `RegTensor<T>` 等矢量资源的生命周期，作用域结束时自动释放寄存器；
3. 与 `VF_CALL` 配合时，`VF_CALL` 调用的微核内部隐含 V pipe 语义，可不显式使用 `__VEC_SCOPE__`；而直接内联的微核（如 `AntiQuantB8CommonNdKn`）需显式标注。

> **何时用 `VF_CALL` vs 直接调用**：
> - `VF_CALL`：微核为独立的 `__aicore__ inline` 函数，通过 `VF_CALL` 调用，适用于 RegBase 路径的 PerGroup 微核与 BasicBlock 路径的 FP8/MX 微核。
> - 直接调用 + `__VEC_SCOPE__`：微核为内联函数，在调用处直接展开并用 `__VEC_SCOPE__` 标注，适用于 BasicBlock 路径的 INT8/INT4 ND 微核（`AntiQuantB8CommonNdKn/NdNk`、`AntiQuantInt4NdKn/NdNk`）。

---

## 4. 反量化三步计算范式

### 4.1 统一计算公式

所有 VF 微核（MX 除外）统一遵循三步反量化（`vf.h:284-297`、`basic_block_vf_nd.h:271-290`）：

```cpp
// 1) 低比特 → FP16/BF16
MicroAPI::Cast<XType, typename RegTensorActualT<WType>::T, castTraitNorm>(weightOut, weightIn, maskWeight);

// 2) + offset（可选）
if constexpr (hasAntiquantOffset) {
    MicroAPI::Add(weightOut, weightOut, offset, maskWeight);
}

// 3) × scale
MicroAPI::Mul(weightOut, weightOut, scale, maskWeight);
```

MX 例外：无 offset，公式为 `w_fp16 = cast(FP4) * cast(E8M0)`。

### 4.2 PerTensor 的标量优化

PerTensor 量化时，scale/offset 为标量，使用 `Duplicate` / `Adds` 直接以标量参与运算，省去 UB 加载（`basic_block_vf_nd.h:84`、`335`）：

```cpp
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    MicroAPI::Duplicate(antiQuantScaleVreg, calculateParam.scaleValue);  // 标量 → reg
    MicroAPI::Adds(weightF16Vreg, weightF16Vreg, calculateParam.offsetValue, maskAll);  // 标量加
} else {
    MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_BRC_B16>(antiQuantScaleVreg, ... + nIdx);  // 广播加载
    MicroAPI::Add(weightF16Vreg, weightF16Vreg, antiQuantOffsetVreg, maskAll);  // 寄存器加
}
```

### 4.3 双路并行模式

部分 VF 微核采用**双路并行**，将 256 个元素分成两路各 128 个，使用独立寄存器并行处理（`vf.h:450-555`、`basic_block_vf_nd.h:108-153`）：

```
路 A: weightVreg0 → Cast → Add(offset0) → Mul(scale0) → Store
路 B: weightVreg1 → Cast → Add(offset1) → Mul(scale1) → Store
```

双路并行的实现方式：
- **group=32**：`Interleave` 拆分 scale（`vf.h:490`）
- **group=64**：`Select` 拼接 scale（`vf.h:596-600`）
- **group=256**：双 `DataCopy` 加载 weight（`vf.h:716-719`）
- **FP8 ND**：双 `DataCopy` 加载 weight + 奇偶拆分（`basic_block_vf_nd.h:98-101`）
- **INT8/INT4 ND**：双 `DataCopy` 加载 weight（`basic_block_vf_nd.h:399-402`）

---

## 5. RegBase 路径 VF 微核（`vf.h`）

RegBase 路径的 VF 微核**仅处理 PerGroup**，共 9 个，按 groupSize 与 dtype 分派。通过 `AscendC::VF_CALL<Microkernel>(param)` 调用。

### 5.1 参数结构

RegBase VF 微核使用 `Params*` 结构体接收参数，按 groupSize 分为多种（`vf.h:46-255`）：

| 参数结构 | 适用微核 | 关键字段 |
|---|---|---|
| `ParamsW8NK<XType>` | `AntiquantW8PerGroupNK` | `groupNum`、`groupSize`、`groupTail`、`vlNum`、`nBub`、`kBubWTypeAlign`、`scaleNStride`、`weightOutFixStride` |
| `ParamsKN<XType>` | `AntiquantPerGroupKN` | `kBub`、`nBub`、`nBubXTypeAlign`、`groupSize`、`groupNum`、`nLoop`、`wNStride`、`wKStride`、`wGroupStride` |
| `ParamsGroupSize32<XType,WType>` | `AntiquantW4Pergroup32NK` | `maskWeight`、`maskWeight1`、`outerExtend`、`innerExtend`、`outerStrideScale`、`outerStrideWeight` |
| `ParamsGroupSize64<XType,WType>` | `AntiquantW4Pergroup64NK` | `outerExtend`、`innerExtend`、`outerStrideScale`、`outerStrideWeight`、`maskWeight` |
| `ParamsGroupSize128And256<XType,WType>` | `AntiquantW4Pergroup128/256NK` | `maskWeight`、`maskWeight1`、`groupNum`、`bubNLen`、`outerStrideScale`、`outerStrideWeight`、`innerStrideWeight` |
| `ParamsGroupSizeGt128<XType,WType>` | `AntiquantW4PergroupGt128NKCase1/2` | `mainGroupNum`、`mainGroupSize`、`numVLInGroup`、`numVLInRemainGroup`、`resGrpMod128`、`resRemainGrpMod128`、`vlB4SizeInByte` |
| `ParamsGroupSize32OddNK<XType>` | `AntiquantW4Pergroup32OddNK` | `maskWeightOdd`、`maskWeightEven`、`scaleGroupPairStride`、`weightGroupPairStride`、`oddGroupVLNum`、`evenGroupVLNum`、`groupPairNum` |

### 5.2 `AntiquantW8PerGroupNK`（W8 ND 转置，`vf.h:257-343`）

W8（INT8）ND 转置 PerGroup 反量化，groupSize 任意（运行时参数）。

**寄存器声明**：
```cpp
MicroAPI::RegTensor<XType> offset;
MicroAPI::RegTensor<XType> scale;
MicroAPI::RegTensor<typename RegTensorActualT<WType>::T> weightIn;  // int8_t
MicroAPI::RegTensor<XType> weightOut;
uint32_t maskWeightValue;
MicroAPI::MaskReg maskWeight;
```

**计算流程**（每个 group × n × k 三重循环）：
1. `CreateAddrReg` 构建 scale/offset 的二维地址（gIdx, nIdx）
2. `DataCopy<DIST_BRC_B16>` 广播加载 scale/offset（1 标量→128 B16 lane）
3. `CreateAddrReg` 构建 weight 的三维地址（gIdx, nIdx, kIdx）
4. `DataCopy<DIST_UNPACK_B8>` 加载 INT8 weight
5. `Cast` INT8→FP16（或 INT8→FP16→BF16 两步）
6. `Add` offset（可选）
7. `Mul` scale
8. `DataCopy<DATA_BLOCK_COPY, POST_MODE_UPDATE>` 存储并自动更新地址

**INT8→BF16 的两步 cast**（`vf.h:287-292`）：
```cpp
if constexpr (AscendC::IsSameType<XType, half>::value) {
    MicroAPI::Cast<XType, typename RegTensorActualT<WType>::T, castTraitNorm>(weightOut, weightIn, maskWeight);
} else {
    MicroAPI::RegTensor<half> weightF16;
    MicroAPI::Cast<half, typename RegTensorActualT<WType>::T, castTraitNorm>(weightF16, weightIn, maskWeight);
    MicroAPI::Cast<XType, half, castTraitF162Bf16>(weightOut, weightF16, maskWeight);
}
```

### 5.3 `AntiquantPerGroupKN`（W4/W8 ND 非转置，`vf.h:345-442`）

W4/W8 ND 非转置 PerGroup 反量化，groupSize 任意。

**与 NK 的差异**：
- scale/offset 用 `DIST_NORM` 加载（每 lane 对应不同 N，无广播）
- weight 按 `(nIdx, gIdx, kIdx)` 三维寻址
- INT8 用 `DIST_UNPACK_B8`，INT4 用 `DIST_UNPACK4_B8`

### 5.4 W4 PerGroup 微核按 groupSize 分派

> 分派顺序见 `AntiquantComputeW4NKPerGroup`（`reg_base_common.h:1201-1422`）：依次判定 `==32`→`==64`→`==128`→`==256`→`%64>0`(OddNK)→`else`(Gt128)。即 `%64>0` 的 groupSize（如 96/160/200）会优先落入 OddNK，只有 `%64==0` 且 `>128 && ≠256`（如 192）才进 Gt128。

| groupSize | 微核 | 寄存器数 | 关键技巧 |
|---|---|---|---|
| 32 | `AntiquantW4Pergroup32NK` | 8 | `DIST_E2B_B16` scale 广播（8 标量→128 lane）+ `Interleave` 拆双路 |
| 64 | `AntiquantW4Pergroup64NK` | 8 | 两个 `DIST_BRC_B16` scale + `Select`（`MaskPattern::H`）合并 |
| 128 | `AntiquantW4Pergroup128NK` | 4 | 单寄存器，`DIST_BRC_B16` scale 广播 |
| 256 | `AntiquantW4Pergroup256NK` | 6 | 两个 128-元素半块，双输出地址 |
| >128 且 ≠256 且 %64==0 | `AntiquantW4PergroupGt128NKCase1` | 4 | 4 种 `tailInMainGroup × tailInTailGroup` 模板组合（kBub≥gs） |
| >128（kBub<gs） | `AntiquantW4PergroupGt128NKCase2` | 4 | 整个 UB tile 为单个不完整组 |
| %64>0（如 96/160/200） | `AntiquantW4Pergroup32OddNK` | 6 | 奇偶组配对 + 跨界处理，`MaskPattern::Q` + `MaskNot` |

### 5.5 group=32 的 `Interleave` 技巧（`vf.h:480-522`）

`DIST_E2B_B16` 将 8 个 B16 标量各扩展为 16 个，填满 128 lane：
```
SRC: 0 1 2 3 4 5 6 7
DST: 0000000000000000 1111111111111111 ... 7777777777777777
```

`Interleave(scale0, scale1, scale0, scale0)` 将单寄存器拆成双路：
```
scale0 (Interleave 前): 0000...1111...2222...3333...4444...5555...6666...7777...
scale0 (Interleave 后): 0000...1111...2222...3333...   ← 前 8 个 block 的 scale
scale1 (Interleave 后): 4444...5555...6666...7777...   ← 后 8 个 block 的 scale
```

双路 weight 分别用 `scale0`/`scale1` 乘，实现并行。

### 5.6 group=64 的 `Select` 技巧（`vf.h:587-600`）

两个 `DIST_BRC_B16` 加载相邻 scale（相距 2 个元素），`Select` 按 `MaskPattern::H`（低半部分）拼接：

```cpp
MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_BRC_B16>(oriScale00, p.scaleBaseAddr00, aregScale);
MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_BRC_B16>(oriScale01, p.scaleBaseAddr01, aregScale);
MicroAPI::Select(scale0, oriScale00, oriScale01, maskRegSelect);  // 低半选 oriScale00，高半选 oriScale01
```

### 5.7 odd group 的跨边界处理（`vf.h:914-1024`）

`AntiquantW4Pergroup32OddNK` 处理 groupSize 非 64 对齐（如 96）的场景，使用奇偶组配对 + 跨界处理：

- `MaskPattern::Q`（低四分之一有效）+ `MaskNot` 生成跨界掩码（低 32 位为 0，高 96 位为 1）
- 模板参数 `crossBorder` 控制是否跨界，`reusePrevGroup` 控制是否复用上一组 weight
- odd group 处理完后，跨界部分用 even group 的 scale 继续处理

---

## 6. BasicBlock ND 路径 VF 微核（`basic_block_vf_nd.h`）

BasicBlock ND 路径支持 PerTensor/PerChannel/PerGroup 三种粒度，覆盖 FP8/INT8/INT4 三种 dtype。

### 6.1 参数结构

```cpp
template <typename xType, typename wType>
struct LocalAddressParam {
    __local_mem__ xType* antiQuantScaleBasePhyAddr;
    __local_mem__ xType* antiQuantScaleBasePhyAddr1;    // KN 双路第二组
    __local_mem__ xType* antiQuantOffsetBasePhyAddr;
    __local_mem__ xType* antiQuantOffsetBasePhyAddr1;
    __local_mem__ wType* weightLowBitPhyAddr0;
    __local_mem__ wType* weightLowBitPhyAddr1;          // 双路第二组
    __local_mem__ xType* weightF16PhyAddr0;
    __local_mem__ xType* weightF16PhyAddr1;
};

template <typename xType>
struct CalculateParam {
    xType offsetValue;    // PerTensor 标量 offset
    xType scaleValue;     // PerTensor 标量 scale
    uint64_t ubLoop;      // 外轴循环次数
};
```

### 6.2 FP8 ND 反量化（`AntiQuantFP8NdNkVf` / `NdKnVf`，`:104-253`）

FP8（E4M3）→ FP16 无直接 cast 指令，采用**奇偶位置拆分 + `Or` 合并**的间接路径。NK/KN 两个微核均被拆分为若干 `Load*` / `Store*` 子函数，便于寄存器复用与代码复用：
- NK：`AntiQuantFP8NdNkVfLoadScaleOffset`（`:73-89`，scale/offset 加载）、`AntiQuantFP8NdNkVfLoadWeight`（`:91-102`，双路 weight 加载）
- KN：`AntiQuantFP8NdKnVfLoadOffset`（`:157-168`）、`AntiQuantFP8NdKnVfLoadScale`（`:170-185`）、`AntiQuantFP8NdKnVfLoadWeight`（`:187-198`）、`AntiQuantFP8NdKnVfStoreWeight`（`:200-208`）

**寄存器声明**：
```cpp
RegTensor<xType> antiQuantScaleVreg, antiQuantOffsetVreg;
RegTensor<wType> weightF8Vreg0, weightF8Vreg1;
RegTensor<xType> weightF16Vreg0, weightF16Vreg1, weightF16Vreg2, weightF16Vreg3;
RegTensor<float> weightF32Vreg0, weightF32Vreg1, weightF32Vreg2, weightF32Vreg3;
```

**转换流程**（`:120-135`）：
```
FP8 (2 个寄存器: vreg0, vreg1)
   ├─ Cast<FP32, FP8, TRAIT_0>(f32vreg0, f8vreg0)   # 偶数位 (RegLayout::ZERO)
   ├─ Cast<FP32, FP8, TRAIT_2>(f32vreg1, f8vreg0)   # 奇数位 (RegLayout::TWO)
   ├─ Cast<FP32, FP8, TRAIT_0>(f32vreg2, f8vreg1)   # 偶数位
   └─ Cast<FP32, FP8, TRAIT_2>(f32vreg3, f8vreg1)   # 奇数位
       ├─ Cast<FP16, FP32, ODD>(f16vreg0, f32vreg0)
       ├─ Cast<FP16, FP32, EVEN>(f16vreg1, f32vreg1)
       ├─ Cast<FP16, FP32, ODD>(f16vreg2, f32vreg2)
       └─ Cast<FP16, FP32, EVEN>(f16vreg3, f32vreg3)
           ├─ Or(f16vreg0, f16vreg0, f16vreg1)   # 合并偶数+奇数
           └─ Or(f16vreg2, f16vreg2, f16vreg3)   # 合并偶数+奇数
```

`Or` 利用 `ZEROING` 模式下空 lane 为 0 的特性，位或重建满寄存器。

### 6.3 INT8 ND 反量化（`AntiQuantB8CommonNdNk` / `NdKn`，`:364-456`）

通过 `CastS8RegTensorToF16RegTensor` 封装（`:256-268`）：
- FP16 目标：直接 `S8→FP16`
- BF16 目标：两步 `S8→FP16→BF16`（`CAST_RINT` 舍入）

`DIST_UNPACK_B8` 加载（1 字节→1 lane，间隔填 0）。

### 6.4 INT4 ND 反量化（`AntiQuantInt4NdNk` / `NdKn`，`:458-559`）

`DIST_UNPACK4_B8` 加载（1 字节→2 个 4-bit），使用函数内局部定义的 `castS4ToF16Trait`（`basic_block_vf_nd.h:478-480`/`:526-528`，其字段值与 NZ 路径的 `CAST_S4_TO_F16_TRAIT` 完全一致：`RegLayout::ZERO`）将每个 4-bit 复制为 4 个 16-bit lane。

INT4 每次 128 个数（64B），故 `weightLowBitPhyAddr1 = weightLowBitPhyAddr0 + (VECTOR_REG_WIDTH >> 2)`（即 64B）。

### 6.5 通用辅助函数

| 函数 | 作用 |
|---|---|
| `CastS8RegTensorToF16RegTensor` | INT8→FP16/BF16 cast 封装（`:256-268`） |
| `AddMulWeightF16RegTensorNdKn` | KN 路径 Add offset + Mul scale（`:270-290`） |
| `AddMulWeightF16RegTensorNdNk` | NK 路径 Add offset + Mul scale（`:304-322`） |
| `WeightF16NdRegTensorToNzUb` | ND→NZ 重排存储，`DATA_BLOCK_COPY` + `WEIGHT_F16_UB_NZ_STRIDE=65`（`:292-302`） |
| `NdNkLoadScaleOffset` | NK 路径 scale/offset 加载（PerTensor 用 `Duplicate`，其他用 `DIST_BRC_B16`）（`:324-340`） |
| `NdKnLoadScaleOffset` | KN 路径 scale/offset 加载（双路，`DIST_NORM`）（`:342-362`） |

---

## 7. BasicBlock NZ 路径 VF 微核（`basic_block_vf_nz.h`）

### 7.1 `AntiQuantInt4NzKnVf`（INT4 NZ，`:60-109`）

NZ 格式 `(n1, k1, k0, n0)` 的 INT4 反量化。由 `AntiQuantProcessNz` 的**非 PER_GROUP 分支**调用（即 PerChannel/PerTensor）；PER_GROUP 走 §7.2 的 `AntiQuantS8S4NzKnGroupVf`。

**参数结构**（`Int4NzParams`，`:34-48`）：
```cpp
template <typename xType, typename wType, typename antiQuantScaleType>
struct Int4NzParams {
    uint64_t loopN1;
    uint64_t loopGroupNum;
    uint64_t loopInnerNum;
    uint64_t innerDstStride;
    uint64_t groupDstStride;
    uint64_t loopN1DstStride;
    uint64_t antiQuantGroupSize;
    __local_mem__ antiQuantScaleType* antiQuantScaleBasePhyAddr;
    __local_mem__ xType* antiQuantOffsetBasePhyAddr;
    __local_mem__ wType* weightLowBitPhyAddr;
    __local_mem__ xType* weightHighBitPhyAddr;
    __local_mem__ uint8_t* antiQuantScaleMaskPhyAddr;
};
```

**计算流程**（三重循环 `loopN1 × loopGroupNum × loopInnerNum`）：
1. `DIST_BLK` 加载 scale（32B→256B 广播）
2. `DIST_UNPACK4_B8` 加载 INT4 weight
3. `Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>` INT4→FP16
4. `Add` offset（可选）
5. `Mul` scale
6. `DIST_NORM_B16` 或 `AddrReg` + `DIST_NORM_B16` 存储到 UB

`useVag` 模板参数控制存储寻址：`loopN1 > 1` 时启用 VAG（`AddrReg` 跨步存储）。

### 7.2 `AntiQuantS8S4NzKnGroupVf`（S8S4 两步 cast，`:111-164`）

VCV 路径 `xType == int8_t` 的 NZ INT4 PerGroup 场景，输出为 INT8，采用**两步 cast INT4→FP16→INT8**：

```cpp
MicroAPI::Cast<half, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);  // INT4→FP16
MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);                    // × scale (FP16)
MicroAPI::Cast<xType, half, CAST_F16_TO_S8_TRAIT>(weightS8Vreg, weightF16Vreg, maskAll);     // FP16→INT8
```

因硬件无直接 INT4→INT8 cast，只能 INT4→FP16（unpack）→ FP16 乘 scale → FP16→INT8（舍入）。

**`maskSelect` 从 UB 加载**（`:121-122`）：这是 arch35 中**唯一从 UB 加载 `MaskReg`**的场景：
```cpp
MicroAPI::MaskReg maskSelect = MicroAPI::CreateMask<uint8_t>();
MicroAPI::DataCopy(maskSelect, int4NzParams.antiQuantScaleMaskPhyAddr);
```
预加载掩码 `0x00000000ffffffff` ×4（`vec_compute.h:306-309`），用于 `Select` 在相邻 16 元素组间选择正确的 scale 寄存器。

---

## 8. MX 路径 VF 微核（`basic_block_vf_mx.h`）

MX（Microscaling）使用 **FP4 weight + E8M0 scale**，`MX_GROUPSIZE = 32`，**无 offset**。

### 8.1 参数结构

```cpp
template <typename xType>
struct MxFp4NdScaleParams {              // scale 预处理参数
    uint64_t ubLoopExternalAxis;
    __local_mem__ uint8_t* antiQuantScaleBasePhyAddr;    // E8M0 原始
    __local_mem__ xType* antiQuantScaleF16PhyAddr0;      // cast 后 FP16/BF16
    __local_mem__ xType* antiQuantScaleF16PhyAddr1;
};

template <typename xType, typename wType>
struct MxFp4NdWeightParams {             // weight 反量化参数
    uint64_t ubLoopExternalAxis;
    __local_mem__ wType* weightLowBitPhyAddr0;
    __local_mem__ wType* weightLowBitPhyAddr1;
    __local_mem__ xType* weightF16PhyAddr0;
    __local_mem__ xType* weightF16PhyAddr1;
    __local_mem__ xType* antiQuantScaleF16PhyAddr0;      // 已 cast 的 scale
    __local_mem__ xType* antiQuantScaleF16PhyAddr1;
};

template <typename xType, typename wType>
struct Fp4NzParams {                     // NZ 格式参数
    uint64_t loopN1;
    uint64_t loopGroupNum;
    uint64_t loopInnerNum;
    uint64_t innerDstStride;
    uint64_t groupDstStride;
    uint64_t loopN1DstStride;
    __local_mem__ xType* antiQuantScaleBasePhyAddr;
    __local_mem__ wType* weightLowBitPhyAddr;
    __local_mem__ xType* weightHighBitPhyAddr;
};
```

### 8.2 `MxScaleVf`（E8M0→BF16/FP16 位级转换，`:74-113`）

利用 **E8M0 字节恰好是 BF16 的高字节**这一巧合：

- E8M0 是 8 位无符号指数 `e`，值 = `2^e`
- BF16 布局 `{sign(1)|exp(8)|mantissa(7)}` = 16 bit。把 E8M0 字节 `0xAB` 放入 BF16 高字节得 `0xAB00` = `{sign=0, exp=0xAB, mantissa=0}` = `2^(0xAB-127)`

**实现**：
```cpp
RegTensor<uint8_t> zeroVreg;
MicroAPI::Duplicate(zeroVreg, 0);
// Interleave [s1,...,s128] 与 0 → [s1,0,s2,0,...,s128,0]，使每个 scale 字节落 16bit 半字高字节
MicroAPI::Interleave(antiQuantScaleE8m0Vreg0, antiQuantScaleE8m0Vreg1, zeroVreg, antiQuantScaleE8m0Vreg0);
// 逻辑右移 1 位对齐到 BF16 指数域
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleF16Vreg0,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg0, SHIFT_FOR_BF16, maskAll);
```

FP16 目标需再 `BF16→FP16`（`CAST_BF16_TO_FP16_TRAIT`）。

### 8.3 MX scale 预处理微核

| 微核 | 方向 | 加载模式 | 说明 |
|---|---|---|---|
| `MxNkScaleVf`（`:131-158`） | NK | `DIST_US_B8`（2 倍上采样） | 128 个 E8M0 → 256 个 → cast 为 256 个 F16 |
| `MxKnScaleVf`（`:160-187`） | KN | `DIST_NORM`（普通加载） | 256 个 E8M0 → cast 为 256 个 F16 |

### 8.4 `CastFp4ToF16`（FP4→FP16/BF16，`:115-129`）

```cpp
if constexpr (!IsSameType<T, vector_f16>::value) {
    MicroAPI::Cast<xType, wType, CAST_FP4_TO_BF16_TRAIT>(f16Vreg, fp4Vreg, maskAll);   // FP4→BF16 直接
} else {
    RegTensor<bfloat16_t> bF16Vreg;
    MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(bF16Vreg, fp4Vreg, maskAll);  // FP4→BF16
    MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(f16Vreg, bF16Vreg, maskAll); // BF16→FP16
}
```

### 8.5 MX weight 反量化微核

| 微核 | 方向 | 格式 | 关键特征 |
|---|---|---|---|
| `MxNkWeightVf`（`:189-234`） | NK | ND | `DIST_E2B_B16` scale 广播 16 倍，乘 256 个 FP4 weight |
| `MxKnWeightVf`（`:236-276`） | KN | ND | 内层 `MX_GROUPSIZE=32` 次循环复用同一 scale，摊销 scale 加载 |
| `AntiQuantFp4NzKnVf`（`:278-316`） | KN | NZ | 三重循环，`DIST_BLK` scale 广播，6 维 `AddrReg` 寻址 |

---

## 9. Y 输出反量化 VF 微核（`anti_quant_y_vf.h`）

### 9.1 `AntiQuantYB32`（INT32→FP16/BF16，`:46-92`）

VCV 路径中，AIC 的 L0C 输出为 INT32（S8S4 MMAD），需在 AIV 做 Y 反量化：

$$y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)$$

**参数结构**（`LocalAddressYParam`，`:31-37`）：
```cpp
template <typename yType>
struct LocalAddressYParam {
    __local_mem__ int32_t* yOriginPhyAddr;    // L0C INT32 原始输出
    __local_mem__ float* cScalePhyAddr;        // perChannelScale (FP32)
    __local_mem__ float* kScalePhyAddr;        // perTokenScale (FP32)
    __local_mem__ float* biasPhyAddr;          // bias (FP32)
    __local_mem__ yType* yPhyAddr;             // 反量化后输出
};
```

**计算流程**（`:78-88`）：
```cpp
MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);   // INT32→FP32
MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);   // × cScale (per-channel, DIST_NORM)
MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);   // × kScale (per-token, DIST_BRC_B32)
if constexpr (hasBias) {
    MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll);           // + bias
}
MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);  // FP32→FP16/BF16
MicroAPI::DataCopy<yType, MicroAPI::StoreDist::DIST_PACK_B32>(...);   // 存储（4 个 FP16 打包入 1 个 32-bit）
```

- `cScale`：`DIST_NORM` 加载，沿 M 广播
- `kScale`：`DIST_BRC_B32` 加载（1 标量→64 FP32 lane），沿 N 广播
- `ANTIQUANT_Y_STANDARD_N_SIZE = VECTOR_REG_WIDTH / sizeof(int32_t) = 64`（`vec_compute.h:178`）

---

## 10. 数据搬运模式（LoadDist / StoreDist）

### 10.1 LoadDist（UB → RegTensor）

| LoadDist | 含义 | 示意图 | 典型场景 |
|---|---|---|---|
| `DIST_NORM` | 普通连续搬运 | `s1 s2 s3 ... s256` | scale/offset 的 ND 加载（`basic_block_vf_nd.h:361`） |
| `DIST_BRC_B16` | 32B（16 个 B16）广播到 256B | `s1 s1 s1... s1 s2 s2 s2... s2 ...` | per-channel/per-group scale 广播（`vf.h:273`） |
| `DIST_BRC_B32` | 32B（8 个 FP32）广播到 256B | `s1 s1...(32次) s2 s2...(32次)...` | Y 反量化 kScale（`anti_quant_y_vf.h:75`） |
| `DIST_BLK` | 32B block 广播到 256B | 32B → 重复 8 次 | NZ 格式 scale 广播（`basic_block_vf_nz.h:72`） |
| `DIST_E2B_B16` | 8 个 B16 → 128 个（每个重复 16 次） | `0000...1111...2222...` | group=32 scale 扩展（`vf.h:484`）；MX NK scale（`basic_block_vf_mx.h:207`） |
| `DIST_US_B8` | 2 倍上采样 | `s1 s1 s2 s2 s3 s3...` | MX NK E8M0 上采样（`basic_block_vf_mx.h:145`） |
| `DIST_UNPACK_B8` | 8-bit 解包（间隔填 0） | `1 0 2 0 3 0 4 0...` | INT8/FP8 weight 加载（`basic_block_vf_nd.h:98`） |
| `DIST_UNPACK4_B8` | 4-bit 解包（每 4bit 展开为 byte） | `0 1 x x x x x x 2 3...` | INT4/FP4 weight 加载（`vf.h:280`） |

### 10.2 StoreDist（RegTensor → UB）

| StoreDist | 含义 | 典型场景 |
|---|---|---|
| `DIST_NORM_B16` | B16 普通存储 | NZ 格式反量化结果（`basic_block_vf_nz.h:102`）；MX scale 存储（`basic_block_vf_mx.h:151`） |
| `DIST_PACK_B16` | 2 个 B16 打包入 1 个 B8 slot | S8S4 NZ INT8 输出（`basic_block_vf_nz.h:159`） |
| `DIST_PACK_B32` | 4 个 FP16 打包入 1 个 32-bit | Y 反量化 FP16 存储（`anti_quant_y_vf.h:87`） |
| `DATA_BLOCK_COPY` + `POST_MODE_UPDATE` | 块拷贝 + 地址自增 | ND 格式反量化结果存储（`vf.h:298-300`） |

### 10.3 `DATA_BLOCK_COPY` 模式

```cpp
MicroAPI::DataCopy<XType, MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                   MicroAPI::PostLiteral::POST_MODE_UPDATE>(
    param.weightOutBaseAddr, weightOut, param.dataBlockStride, param.repeatStride, maskWeight);
```

- `dataBlockStride`：相邻 32B 块间的跨度（解决 bank 冲突，BasicBlock ND 路径为 `WEIGHT_F16_UB_NZ_STRIDE=65`）
- `repeatStride`：同一 32B 块内重复存储的步长
- `POST_MODE_UPDATE`：存储后自动更新 `weightOutBaseAddr`

---

## 11. CastTrait 类型转换体系

### 11.1 CastTrait 结构

```cpp
struct CastTrait {
    RegLayout regLayout;         // 输入寄存器布局（ZERO/ONE/TWO/UNKNOWN）
    SatMode satMode;             // 饱和模式（UNKNOWN/NO_SAT）
    MaskMergeMode maskMergeMode; // 掩码合并（ZEROING）
    RoundMode roundMode;         // 舍入模式（UNKNOWN/CAST_RINT/CAST_ROUND）
};
```

### 11.2 arch35 中定义的 CastTrait

| 常量名 | 定义位置 | 用途 | RegLayout | RoundMode |
|---|---|---|---|---|
| `castTraitNorm` | `vf.h:38` | 通用 INT8→FP16/BF16、INT4→FP16 | `ZERO` | `UNKNOWN` |
| `castTraitF162Bf16` | `vf.h:42` | FP16→BF16（间接路径） | `UNKNOWN` | `CAST_RINT` |
| `CAST_S4_TO_F16_TRAIT` | `basic_block_vf_nz.h:50` | INT4→FP16/BF16（NZ 路径） | `ZERO` | `UNKNOWN` |
| `CAST_F16_TO_S8_TRAIT` | `basic_block_vf_nz.h:54` | FP16→INT8 | `ZERO` | `CAST_RINT`，`NO_SAT` |
| `CAST_FP4_TO_BF16_TRAIT` | `basic_block_vf_mx.h:70` | FP4→BF16 | `ZERO` | `UNKNOWN` |
| `CAST_BF16_TO_FP16_TRAIT` | `basic_block_vf_mx.h:66` | BF16→FP16 | `ZERO` | `CAST_RINT` |
| `FP8_TO_FP32_TRAIT_0` | `basic_block_vf_nd.h:52` | FP8→FP32（偶数位） | `ZERO` | `UNKNOWN` |
| `FP8_TO_FP32_TRAIT_2` | `basic_block_vf_nd.h:55` | FP8→FP32（奇数位） | `TWO` | `UNKNOWN` |
| `FP32_TO_F16_ODD` | `basic_block_vf_nd.h:59` | FP32→FP16（奇数位） | `ZERO` | `CAST_ROUND` |
| `FP32_TO_F16_EVEN` | `basic_block_vf_nd.h:62` | FP32→FP16（偶数位） | `ONE` | `CAST_ROUND` |
| `S8_TO_FP16_TRAIT_ODD` | `basic_block_vf_nd.h:66` | INT8→FP16 | `ZERO` | `UNKNOWN` |
| `FP16_TO_BF16_TRAIT` | `basic_block_vf_nd.h:69` | FP16→BF16 | `UNKNOWN` | `CAST_RINT` |
| `C32_TO_FP32_TRAIT` | `anti_quant_y_vf.h:39` | INT32→FP32 | `UNKNOWN` | `CAST_RINT` |
| `FP32_TO_F16` | `anti_quant_y_vf.h:43` | FP32→FP16（Y 输出） | `ZERO` | `CAST_RINT`，`NO_SAT` |

### 11.3 RegLayout 含义

`RegLayout` 描述源寄存器中有效数据的排布，影响 Cast 指令如何抽取元素：

| RegLayout | 含义 | 抽取位置 |
|---|---|---|
| `ZERO` | 从第 0 个位置开始取 | 奇数位元素 |
| `ONE` | 从第 1 个位置开始取 | 偶数位元素 |
| `TWO` | 从第 2 个位置开始取 | — |
| `UNKNOWN` | 不指定，由编译器决定 | — |

### 11.4 间接 Cast 路径汇总

arch35 因硬件无直接 cast 指令，以下类型需多步中转：

| 源类型 | 目标类型 | 中转路径 | 涉及 CastTrait |
|---|---|---|---|
| INT8 | BF16 | INT8→FP16→BF16 | `castTraitNorm` → `castTraitF162Bf16` |
| FP8 | FP16 | FP8→FP32(偶)+FP32(奇)→FP16(偶)+FP16(奇)→Or 合并 | `FP8_TO_FP32_TRAIT_0/2` → `FP32_TO_F16_ODD/EVEN` |
| FP4 | FP16 | FP4→BF16→FP16 | `CAST_FP4_TO_BF16_TRAIT` → `CAST_BF16_TO_FP16_TRAIT` |
| E8M0 | BF16 | Interleave+ShiftRights → BF16 | 位级操作（非 Cast） |
| E8M0 | FP16 | E8M0→BF16→FP16 | 位级操作 → `CAST_BF16_TO_FP16_TRAIT` |
| INT4 | INT8 | INT4→FP16→INT8 | `CAST_S4_TO_F16_TRAIT` → `CAST_F16_TO_S8_TRAIT` |

---

## 12. 数据重排指令

### 12.1 指令总览

| 指令 | 签名语义 | 作用 | 典型用途 |
|---|---|---|---|
| `Interleave(dst0, dst1, src0, src1)` | 交织两个源寄存器 | 按 16bit 粒度交织拆成两路 | group=32 scale 拆双路（`vf.h:490`）；MX E8M0 与零交织（`basic_block_vf_mx.h:87`） |
| `Select(dst, src0, src1, mask)` | 按掩码选择 | 低半选 `src0`、高半选 `src1` | group=64 拼接 scale（`vf.h:600`）；S8S4 选 scale（`basic_block_vf_nz.h:134`） |
| `Or(dst, src0, src1, mask)` | 按位或 | 两个寄存器按位或 | FP8 合并偶数位+奇数位（`basic_block_vf_nd.h:130`） |
| `ShiftRights(dst, src, shift, mask)` | 逻辑右移 | 整个寄存器右移 | E8M0→BF16 转换（右移 1 位，`basic_block_vf_mx.h:96`） |
| `MaskNot(dst, src, maskAll)` | 掩码取反 | 对掩码寄存器取反 | 跨 group 边界生成高 96 位有效掩码（`vf.h:928`） |
| `Duplicate(reg, value)` | 标量广播 | 用标量填充整个寄存器 | PerTensor scale（`basic_block_vf_nd.h:84`）；生成全 0（`basic_block_vf_mx.h:80`） |
| `Adds(dst, src, scalar, mask)` | 标量加 | 寄存器与标量相加 | PerTensor offset（`basic_block_vf_nd.h:139`） |

### 12.2 `Interleave` 详解

`Interleave(dst0, dst1, src0, src1)` 将 `src0` 和 `src1` 的元素按 16bit 粒度交织，结果分两路输出：

```
src0: A0 A1 A2 A3 ... A127
src1: B0 B1 B2 B3 ... B127
dst0: A0 B0 A1 B1 A2 B2 ... A63 B63
dst1: A64 B64 A65 B65 ... A127 B127
```

**MX E8M0 场景**（`basic_block_vf_mx.h:87`）：
```
zeroVreg:        0 0 0 0 ... 0
e8m0Vreg0:       s1 s2 s3 ... s128
Interleave 后:
  e8m0Vreg0:     s1 0 s2 0 s3 0 ... s64 0      ← 每个 scale 字节落 16bit 半字高字节
  e8m0Vreg1:     s65 0 s66 0 ... s128 0
```

### 12.3 `Select` 详解

`Select(dst, src0, src1, mask)` 按 mask 的 H pattern 选择：低半部分选 `src0`，高半部分选 `src1`。

```
src0:   A0 A1 ... A63  x  x  ...  x       (低半有效)
src1:    x  x  ...  x  B0 B1 ... B63       (高半有效)
dst:    A0 A1 ... A63 B0 B1 ... B63
```

---

## 13. 掩码处理

### 13.1 MaskReg 创建方式

```cpp
// 全 1 掩码（所有元素有效）
MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

// 按指定元素数更新掩码（处理尾块）
MicroAPI::MaskReg maskWeight = MicroAPI::UpdateMask<XType>(maskWeightValue);

// 半掩码（低半部分有效）
MicroAPI::MaskReg maskRegSelect = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::H>();

// 四分之一掩码（低四分之一有效）
MicroAPI::MaskReg maskWeightBorder = MicroAPI::CreateMask<XType, MicroAPI::MaskPattern::Q>();
MicroAPI::MaskNot(maskWeightBorder, maskWeightBorder, maskAll);  // 取反：低 32 位为 0，高 96 位为 1

// 从 UB 加载掩码（S8S4 唯一场景）
MicroAPI::MaskReg maskSelect = MicroAPI::CreateMask<uint8_t>();
MicroAPI::DataCopy(maskSelect, antiQuantScaleMaskPhyAddr);
```

### 13.2 MaskPattern 枚举

| Pattern | 含义 | 典型用途 |
|---|---|---|
| `ALL` | 全 1 | 常规全寄存器运算 |
| `H` | 低半部分有效 | `Select` 拼接两个 scale（group=64） |
| `Q` | 低四分之一有效 | 跨 group 边界区分 odd/even 部分 |

### 13.3 尾块处理

通过 `UpdateMask` 动态调整掩码，处理不足 128 元素的尾块（`vf.h:275-277`）：

```cpp
maskWeightValue = param.groupSize;  // 尾块实际元素数
for (uint16_t kIdx = 0; kIdx < param.vlNum; ++kIdx) {
    maskWeight = MicroAPI::UpdateMask<XType>(maskWeightValue);
    // 后续 Cast/Add/Mul/DataCopy 均使用此 mask
}
```

---

## 14. VAG 多维寻址（AddrReg）

### 14.1 CreateAddrReg

`AddrReg` 用于 `DataCopy` 的 **VAG（Vector Address Generator）模式**，可声明多维度的地址偏移：

```cpp
// 二维地址
MicroAPI::AddrReg aregScale = MicroAPI::CreateAddrReg<XType>(idx0, stride0, idx1, stride1);

// 三维地址
MicroAPI::AddrReg aregWeight = MicroAPI::CreateAddrReg<T>(idx0, stride0, idx1, stride1, idx2, stride2);

// 六维地址（NZ FP4）
MicroAPI::AddrReg aregWeight = MicroAPI::CreateAddrReg<wType>(
    loopN1Idx, BLOCK_CUBE * ubMte2KSize >> 1,
    loopGroupIdx, MX_GROUPSIZE * BLOCK_CUBE >> 1,
    loopGroupInnerIdx, VEC_MAX_ELEM_B16 >> 1);
```

**参数语义**：`CreateAddrReg<T>(idx0, stride0, idx1, stride1, ...)` 生成的有效地址为：
```
base + idx0 * stride0 + idx1 * stride1 + idx2 * stride2 + ...
```

### 14.2 useVag 模板参数

部分微核通过 `useVag` 模板参数控制是否使用 VAG：

- **`useVag=true`**：手写 `areg`，循环维度固定且编译器可优化时，避免编译器无法优化（`vf.h:468`、`basic_block_vf_nz.h:96`）
- **`useVag=false`**：直接传 `baseAddr + offset`，避免 `areg` 数量限制导致编译失败（`vf.h:506`、`basic_block_vf_nz.h:101`）

```cpp
if constexpr (useVag) {
    MicroAPI::AddrReg aregScale = MicroAPI::CreateAddrReg<XType>(innerIdx, 8, outerIdx, p.outerStrideScale);
    MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_E2B_B16>(scale0, p.scaleBaseAddr0, aregScale);
} else {
    MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_E2B_B16>(
        scale0, p.scaleBaseAddr0 + innerIdx * 8 + outerIdx * p.outerStrideScale);
}
```

**`useVag` 的实际选取规则**（由驱动层 `AntiquantComputeW4NKPerGroup` / `AntiQuantProcessNz` 在调用 `VF_CALL` 时决定）：

| 微核 | `useVag` 选取条件 | 决策位置 |
|---|---|---|
| `AntiquantW4Pergroup32NK` | 恒为 `true` | `reg_base_common.h:1227` |
| `AntiquantW4Pergroup64NK` | 恒为 `true` | `reg_base_common.h:1248` |
| `AntiquantW4Pergroup128NK` | `!(groupNum == 1 \|\| bubNLen == 1)`，即多组多 N 时用 VAG | `reg_base_common.h:1269-1273` |
| `AntiquantW4Pergroup256NK` | `!(groupNum == 1 \|\| bubNLen == 1)` | `reg_base_common.h:1297-1301` |
| `AntiquantW4Pergroup32OddNK` | even 段按 `useVag` 模板，crossBorder/reusePrevGroup 由 `evenGroupVLNum`/`bubKLen` 决定 | `reg_base_common.h:1356-1366` |
| `AntiQuantInt4NzKnVf` | `loopN1 > 1` 用 VAG，`loopN1 == 1` 不用 | `vec_compute.h:898-904` |

> 单组或单 N 场景关闭 VAG，是因为此时地址偏移退化为常量，编译器可直接优化，反而节省 `areg` 资源；多组多 N 时手写 `areg` 才能保证循环内的多维地址生成被正确向量化。

---

## 15. VF 在 AIV 三管道流水中的集成

### 15.1 三管道流水

AIV 反量化使用 **MTE2 → V → MTE3** 三管道流水，VF 微核在 V 管道执行：

```
MTE2:  GM ──DataCopyPad2D──▶ UB(输入)     ← 搬运 weight/scale/offset 到 UB
  ↓ MTE2_V 同步
V:     UB(输入) ──DataCopy──▶ RegTensor   ← VF 微核执行
      Cast → Add → Mul
      RegTensor ──DataCopy──▶ UB(输出)
  ↓ V_MTE3 同步
MTE3:  UB(输出) ──DataCopy──▶ L1          ← 搬运反量化结果到 L1
```

### 15.2 HardEvent 同步

| HardEvent | 方向 | 用途 | 典型位置 |
|---|---|---|---|
| `MTE2_V` | MTE2→V | MTE2 写完输入 UB，V 可读 | `CopyGmToUb` 后 `SetFlag`+`WaitFlag`（`vec_compute.h:378-380`） |
| `V_MTE3` | V→MTE3 | V 写完输出 UB，MTE3 可搬走 | `WeightAntiQuantCompute`（`vec_compute.h:636-638`） |
| `V_MTE2` | V→MTE2 | V 读完输入 UB，MTE2 可覆盖 | `SetVToMTE2`（`vec_compute.h:341-354`） |
| `MTE3_V` | MTE3→V | MTE3 读完输出 UB，V 可覆盖 | `WeightAntiQuantCompute` 开头 `WaitFlag`（`vec_compute.h:602`） |

### 15.3 UB 多缓冲

VF 微核的输入/输出通过 UB 多缓冲（2/4 buffer）掩盖延迟：

| 格式 | 输入 buffer 数 | 输出 buffer 数 | 说明 |
|---|---|---|---|
| ND | 2 | 2 | `GetNdBufferInfo` |
| NZ | 2/4 | 4 | `GetNzBufferInfo` / `GetS8S4NzBufferInfo` |
| MX ND | 2 | 2 | `GetMxFp4NdBufferInfo` |
| MX NZ | 2/4 | 4 | `GetMxFp4NzBufferInfo` |

事件 ID 按 buffer 数轮转（`vec_compute.h:332-338`）：
```cpp
if constexpr (vecConfig.ubMte2BufferNum == 2 || vecConfig.ubMte2BufferNum == 4) {
    WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ & (vecConfig.ubMte2BufferNum - 1)]);
} else {
    WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum]);
}
```

### 15.4 VfConfig 标准 tile

`GetVfConfig`（`basic_block_config.h:203-221`）按格式 × 转置 × dtype 选择 VF 微核的 tile 形状：

| # | 格式 | bTrans | antiQuantType | xType | vfN | vfK |
|---|---|---|---|---|---|---|
| 1 | ND | true | 任意 | half/bf16 | 64 | 256 |
| 2 | ND | false | 任意 | half/bf16 | 256 | 64 |
| 3 | NZ | false | MX | half/bf16 | `32*512/ubMte2InnerSize` | `ubMte2InnerSize` |
| 4 | NZ | false | Group/Channel/Tensor | int8_t | 64 | 512 |
| 5 | NZ | false | Group/Channel/Tensor | half/bf16 | 64 | 256 |

### 15.5 配置驱动的 VF 微核选择

VF 微核的最终选取由两个编译期配置结构体驱动，均定义在 `basic_block_config.h`：

```cpp
struct WqmmConfig {          // 算子级配置（来自 TilingKey）
    bool aTrans;
    bool bTrans;             // 决定 NK / KN 路径
    QuantType antiQuantType; // PER_TENSOR / PER_CHANNEL / PER_GROUP / MX
    bool hasAntiQuantOffset; // 是否有 offset（控制 Add 分支）
    QuantType quantType;
    CubeFormat weightFormat; // ND / NZ
};

struct VecAntiQuantConfig {  // 矢量核流水配置
    uint64_t ubMte2BufferNum = 2;   // MTE2 输入 buffer 数（2 或 4）
    uint64_t ubMte2InnerSize = 512; // MTE2 单次搬运内轴元素数
};
```

**选择链路**（`AntiQuantProcess` → `AntiQuantProcessNd/Nz/NdMx/NzMx`）：

1. `weightFormat` 决定走 ND 还是 NZ 分支（`AntiQuantProcessNd` / `AntiQuantProcessNz`）；
2. ND 分支内按 `wType` 分派：`int8_t`/`hifloat8_t` → `AntiQuantB8CommonNd*`，`fp8_e4m3fn_t` → `AntiQuantFP8Nd*Vf`，其余（INT4）→ `AntiQuantInt4Nd*`；
3. `bTrans` 决定 NK（`NdNk`）还是 KN（`NdKn`）子分支；
4. `antiQuantType == MX` 时单独走 `AntiQuantProcessNdMx/NzMx`，先 `Mx*ScaleVf` 预处理 scale，再 `Mx*WeightVf` / `AntiQuantFp4NzKnVf` 反量化 weight；
5. NZ 分支按 `antiQuantType` 分派：`PER_GROUP` → `AntiQuantS8S4NzKnGroupVf`（两步 cast，对应 `xType==int8_t` 的 VCV 路径），其余 → `AntiQuantInt4NzKnVf`；其中 `loopN1` 决定 `useVag`（见 §14.2）。

`hasAntiQuantOffset` 与 `antiQuantType` 作为模板参数透传到微核内部，由 `if constexpr` 在编译期裁剪 Add/offset 分支与 PerTensor 标量路径，运行时零开销。

---

## 16. 性能优化技术

### 16.1 双路并行

通过 `Interleave` / `Select` / 双 `DataCopy` 将数据分两路并行处理，提升寄存器利用率（见 §4.3、§5.5、§5.6）。

### 16.2 scale 复用

KN 路径中，scale/offset 只加载一次，在 K 循环内复用（`basic_block_vf_nd.h:390-393`）：

```cpp
NdKnLoadScaleOffset(...);  // 循环外加载一次
for (uint16_t ubLoopKIdx = 0; ubLoopKIdx < ubLoop; ubLoopKIdx++) {
    // 只加载 weight，复用 scale/offset
}
```

MX KN 路径更进一步，内层 `MX_GROUPSIZE=32` 次循环复用同一 scale 寄存器（`basic_block_vf_mx.h:255`）。

### 16.3 bank 冲突规避

| 格式 | 策略 | 实现 |
|---|---|---|
| ND | `dataBlockStride = CeilAlign(n, 16) + 1` | `WEIGHT_F16_UB_NZ_STRIDE = 65`（`basic_block_config.h:29`） |
| NZ | 间隔 `VEC_MAX_ELEM_B16 * bufNum` 写入 | `innerDstStride = VEC_MAX_ELEM_B16 * UB_BUFFER_INFO.ubWeightOutputHighBitBufferNum`（`vec_compute.h:879`） |

### 16.4 PerTensor 标量优化

PerTensor 量化时用 `Duplicate`/`Adds` 直接以标量参与运算，省去 scale/offset 的 UB 加载与 `DataCopy`（见 §4.2）。

### 16.5 useVag 编译优化

手写 `areg` 避免编译器无法优化地址生成，在循环维度固定时提升性能（见 §14.2）。

### 16.6 尾块 mask 处理

通过 `UpdateMask` 动态调整掩码，避免尾块越界访问，无需额外分支（见 §13.3）。

---

## 17. VF 微核全索引

### 17.1 RegBase 路径（`vf.h`）

| 微核 | 行号 | 场景 | RegTensor 数 | 关键技巧 |
|---|---|---|---|---|
| `AntiquantW8PerGroupNK` | `:257-343` | W8 ND 转置 PerGroup | 4 | `DIST_BRC_B16` scale 广播；INT8→FP16 或两步→BF16 |
| `AntiquantPerGroupKN` | `:345-442` | W4/W8 ND 非转置 PerGroup | 4 | `DIST_NORM` scale（每 lane 不同 N） |
| `AntiquantW4Pergroup32NK` | `:444-562` | W4 ND 转置 group=32 | 8 | `DIST_E2B_B16` + `Interleave` 双路 |
| `AntiquantW4Pergroup64NK` | `:564-634` | W4 ND 转置 group=64 | 7 | `DIST_BRC_B16` + `Select`（H pattern） |
| `AntiquantW4Pergroup128NK` | `:636-687` | W4 ND 转置 group=128 | 4 | 单路 `DIST_BRC_B16` |
| `AntiquantW4Pergroup256NK` | `:689-756` | W4 ND 转置 group=256 | 6 | 双路 128 元素半块 |
| `AntiquantW4PergroupGt128NKCase1` | `:758-860` | W4 ND 转置 group>128 且 ≠256 | 4 | 4 种 tail 模板组合 |
| `AntiquantW4PergroupGt128NKCase2` | `:862-912` | W4 ND 转置 group>128（kBub<group） | 4 | 整 tile 单不完整组 |
| `AntiquantW4Pergroup32OddNK` | `:914-1024` | W4 ND 转置 group%64>0 | 6 | 奇偶组配对 + `MaskPattern::Q` + `MaskNot` |

### 17.2 BasicBlock ND 路径（`basic_block_vf_nd.h`）

| 微核 | 行号 | 场景 | RegTensor 数 | 关键技巧 |
|---|---|---|---|---|
| `AntiQuantFP8NdNkVf` | `:104-155` | FP8 ND NK（PerTensor/Channel） | 12 | FP8→FP32 奇偶拆分 + `Or` 合并；拆分为 `LoadScaleOffset`/`LoadWeight` 子函数 |
| `AntiQuantFP8NdNkVfLoadScaleOffset` | `:73-89` | FP8 NK scale/offset 加载 | — | PerTensor 用 `Duplicate`，其他用 `DIST_BRC_B16` |
| `AntiQuantFP8NdNkVfLoadWeight` | `:91-102` | FP8 NK 双路 weight 加载 | — | `DIST_UNPACK_B8` |
| `AntiQuantFP8NdKnVf` | `:210-253` | FP8 ND KN（PerTensor/Channel） | 14 | 双路 + 奇偶拆分；拆分为 `LoadOffset`/`LoadScale`/`LoadWeight`/`StoreWeight` 子函数 |
| `AntiQuantFP8NdKnVfLoadOffset` | `:157-168` | FP8 KN offset 加载 | — | 双路 `DIST_NORM` |
| `AntiQuantFP8NdKnVfLoadScale` | `:170-185` | FP8 KN scale 加载 | — | PerTensor 用 `Duplicate`，其他用 `DIST_NORM` |
| `AntiQuantFP8NdKnVfLoadWeight` | `:187-198` | FP8 KN 双路 weight 加载 | — | `DIST_UNPACK_B8` |
| `AntiQuantFP8NdKnVfStoreWeight` | `:200-208` | FP8 KN weight 存储 | — | `DATA_BLOCK_COPY` + `WEIGHT_F16_UB_NZ_STRIDE` |
| `CastS8RegTensorToF16RegTensor` | `:256-268` | INT8→FP16/BF16 cast 封装 | 3 | 直接或两步 cast |
| `AddMulWeightF16RegTensorNdKn` | `:270-290` | KN Add offset + Mul scale | — | PerTensor 用 `Adds`，其他用 `Add` |
| `AddMulWeightF16RegTensorNdNk` | `:304-322` | NK Add offset + Mul scale | — | 同上 |
| `WeightF16NdRegTensorToNzUb` | `:292-302` | ND→NZ 重排存储 | — | `DATA_BLOCK_COPY` + `WEIGHT_F16_UB_NZ_STRIDE=65` |
| `AntiQuantB8CommonNdKn` | `:364-412` | INT8/HIFLOAT8 ND KN | 10 | 双路 + scale 复用 |
| `AntiQuantB8CommonNdNk` | `:414-456` | INT8/HIFLOAT8 ND NK | 8 | 双路 + scale 每轮加载 |
| `AntiQuantInt4NdNk` | `:458-507` | INT4 ND NK | 6 | `DIST_UNPACK4_B8` + 局部 `castS4ToF16Trait`（= `CAST_S4_TO_F16_TRAIT`） |
| `AntiQuantInt4NdKn` | `:509-559` | INT4 ND KN | 8 | 双路 + scale 复用；局部 `castS4ToF16Trait` |
| `NdNkLoadScaleOffset` | `:324-340` | NK scale/offset 加载 | — | PerTensor `Duplicate`，其他 `DIST_BRC_B16` |
| `NdKnLoadScaleOffset` | `:342-362` | KN scale/offset 加载 | — | 双路 `DIST_NORM` |

### 17.3 BasicBlock NZ 路径（`basic_block_vf_nz.h`）

| 微核 | 行号 | 场景 | RegTensor 数 | 关键技巧 |
|---|---|---|---|---|
| `AntiQuantInt4NzKnVf` | `:60-109` | INT4 NZ KN（PerChannel/PerTensor，非 PER_GROUP） | 4 | `DIST_BLK` scale 广播 + `DIST_UNPACK4_B8`；`useVag = loopN1>1` |
| `AntiQuantS8S4NzKnGroupVf` | `:111-164` | S8S4 NZ KN PerGroup（xType==int8_t 的 VCV 路径） | 5 | 两步 cast INT4→FP16→INT8 + `maskSelect` 从 UB 加载 |

### 17.4 MX 路径（`basic_block_vf_mx.h`）

| 微核 | 行号 | 场景 | RegTensor 数 | 关键技巧 |
|---|---|---|---|---|
| `MxScaleVf` | `:74-113` | E8M0→BF16/FP16 位级转换 | 5（BF16）/ 7（FP16） | `Interleave` + `ShiftRights`（E8M0 字节 = BF16 高字节）；4 个 Ref 入参 + `zeroVreg`，FP16 路径额外 2 个 `BF16` 中转寄存器 |
| `CastFp4ToF16` | `:115-129` | FP4→FP16/BF16 | 2 | 直接或 BF16 中转 |
| `MxNkScaleVf` | `:131-158` | MX NK scale 预处理 | 4 | `DIST_US_B8` 2 倍上采样 |
| `MxKnScaleVf` | `:160-187` | MX KN scale 预处理 | 4 | `DIST_NORM` 普通加载 |
| `MxNkWeightVf` | `:189-234` | MX NK weight 反量化 | 6 | `DIST_E2B_B16` scale 广播 16 倍 |
| `MxKnWeightVf` | `:236-276` | MX KN weight 反量化 | 6 | 内层 `MX_GROUPSIZE=32` 次复用 scale |
| `AntiQuantFp4NzKnVf` | `:278-316` | MX NZ FP4 反量化 | 3 | 三重循环 + 6 维 `AddrReg` |

### 17.5 Y 反量化（`anti_quant_y_vf.h`）

| 微核 | 行号 | 场景 | RegTensor 数 | 关键技巧 |
|---|---|---|---|---|
| `AntiQuantYB32` | `:46-92` | Y 反量化 INT32→FP16/BF16 | 6 | `C32_TO_FP32_TRAIT` + `DIST_BRC_B32` kScale 广播 + `DIST_PACK_B32` 存储 |

---

## 18. VF 微核选择决策树

```
反量化路径？  （由 WqmmConfig.weightFormat / antiQuantType / bTrans / wType / xType 驱动，见 §15.5）
├─ RegBase (ANTI_REG_SCSC)
│  └─ PerGroup only  （AntiquantComputeW4NKPerGroup / AntiquantComputeW8NKPerGroup）
│     ├─ bTrans && W8 && ND → AntiquantW8PerGroupNK
│     ├─ !bTrans && (W4/W8) && ND → AntiquantPerGroupKN
│     ├─ bTrans && W4 && ND  （按以下顺序逐 if 判定，reg_base_common.h:1201-1422）
│     │  ├─ groupSize == 32            → AntiquantW4Pergroup32NK            (useVag=true)
│     │  ├─ groupSize == 64            → AntiquantW4Pergroup64NK            (useVag=true)
│     │  ├─ groupSize == 128           → AntiquantW4Pergroup128NK           (useVag = !(grpNum==1‖nBub==1))
│     │  ├─ groupSize == 256           → AntiquantW4Pergroup256NK           (useVag = !(grpNum==1‖nBub==1))
│     │  ├─ groupSize % 64 > 0         → AntiquantW4Pergroup32OddNK         (奇偶组配对，如 96/160/200)
│     │  │     ├─ bubKLen > gs && evenVL==1 → <reuse=false,cross=true,useVag=false>
│     │  │     ├─ bubKLen > gs && evenVL>1  → <reuse=false,cross=true,useVag=true>
│     │  │     └─ bubKLen <= gs              → <reuse=false,cross=false,useVag=true>
│     │  └─ else (gs>128 && gs≠256 && gs%64==0) → AntiquantW4PergroupGt128NKCase1/2
│     │        ├─ kBub >= gs → Case1 (4 种 tailInMainGroup×tailInTailGroup 模板)
│     │        └─ kBub <  gs → Case2 (整 tile 单不完整组)
│     └─ !bTrans && W4 && NZ → AntiQuantComputeKNGroupWeightNz (非 VF，内联)
│
├─ BasicBlock / VCV
│  ├─ MX (FP4 + E8M0)   （先 scale 预处理，再 weight 反量化）
│  │  ├─ scale 预处理: bTrans→MxNkScaleVf / !bTrans→MxKnScaleVf  (E8M0→BF16/FP16)
│  │  ├─ ND NK weight: MxNkWeightVf       (bTrans)
│  │  ├─ ND KN weight: MxKnWeightVf       (!bTrans)
│  │  └─ NZ weight:    AntiQuantFp4NzKnVf
│  │
│  ├─ ND 格式           (AntiQuantProcessNd，按 wType 分派)
│  │  ├─ FP8 (e4m3)   → bTrans?AntiQuantFP8NdNkVf : AntiQuantFP8NdKnVf   (奇偶拆分 + Or)
│  │  ├─ INT8/HIF8     → bTrans?AntiQuantB8CommonNdNk : AntiQuantB8CommonNdKn
│  │  └─ INT4          → bTrans?AntiQuantInt4NdNk : AntiQuantInt4NdKn
│  │
│  ├─ NZ 格式           (AntiQuantProcessNz，!bTrans only；按 antiQuantType 分派)
│  │  ├─ PER_GROUP  → AntiQuantS8S4NzKnGroupVf  (两步 cast INT4→FP16→INT8，对应 xType==int8_t 的 VCV 路径)
│  │  └─ 非 PER_GROUP → AntiQuantInt4NzKnVf      (PerChannel/PerTensor；useVag = loopN1>1)
│  │
│  └─ Y 反量化 (VCV)    (AntiQuantYWithKc)
│     └─ AntiQuantYB32  (INT32→FP32→×cScale×kScale[+bias]→FP16/BF16)
│
└─ FixPipe (硬件反量化，无 VF 微核)
```

---

## 19. 文件索引

| 文件 | VF 微核用途 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h` | RegBase PerGroup 反量化微核（9 个），`RegTensorActualT`、`castTraitNorm`、`castTraitF162Bf16`、`Params*` 参数结构 |
| `op_kernel/arch35/n_first/basic_block_vf_nd.h` | ND 格式反量化微核（FP8/INT8/INT4 NK/KN），`LocalAddressParam`、`CalculateParam`、辅助函数 |
| `op_kernel/arch35/n_first/basic_block_vf_nz.h` | NZ 格式反量化微核（INT4/S8S4），`Int4NzParams`、`CAST_S4_TO_F16_TRAIT`、`CAST_F16_TO_S8_TRAIT` |
| `op_kernel/arch35/n_first/basic_block_vf_mx.h` | MX 反量化微核（scale 转换 + weight 反量化），`MxFp4NdScaleParams`、`MxFp4NdWeightParams`、`Fp4NzParams` |
| `op_kernel/arch35/n_first/anti_quant_y_vf.h` | Y 输出反量化微核，`LocalAddressYParam`、`C32_TO_FP32_TRAIT`、`FP32_TO_F16` |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | BasicBlock AIV 驱动类 `BasicBlockLibVectorAntiQuantCompute`，VF 微核调用编排 |
| `op_kernel/arch35/n_first/basic_block_config.h` | `WqmmConfig`、`VecAntiQuantConfig`、`VfConfig`、`UbBufferInfo`、`WEIGHT_F16_UB_NZ_STRIDE`、`SHIFT_FOR_BF16` |
| `op_kernel/arch35/tool_arch35.h` | `VECTOR_REG_WIDTH`、`VEC_MAX_ELEM_B16`、`MX_GROUPSIZE`、`C0_SIZE_B8`、同步常量 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | RegBase 反量化驱动，`AntiQuantCompute` 派发器、`VF_CALL` 调用 |

---

## 20. 相关文档

- [arch35 反量化详细介绍](arch35_antiquant.md)：反量化公式、两大算法、五条 Tiling 路径、scale/offset 布局、FixPipe 硬件反量化
- [arch35 寄存器详细介绍](arch35_registers.md)：寄存器类型、LoadDist/StoreDist、CastTrait、各 dtype 寄存器编排
- [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 核硬件、UB 布局、AIV 驱动类、跨核同步
- [arch35 Cube Core 详细介绍](arch35_cube_core.md)：AIC 核、MMAD、FixPipe 管道
- [arch35 UB 详细介绍](arch35_ub.md)：UB 缓冲布局、多缓冲、bank 冲突规避
- [arch35 Tiling 详细介绍](arch35_tiling.md)：五条 Tiling 路径、TilingData/TilingKey、Host 侧求解
