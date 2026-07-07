# arch35 平台低精度数据类型详细介绍

> 本文档系统介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上涉及的**全部低精度数据类型**：它们的位级表示、编译期识别宏、寄存器级 Cast 路径、加载/存储分布模式（LoadDist/StoreDist）、UB 缓冲布局差异、Host 侧识别与约束，以及各 Tiling 路径的派发关系。
>
> 本文是各专题文档（反量化、Microscaling、FixPipe、UB、寄存器）的**数据类型总纲**，聚焦"类型本身"而非"算子流程"。各类型的反量化数据流与微核编排详见：
> - [arch35 反量化详细介绍](arch35_antiquant.md)——四种反量化粒度的通用原理与五条 Tiling 路径
> - [arch35 Microscaling 详细介绍](arch35_microscaling.md)——MX（FP4+E8M0）专题
> - [arch35 输出反量化详细介绍](arch35_output_dequant.md)——输出量化与 Y 反量化
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：6 个数据类型编译期识别宏（`WQBMMV2_S4` / `WQBMMV2_S8` / `WEIGHT_F8_INPUT` / `WEIGHT_B8_BRANCH` / `F4` / `MICROSCALING`）、`DTYPE_WEIGHT` 重定义、Tiling Key 模板特化块
> - `op_kernel/arch35/tool_arch35.h`：`MX_GROUPSIZE = 32`、`C0_SIZE_B8 = 32`、`VEC_MAX_ELEM_B16 = 128`、`GetKBUnit`、`DataCopyPad2D`（4bit 字节减半处理）
> - `op_kernel/arch35/n_first/basic_block_vf_nd.h`：ND 格式反量化微核（FP8 奇偶拆分、INT8 两步 cast、INT4 直接 cast）、`CastS8RegTensorToF16RegTensor`
> - `op_kernel/arch35/n_first/basic_block_vf_nz.h`：NZ 格式反量化微核（`CAST_S4_TO_F16_TRAIT`、`CAST_F16_TO_S8_TRAIT`、S8S4 两步 cast）
> - `op_kernel/arch35/n_first/basic_block_vf_mx.h`：MX 微核（`CAST_FP4_TO_BF16_TRAIT`、`CAST_BF16_TO_FP16_TRAIT`、`MxScaleVf` 位级 E8M0→BF16 转换、`CastFp4ToF16`）
> - `op_kernel/arch35/n_first/basic_block_config.h`：`SHIFT_FOR_BF16 = 1`、`WEIGHT_F16_UB_NZ_STRIDE = 65`、5 种 `UbBufferInfo`（NZ/S8S4NZ/ND/MxFp4Nd/MxFp4Nz）、`GetBufferConfig` / `GetVfConfig`
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：VCV 路径 Y 输出反量化（`C32_TO_FP32_TRAIT`、`FP32_TO_F16`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`：RegBase 路径 PerGroup 反量化微核、`RegTensorActualT`（int4b_t→int4x2_t 打包映射）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：`Is4BitWeight` 谓词、NZ PerGroup FP4/INT4 双路径反量化（`AntiQuantComputeKNGroupWeightNz`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：FixPipe 硬件反量化（`scaleScalar = *((uint64_t*)antiquantScale)` type-punning、`SetQuantScalar` / `SetQuantVector`）
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `ConfigBAntiquantScmc` 5 种特化、`B8` 谓词（INT8/FP8/HIFLOAT8 归并）
> - `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.cpp`：MX 识别、PerTensor/PerChannel/PerGroup 判定、FP8/HIFLOAT8 PerTensor→PerChannel 提升、INT32→INT4 / FLOAT→FP4 重映射
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`CheckWeightMicroscalingFp4Scene`、MX 高性能场景判定
> - `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp`：`CheckMicroScalingCondition`、`CheckValForWeightFp4`、`CheckValForWeightFp8Hif8`、`unsupportOffsetFlag`、dtype 重映射

---

## 1. 低精度数据类型总览

### 1.1 算子中的数据类型角色

`WeightQuantBatchMatmulV2` 的核心公式 $y = x @ \text{ANTIQUANT}(weight) + bias$ 中，张量按角色分为三类，每类支持的 dtype 不同：

| 张量角色 | 支持的低精度 dtype | 高精度对应 | 说明 |
|---|---|---|---|
| **weight（右矩阵）** | INT8, INT4, INT32(→INT4), FP8_E4M3FN, HIFLOAT8, FP4_E2M1 | FP16/BF16 | 反量化的对象，由低比特恢复为高精度 |
| **antiquantScale（反量化 scale）** | FP16, BF16, UINT64, INT64, **FP8_E8M0** | — | scale 的 dtype 决定反量化路径 |
| **antiquantOffset（反量化 offset）** | FP16, BF16, INT32 | — | 可选，FP4/FP8/HIFLOAT8 不支持 offset |
| **quantScale/quantOffset（输出量化）** | FP32, UINT64 / FP32 | — | 输出侧量化，与反量化方向相反 |
| **y（输出）** | FP16, BF16, **INT8** | — | INT8 输出走 VCV 路径 |

> **本文聚焦前两类低精度 dtype**：weight 的 6 种低比特类型 + scale 的 FP8_E8M0 + FixPipe 专用的 UINT64/INT64。INT32 作为 weight 的别名（→INT4）也一并说明。输出侧的 INT8 与 Y 反量化（INT32→FP32→FP16）在 §10 简述。

### 1.2 全部低精度 dtype 速查表

| dtype | C++ 类型 | 位宽 | 位布局 | 角色 | 编译期宏 | 值域/特点 |
|---|---|---|---|---|---|---|
| **INT8** | `int8_t` | 8 | 有符号整数（二进制补码） | weight | `WQBMMV2_S8` | [-128, 127] |
| **INT4** | `AscendC::int4b_t` | 4 | 有符号整数，2 个打包/字节 | weight | `WQBMMV2_S4` | [-8, 7]，高 nibble 在前 |
| **INT32** | `int4b_t`（重映射） | — | — | weight（兼容别名） | `WQBMMV2_S4` | 实为 INT4 的 NZ 打包别名 |
| **FP8_E4M3FN** | `float8_e4m3fn_t` | 8 | `{S1\|E4\|M3}` | weight | `WEIGHT_F8_INPUT` | bias=7，有 NaN |
| **HIFLOAT8** | `hifloat8_t` | 8 | `{S1\|E5\|M2}` | weight | `WEIGHT_F8_INPUT` | E5M2，与 FP8 共用宏 |
| **FP4_E2M1** | `fp4x2_e2m1_t` | 4 | `{S1\|E2\|M1}`，2 个打包/字节 | weight | `F4`（非 MX）/ `MICROSCALING`（MX） | bias=1，±{0,1,2,3} |
| **FP8_E8M0** | `fp8_e8m0_t` | 8 | 纯指数 `{E8}`，无符号无尾数 | **scale（仅 MX）** | `MICROSCALING` | 数值=2^e，e∈[0,255] |
| **UINT64/INT64** | `uint64_t` | 64 | FP16/BF16 位模式的 type-punning | scale（仅 FixPipe） | — | 硬件寄存器直写 |

### 1.3 编译期识别：6 个守卫宏

数据类型在**编译期**由 Tiling Key 驱动的 `#define` 宏选定，定义在 `weight_quant_batch_matmul_v2_arch35_tiling_key.h`。这些宏控制模板特化与代码分支，是理解 arch35 dtype 体系的关键：

```cpp
// weight_quant_batch_matmul_v2_arch35_tiling_key.h:31-77（节选）
#if ORIG_DTYPE_WEIGHT == DT_INT4 || ORIG_DTYPE_WEIGHT == DT_INT32   // INT4 / INT32
  #define WQBMMV2_S4
  #undef DTYPE_WEIGHT
  #define DTYPE_WEIGHT AscendC::int4b_t
#endif
#if ORIG_DTYPE_ANTIQUANT_SCALE == DT_FLOAT8_E8M0                    // MX scale
  #define MICROSCALING
#endif
#if !defined(MICROSCALING) && (ORIG_DTYPE_WEIGHT == DT_FLOAT4_E2M1  // 非 MX 的 FP4
                                 || ORIG_DTYPE_WEIGHT == DT_FLOAT)
  #define F4
  #if ORIG_DTYPE_WEIGHT == DT_FLOAT
    #undef DTYPE_WEIGHT
    #define DTYPE_WEIGHT fp4x2_e2m1_t
  #endif
#endif
#if ORIG_DTYPE_WEIGHT == DT_INT8                                    // INT8
  #define WQBMMV2_S8
#endif
#if ORIG_DTYPE_WEIGHT == DT_INT8 || DT_FLOAT8_E4M3FN || DT_HIFLOAT8 // 8-bit weight 分支
  #define WEIGHT_B8_BRANCH
#endif
#if ORIG_DTYPE_WEIGHT == DT_FLOAT8_E4M3FN || DT_HIFLOAT8            // FP8/HIF8 输入
  #define WEIGHT_F8_INPUT
#endif
```

**宏之间的关键关系**：

| 关系 | 含义 |
|---|---|
| `MICROSCALING` ⊃ FP4 | MX 场景下 FP4 由 `MICROSCALING` 宏独占，`F4` 不定义（`tiling_key.h:42` 的 `!defined(MICROSCALING)` 守卫） |
| `F4` = 非 MX 的 FP4 | scale 为 FP16/BF16，走 RegBase NZ PerGroup 路径，**支持 offset** |
| `WEIGHT_F8_INPUT` ⊃ {FP8_E4M3FN, HIFLOAT8} | 两者共用宏但**微核路径不同**（见 §5、§6） |
| `WEIGHT_B8_BRANCH` ⊃ {INT8, FP8, HIFLOAT8} | 用于缓冲区尺寸归并（`cmct_convertor.h:476` 的 `B8` 谓词） |
| `WQBMMV2_S4` ⊃ {INT4, INT32} | INT32 在 Host/API 侧重映射为 INT4（`tiling.cpp:239-242`）；tiling_key 同步把 `ORIG_DTYPE_WEIGHT` 归一为 `DT_INT4`（`tiling_key.h:36-37`） |

> **`ORIG_DTYPE_WEIGHT` 归一化**：`tiling_key.h:31-38` 在定义 `WQBMMV2_S4` 时不仅重写 `DTYPE_WEIGHT` 为 `int4b_t`，还把 `ORIG_DTYPE_WEIGHT` 强制归一为 `DT_INT4`（`#undef ORIG_DTYPE_WEIGHT` / `#define ORIG_DTYPE_WEIGHT DT_INT4`），使后续所有依赖 `ORIG_DTYPE_WEIGHT` 的守卫（如 `WEIGHT_B8_BRANCH`、`WEIGHT_F8_INPUT`）对 INT32 入参也按 INT4 语义判定。此外 `tiling_key.h:74-77` 有一处**独立的** FLOAT→`fp4x2_e2m1_t` 重定义（与 `F4` 守卫块 `:46-49` 互补），确保 PTA 图模式以 `DT_FLOAT` 传入的 FP4 NZ（C0=2 打包）也能被正确解析为 FP4 寄存器类型。

### 1.4 4-bit 谓词与寄存器打包

arch35 把 INT4 与 FP4 统一视为"4-bit weight"，由两个共用谓词/映射处理：

```cpp
// weight_quant_batch_matmul_v2_reg_base_common.h:65-69
template <typename DtypeWeight>
constexpr bool Is4BitWeight() {
    return (IsSameType<DtypeWeight, int4b_t>::value || IsSameType<DtypeWeight, fp4x2_e2m1_t>::value);
}

// weight_quant_batch_matmul_v2_vf.h:29-36 —— 4-bit 的寄存器实际类型
template <typename TIN> struct RegTensorActualT { using T = TIN; };
template <> struct RegTensorActualT<AscendC::int4b_t> { using T = int4x2_t; };  // 1 字节装 2 个 4-bit
```

`int4x2_t` 是 4-bit 的**打包寄存器类型**：1 字节存 2 个 4-bit 元素（高 nibble = 第一个，低 nibble = 第二个）。`fp4x2_e2m1_t` 同理。所有 4-bit 操作的地址计算都需 `>> 1`（`tool_arch35.h:100-106` 的 `DataCopyPad2D` 4bit 分支、`basic_block_vf_nd.h:466` 的 `VECTOR_REG_WIDTH >> 2`）。

---

## 2. INT8（`int8_t`）—— guard macro `WQBMMV2_S8`

### 2.1 位级表示

8 位有符号二进制补码整数，1 字节 = 1 元素，值域 [-128, 127]。

### 2.2 加载分布：`DIST_UNPACK_B8`

INT8 进寄存器时用 `DIST_UNPACK_B8`，把连续字节**间隔填零**展开为 16-bit 通道：

```
  Vn 1 2 3 4 5 6 7 8 9 a b c d e f g .....   (8-bit each)
  Vd 1 0 2 0 3 0 4 0 5 0 6 0 7 0 8 0 .....   (每 8-bit 后补 0 拼成 16-bit)
```
（`basic_block_vf_nd.h:96-101, 194-197, 399-402, 443-446`）

### 2.3 Cast Trait 与转换路径

```cpp
// basic_block_vf_nd.h:66-71
static constexpr MicroAPI::CastTrait S8_TO_FP16_TRAIT_ODD =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait FP16_TO_BF16_TRAIT =
    {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
```

`RegLayout::ZERO` 的语义（注释 `basic_block_vf_nd.h:259-261`）：每个 8-bit 值**复制填满** 16-bit 通道：

```
  Vn 1 0 2 0 3 0 4 0 5 0 6 0 7 0 8 0 .....
  Vd 1 1 2 2 3 3 4 4 5 5 6 6 7 7 8 8 .....
```

**目标精度分支**（`CastS8RegTensorToF16RegTensor`，`basic_block_vf_nd.h:255-268`）：

| xType | 转换路径 | 是否两步 |
|---|---|---|
| **FP16** | INT8 → FP16（直接，`S8_TO_FP16_TRAIT_ODD`） | 一步 |
| **BF16** | INT8 → FP16 → BF16（无直接 INT8→BF16 指令） | 两步 |

```cpp
if constexpr (!IsSameType<typename MicroAPI::TypeGet<xType>::T, vector_f16>::value) {
    MicroAPI::Cast<half, wType, S8_TO_FP16_TRAIT_ODD>(weightFp16Vreg, weightS8Vreg, maskAll);  // S8->FP16
    MicroAPI::Cast<xType, half, FP16_TO_BF16_TRAIT>(weightF16Vreg, weightFp16Vreg, maskAll);   // FP16->BF16
} else {
    MicroAPI::Cast<xType, wType, S8_TO_FP16_TRAIT_ODD>(weightF16Vreg, weightS8Vreg, maskAll);  // S8->FP16
}
```

### 2.4 使用位置

| 路径 | 微核 | 文件:行 |
|---|---|---|
| BasicBlock ND KN/NK | `AntiQuantB8CommonNdKn` / `AntiQuantB8CommonNdNk` | `basic_block_vf_nd.h:364-456` |
| RegBase ND PerGroup | `AntiquantW8PerGroupNK`（用 `castTraitNorm`/`castTraitF162Bf16`） | `weight_quant_batch_matmul_v2_vf.h:257-343` |
| FixPipe（ASW/IterBatch） | weight 保持 INT8 进 L0B，MMAD 为 INT8×FP16→INT32 | `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` |
| VCV（INT8 输出） | INT8 是**输出**而非输入 | 见 §10 |

### 2.5 约束

- 支持 PerTensor / PerChannel / PerGroup 全部粒度。
- 支持 offset（与 INT4/FP4 不同）。
- FixPipe 路径需 SOC `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` + `__CUBE_S8S4_S4S4__` 编译标志。

---

## 3. INT4（`int4b_t`）—— guard macro `WQBMMV2_S4`

### 3.1 位级表示

4 位有符号整数，**2 个打包在 1 字节内**，高 nibble 为第一个元素：

```
  bit:  7  6  5  4 | 3  2  1  0
       └──INT4 高─┘ └──INT4 低─┘
        s v v v       s v v v
```
值域 [-8, 7]。weight 字节总数 = `K * N / 2`。

### 3.2 加载分布：`DIST_UNPACK4_B8`

4-bit 进寄存器用 `DIST_UNPACK4_B8`，1 字节（2 个 4-bit）展开为 2 个 16-bit 通道（间隔填零）：

```
  Vn 0 1 2 3 4 5 6 7 8 9 a b c d e f   (4-bit each, 0.5 Byte)
  Vd 0 1 x x x x x x 2 3 x x x x x x   (每对补 6 个零拼成 2×16-bit)
```
（`basic_block_vf_nd.h:484-486`、`basic_block_vf_nz.h:80-82`、`basic_block_vf_mx.h:295-297`）

### 3.3 Cast Trait 与转换路径

```cpp
// basic_block_vf_nz.h:50-52
static constexpr MicroAPI::CastTrait CAST_S4_TO_F16_TRAIT =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
```
（ND 路径在 `basic_block_vf_nd.h:478-480, 526-528` 内有同名局部副本 `castS4ToF16Trait`）

`RegLayout::ZERO` 把每个 4-bit 值**复制 4 次填满** 16-bit 通道（注释 `basic_block_vf_nd.h:495-497`、`basic_block_vf_nz.h:87-89`）：

```
  Vn 1 2 0 0 0 0 0 0 3 4 0 0 0 0 0 0
  Vd 1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4
```

**目标精度**：INT4 → FP16 / BF16 均**一步直接**（同一 `CAST_S4_TO_F16_TRAIT`，硬件按目标 xType 解析）：

```cpp
MicroAPI::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);
```
（`basic_block_vf_nd.h:498-499, 549-550`、`basic_block_vf_nz.h:90`、`reg_base_common.h:1038`）

> **与 INT8 的差异**：INT8→BF16 需两步（经 FP16），而 INT4→BF16 一步直达——因为 `CAST_S4_TO_F16_TRAIT` 的 `RegLayout::ZERO` 复制填充方式对 BF16 通道同样适用。

### 3.4 使用位置

| 路径 | 微核 | 文件:行 |
|---|---|---|
| BasicBlock ND NK/KN | `AntiQuantInt4NdNk` / `AntiQuantInt4NdKn` | `basic_block_vf_nd.h:458-559` |
| BasicBlock NZ KN | `AntiQuantInt4NzKnVf` | `basic_block_vf_nz.h:60-109` |
| RegBase NZ PerGroup | `AntiQuantComputeKNGroupWeightNz`（INT4 分支） | `reg_base_common.h:1037-1038` |
| FixPipe | weight 保持 INT4 进 L0B，MMAD 为 S4×FP16→INT32 | `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` |

### 3.5 VCV 路径的 S8S4 两步 cast（INT4→INT8）

当 VCV 路径输出为 INT8（`xType == int8_t`）时，**无直接 INT4→INT8 cast 指令**，需经 FP16 桥接：

```cpp
// basic_block_vf_nz.h:54-56, 111-164 —— AntiQuantS8S4NzKnGroupVf
static constexpr MicroAPI::CastTrait CAST_F16_TO_S8_TRAIT =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
...
MicroAPI::Cast<half, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);  // INT4->FP16
MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);                     // ×scale
MicroAPI::Cast<xType, half, CAST_F16_TO_S8_TRAIT>(weightS8Vreg, weightF16Vreg, maskAll);      // FP16->INT8
```

存储用 `DIST_PACK_B16`（2 个 int8 打包进 1 个 int16）。`Select` + 预加载掩码（`0x00000000ffffffff` ×4）在 16 元素组间挑选正确的 scale 寄存器。该路径用独立 UB 配置 `GetS8S4NzBufferInfo`（`basic_block_config.h:108-123`，含 32B 的 `antiQuantScaleMaskBufferSize`）。

### 3.6 约束

- 支持 PerTensor / PerChannel / PerGroup。
- 支持 offset。
- NZ + INT4 + `transposeWeight=true` 时 y 不能为 INT8（`aclnn...:718-721`）。

---

## 4. INT32 —— INT4 的 NZ 打包别名

INT32 **不是 arch35 的真实 weight dtype**，而是 INT4 在 NZ "int4pack" 打包下（C0=2 nibble 对暴露为一个 int32 lane）的兼容别名。Host 与 API 两侧在入口处统一重映射为 INT4：

```cpp
// op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.cpp:239-242
if (matmulInfoPtr_->bDtype == ge::DT_INT32) {
    matmulInfoPtr_->bDtype = ge::DT_INT4;
    OP_LOGI(opName_, "The conversion of weight from int32 to int4 is completed.");
}

// op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp:1513-1514
if (weight->GetDataType() == DataType::DT_INT32) {
    CHECK_RET(ModifyTensorDtype(tensorWeight, weightTemp, DataType::DT_INT4, executor) == ACLNN_SUCCESS, ...);
```

重映射后，tiling_key 宏 `WQBMMV2_S4` 生效（`tiling_key.h:31-38` 对 `DT_INT4` 和 `DT_INT32` 都定义该宏并改写 `DTYPE_WEIGHT` 为 `int4b_t`），后续完全走 §3 的 INT4 路径。

---

## 5. FP8_E4M3FN（`float8_e4m3fn_t`）—— guard macro `WEIGHT_F8_INPUT`

### 5.1 位级表示

8 位浮点，标准 E4M3 布局：`{sign(1) | exp(4) | mantissa(3)}`，1 字节 = 1 元素，bias = 7，含 NaN 表示。

### 5.2 关键特殊性：无直接 FP8→FP16 packed cast，需奇偶拆分 + FP32 中转

arch35 **没有直接的 packed FP8→FP16 cast 指令**。一个 FP8 寄存器（256B = 256 个 FP8）映射到 FP32 时只能填满一半通道，因此需要把元素**按奇偶位置拆分到 2 个 FP32 寄存器**，再各自转 FP16，最后用按位 `Or` 合并。

### 5.3 Cast Trait

```cpp
// basic_block_vf_nd.h:52-64
// FP8 -> FP32，两个互补位置：
static constexpr MicroAPI::CastTrait FP8_TO_FP32_TRAIT_0 =
    {MicroAPI::RegLayout::ZERO, ..., AscendC::RoundMode::UNKNOWN};   // 偶数位置
static constexpr MicroAPI::CastTrait FP8_TO_FP32_TRAIT_2 =
    {MicroAPI::RegLayout::TWO,  ..., AscendC::RoundMode::UNKNOWN};   // 奇数位置

// FP32 -> FP16，两个互补半寄存器填充：
static constexpr MicroAPI::CastTrait FP32_TO_F16_ODD =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};
static constexpr MicroAPI::CastTrait FP32_TO_F16_EVEN =
    {MicroAPI::RegLayout::ONE,  MicroAPI::SatMode::NO_SAT,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND};
```

### 5.4 转换路径（FP8 → FP32 → FP16，Or 合并）

`AntiQuantFP8NdKnVf`（`basic_block_vf_nd.h:210-253`）与 `AntiQuantFP8NdNkVf`（`:104-155`）：

```cpp
// 注释：奇数、偶数位置分散到2个fp32寄存器存储
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_0>(weightF32Vreg0, weightF8Vreg0, maskAll); // 偶
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_2>(weightF32Vreg1, weightF8Vreg0, maskAll); // 奇
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_0>(weightF32Vreg2, weightF8Vreg1, maskAll);
MicroAPI::Cast<float, wType, FP8_TO_FP32_TRAIT_2>(weightF32Vreg3, weightF8Vreg1, maskAll);

MicroAPI::Cast<xType, float, FP32_TO_F16_ODD>(weightF16Vreg0, weightF32Vreg0, maskAll);
MicroAPI::Cast<xType, float, FP32_TO_F16_EVEN>(weightF16Vreg1, weightF32Vreg1, maskAll);
MicroAPI::Cast<xType, float, FP32_TO_F16_ODD>(weightF16Vreg2, weightF32Vreg2, maskAll);
MicroAPI::Cast<xType, float, FP32_TO_F16_EVEN>(weightF16Vreg3, weightF32Vreg3, maskAll);

// Or-合并两个半满寄存器（ZEROING 模式 ⇒ 空通道为 0）
MicroAPI::Or<uint16_t, MicroAPI::MaskMergeMode::ZEROING>(
    (RegTensor<uint16_t>&)weightF16Vreg0,
    (RegTensor<uint16_t>&)weightF16Vreg0,
    (RegTensor<uint16_t>&)weightF16Vreg1, maskAll);
```

随后是标准 `Add(offset)` / `Mul(scale)`——FP8 **支持 offset**（与 MX 不同）。

### 5.5 派发

```cpp
// weight_quant_batch_matmul_v2_vec_compute.h:841-852 —— AntiQuantProcessNd
} else if constexpr (IsSameType<wType, fp8_e4m3fn_t>::value) {
    if constexpr (wqmmConfig.bTrans) {
        AscendC::VF_CALL<AntiQuantFP8NdNkVf<...>>(addressParam, calculateParam);
    } else {
        AscendC::VF_CALL<AntiQuantFP8NdKnVf<...>>(addressParam, calculateParam);
    }
}
```

> FP8 在 `AntiQuantProcessNd` 中独占第二路 `else if`（与 INT8/HIFLOAT8 的第一路、INT4 的 `else` 第三路并列）。完整三路决策树见 §17.2。

### 5.6 约束（`CheckValForWeightFp8Hif8`，`aclnn...:758-791`）

- **仅 PerChannel**：Tiling 层把 PerTensor → PerChannel（`tiling.cpp:234-237`）；API 层 PerTensor 仅当 N=1 时允许（等价 PerChannel）。
- **不支持 MX**：`antiquantScale == DT_FLOAT8_E8M0` 被拒（`aclnn...:766-771`）。
- **不支持 PerGroup**：`antiquantGroupSize > 0` 被拒（`aclnn...:774-780`）。
- **不支持 offset**：`unsupportOffsetFlag` 覆盖 FP8_E4M3FN（`aclnn...:945-951`）。
- 仅 ND 格式（NZ weight 仅限 INT4/FLOAT4_E2M1/INT8，`aclnn...:1062-1066`）。

---

## 6. HIFLOAT8（`hifloat8_t`）—— guard macro `WEIGHT_F8_INPUT`（与 FP8 共用）

### 6.1 位级表示

8 位浮点，E5M2 布局：`{sign(1) | exp(5) | mantissa(2)}`，bias = 15。

### 6.2 关键特殊性：复用 INT8 cast 路径，不走 FP8 奇偶拆分

**这是 arch35 dtype 体系中最易误解的一点**：HIFLOAT8 与 FP8_E4M3FN 共用 `WEIGHT_F8_INPUT` 宏（`tiling_key.h:70-72`），但二者在微核层**走向完全不同**。HIFLOAT8 被派发到与 INT8 **相同**的 `AntiQuantB8CommonNd*` 路径，复用 `S8_TO_FP16_TRAIT_ODD` 直接 cast，**不走** FP8 的奇偶 FP32 中转：

```cpp
// weight_quant_batch_matmul_v2_vec_compute.h:829-840 —— AntiQuantProcessNd
if constexpr (IsSameType<wType, int8_t>::value || IsSameType<wType, hifloat8_t>::value) {
    if constexpr (wqmmConfig.bTrans) {
        AntiQuantB8CommonNdNk<xType, wType, wqmmConfig, vecConfig>(...);   // 与 INT8 同路径
    } else {
        AntiQuantB8CommonNdKn<xType, wType, wqmmConfig, vecConfig>(...);
    }
} else if constexpr (IsSameType<wType, fp8_e4m3fn_t>::value) {
    // ... FP8 奇偶拆分路径（§5）...
}
```

> HIFLOAT8 与 INT8 在 `AntiQuantProcessNd` 第一路用 `||` 合并（`vec_compute.h:829`），是二者共用 cast 路径的派发层根因。完整三路决策树见 §17.2。

CMCT 库同样把 HIFLOAT8 与 INT8/FP8 归并为 `B8`（`cmct_convertor.h:476-478`）：

```cpp
static constexpr bool B8 = IsSameType<DTYPE_WEIGHT, int8_t>::value ||
                           IsSameType<DTYPE_WEIGHT, float8_e4m3_t>::value ||
                           IsSameType<DTYPE_WEIGHT, hifloat8_t>::value;
```

### 6.3 转换路径

| xType | 转换路径 |
|---|---|
| **FP16** | HIFLOAT8 → FP16（直接，`S8_TO_FP16_TRAIT_ODD`，复用 INT8 硬件 cast） |
| **BF16** | HIFLOAT8 → FP16 → BF16（两步） |

加载用 `DIST_UNPACK_B8`（与 INT8 完全一致）。

### 6.4 约束

与 FP8_E4M3FN 完全相同（同一 `CheckValForWeightFp8Hif8`）：仅 PerChannel、无 MX、无 PerGroup、无 offset、仅 ND。

> **FP8 vs HIFLOAT8 对照**：二者同属 `WEIGHT_F8_INPUT`，约束一致，但**微核 cast 路径不同**——FP8_E4M3FN 需 4 次 Cast + 2 次 Or 的奇偶 FP32 中转；HIFLOAT8 直接复用 INT8 的单步 `S8_TO_FP16_TRAIT_ODD`。这是因为硬件对 E5M2 的位模式可直接按 INT8 通道解释 cast，而 E4M3 不行。

---

## 7. FP4_E2M1（`fp4x2_e2m1_t`）—— guard macro `F4`（非 MX）/ `MICROSCALING`（MX）

### 7.1 位级表示

4 位浮点，`{sign(1) | exp(2) | mantissa(1)}`，bias = 1，**2 个打包在 1 字节内**（高 nibble 在前）：

```
  bit:  7  6  5  4 | 3  2  1  0
       └──FP4 高──┘ └──FP4 低──┘
        s e e m       s e e m
```
值域 ±{0, 1, 2, 3}（含 subnormal）。weight 字节总数 = `K * N / 2`。

### 7.2 两条完全独立的代码路径

FP4 是唯一有**两条互斥路径**的 dtype，由 scale 的 dtype 决定：

| 路径 | 宏 | scale dtype | offset | 分组 | 文件 |
|---|---|---|---|---|---|
| **MX** | `MICROSCALING` | FP8_E8M0 | **无** | 固定 32 | `basic_block_vf_mx.h` |
| **非 MX（F4）** | `F4` | FP16/BF16 | **支持** | PerGroup（可配） | `reg_base_common.h` |

互斥性来自 `tiling_key.h:42`：`F4` 仅在 `!defined(MICROSCALING)` 时定义。MX 的完整数据流详见 [arch35 Microscaling 详细介绍](arch35_microscaling.md)，本节聚焦 FP4 类型本身的 cast。

### 7.3 Cast Trait

```cpp
// basic_block_vf_mx.h:66-72
static constexpr MicroAPI::CastTrait CAST_BF16_TO_FP16_TRAIT =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait CAST_FP4_TO_BF16_TRAIT =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
```

`RegLayout::ZERO` 把每个 4-bit FP4 复制 4 次填满 16-bit 通道（注释 `basic_block_vf_mx.h:119-121`）：

```
  Vn 1 2 0 0 0 0 0 0 3 4 0 0 0 0 0 0
  Vd 1 1 1 1 2 2 2 2 3 3 3 3 4 4 4 4
```

加载用 `DIST_UNPACK4_B8`（与 INT4 相同）。

### 7.4 转换路径：无直接 FP4→FP16 指令，必经 BF16

`CastFp4ToF16`（`basic_block_vf_mx.h:115-129`）—— **MX 与非 MX 共用此函数**：

| xType | 转换路径 | 是否两步 |
|---|---|---|
| **BF16** | FP4 → BF16（直接，`CAST_FP4_TO_BF16_TRAIT`） | 一步 |
| **FP16** | FP4 → BF16 → FP16（无直接 FP4→FP16 指令） | 两步 |

```cpp
if constexpr (!IsSameType<typename MicroAPI::TypeGet<xType>::T, vector_f16>::value) {
    MicroAPI::Cast<xType, wType, CAST_FP4_TO_BF16_TRAIT>(f16Vreg, fp4Vreg, maskAll);     // FP4->BF16
} else {
    // FP4-->FP16指令不支持，需要转换为BF16再转换为FP16
    RegTensor<bfloat16_t> bF16Vreg;
    MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(bF16Vreg, fp4Vreg, maskAll);  // FP4->BF16
    MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(f16Vreg, bF16Vreg, maskAll); // BF16->FP16
}
```

### 7.5 非 MX 的 FP4（F4 宏）—— RegBase NZ PerGroup

当 weight 是 FP4 但 scale 是 FP16/BF16 时，走 RegBase NZ PerGroup 路径。**同一微核 `AntiQuantComputeKNGroupWeightNz` 通过 `IsSameType` 编译期分支同时处理 INT4 和 FP4**（`reg_base_common.h:1026-1036`）：

```cpp
if constexpr (IsSameType<wType, fp4x2_e2m1_t>::value) {
    if constexpr (!IsSameType<xType, half>::value) {
        MicroAPI::Cast<xType, wType, CAST_FP4_TO_BF16_TRAIT>(wNzF16Part0, wNz4BitPart0, preg);  // FP4->BF16
    } else {
        RegTensor<bfloat16_t> weightBF16Vreg0;
        MicroAPI::Cast<bfloat16_t, wType, CAST_FP4_TO_BF16_TRAIT>(weightBF16Vreg0, wNz4BitPart0, preg);
        MicroAPI::Cast<xType, bfloat16_t, CAST_BF16_TO_FP16_TRAIT>(wNzF16Part0, weightBF16Vreg0, preg);
    }
} else {
    MicroAPI::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(wNzF16Part0, wNz4BitPart0, preg);  // INT4 路径
}
```

**非 MX FP4 与 MX FP4 的差异**：
- 非 MX 用 FP16/BF16 scale（直接 `Mul`），MX 用 E8M0 scale（先位级转 BF16 再 `Mul`）。
- 非 MX **支持 offset**（`if constexpr (hasAntiQuantOffset) Add(...)` 存在），MX **恒无 offset**。
- 非 MX 分组大小可配（PerGroup），MX 固定 32。
- 非 MX 仅 RegBase NZ PerGroup 一条路径；MX 走 BasicBlock/CMCT 多条路径。

### 7.6 Host 侧 FP4 检测与约束

- **MX 检测**（`CheckMicroScalingCondition`，`aclnn...:323-342`）：`weight==FLOAT4_E2M1 && scale==FLOAT8_E8M0` ⇒ `microScalingFlag`，强制 `groupSize==32`、`offset==nullptr`。
- **非 MX FP4**（`CheckValForWeightFp4`，`aclnn...:735-756`）：FP4 + 非 E8M0 scale ⇒ `antiquantGroupSize` 必须 > 0（仅 PerGroup）。
- **NZ FP4 需 `transB==false`**（`aclnn...:724-730`）。
- PTA 图模式传 FP4 NZ（C0=2 打包）为 `DT_FLOAT`，tiling 修正为 `DT_FLOAT4_E2M1`（`tiling.cpp:244-247`），tiling_key 再改写 `DTYPE_WEIGHT` 为 `fp4x2_e2m1_t`（`tiling_key.h:74-77`）。
- **不支持 offset**：FP4 在 `unsupportOffsetFlag` 内（`aclnn...:945-951`）——注意这针对 MX；非 MX 的 F4 路径代码层支持 offset，但 API 层对 FP4 一律禁 offset。

---

## 8. FP8_E8M0（`fp8_e8m0_t`）—— MX 专用 scale 类型，guard macro `MICROSCALING`

### 8.1 位级表示

8 位**纯指数**格式，无符号位、无尾数位：

```
  bit:  7  6  5  4  3  2  1  0
       └───── e（8 位无符号指数）────┘
```
数值 = $2^e$，$e \in [0, 255]$。即 scale 只能是 2 的幂：$2^0, 2^1, \ldots, 2^{255}$。scale 形状 `(N, K/32)`：每 32 个 weight（沿 K）共享 1 个 E8M0 字节。

### 8.2 MX 由 scale dtype 触发，而非 weight dtype

```cpp
// op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.cpp:208-209
if (matmulInfo.antiQuantScaleDtype == ge::DT_FLOAT8_E8M0) {
    matmulInfo.antiQuantType = QuantType::MX;
}
// op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h:39-41
#if defined(ORIG_DTYPE_ANTIQUANT_SCALE) && (ORIG_DTYPE_ANTIQUANT_SCALE == DT_FLOAT8_E8M0)
  #define MICROSCALING
#endif
```

MX 要求 FP4 weight + E8M0 scale + `groupSize == 32` + **无 offset**。

### 8.3 位级 E8M0 → BF16 转换巧思（`MxScaleVf`）

E8M0 是 arch35 中**唯一有专属 cast 逻辑的 scale dtype**（其余 scale dtype 直接消费或 type-pun）。核心是利用 E8M0 的 8 位指数域**宽度恰好等于 BF16 的 8 位指数域**，但 BF16 多一个前导符号位。用两条寄存器指令即可完成转换，无需 LUT、无需浮点运算：

```cpp
// basic_block_vf_mx.h:74-113 —— MxScaleVf
RegTensor<uint8_t> zeroVreg;
MicroAPI::Duplicate(zeroVreg, 0);

// 步骤1: Interleave 把 E8M0 字节与零字节交织 → 每个 scale 字节落入 16-bit 半字的高字节
//   [s1, 0, s2, 0, ...]  => 0xAB00（对应字节 0xAB）
MicroAPI::Interleave(antiQuantScaleE8m0Vreg0, antiQuantScaleE8m0Vreg1, zeroVreg, antiQuantScaleE8m0Vreg0);

// 步骤2(BF16 目标): 逻辑右移 SHIFT_FOR_BF16=1 位
//   0xAB00 >> 1 = 0x5580 = [sign=0 | exp=0xAB(171) | mantissa=0]
//   => BF16 = 2^(171-127) = 2^44  （E8M0 原值 2^171；差常数 2^-127）
MicroAPI::ShiftRights((RegTensor<uint16_t>&)antiQuantScaleF16Vreg0,
                      (RegTensor<uint16_t>&)antiQuantScaleE8m0Vreg0, SHIFT_FOR_BF16, maskAll);
```

常量 `SHIFT_FOR_BF16 = 1`（`basic_block_config.h:30`）。结果 BF16 值 = E8M0 × $2^{-127}$（一个所有组均匀吸收的常数因子，不影响组间相对比例）。`Interleave` 2 倍上采样使一个 E8M0 寄存器（256 字节 = 256 scale）变成两个 halfword 寄存器（各 128 BF16，共 256 BF16 scale）。

**FP16 目标**：无直接 E8M0→FP16，走 E8M0 → BF16 → FP16 两步（`basic_block_vf_mx.h:100-112`）。

### 8.4 E8M0 scale 预处理微核

| 微核 | 方向 | 加载分布 | 说明 | 文件:行 |
|---|---|---|---|---|
| `MxNkScaleVf` | NK | `DIST_US_B8`（2× 上采样 `s1 s1 s2 s2 ...`） | 每次处理 128 个 E8M0 → 256 个 F16 | `basic_block_vf_mx.h:131-158` |
| `MxKnScaleVf` | KN | `DIST_NORM`（逐字节） | 每次处理 256 个 E8M0 | `basic_block_vf_mx.h:160-187` |

### 8.5 MX weight 微核（FP4 × cast-scale）

| 微核 | 方向 | 关键优化 | 文件:行 |
|---|---|---|---|
| `MxNkWeightVf` | NK | scale 广播 `DIST_E2B_B16`（1 scale → 16 通道） | `basic_block_vf_mx.h:189-234` |
| `MxKnWeightVf` | KN | **内层 `MX_GROUPSIZE=32` 循环复用同一 scale 寄存器**——MX 核心性能优化（1 次 scale load 服务 32 次 weight 乘法） | `basic_block_vf_mx.h:236-276` |
| `AntiQuantFp4NzKnVf` | NZ KN | scale 广播 `DIST_BLK`（16→128），三层嵌套 `loopN1 × loopGroupNum × loopInnerNum` | `basic_block_vf_mx.h:278-316` |

### 8.6 MX 专属 UB 布局：`antiQuantScaleAfterCastUb`

MX 是唯一需要"scale cast 后缓冲"的路径。`GetMxFp4NdBufferInfo` / `GetMxFp4NzBufferInfo`（`basic_block_config.h:142-174`）：

| 缓冲 | ND-MX | NZ-MX |
|---|---|---|
| scale raw | 8KB（int8 单位） | 8KB |
| **scale-after-cast** | **32KB（half）** | **16KB** |
| offset | 0 | 0 |
| high-bit 输出 | 66KB | 128KB |
| weight low-bit | 128KB | 64KB |
| 输出 buffer num | 2（双缓冲） | 4（四缓冲） |

### 8.7 约束

- `groupSize` 必须为 32（`tiling.cpp:632`，`MICROSCALING_GROUP_SIZE = 32`）。
- 无 offset（`aclnn...:326-338`，`microScalingFlag` ⇒ `antiquantOffsetOptional` 必须为 null）。
- NZ FP4 需 `transB == false`（`aclnn...:724-730`）。
- `quantScale`/`quantOffset` 为 null；`y` 为 FP16/BF16。
- MX 高性能场景判定：`CheckWeightMicroscalingFp4Scene`（`adaptive_split_tiling.cpp:533-540`）—— `scale==E8M0 && weight==FP4`。

---

## 9. UINT64 / INT64 —— FixPipe 专用 scale（type-punning）

### 9.1 角色与原理

UINT64/INT64 **不是 weight dtype**，而是 `antiquantScale` 的 dtype，**仅用于 FixPipe 硬件反量化路径**（ASW / IterBatch）。其原理是 **type-punning**：把 FP16/BF16 scale 的位模式按 64 位整数读取，直接写入 FixPipe 硬件寄存器，硬件按浮点解释执行乘法。

### 9.2 Type-punning 实现

```cpp
// weight_quant_batch_matmul_v2_adaptive_sliding_window.h:117-121 —— UpdateGlobalAddr
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale);   // 读 FP16 位为 uint64
} else {
    scaleGlobal_.SetGlobalBuffer((__gm__ uint64_t*)antiquantScale);     // PerChannel: uint64 向量
}
```

计算时（`:207-223`，`SetMMParaAndCompute`）：

```cpp
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    mm_.SetQuantScalar(block_.offset_.scaleScalar);                  // 标量 scale
} else {
    mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]);    // per-N 向量 scale
}
mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);            // B 保持 INT8/INT4（不反量化）
mm_.Iterate();
mm_.GetTensorC(cGlobal_[block_.offset_.offsetC]);                    // 触发 FixPipe L0C->GM 反量化
```

### 9.3 同一硬件 API 的双重用途

`SetQuantScalar` / `SetQuantVector` 这同一组硬件 API 被**重载用于两个方向**：

| 用途 | scale 来源 | B/y 状态 | 路径 |
|---|---|---|---|
| **输入反量化**（antiquant） | `antiquantScale`（uint64 type-pun） | B 保持低比特进 L0B，MMAD 为 INT8×FP16→INT32 | ASW / IterBatch |
| **输出量化**（quant） | `quantScale`（uint64 type-pun） | y 输出为 INT8 | BasicBlock INT8 输出（`cube_compute.h:77,89,153-155`） |

输出侧 `quantScaleValue_ = this->quantScaleGlobal_.GetValue(0)`（`cube_compute.h:405`）。

### 9.4 约束（`CheckAntiQuantDtype`，`tiling.cpp:764-813`）

- UINT64/INT64 scale ⇒ SOC 必须为 `ASCEND910B`，**x（A）dtype 必须为 FP16**，offset（若有）必须为 `DT_INT32`。
- 这是 legacy 的"int64 scale" FixPipe 路径；arch35（DAV_3510）FixPipe 也支持普通 FP16/BF16 scale 经同一 API。

### 9.5 FixPipe 路径约束

- 仅 `PER_TENSOR` / `PER_CHANNEL`（`tiling_key.h:588-607`）。
- `HAS_ANTIQUANT_OFFSET = 0`（FixPipe 不支持 offset）。
- `IS_WEIGHT_NZ = 0`（仅 ND）。
- SOC `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` + `__CUBE_S8S4_S4S4__` 编译标志。
- AIC_ONLY：`if ASCEND_IS_AIV { return; }`，AIV 不参与（`adaptive_sliding_window.h:100-102, 135-137`）。

---

## 10. 输出侧低精度：INT8 输出与 Y 反量化（VCV 路径）

本节简述输出侧的低精度处理，完整内容见 [arch35 输出反量化详细介绍](arch35_output_dequant.md)。

### 10.1 VCV 路径的 Y 反量化（INT32 → FP32 → FP16/BF16）

VCV 路径中 MMAD 累加结果为 INT32（存 L0C），需在 AIV 上反量化为 FP16/BF16。公式：$y = (\text{cast\_fp32}(y_{int32}) \times cScale \times kScale) + bias$，再 cast 到 FP16/BF16。

```cpp
// anti_quant_y_vf.h:39-44
static constexpr MicroAPI::CastTrait C32_TO_FP32_TRAIT =
    {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};     // INT32 -> FP32
static constexpr MicroAPI::CastTrait FP32_TO_F16 =
    {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
     MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};     // FP32 -> FP16/BF16
```

转换（`anti_quant_y_vf.h:73-88`）：

```cpp
MicroAPI::DataCopy<int32_t, DIST_NORM>(yOriginVreg, ... + yOffset);              // 从 L0C 读 INT32
MicroAPI::DataCopy<float, DIST_BRC_B32>(antiQuantKScaleVreg, ... + mId);         // kScale 广播(1->64 FP32)
MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);  // INT32 -> FP32
MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                       // × cScale (per-N, FP32)
MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                       // × kScale (per-M, FP32)
if constexpr (hasBias) MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll);
MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);            // FP32 -> FP16/BF16
MicroAPI::DataCopy<yType, DIST_PACK_B32>(yPhyAddr + ubYOffset * 2, yF16Vreg, yResultMask);  // 4 FP16/32-bit
```

- `cScale` = perChannelScale（FP32，沿 N），`DIST_NORM` 加载，沿 M 广播。
- `kScale` = perTokenScale（FP32，沿 M），`DIST_BRC_B32` 加载（1→64），沿 N 广播。
- `DIST_PACK_B32` 存储：4 FP16 打包进 1 个 32-bit 槽，故 `ubYOffset * 2`。

---

## 11. Cast Trait 与转换路径总览表

下表是全部低精度 dtype 的 cast 路径权威速查。所有 Cast Trait 的定义位置：

| Cast Trait | 定义位置 |
|---|---|
| `castTraitNorm`, `castTraitF162Bf16` | `weight_quant_batch_matmul_v2_vf.h:38-44` |
| `CAST_S4_TO_F16_TRAIT`, `CAST_F16_TO_S8_TRAIT` | `basic_block_vf_nz.h:50-56` |
| `CAST_FP4_TO_BF16_TRAIT`, `CAST_BF16_TO_FP16_TRAIT` | `basic_block_vf_mx.h:66-72` |
| `FP8_TO_FP32_TRAIT_0/2`, `FP32_TO_F16_ODD/EVEN`, `S8_TO_FP16_TRAIT_ODD`, `FP16_TO_BF16_TRAIT` | `basic_block_vf_nd.h:52-71` |
| `C32_TO_FP32_TRAIT`, `FP32_TO_F16` | `anti_quant_y_vf.h:39-44` |

### 11.1 weight → 高精度转换路径

| dtype | 宏 | Cast Trait(s) | LoadDist | → FP16 | → BF16 | 两步? |
|---|---|---|---|---|---|---|
| **INT8** | `WQBMMV2_S8` | `S8_TO_FP16_TRAIT_ODD`(ZERO); `FP16_TO_BF16_TRAIT` | `DIST_UNPACK_B8` | INT8→FP16（直接） | INT8→FP16→BF16 | 仅 BF16 |
| **INT4** | `WQBMMV2_S4` | `CAST_S4_TO_F16_TRAIT`(ZERO) | `DIST_UNPACK4_B8` | INT4→FP16（直接） | INT4→BF16（直接） | 否 |
| **INT32** | `WQBMMV2_S4` | （同 INT4） | （同 INT4） | （重映射为 INT4） | — | — |
| **FP8_E4M3FN** | `WEIGHT_F8_INPUT` | `FP8_TO_FP32_TRAIT_0/2`(ZERO/TWO); `FP32_TO_F16_ODD/EVEN`(ZERO/ONE, CAST_ROUND) | `DIST_UNPACK_B8` | FP8→FP32(奇+偶)→FP16(奇+偶)→Or 合并 | 同（xType 模板化） | 总是（FP32 中转） |
| **HIFLOAT8** | `WEIGHT_F8_INPUT` | `S8_TO_FP16_TRAIT_ODD`（**复用 INT8 路径**） | `DIST_UNPACK_B8` | HF8→FP16（直接） | HF8→FP16→BF16 | 仅 BF16 |
| **FP4_E2M1** (MX) | `MICROSCALING` | `CAST_FP4_TO_BF16_TRAIT`(ZERO); `CAST_BF16_TO_FP16_TRAIT` | `DIST_UNPACK4_B8` | FP4→BF16→FP16 | FP4→BF16（直接） | 仅 FP16 |
| **FP4_E2M1** (非 MX) | `F4` | （同 MX） | `DIST_UNPACK4_B8` | FP4→BF16→FP16 | FP4→BF16（直接） | 仅 FP16 |

### 11.2 scale → 高精度转换路径

| scale dtype | 宏 | 转换方式 | → FP16 | → BF16 | 路径 |
|---|---|---|---|---|---|
| **FP8_E8M0** | `MICROSCALING` | 位级 `Interleave` + `ShiftRights(1)` | E8M0→BF16→FP16（两步） | E8M0→BF16（`MxScaleVf`） | 仅 MX |
| **UINT64/INT64** | — | type-punning（无 cast） | `*((uint64_t*)scale)` → `SetQuantScalar/Vector` | — | 仅 FixPipe |
| **FP16/BF16** | — | 直接消费（无 cast） | 直接 `Mul` | 直接 `Mul` | 通用 |

### 11.3 输出侧转换（Y 反量化）

| 转换 | Cast Trait(s) | 路径 |
|---|---|---|
| INT32 → FP32 → FP16/BF16 | `C32_TO_FP32_TRAIT`(CAST_RINT); `FP32_TO_F16`(NO_SAT, CAST_RINT) | VCV Y 反量化 |
| FP16 → INT8（VCV 输出） | `CAST_F16_TO_S8_TRAIT`(ZERO, NO_SAT, CAST_RINT) | S8S4 两步 cast |

---

## 12. UB 缓冲布局按 dtype 分化

`GetBufferConfig`（`basic_block_config.h:176-196`）按 `antiQuantType` 与 `weightFormat` 选 5 种 `UbBufferInfo` 之一。差异主要在 4-bit vs 8-bit 的 low-bit 缓冲尺寸、以及 MX 专属的 scale-after-cast 缓冲：

| 配置 | 触发条件 | weight low-bit | high-bit 输出 | scale | scale-after-cast | offset | 输出 buffer num | 文件:行 |
|---|---|---|---|---|---|---|---|---|
| `GetNzBufferInfo` | NZ, 非 MX, 非 S8S4 | 112KB(int8 单位) | 128KB(half) | 4KB | 0 | 4KB | 4 | `:91-106` |
| `GetS8S4NzBufferInfo` | NZ, xType==int8 (VCV S8S4) | 96KB(int8) | 128KB(int8) | 12KB | 0 | 0 | 4 | `:108-123` |
| `GetNdBufferInfo` | ND, 非 MX | 174KB(int8) | 66KB(half) | 4KB | 0 | 4KB | 2 | `:125-140` |
| `GetMxFp4NdBufferInfo` | ND, MX | 128KB(int8) | 66KB(half) | 8KB(int8) | **32KB(half)** | 0 | 2 | `:142-157` |
| `GetMxFp4NzBufferInfo` | NZ, MX | 64KB(int8) | 128KB(half) | 8KB(int8) | **16KB(half)** | 0 | 4 | `:159-174` |

> - `GetKBUnit<T>()`（`tool_arch35.h:110-123`）按元素位宽换算 KB 对应元素数：int4b_t=2048、int8_t=1024、half=512、float=256。
> - `antiQuantScaleAfterCastUbTotalSize` **仅 MX 非零**（E8M0→F16 cast 缓冲）。
> - `antiQuantScaleMaskBufferSize` **仅 S8S4 非零**（32B，4 个 uint64 掩码）。
> - `GetVfConfig`（`:203-221`）按格式/转置/MX 决定 `(vfNStandardLen, vfKStandardLen)`，MX NZ 用 `32*GetKBUnit<half>()/ubMte2InnerSize` 动态计算。

---

## 13. Tiling Key 按 dtype 的模板特化块

`weight_quant_batch_matmul_v2_arch35_tiling_key.h` 的 `ASCENDC_TPL_SEL` 区块按 dtype 守卫宏组合出特化块。下表列出主要的 dtype→路径映射（完整派发逻辑见 [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)）：

| 守卫条件 | dtype | ANTIQUANT_TYPE | SUB_ALGORITHM | IS_WEIGHT_NZ | 结构体 |
|---|---|---|---|---|---|
| `MICROSCALING && !WEIGHT_ND` | MX FP4 NZ | MX | N_FIRST_TAIL_RESPLIT | 1 | ASTilingDataParams |
| `MICROSCALING && WEIGHT_ND` (transB) | MX FP4 ND | MX | N_FIRST_TAIL_RESPLIT | 0 | ASTilingDataParams |
| `MICROSCALING && WEIGHT_ND` (!transB) | MX FP4 ND | MX | N_FIRST_BASIC_BLOCK | 0 | ASTilingDataParams |
| `F4 && !WEIGHT_ND` | FP4 非 MX NZ | PER_GROUP | ANTI_REG_SCSC | 1 | RegBaseTilingDataParams |
| `WQBMMV2_S4 && !WEIGHT_ND` | INT4 NZ | PER_GROUP | ANTI_REG_SCSC | 1 | RegBaseTilingDataParams |
| `WQBMMV2_S4 && !WEIGHT_ND` | INT4 NZ | PER_CHANNEL | N_FIRST_TAIL_RESPLIT | 1 | ASTilingDataParams |
| `(S8\|S4) && WEIGHT_ND` | INT8/INT4 ND | PER_GROUP | ANTI_REG_SCSC | 0 | RegBaseTilingDataParams |
| `(S8\|S4) && WEIGHT_ND` | INT8/INT4 ND | PER_TENSOR/CHANNEL | N_FIRST_BASIC_BLOCK | 0 | ASTilingDataParams |
| `WEIGHT_F8_INPUT && WEIGHT_ND` | FP8/HIF8 ND | PER_CHANNEL | N_FIRST_BASIC_BLOCK/TAIL_RESPLIT | 0 | ASTilingDataParams |
| `WQBMMV2_S8 && !WEIGHT_ND` | INT8 NZ | PER_CHANNEL/PER_GROUP | CUSTOM_BACKWARD_COMPATIBLE | 1 | TilingData |
| `S8S4` (FixPipe) | INT8/INT4 ND | PER_TENSOR/PER_CHANNEL | ASW/ITERATE_BATCH | 0 | ASWTilingDataParams |

> **规律**：4-bit NZ（INT4/FP4 非 MX）走 RegBase 或 TailResplit；8-bit ND（INT8/FP8/HIF8）走 BasicBlock/TailResplit；MX FP4 走 BasicBlock/TailResplit（视 transB）；FixPipe（ASW/IterBatch）仅 INT8/INT4 + PerTensor/PerChannel。

---

## 14. Host 侧 dtype 识别与约束汇总

### 14.1 dtype 重映射（入口统一）

| 原始 dtype | 重映射为 | 位置 | 原因 |
|---|---|---|---|
| `DT_INT32` | `DT_INT4` | `tiling.cpp:239-242`, `aclnn...:1513` | INT4 的 NZ int4pack 别名 |
| `DT_FLOAT` | `DT_FLOAT4_E2M1` | `tiling.cpp:244-247`, `aclnn...:1519` | PTA 图模式 FP4 NZ (C0=2) 打包 |
| `FORMAT_FRACTAL_NZ_C0_2` | `FORMAT_FRACTAL_NZ` | `tiling.cpp:248-251` | NZ C0=2 格式归一 |

### 14.2 AntiQuantType 判定（`tiling.cpp:207-218`）

| 条件 | AntiQuantType |
|---|---|
| `antiQuantScaleDtype == DT_FLOAT8_E8M0` | **MX**（最高优先级，忽略 shape） |
| `scaleShapeSize == 1` | PER_TENSOR |
| `groupSize > 0` | PER_GROUP |
| else | PER_CHANNEL |

### 14.3 各 dtype 的约束矩阵

| dtype | PerTensor | PerChannel | PerGroup | MX | offset | NZ | ND |
|---|---|---|---|---|---|---|---|
| **INT8** | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ |
| **INT4** | ✓ | ✓ | ✓ | — | ✓ | ✓ | ✓ |
| **FP8_E4M3FN** | ✗(→PerChannel) | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ |
| **HIFLOAT8** | ✗(→PerChannel) | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ |
| **FP4_E2M1** (MX) | — | — | — | ✓(g=32) | ✗ | ✓(transB=F) | ✓ |
| **FP4_E2M1** (非 MX) | ✗ | ✗ | ✓ | — | ✗(API 禁) | ✓(transB=F) | — |

> - FP8/HIF8 的 PerTensor 在 Tiling 层自动提升为 PerChannel（`tiling.cpp:234-237`），API 层仅 N=1 时允许 PerTensor（等价 PerChannel）。
> - FP4 非 MX 仅 PerGroup（`aclnn...:748-753`），且代码层 F4 路径支持 offset 但 API 层对 FP4 一律禁 offset（`unsupportOffsetFlag`）。
> - NZ weight 仅限 INT4/FLOAT4_E2M1/INT8（`aclnn...:1062-1066`）。

### 14.4 支持的 dtype 列表

```cpp
// aclnn_weight_quant_batch_matmul_v2.cpp:80 —— 支持的 weight dtype
{DT_INT8, DT_INT4, DT_FLOAT8_E4M3FN, DT_HIFLOAT8, DT_FLOAT4_E2M1}
// :82 —— 支持的 scale dtype
{DT_FLOAT16, DT_BF16, DT_FLOAT8_E8M0}
// tiling.cpp:49 —— Host 侧支持的 weight dtype（含别名）
{INT32, INT8, FLOAT8_E4M3FN, HIFLOAT8, INT4, FLOAT4_E2M1, FLOAT}
// tiling.cpp:50-51 —— 8-bit weight 列表
{INT8, FLOAT8_E4M3FN, HIFLOAT8}
```

---

## 15. 关键常量速查

| 常量 | 值 | 含义 | 位置 |
|---|---|---|---|
| `MX_GROUPSIZE` | 32 | MX 固定分组大小 | `tool_arch35.h:48` |
| `MICROSCALING_GROUP_SIZE` | 32 | MX groupSize 校验值 | `tiling.cpp:35` |
| `SHIFT_FOR_BF16` | 1 | E8M0→BF16 逻辑右移位数 | `basic_block_config.h:30` |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | NZ weight F16 UB 步长 | `basic_block_config.h:29` |
| `VEC_MAX_ELEM_B16` | 128 | B16 寄存器元素数（=VECTOR_REG_WIDTH/sizeof(half)） | `tool_arch35.h:49` |
| `C0_SIZE_B8` | 32 | 8-bit C0 尺寸 | `tool_arch35.h:51` |
| `FP32_BLOCK_SIZE` | 8 | FP32 块大小 | `tool_arch35.h:50` |
| `ANTIQUANT_GROUP_SIZE_MIN_VALUE` | 32 | groupSize 最小值（MX 校验） | `aclnn...:329` |
| `GetKBUnit<int4b_t>` | 2048 | 4-bit 1KB 元素数 | `tool_arch35.h:113-115` |
| `GetKBUnit<int8_t>` | 1024 | 8-bit 1KB 元素数 | `tool_arch35.h:116-117` |
| `GetKBUnit<half>` | 512 | 16-bit 1KB 元素数 | `tool_arch35.h:122` |

---

## 16. 架构性观察

1. **FP8_E4M3FN 与 HIFLOAT8 在微核层分道扬镳**：尽管共用 `WEIGHT_F8_INPUT` 宏、约束完全相同，FP8_E4M3FN 需 4 次 Cast + 2 次 Or 的奇偶 FP32 中转（无直接 packed FP8→FP16 指令），HIFLOAT8 却复用 INT8 的单步 `S8_TO_FP16_TRAIT_ODD` 直接 cast。这是 arch35 dtype 体系中最重要的一处不对称。

2. **FP4 有两条互斥路径**：(a) MX（`MICROSCALING`）—— FP4 weight + E8M0 scale + 无 offset + 固定 g=32，走 `basic_block_vf_mx.h`；(b) 非 MX（`F4`）—— FP4 weight + FP16/BF16 scale + 支持 offset + PerGroup，走 `reg_base_common.h`。二者共享 `CAST_FP4_TO_BF16_TRAIT` 与 FP4→BF16→FP16 两步路径。

3. **E8M0 是唯一有专属 cast 逻辑的 scale dtype**：其余 scale dtype（FP16/BF16 直接消费、UINT64 type-pun）无需 cast。`Interleave` + `ShiftRights(1)` 的位级巧思是 MX 的核心技术亮点。

4. **无直接 INT4→INT8 cast**：VCV 的 S8S4 路径经 FP16 桥接（INT4→FP16→×scale→INT8），用独立 UB 配置 `GetS8S4NzBufferInfo` 与 32B 掩码缓冲。

5. **同一 `SetQuantScalar`/`SetQuantVector` 硬件 API 双向复用**：输入反量化（ASW/IterBatch，scale 来自 `antiquantScale`，B 保持低比特）与输出量化（BasicBlock INT8 输出，scale 来自 `quantScale`，y 为 INT8）共用同一硬件单元，均用 `uint64_t` type-punning。

6. **4-bit 统一抽象**：`Is4BitWeight` 谓词与 `RegTensorActualT`（int4b_t→int4x2_t）把 INT4 与 FP4 在地址计算、加载分布（`DIST_UNPACK4_B8`）、NZ PerGroup 微核层归并，仅 cast trait 不同（`CAST_S4_TO_F16_TRAIT` vs `CAST_FP4_TO_BF16_TRAIT`）。

7. **BF16 目标普遍需经 FP16 中转**：INT8→BF16、FP8→BF16（经 FP32）、HIFLOAT8→BF16 均 two-step；唯 INT4→BF16 与 FP4→BF16 一步直达（因 `RegLayout::ZERO` 复制填充对 BF16 通道同样适用）。

---

## 17. 内核侧派发决策树（dtype → 微核路由）

§2–§9 按 dtype 逐一介绍了 cast 路径，本节给出**运行时（kernel 侧）的完整派发决策树**，把所有 dtype 的微核路由集中到一处。这是对 §5.5（FP8 派发）、§6.2（HIFLOAT8 派发）等零散派发片段的**统一视图**，与 §13（编译期 Tiling Key 模板特化）互补：§13 是编译期 `ASCENDC_TPL_SEL`，本节是 AIV 驱动类 `BasicBlockLibVectorAntiQuantCompute` 内的 `if constexpr` 运行时分支。

> 源码位置：`op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`

### 17.1 顶层派发：`AntiQuantProcess`（`:693-712`）

```
AntiQuantProcess(vfExternalRealLen, vfInnerRealLen, ...)
├─ antiQuantType == MX ?
│   ├─ YES → AntiQuantProcessNdMx / AntiQuantProcessNzMx   // §7.4 / §8.5（MX 专属，见下）
│   └─ NO  → weightFormat == NZ ?
│             ├─ YES → AntiQuantProcessNz                  // §17.3
│             └─ NO  → AntiQuantProcessNd                  // §17.2
```

### 17.2 ND 路径：`AntiQuantProcessNd`（`:824-866`）—— 三路 `if constexpr`

这是把 6 种 weight dtype 中**ND 格式的 5 种**（INT8 / INT4 / FP8_E4M3FN / HIFLOAT8；FP4 非 MX 走 RegBase 不经此处）路由到具体微核的核心决策点。注意 **INT8 与 HIFLOAT8 共用第一路**，FP8 独占第二路，INT4 走 `else`：

```cpp
// vec_compute.h:829-865（结构化展示）
if constexpr (IsSameType<wType, int8_t>::value || IsSameType<wType, hifloat8_t>::value) {
    // —— 第一路：B8 common（INT8 + HIFLOAT8 共用，§2 / §6）
    bTrans ? AntiQuantB8CommonNdNk<...>(...)   // NK
           : AntiQuantB8CommonNdKn<...>(...);  // KN
} else if constexpr (IsSameType<wType, fp8_e4m3fn_t>::value) {
    // —— 第二路：FP8 奇偶拆分（§5）
    bTrans ? VF_CALL<AntiQuantFP8NdNkVf<...>>(...)  // NK
           : VF_CALL<AntiQuantFP8NdKnVf<...>>(...); // KN
} else {
    // —— 第三路：INT4（else 分支，§3）
    bTrans ? AntiQuantInt4NdNk<...>(...)  // NK
           : AntiQuantInt4NdKn<...>(...); // KN
}
```

| 分支 | 触发 dtype | 微核（NK / KN） | cast 路径 | 详见 |
|---|---|---|---|---|
| 第一路 | INT8, HIFLOAT8 | `AntiQuantB8CommonNdNk` / `AntiQuantB8CommonNdKn` | `S8_TO_FP16_TRAIT_ODD`（`DIST_UNPACK_B8`） | §2.3 / §6.3 |
| 第二路 | FP8_E4M3FN | `AntiQuantFP8NdNkVf` / `AntiQuantFP8NdKnVf` | FP8→FP32(奇+偶)→FP16(奇+偶)→Or | §5.4 |
| 第三路 | INT4 | `AntiQuantInt4NdNk` / `AntiQuantInt4NdKn` | `CAST_S4_TO_F16_TRAIT`（`DIST_UNPACK4_B8`） | §3.3 |

> **关键不对称**（§16 观察 1 的代码根因）：第一路用 `||` 把 `int8_t` 与 `hifloat8_t` 合并，二者共用 `AntiQuantB8CommonNd*` 与 `S8_TO_FP16_TRAIT_ODD`；第二路单独判定 `fp8_e4m3fn_t`，走向完全不同的奇偶 FP32 中转。这正是 HIFLOAT8「复用 INT8 cast」而 FP8「需 4 次 Cast + 2 次 Or」的派发层体现。

### 17.3 NZ 路径：`AntiQuantProcessNz`（`:871-907`）—— 仅 KN（`!bTrans`）

NZ 格式仅支持 KN（不转置）。按 `antiQuantType` 二分：

```cpp
// vec_compute.h:874-906（结构化展示）
if constexpr (!wqmmConfig.bTrans) {  // NZ 仅 KN
    if constexpr (antiQuantType == PER_GROUP) {
        // —— S8S4 两步 cast 路径（VCV INT8 输出 / PerGroup，§3.5）
        VF_CALL<AntiQuantS8S4NzKnGroupVf<...>>(int4NzParams);
    } else {
        // —— PerTensor / PerChannel 的 NZ INT4 反量化（§3.4）
        (loopN1 == 1) ? VF_CALL<AntiQuantInt4NzKnVf<..., false>>(...)  // 单 N1 块，直接寻址
                      : VF_CALL<AntiQuantInt4NzKnVf<..., true>>(...);  // 多 N1 块，用 AddrReg(useVag) 寻址
    }
}
```

| 分支 | 触发条件 | 微核 | cast 路径 | 详见 |
|---|---|---|---|---|
| PerGroup | `antiQuantType == PER_GROUP` | `AntiQuantS8S4NzKnGroupVf` | INT4→FP16(`CAST_S4_TO_F16_TRAIT`)→×scale→INT8(`CAST_F16_TO_S8_TRAIT`)，`DIST_PACK_B16` 存储 | §3.5 |
| PerTensor/Channel | else | `AntiQuantInt4NzKnVf` | INT4→FP16/BF16(`CAST_S4_TO_F16_TRAIT`)，`DIST_BLK` 广播 scale | §3.4 |

> `AntiQuantS8S4NzKnGroupVf` 用 `Select` + 预加载掩码（`maskSelect`，`basic_block_vf_nz.h:121-134`）在 16 元素组间挑选正确 scale 寄存器，并带独立的 `antiQuantScaleMaskPhyAddr`（32B，4 个 uint64 掩码，`GetS8S4NzBufferInfo`）。`AntiQuantInt4NzKnVf` 的 `useVag` 模板参数（`basic_block_vf_nz.h:61`）控制是否用 `AddrReg` 多维寻址：单 N1 块时直接线性偏移更快，多 N1 块时需 `AddrReg` 计算 NZ 复杂寻址。

### 17.4 MX 路径：`AntiQuantProcessNdMx` / `AntiQuantProcessNzMx`（`:718-819`）

MX 由顶层 `antiQuantType == MX` 独占派发，**不经** §17.2/§17.3 的 dtype 分支：

```
AntiQuantProcessNdMx (ND, :718-769)
├─ bTrans (NK) → VF_CALL<MxNkWeightVf>   // scale DIST_E2B_B16 广播
└─ !bTrans(KN)→ VF_CALL<MxKnWeightVf>   // 内层 MX_GROUPSIZE=32 复用 scale

AntiQuantProcessNzMx (NZ, :771-819)
└─ !bTrans(KN)→ VF_CALL<AntiQuantFp4NzKnVf>  // scale DIST_BLK 广播，三层循环
```

三者均先经 `MxScaleProcess`（`:505-543`）把 E8M0 cast 为 BF16/FP16 存入 `antiQuantScaleAfterCastUb`，再调用 `CastFp4ToF16` + `Mul`。详见 §8.4–§8.5。

### 17.5 派发决策树总览（一图速查）

```
                         AntiQuantProcess (vec_compute.h:693)
                         │
              ┌──────────┴───────────┐
          MX? │ YES              NO  │
              ▼                      ▼
     AntiQuantProcessNdMx/NzMx   weightFormat==NZ?
     (FP4, §17.4)                │
                          ┌──────┴──────┐
                     NO   │         YES │
                          ▼             ▼
                  AntiQuantProcessNd  AntiQuantProcessNz
                  (§17.2)            (§17.3, 仅 KN)
                  │                  │
        ┌─────────┼─────────┐        ├─ PER_GROUP → AntiQuantS8S4NzKnGroupVf
        ▼         ▼         ▼        │              (INT4→FP16→×scale→INT8, §3.5)
   int8_t/    fp8_e4m3   else        └─ else → AntiQuantInt4NzKnVf
   hifloat8              (INT4)                 (INT4→FP16/BF16, §3.4)
       │        │          │
       ▼        ▼          ▼
  AntiQuantB8  AntiQuantFP8  AntiQuantInt4
  CommonNd*    Nd*NkVf       Nd*
  (S8_TRAIT)   (奇偶FP32)    (S4_TRAIT)
  §2/§6        §5            §3
```

> **未出现在此决策树的 dtype**：
> - **FP4 非 MX（`F4` 宏）**：走 RegBase NZ PerGroup（`reg_base_common.h` 的 `AntiQuantComputeKNGroupWeightNz`），不经 `BasicBlockLibVectorAntiQuantCompute`。详见 §7.5。
> - **INT8/INT4 FixPipe（ASW/IterBatch）**：weight 保持低比特进 L0B，无 AIV cast，由 AIC `SetQuantScalar/Vector` 硬件反量化。详见 §9。
> - **FP8/HIFLOAT8 NZ**：不支持 NZ（仅 ND，`aclnn...:1062-1066`），故 NZ 决策树无 FP8/HIF8 分支。

---

## 相关文档

- [arch35 总览](arch35_overview.md)——算子公式、反量化原理、硬件层级、Tiling 路径总览
- [arch35 反量化详细介绍](arch35_antiquant.md)——四种反量化粒度、五条 Tiling 路径、scale/offset 布局
- [arch35 Microscaling 详细介绍](arch35_microscaling.md)——MX（FP4+E8M0）专题
- [arch35 输出反量化详细介绍](arch35_output_dequant.md)——输出量化与 Y 反量化
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)——FixPipe 硬件反量化
- [arch35 UB 详细介绍](arch35_ub.md)——UB 缓冲布局
- [arch35 寄存器详细介绍](arch35_registers.md)——寄存器级指令编排
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)——Tiling Key 模板特化
