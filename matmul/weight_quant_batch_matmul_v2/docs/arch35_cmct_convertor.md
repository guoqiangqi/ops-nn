# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（CMCT 转换器）

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的 **CMCT 转换器（CMCT Convertor）**——即 `cmct_convertor.h` 文件所实现的，将算子的反量化 + 矩阵乘需求适配到 **CMCT（CANN Matmul Compute Template）库** 托管执行体的适配层。
>
> CMCT 转换器是 arch35 矢量核反量化路径族中 **N-first TailResplit** 与 **N-first BasicBlock** 两条子路径的共用 kernel 入口，负责把 tiling key 的编译期模板参数映射为 CMCT 库所需的类型系统（`GemmType`、`Layout`、`BlockMmad`、`BlockPrologue`、`BlockScheduler`），并实例化 `KernelMatmulAPrefetchBAntiquant` 这个「A 预取 + B 反量化 prologue + MMAD」一体化的库内核。
>
> 相关源码位置：
> - `op_kernel/arch35/cmct_convertor.h`：**本文档的核心分析对象**，包含 `InvokeKernel` 入口、`ScmcKernel` 内核组装、`ConfigBAntiquantScmc` 5 种特化、Shape/Stride 辅助结构
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：算子主入口，`:164-176` 按 `SUB_ALGORITHM` 分派到 `InvokeKernel`
> - `op_kernel/arch35/tool_arch35.h`：平台常量（`L1_SIZE`、`MX_GROUPSIZE`、`VEC_MAX_ELEM_B16`、`C0_SIZE_B8`、同步 flag）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：Tiling Key 16 字段、`TEMPLATE_CUSTOM` 7 种配置、路径约束
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`WeightQuantBatchMatmulV2ASTilingDataParams`（CMCT 路径使用的 TilingData 结构）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：Host 侧 AS 求解器，决定走 TailResplit 还是 BasicBlock，并选择 `TEMPLATE_CUSTOM`

---

## 1. 概述

### 1.1 什么是 CMCT

**CMCT**（CANN Matmul Compute Template）是昇腾 CANN 软件栈提供的一套 **模板化的矩阵乘计算框架库**。它将矩阵乘的执行分解为若干可组合的编译期组件：

| 组件 | 命名空间 | 职责 |
|---|---|---|
| `Kernel` | `Cmct::Gemm::Kernel` | 顶层内核，编排 prologue + mmad + epilogue 的流水 |
| `BlockMmad` | `Cmct::Gemm::Block` | MMAD 块：管理 L0A/L0B→L0C 的立方体乘累加 |
| `BlockPrologue` | `Cmct::Prologue` | prologue 块：AIV 侧的反量化预处理（weight 低比特→FP16/BF16） |
| `BlockScheduler` | `Cmct::Gemm::Block` | 块调度器：管理核间任务分配与尾块重切分 |
| `GemmType` | `Cmct::Gemm` | 类型封装器：把 dtype + Layout 组合为 GEMM 类型 |
| `DispatchPolicy` | `Cmct::Gemm::Arch` | 调度策略：按架构（如 `DAV3510`）选择硬件特化路径 |

CMCT 库通过 **C++ 模板元编程** 实现编译期特化：所有数据类型、布局、tile 形状、缓冲策略均在编译期决定，运行时零分派开销。这使得它非常适合 arch35 上对性能敏感的矢量核反量化路径。

### 1.2 什么是 CMCT 转换器

`cmct_convertor.h` 实现的 **CMCT 转换器** 是一个 **适配层（Adapter）**，其核心职责是：

```
WeightQuantBatchMatmulV2 算子语义          CMCT 库执行体
┌─────────────────────────┐              ┌──────────────────────────────┐
│ Tiling Key 模板参数      │              │ KernelMatmulAPrefetchBAntiquant│
│ (TEMPLATE_CUSTOM,        │   转换器      │  <ProblemShape,               │
│  TRANS_A/B,              │ ──────────▶  │   BlockMmad,                  │
│  ANTIQUANT_TYPE,         │              │   BlockPrologue,              │
│  HAS_ANTIQUANT_OFFSET,   │              │   BlockSchedulerTailResplit   │
│  IS_BIAS_FP32,           │              │  >                            │
│  IS_WEIGHT_NZ)           │              │                              │
│ TilingData 运行时参数     │              │ Arguments {ptrA, ptrB, ...}  │
└─────────────────────────┘              └──────────────────────────────┘
```

具体而言，转换器完成以下 **五项适配工作**：

1. **编译期参数映射**：把 tiling key 的 `TEMPLATE_CUSTOM`（控制 UB MTE2 内轴大小与缓冲数）映射为 CMCT prologue 所需的 `ubMte2InnerSize` / `ubMte2BufNum` 编译期常量。
2. **类型系统构建**：把算子的 dtype（`DTYPE_X`、`DTYPE_WEIGHT`、`DTYPE_ANTIQUANT_SCALE`、`DTYPE_Y`）与布局（ND/NZ、转置/非转置）封装为 CMCT 的 `GemmType<Dtype, Layout>` 类型别名。
3. **Prologue 配置选择**：通过 `ConfigBAntiquantScmc` 的 5 种模板特化，按 `IsWeightNz × AntiquantType × dtype` 选择 B 反量化 prologue 的 UB 缓冲布局（输入/输出缓冲大小、scale/offset 缓冲、VF tile 形状）。
4. **内核组装**：在 `ScmcKernel` 结构体中把 `BlockMmad`、`BlockPrologue`、`BlockSchedulerTailResplitExpanded` 组装为 `KernelMatmulAPrefetchBAntiquant` 内核，并填充 `Arguments`（GM 指针、布局、problem shape）。
5. **运行时 tiling 衔接**：从 `WeightQuantBatchMatmulV2ASTilingDataParams` 中读取 `mSize`/`nSize`/`kSize`/`groupSize` 等运行时参数，构造 CMCT 内核的 `Arguments` 并调用 `Kernel::ToUnderlyingArguments` + `op(kernelParams)` 启动执行。

### 1.3 转换器在算子路径中的位置

```
weight_quant_batch_matmul_v2.cpp (主入口)
  │
  ├─ SUB_ALGORITHM == ANTI_REG_SCSC (5)         ──▶ RegBase 路径 (reg_base.h)
  ├─ SUB_ALGORITHM == N_FIRST_TAIL_RESPLIT (2)  ─┐
  ├─ SUB_ALGORITHM == N_FIRST_BASIC_BLOCK (3)   ─┤──▶ InvokeKernel (cmct_convertor.h)
  │                                              │      ├─ ScmcKernel
  │                                              │      │   ├─ BlockMmad (AIC MMAD)
  │                                              │      │   ├─ BlockPrologue (AIV 反量化)
  │                                              │      │   └─ BlockSchedulerTailResplitExpanded
  │                                              │      └─ KernelMatmulAPrefetchBAntiquant
  │                                              │
  └─ SUB_ALGORITHM == CUSTOM_BACKWARD_COMPATIBLE ──▶ Custom 路径 (custom_weight_nz.h)
```

> **注意**：`N_FIRST_TAIL_RESPLIT` 与 `N_FIRST_BASIC_BLOCK` 在 kernel 侧**共用同一个 `InvokeKernel` 入口**（`weight_quant_batch_matmul_v2.cpp:164-170`）。两者的差异不在 kernel 执行体，而在 **Host 侧 tiling 求解器** 的调度策略——TailResplit 走 `ComputeTailResplitTiling()`（启用 A 预加载、baseN 重算），BasicBlock 走 `ComputeBasicTiling()`。CMCT 库的 `BlockSchedulerTailResplitExpanded` 调度器在两条子路径上都能工作（它实现的是通用的三级尾块遍历逻辑）。

### 1.4 高性能场景准入：`CheckHighPerfScene()`

Host 侧 AS 求解器（`adaptive_split_tiling.cpp:515-531`）通过 `CheckHighPerfScene()` 判定是否走 TailResplit 高性能路径。**只有满足以下 4 类场景之一**（且非 910-55、非 `transA`、非 INT8 输出）才返回 `true`，触发 `ComputeTailResplitTiling()`；否则走 `ComputeBasicTiling()` 通用路径：

| # | 场景名称 | transB | AntiquantType | weight dtype | 格式 | 附加条件 |
|---|---|---|---|---|---|---|
| 1 | A16W8/W4 ND 高性能 | true | PER_CHANNEL | INT8/INT4 | ND | — |
| 2 | A16MX FP4 ND 高性能 | true | MX | FP4_E2M1 | ND | `weightMxFp4Flag_`（scale 为 E8M0） |
| 3 | A16W4/MX FP4 NZ 高性能 | false | PER_TENSOR / PER_CHANNEL / MX | INT4/FP4 | NZ | `IsWeight4Nz()`（INT4 或 MX FP4 + NZ + !transB） |
| 4 | A16W4 INT4 NZ PerGroup | false | PER_GROUP | INT4 | NZ | `IsWeight4Nz()`（含 PerGroup 迁移场景，groupSize ∈ {32,64,128,256}） |

```cpp
// adaptive_split_tiling.cpp:515-531 (简化)
bool CheckHighPerfScene() const {
    bool a16w8w4NdHighPerfScene = transB && antiQuantType == PER_CHANNEL;
    bool a16MxFp4NdHighPerfScene = weightMxFp4Flag_ && transB && bFormat != FRACTAL_NZ;
    bool transACDtypeRestriction = !transA && cDtype != DT_INT8;
    return socVersion != ASCEND910_55 && transACDtypeRestriction &&
           (a16w8w4NdHighPerfScene || a16MxFp4NdHighPerfScene || IsWeight4Nz());
}
```

> **910-55 恒返回 false**：`CheckHighPerfScene()` 中的 `socVersion != ASCEND910_55` 条件使 910-55 永远走 `ComputeBasicTiling()`（`adaptive_split_tiling.cpp:156-163`），即 910-55 **无 TailResplit 路径**，仅 `N_FIRST_BASIC_BLOCK`。这与 §8.2 的结论一致——910-55 走自研控制器而非 CMCT。

> **`IsWeight4Nz()` 判定**（`:174-177`）：`weightInt4Flag_ || weightMxFp4Flag_` 且 `nzSceneFlag_`（NZ 格式 + !transB）。注意 PerGroup 场景仅支持 INT4 + NZ + groupSize ∈ {32,64,128,256}（`IsCapable()` `:102-111` 强制约束）。

### 1.5 `aPreloadSize`：A 矩阵预加载准入

TailResplit 路径启用后，`SetPreLoad()`（`:779-795`）决定是否设置 `aPreloadSize`（A 矩阵预加载到 L1 的大小）。准入条件：

```
mSize < 512 && (mSize * kSize * sizeof(DTYPE_X)) < cubeNumBlocksM * cubeNumBlocksN * aL1MaxSize
```

即 M 较小且 A 矩阵总大小小于所有核的 L1 容量之和时，A 可全载到 L1，在 N 块切换前预取，避免 AIC 空等 AIV 反量化。`aL1MaxSize` 在有 bias 或 INT8 输出时为 240KB，否则 256KB（`:782-784`）。

---

## 2. 入口函数：`InvokeKernel`

### 2.1 函数签名

```cpp
// cmct_convertor.h:467-491
template <int TemplateCustom, bool TransA, bool TransB, int AntiquantType,
          bool HasAntiquantOffset, bool IsBiasFp32, bool IsWeightNz>
__aicore__ inline void InvokeKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale,
                                    GM_ADDR antiquantOffset, GM_ADDR quantScale,
                                    GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y,
                                    GM_ADDR workspace, GM_ADDR tiling)
```

`InvokeKernel` 是 CMCT 路径的唯一 kernel 入口，由主入口 `weight_quant_batch_matmul_v2.cpp:168-169` 调用：

```cpp
InvokeKernel<TEMPLATE_CUSTOM, TRANS_A, TRANS_B, ANTIQUANT_TYPE,
             HAS_ANTIQUANT_OFFSET, IS_BIAS_FP32, IS_WEIGHT_NZ>(KERNEL_PARAMS);
```

### 2.2 `TEMPLATE_CUSTOM` → UB 参数映射

`InvokeKernel` 的第一项工作是编译期映射 `TemplateCustom`（tiling key 字段）为两个 UB 流水参数：

```cpp
static constexpr Cmct::Gemm::QuantType ANTIQUANT_TYPE = static_cast<Cmct::Gemm::QuantType>(AntiquantType);

static constexpr bool B8 = IsSameType<DTYPE_WEIGHT, int8_t>::value ||
                           IsSameType<DTYPE_WEIGHT, float8_e4m3_t>::value ||
                           IsSameType<DTYPE_WEIGHT, hifloat8_t>::value;

static constexpr uint32_t UB_MTE2_INNER_SIZE =
    (TemplateCustom == 0 || TemplateCustom == 1 || TemplateCustom == 4) ? 512 :
    (TemplateCustom == 2 || TemplateCustom == 6) ? 1024 : 256;

static constexpr uint32_t UB_MTE2_BUF_NUM =
    (TemplateCustom == 0 || TemplateCustom == 2 ||
     (TemplateCustom == 4 && B8) || TemplateCustom == 5) ? 2 : 4;
```

完整的 7 种 `TEMPLATE_CUSTOM` 映射表：

| `TemplateCustom` | 宏名 | `UB_MTE2_INNER_SIZE` | `UB_MTE2_BUF_NUM` | 说明 |
|---|---|---|---|---|
| 0 | `MTE2_INNER_SIZE_512_BUF_NUM_2` | 512 | 2 | 通用默认 |
| 1 | `MTE2_INNER_SIZE_512_BUF_NUM_4` | 512 | 4 | 4 缓冲深流水 |
| 2 | `MTE2_INNER_SIZE_1024_BUF_NUM_2` | 1024 | 2 | 大内轴 |
| 3 | `MTE2_INNER_SIZE_256_BUF_NUM_4` | 256 | 4 | 小内轴 + 4 缓冲 |
| 4 | `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 512 | B8→2，否则 4 | dtype 自适应 |
| 5 | `MTE2_INNER_SIZE_256_BUF_NUM_2` | 256 | 2 | 小内轴浅流水 |
| 6 | `MTE2_INNER_SIZE_1024_BUF_NUM_4` | 1024 | 4 | 大内轴 + 4 缓冲 |

> **`UB_MTE2_INNER_SIZE`** 是 AIV MTE2 管道每次从 GM 搬入 UB 的 K 方向元素数（即 weight 的内轴 K 块大小）。值越大，单次 MTE2 搬运越高效（ amortize 头开销），但 UB 占用越大。**`UB_MTE2_BUF_NUM`** 是 UB 输入缓冲的 ping-pong 数（2=双缓冲，4=四缓冲），控制 MTE2 与 V 管道的流水深度。
>
> **`TemplateCustom == 4` 的 dtype 自适应**：当 weight 为 8-bit（`int8_t`/`float8_e4m3_t`/`hifloat8_t`）时 buf=2，否则 buf=4。这是因为 8-bit weight 的 UB 占用是 4-bit 的两倍，用 2 缓冲可避免 UB 溢出。

### 2.3 任务类型设置

```cpp
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
```

CMCT 路径固定使用 **1:2 混合核任务比**（1 个 AIC 配 2 个 AIV 子核）。这与 910-55（`__DAV_310R6__`，1:1）不同——910-55 不经过 `InvokeKernel`，而是走独立的 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 宏直接实例化自研控制器。

### 2.4 派发到 `ScmcKernel`

映射完成后，`InvokeKernel` 实例化 `ScmcKernel` 并传入所有 GM 地址：

```cpp
ScmcKernel<UB_MTE2_INNER_SIZE, UB_MTE2_BUF_NUM, TransA, TransB, ANTIQUANT_TYPE,
           HasAntiquantOffset, IsBiasFp32, IsWeightNz>{}(
    x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset,
    bias, y, workspace, tiling);
```

---

## 3. 内核组装：`ScmcKernel`

`ScmcKernel` 是 CMCT 转换器的核心结构体，负责把所有组件组装为 CMCT 库的 `KernelMatmulAPrefetchBAntiquant` 内核。

### 3.1 模板参数

```cpp
// cmct_convertor.h:386-388
template <uint32_t UbMte2InnerSize, uint32_t UbMte2BufNum, bool TransA, bool TransB,
          Cmct::Gemm::QuantType AntiquantType, bool HasAntiquantOffset,
          bool IsBiasFp32, bool IsWeightNz>
struct ScmcKernel;
```

这 8 个模板参数完整描述了 CMCT 路径的编译期配置：
- `UbMte2InnerSize` / `UbMte2BufNum`：UB 流水参数（由 `InvokeKernel` 从 `TemplateCustom` 映射而来）。
- `TransA` / `TransB`：A/B 矩阵转置标志。
- `AntiquantType`：反量化粒度（`PER_TENSOR` / `PER_CHANNEL` / `PER_GROUP` / `MX`）。
- `HasAntiquantOffset`：是否有反量化 offset。
- `IsBiasFp32`：bias 是否为 FP32。
- `IsWeightNz`：weight 是否为 NZ 格式。

### 3.2 `SUB_BLOCK_NUM`：AIV 子核数

```cpp
// cmct_convertor.h:389-393
#if defined(__DAV_310R6__)
    static constexpr int SUB_BLOCK_NUM = 1;   // 910-55: 1 AIC : 1 AIV
#else
    static constexpr int SUB_BLOCK_NUM = 2;   // 950:    1 AIC : 2 AIV
#endif
```

`SUB_BLOCK_NUM` 表示每个 AIC 配套的 AIV 子核数，作为 `AIV_NUM` 传入 `ConfigBAntiquantScmc`（prologue 配置）与 `MmadAPrefetchBAntiquantScmc`（MMAD 调度策略）。CMCT 库内部用此值决定 AIV 侧的任务切分粒度（双子核沿 N 或 K 切分）。

> 虽然代码中有 `__DAV_310R6__` 分支，但 910-55 实际不走 `InvokeKernel`（主入口 `weight_quant_batch_matmul_v2.cpp` 的 `__DAV_310R6__` 分支在 `:177-285`，走自研控制器）。此分支是为代码鲁棒性保留的编译期兼容路径。

### 3.3 类型系统构建

`ScmcKernel` 用一系列 `using` 别名将算子 dtype + 布局封装为 CMCT 的 `GemmType`：

#### 3.3.1 A 矩阵（左矩阵 x）

```cpp
// cmct_convertor.h:395-397
using ShapeA = typename XWeightShape<!TransA, false>::Type;
using StrideA = typename StrideXWeight<false, !TransA>::Type;
using AType = GemmType<DTYPE_X, AscendC::Layout<ShapeA, StrideA>>;
```

- A 始终为 ND 格式（`IsNz=false`）。
- `!TransA`：A 非 TransA 时 InnerK=true（K 为内轴，shape 为 `(m, k)`）；TransA 时 InnerK=false（K 为外轴，shape 为 `(k, m)`）。
- `GemmType` 把 dtype（`DTYPE_X` = FP16/BF16）与 Layout 组合为 CMCT 类型。

#### 3.3.2 B 矩阵（右矩阵 weight）

```cpp
// cmct_convertor.h:399-401
using ShapeB = typename XWeightShape<TransB, IsWeightNz>::Type;
using StrideB = typename StrideXWeight<IsWeightNz, TransB>::Type;
using BType = GemmType<DTYPE_WEIGHT, AscendC::Layout<ShapeB, StrideB>>;
```

- B 的格式（ND/NZ）与转置（TransB）共同决定 shape/stride。
- ND 时 shape 为 `(k, n)` 或 `(n, k)`（取决于 TransB）；NZ 时 shape 为嵌套的 `(k1, n1, n0, k0)` 结构，`k0=n0=16`。

#### 3.3.3 Scale 矩阵（反量化缩放因子）

```cpp
// cmct_convertor.h:403-405
using ShapeScale = typename ScaleOffsetShape<TransB, AntiquantType>::Type;
using StrideAntiquantScale = typename StrideAntiquant<AntiquantType, TransB>::Type;
using ScaleType = GemmType<DTYPE_ANTIQUANT_SCALE, AscendC::Layout<ShapeScale, StrideAntiquantScale>>;
```

- Scale 的 shape/stride 随 `AntiquantType` 与 `TransB` 变化（详见 §5.2）。

#### 3.3.4 C 矩阵（输出 y）与 Bias

```cpp
// cmct_convertor.h:407-413
using ShapeC = AscendC::Std::tuple<uint64_t, uint64_t>;                    // (m, n)
using StrideC = AscendC::Std::tuple<uint64_t, Cmct::Gemm::_1>;            // row-major
using CType = GemmType<DTYPE_Y, AscendC::Layout<ShapeC, StrideC>>;

using DtypeBias = AscendC::Std::conditional_t<IsBiasFp32, float, DTYPE_X>; // FP32 或与 x 一致
using BiasType = GemmType<DtypeBias,
                          AscendC::Layout<AscendC::Std::tuple<uint64_t>,
                                           AscendC::Std::tuple<Cmct::Gemm::_1>>>;
```

- C 恒为 ND row-major（`stride = (n, 1)`），shape 由 tiling 运行时填充。
- Bias 为 1D 向量（沿 N 轴），dtype 由 `IsBiasFp32` 决定。

### 3.4 组件组装

```cpp
// cmct_convertor.h:415-424
using DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>;
using BlockMmad = BlockMmad<DispatchPolicyMmad, TileShapeL1, TileShapeL0, AType, BType, CType, BiasType>;

using DispatchPolicyPrologue = typename ConfigBAntiquantScmc<
    DTYPE_X, DTYPE_ANTIQUANT_SCALE, IsWeightNz, TransB, DTYPE_X, DTYPE_WEIGHT,
    UbMte2InnerSize, UbMte2BufNum, HasAntiquantOffset, SUB_BLOCK_NUM, AntiquantType>::Type;
using BlockPrologue = BlockPrologue<DispatchPolicyPrologue, BType, ScaleType, TileShapeL1>;

using Kernel = KernelMatmulAPrefetchBAntiquant<ProblemShape, BlockMmad, BlockPrologue,
                                               BlockSchedulerTailResplitExpanded>;
```

组装层次：

```
Kernel = KernelMatmulAPrefetchBAntiquant
         │
         ├─ ProblemShape        (m, n, k) — 运行时从 tiling 获取
         ├─ BlockMmad           — AIC 侧 MMAD 块
         │   ├─ DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>
         │   ├─ TileShapeL1      (m, n, ka, kb) — 编译期 L1 tile 形状
         │   ├─ TileShapeL0      (m, n, k)     — 编译期 L0 tile 形状
         │   ├─ AType            (DTYPE_X + Layout)
         │   ├─ BType            (DTYPE_WEIGHT + Layout)
         │   ├─ CType            (DTYPE_Y + Layout)
         │   └─ BiasType         (DtypeBias + Layout)
         ├─ BlockPrologue        — AIV 侧反量化 prologue 块
         │   ├─ DispatchPolicyPrologue = ConfigBAntiquantScmc<...>::Type (5 特化之一)
         │   ├─ BType            (weight 类型 + 布局)
         │   ├─ ScaleType        (scale 类型 + 布局)
         │   └─ TileShapeL1      (与 BlockMmad 共享)
         └─ BlockSchedulerTailResplitExpanded — 尾块重切分调度器
```

| 组件 | CMCT 库来源 | 作用 |
|---|---|---|
| `MmadAPrefetchBAntiquantScmc` | `cmct/policy/dispatch_policy.h` | A 预取 + B 反量化的 MMAD 调度策略（SCMC = Software Compute Managed Compute） |
| `BlockMmad` | `cmct/block/block_mmad.h` | 管理 L0A/L0B→L0C 的 MMAD 执行与 L1 双缓冲 |
| `BlockPrologue` | `cmct/prologue/block_prologue.h` | 管理 AIV 侧 weight 反量化 prologue（MTE2→V→MTE3 三管道流水） |
| `BlockSchedulerTailResplitExpanded` | `cmct/block/block_scheduler_tail_resplit_expanded.h` | 三级尾块重切分调度（主块+一级尾块+二级尾块） |
| `KernelMatmulAPrefetchBAntiquant` | `cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h` | 顶层内核：编排 A 预取 + B 反量化 prologue + MMAD 的协同流水 |

### 3.5 `operator()`：运行时执行

```cpp
// cmct_convertor.h:426-464
__aicore__ inline void operator()(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale,
                                  GM_ADDR antiquantOffset, GM_ADDR quantScale,
                                  GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y,
                                  GM_ADDR workspace, GM_ADDR tiling)
{
    // 1. 解析 tiling
    GET_TILING_DATA_WITH_STRUCT(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams,
                                tilingDataIn, tiling);
    auto problemShape = AscendC::Std::make_tuple(tilingDataIn.mSize, tilingDataIn.nSize,
                                                  tilingDataIn.kSize);

    // 2. 构造 BlockMmad 参数
    typename BlockMmad::Arguments mmadArgs{
        .ptrA = x,
        .ptrC = y,
        .ptrBias = bias,
        .layoutA = AscendC::MakeLayout(
            XWeightShapeObj<false>{}(tilingDataIn.mSize, tilingDataIn.kSize),
            XWeightStride<!TransA, false, DTYPE_X, DTYPE_WEIGHT>{}(tilingDataIn.mSize, tilingDataIn.kSize)),
        .layoutC = AscendC::MakeLayout(
            AscendC::MakeShape(tilingDataIn.mSize, tilingDataIn.nSize),
            AscendC::MakeStride(tilingDataIn.nSize, Cmct::Gemm::_1{})),
        .layoutBias = AscendC::MakeLayout(
            AscendC::MakeShape(tilingDataIn.nSize),
            AscendC::MakeStride(Cmct::Gemm::_1{}))};

    // 3. 构造 BlockPrologue 参数
    typename BlockPrologue::Arguments prologueArgs{
        .ptrB = weight,
        .ptrScale = antiquantScale,
        .ptrOffset = antiquantOffset,
        .layoutB = AscendC::MakeLayout(
            XWeightShapeObj<IsWeightNz>{}(tilingDataIn.nSize, tilingDataIn.kSize),
            XWeightStride<TransB, IsWeightNz, DTYPE_X, DTYPE_WEIGHT>{}(tilingDataIn.nSize, tilingDataIn.kSize)),
        .layoutScale = AscendC::MakeLayout(
            ScaleOffsetShapeObj<AntiquantType>{}(tilingDataIn.nSize, tilingDataIn.kSize, tilingDataIn.groupSize),
            ScaleOffsetStride<TransB, AntiquantType>{}(tilingDataIn.nSize, tilingDataIn.kSize,
                                                         tilingDataIn.groupSize)),
        .antiQuantGroupSize = tilingDataIn.groupSize};

    // 4. 构造 Scheduler 参数
    typename BlockSchedulerTailResplitExpanded::Arguments schedulerArgs{};

    // 5. 组装 Kernel 参数并执行
    typename Kernel::Arguments args{
        .problemShape = problemShape, .mmad = mmadArgs,
        .prologue = prologueArgs, .scheduler = schedulerArgs};
    auto kernelParams = Kernel::ToUnderlyingArguments(args, &tilingDataIn);
    Kernel op;
    op(kernelParams);
}
```

执行流程五步：

1. **解析 TilingData**：从 GM 读取 `WeightQuantBatchMatmulV2ASTilingDataParams`，取出 `mSize`/`nSize`/`kSize`/`groupSize`。
2. **构造 MMAD 参数**：绑定 A/C/Bias 的 GM 指针与运行时 Layout（shape 从 tiling 填充，stride 由 `XWeightStride`/`MakeStride` 计算）。
3. **构造 Prologue 参数**：绑定 B/Scale/Offset 的 GM 指针与运行时 Layout，传入 `antiQuantGroupSize`（PerGroup 场景的 K 方向分组大小）。
4. **构造 Scheduler 参数**：`BlockSchedulerTailResplitExpanded` 的参数为空结构体——三级尾块切分信息已编入 `tilingDataIn`（`mainBlockCount`/`firstTailBlockCount`/`secondTailBlockCount` 等字段），由 `ToUnderlyingArguments` 直接读取。
5. **执行内核**：`Kernel::ToUnderlyingArguments` 把高层 `Arguments` 转换为底层可执行参数，`op(kernelParams)` 启动 CMCT 内核。

> **`quantScale` / `quantOffset` 未使用**：`operator()` 接收了 `quantScale`/`quantOffset` 参数但未传入 CMCT 内核——输出量化（quant）在 CMCT 路径上由 `BlockMmad` 内部 FixPipe 阶段处理，或由 tiling key `QUANT_TYPE` 控制（`QUANT_TYPE_PER_TENSOR` 时启用输出量化 INT8）。

---

## 4. Prologue 配置：`ConfigBAntiquantScmc` 5 种特化

`ConfigBAntiquantScmc` 是 CMCT 转换器中**最复杂的适配逻辑**——它按 `IsWeightNz × AntiquantType × dtype` 的组合，特化出 5 种 prologue 配置，每种配置定义了 AIV 侧 UB 的缓冲布局与 VF（Vector Function）tile 形状。

### 4.1 主模板与特化总览

```cpp
// cmct_convertor.h:273-276
template <typename HighBitType, typename ScaleType, bool IsWeightNz, bool bTrans,
          typename xType, typename wType, uint32_t ubMte2InnerSize, uint32_t ubMte2BufNum,
          bool hasAntiquantOffset, uint64_t AIV_NUM, Cmct::Gemm::QuantType QuantType>
struct ConfigBAntiquantScmc {};  // 主模板：无定义，仅特化可用
```

5 种特化：

| # | 特化条件 | 格式 | AntiquantType | dtype | 场景 |
|---|---|---|---|---|---|
| 1 | `IsWeightNz=true, QuantType=PER_CHANNEL` (含 PER_TENSOR) | NZ | PerChannel/PerTensor | A16 | NZ + 通道/张量级反量化 |
| 2 | `IsWeightNz=true, wType=int4b_t, QuantType=PER_GROUP` | NZ | PerGroup | INT4 | NZ INT4 分组反量化 |
| 3 | `IsWeightNz=false` (通用 ND) | ND | PerChannel/PerTensor | A16 | ND + 通道/张量级反量化 |
| 4 | `IsWeightNz=false, QuantType=MX` | ND | MX | A16 | ND + Microscaling |
| 5 | `IsWeightNz=true, QuantType=MX` | NZ | MX | A16 | NZ + Microscaling |

### 4.2 各特化的 UB 缓冲配置

每种特化定义了以下编译期常量，控制 CMCT prologue 的 UB 内存分配与 VF tile 形状：

| 配置项 | 含义 |
|---|---|
| `UB_OUT_BUF_NUM` | 输出缓冲 ping-pong 数（2=双缓冲，4=四缓冲） |
| `UB_IN_SIZE` | 输入缓冲大小（weight 低比特，单位：元素数/KB） |
| `UB_OUT_SIZE` | 输出缓冲大小（weight 反量化后 FP16/BF16） |
| `SCALE_SIZE` | scale 缓冲大小 |
| `OFFSET_SIZE` | offset 缓冲大小（MX 恒为 0，因 MX 无 offset） |
| `ANTIQUANT_SCALE_AFTER_CAST_SIZE` | scale cast 后缓冲（仅 MX 非零，E8M0→BF16/FP16 转换结果） |
| `VF_N` | VF tile 的 N 方向元素数 |
| `VF_K` | VF tile 的 K 方向元素数 |

5 种特化的具体值：

| # | `UB_OUT_BUF` | `UB_IN` | `UB_OUT` | `SCALE` | `OFFSET` | `SCALE_AFTER_CAST` | `VF_N` | `VF_K` |
|---|---|---|---|---|---|---|---|---|
| 1 (NZ+Channel) | 4 | 112 | 128 | 4 | 4 | 0 | 64 | 256 |
| 2 (NZ+Group+INT4) | 2 | 128 | 64 | 16 | 16 | 0 | 32 | 512 |
| 3 (ND+Channel/Tensor) | 2 | 174 | 66 | 4 | 4 | 0 | bTrans?64:256 | bTrans?256:64 |
| 4 (ND+MX) | 2 | 128 | 66 | 8 | 0 | 32 | bTrans?64:256 | bTrans?256:64 |
| 5 (NZ+MX) | 4 | 64 | 128 | 8 | 0 | 16 | `32*KB_ELEM/inner` | `inner` |

> **特化 #1 的 `static_assert(VF_K == ubMte2InnerSize)`**（`:295`）：特化 #1 断言 `VF_K=256` 必须等于 `ubMte2InnerSize`，即该特化仅允许 `TEMPLATE_CUSTOM` 映射到 `inner=256` 的配置（TC=3 或 TC=5）。Host 侧 tiling 求解器在注册 NZ+PerChannel 的 tiling key 时使用 `MTE2_INNER_SIZE_256_BUF_NUM_4`（TC=3），与此断言一致。

### 4.3 配置决策逻辑

#### 4.3.1 NZ 用 4 缓冲，ND 用 2 缓冲

NZ 特化（#1、#5）的 `UB_OUT_BUF_NUM=4`，ND 特化（#3、#4）为 2。NZ 格式的反量化结果写 L1 时需按 `(n1, k1, k0, n0)` 重排，4 缓冲可提供更深的写流水，掩盖 MTE3 的非连续搬运延迟。

> 特化 #2（NZ+PerGroup+INT4）是例外，用 2 缓冲——因为 INT4 的 `UB_IN_SIZE=128`（4-bit 打包后仅 64B），UB 占用小，2 缓冲已足够且节省 UB 空间给 scale/offset（`SCALE_SIZE=OFFSET_SIZE=16`，是其他特化的 4 倍）。

#### 4.3.2 MX 的 `ANTIQUANT_SCALE_AFTER_CAST_SIZE`

MX 场景的 scale 为 `fp8_e8m0_t`（8 位纯指数），必须先在 V 管道 cast 为 BF16/FP16 才能用于 weight 乘法。特化 #4（ND）预留 32 元素、#5（NZ）预留 16 元素的 `ANTIQUANT_SCALE_AFTER_CAST_SIZE` 缓冲存放 cast 结果。非 MX 特化此值为 0。

#### 4.3.3 MX 无 offset

MX（Microscaling）反量化公式为 $w_{fp} = \text{cast}(FP4) \times \text{cast}(E8M0)$，**无 offset 项**，故所有 MX 特化的 `OFFSET_SIZE=0`。

#### 4.3.4 VF tile 形状的转置敏感性

ND 特化（#3、#4）的 `VF_N`/`VF_K` 随 `bTrans` 翻转：
- `bTrans=true`：`VF_N=64, VF_K=256`（N 小 K 大，适合转置 weight 的 NK 布局）
- `bTrans=false`：`VF_N=256, VF_K=64`（N 大 K 小，适合非转置 weight 的 KN 布局）

NZ 特化的 VF tile 不随转置翻转——NZ 格式下转置通过 stride 调整实现，不影响 tile 形状。

#### 4.3.5 NZ+MX 的 `KB_ELEM` 自适应

特化 #5（NZ+MX）的 `VF_N = 32 * KB_ELEM<HighBitType> / ubMte2InnerSize`，`VF_K = ubMte2InnerSize`。

`KB_ELEM<HighBitType>` 是 CMCT 库的工具函数，返回给定 dtype 在 1KB 内的元素数（如 FP16=512，INT4=2048）。这使得 VF_N 随 `ubMte2InnerSize`（256/512/1024）反比缩放——inner size 越大，VF_N 越小（UB 单次装更多 K，N 方向相应缩窄）。

#### 4.3.6 `bTrans` 的反转语义

NZ 特化（#1、#2、#5）传入 `BAntiquantScmc` 的 `bTrans` 参数取 `!bTrans`（逻辑取反）：

```cpp
// 特化 #1 (NZ+Channel), :297
using Type = Cmct::Prologue::BAntiquantScmc<
    DAV3510, HighBitType, ScaleType, !bTrans, false, AIV_NUM, ...>;

// 特化 #3 (ND), :339
using Type = Cmct::Prologue::BAntiquantScmc<
    DAV3510, HighBitType, ScaleType, bTrans, false, AIV_NUM, ...>;
```

这是因为 NZ 格式的「转置」语义与 ND 相反：NZ 的 `(n1, k1, k0, n0)` 布局中，`bTrans` 控制的是 n1/k1 的排列顺序，CMCT prologue 期望的 `bTrans` 参数语义与算子 tiling key 的 `TransB` 恰好互补。

### 4.4 `BAntiquantScmc` 模板参数

所有特化最终实例化的 CMCT 库类型为 `Cmct::Prologue::BAntiquantScmc`，其模板参数列表：

```cpp
Cmct::Prologue::BAntiquantScmc<
    DAV3510,              // 架构：arch35
    HighBitType,          // 反量化后高比特类型 (DTYPE_X = FP16/BF16)
    ScaleType,            // scale 类型 (DTYPE_ANTIQUANT_SCALE)
    bTransParam,          // 转置参数 (ND: bTrans; NZ: !bTrans)
    needsPerGroupScale,   // 是否需要逐 K 组 scale 处理 (特化 #2 PerGroup 和 #5 MX 为 true，其余 false)
    AIV_NUM,              // AIV 子核数 (SUB_BLOCK_NUM)
    hasAntiquantOffset,   // 是否有 offset
    ubMte2BufNum,         // UB 输入缓冲数
    ubMte2InnerSize,      // UB MTE2 内轴 K 大小
    VF_N,                 // VF tile N
    VF_K,                 // VF tile K
    UB_OUT_BUF_NUM,       // UB 输出缓冲数
    UB_IN_SIZE,           // UB 输入缓冲大小
    UB_OUT_SIZE,          // UB 输出缓冲大小
    SCALE_SIZE,           // scale 缓冲大小
    OFFSET_SIZE,          // offset 缓冲大小
    ANTIQUANT_SCALE_AFTER_CAST_SIZE  // scale cast 后缓冲大小
>
```

> **`needsPerGroupScale` 参数**：第 5 个模板参数在特化 #2（PerGroup+INT4）和 #5（MX）中为 `true`，其余为 `false`。PerGroup 和 MX 都需要沿 K 方向逐组切换 scale（PerGroup 按 `groupSize` 切换，MX 按 `MX_GROUPSIZE=32` 切换），故 CMCT prologue 内部对这两类反量化采用相同的「逐组 scale」处理路径。

---

## 5. Shape / Stride 辅助结构

CMCT 转换器定义了一组模板辅助结构，用于在不同 `TransB`/`IsWeightNz`/`AntiquantType` 组合下计算 weight 与 scale/offset 的 shape 和 stride。这些结构分为 **编译期**（类型级，`using Type = ...`）与 **运行期**（函数调用级，`__aicore__ operator()`）两类。

### 5.1 Weight 的 Shape / Stride

#### 5.1.1 `XWeightShape` / `StrideXWeight`（编译期）

```cpp
// cmct_convertor.h:35-50
template <bool InnerK, bool IsNz>
struct XWeightShape;

template <bool InnerK>
struct XWeightShape<InnerK, false> {  // ND
    using Type = AscendC::Std::tuple<uint64_t, uint64_t>;  // (outer, k) 或 (k, outer)
};

template <bool InnerK>
struct XWeightShape<InnerK, true> {   // NZ
    // (k1, n1, n0, k0)，n0=k0=16
    using Type = AscendC::Std::tuple<
        AscendC::Std::tuple<Cmct::Gemm::_16, uint64_t>,   // (n0, n1)
        AscendC::Std::tuple<Cmct::Gemm::_16, uint64_t>>;  // (k0, k1)
};
```

```cpp
// cmct_convertor.h:143-169
template <bool WeightNz, bool InnerK>
struct StrideXWeight;

// NZ + InnerK (n,k → k1,n1,n0,k0): stride = ((1, k1_align*16), (16, 256))
template <>
struct StrideXWeight<true, true> {
    using Type = AscendC::Std::tuple<
        AscendC::Std::tuple<Cmct::Gemm::_16, Cmct::Gemm::_256>,
        AscendC::Std::tuple<Cmct::Gemm::_1, uint64_t>>;
};

// NZ + !InnerK (k,n → n1,k1,k0,n0): stride = ((1, k_align*16), (16, 256))
template <>
struct StrideXWeight<true, false> {
    using Type = AscendC::Std::tuple<
        AscendC::Std::tuple<Cmct::Gemm::_1, uint64_t>,
        AscendC::Std::tuple<Cmct::Gemm::_16, Cmct::Gemm::_256>>;
};

// ND + InnerK (m,k): stride = (k, 1) — K 为内轴
template <>
struct StrideXWeight<false, true> {
    using Type = AscendC::Std::tuple<uint64_t, Cmct::Gemm::_1>;
};

// ND + !InnerK (k,m): stride = (1, m) — K 为外轴
template <>
struct StrideXWeight<false, false> {
    using Type = AscendC::Std::tuple<Cmct::Gemm::_1, uint64_t>;
};
```

NZ 的 stride 编码了 FRACTAL_NZ 的内存布局：`(n1, k1, k0=16, n0=16)`，每个 16×16 的分形块在内存中连续，stride 为 `k0*m0=256`（块间 K 步长）和 `1`（块内步长）。

#### 5.1.2 `XWeightShapeObj` / `XWeightStride`（运行期）

编译期 shape/stride 使用 `Cmct::Gemm::_16`、`Cmct::Gemm::_256` 等编译期常量；运行时需根据实际 `mSize`/`nSize`/`kSize` 计算动态维度：

```cpp
// cmct_convertor.h:201-222
template <bool IsNz>
struct XWeightShapeObj {};

template <>
struct XWeightShapeObj<false> {  // ND: (outer, k)
    __aicore__ inline decltype(auto) operator()(uint64_t outer, uint64_t k) {
        return AscendC::Std::make_tuple(outer, k);
    }
};

template <>
struct XWeightShapeObj<true> {   // NZ: (n0=16, n1=ceil(n/16), k0=16, k1=ceil(k/16))
    __aicore__ inline decltype(auto) operator()(uint64_t outer, uint64_t k) {
        return AscendC::MakeShape(
            AscendC::MakeShape(Cmct::Gemm::_16{}, Cmct::CeilDiv(outer, 16UL)),
            AscendC::MakeShape(Cmct::Gemm::_16{}, Cmct::CeilDiv(k, 16UL)));
    }
};
```

```cpp
// cmct_convertor.h:52-93
template <bool InnerK, bool IsNz, typename DtypeA, typename DtypeB>
struct XWeightStride;

// ND + InnerK: stride = (1, outer)
template <typename DtypeA, typename DtypeB>
struct XWeightStride<true, false, DtypeA, DtypeB> {
    __aicore__ inline decltype(auto) operator()(uint64_t outer, uint64_t k) {
        return AscendC::Std::make_tuple(k, Cmct::Gemm::_1{});
    }
};

// NZ + InnerK: stride = ((1, ceil(outer,16)*16), (16, 256))
template <bool InnerK, typename DtypeA, typename DtypeB>
struct XWeightStride<InnerK, true, DtypeA, DtypeB> {
    __aicore__ inline decltype(auto) operator()(uint64_t outer, uint64_t k) {
        if constexpr (InnerK) {
            return AscendC::MakeStride(
                AscendC::MakeStride(Cmct::Gemm::_16{}, Cmct::Gemm::_256{}),
                AscendC::MakeStride(Cmct::Gemm::_1{}, Cmct::CeilAlign(outer, 16UL) * 16UL));
        } else {
            return AscendC::MakeStride(
                AscendC::MakeStride(Cmct::Gemm::_1{}, Cmct::CeilAlign(k, 16UL) * 16UL),
                AscendC::MakeStride(Cmct::Gemm::_16{}, Cmct::Gemm::_256{}));
        }
    }
};
```

### 5.2 Scale / Offset 的 Shape / Stride

#### 5.2.1 `ScaleOffsetShape` / `StrideAntiquant`（编译期）

```cpp
// cmct_convertor.h:253-271
template <bool trans, Cmct::Gemm::QuantType AntiquantType, typename Enable = void>
struct ScaleOffsetShape;

// PER_TENSOR: (1,) — 标量
template <bool trans>
struct ScaleOffsetShape<trans, Cmct::Gemm::QuantType::PER_TENSOR> {
    using Type = AscendC::Std::tuple<Cmct::Gemm::_1>;
};

// PER_CHANNEL: (n, 1) — 沿 N 轴每通道 1 个
template <bool trans>
struct ScaleOffsetShape<trans, Cmct::Gemm::QuantType::PER_CHANNEL> {
    using Type = AscendC::Std::tuple<uint64_t, Cmct::Gemm::_1>;
};

// PER_GROUP / MX: (n, k/groupSize) 或 (k/groupSize, n) — 二维
template <Cmct::Gemm::QuantType AntiquantType, bool trans>
struct ScaleOffsetShape<trans, AntiquantType, /* enable_if PER_GROUP || MX */> {
    using Type = AscendC::Std::tuple<uint64_t, uint64_t>;
};
```

```cpp
// cmct_convertor.h:171-199
template <Cmct::Gemm::QuantType AntiquantType, bool InnerK, typename Enable = void>
struct StrideAntiquant;

// PER_TENSOR: (1,)
// PER_CHANNEL: (1, n)
// PER_GROUP/MX + InnerK(transB): (k/groupSize, 1) — K 分组在外
// PER_GROUP/MX + !InnerK(!transB): (1, n) — K 分组在内
```

#### 5.2.2 `ScaleOffsetShapeObj` / `ScaleOffsetStride`（运行期）

```cpp
// cmct_convertor.h:224-251
template <Cmct::Gemm::QuantType AntiquantType, typename Enable = void>
struct ScaleOffsetShapeObj;

// PER_TENSOR: make_tuple(1)
// PER_CHANNEL: make_tuple(n, 1)
// PER_GROUP/MX: make_tuple(n, CeilDiv(k, groupSize))
```

```cpp
// cmct_convertor.h:95-133
template <bool Trans, Cmct::Gemm::QuantType AntiquantType, typename Enable = void>
struct ScaleOffsetStride;

// PER_TENSOR: make_tuple(1)
// PER_CHANNEL: make_tuple(1, n)
// PER_GROUP/MX + !Trans: make_tuple(1, n)
// PER_GROUP/MX + Trans: make_tuple(groupSize==0 ? k : CeilDiv(k, groupSize), 1)
```

> **PerGroup + TransB 的 stride 语义**：转置场景（`TransB=true`）下 scale 形状为 `(N, K/groupSize)`，stride 为 `(1, N)`（N 为内轴）；非转置场景下 scale 形状为 `(K/groupSize, N)`，stride 为 `(1, N)`（K 分组为内轴）。`groupSize==0` 时退化为 `(k, 1)`（即 PerChannel）。

### 5.3 编译期 vs 运行期的双轨设计

CMCT 转换器对 shape/stride 采用了**编译期类型 + 运行时值**的双轨设计：

| 维度 | 编译期 | 运行期 | 用途 |
|---|---|---|---|
| Shape | `XWeightShape` / `ScaleOffsetShape` | `XWeightShapeObj` / `ScaleOffsetShapeObj` | 编译期用于类型推导（`GemmType`），运行期用于 `MakeLayout` |
| Stride | `StrideXWeight` / `StrideAntiquant` | `XWeightStride` / `ScaleOffsetStride` | 编译期用于 stride 类型推导，运行期用于 `MakeLayout` |

这种设计的原因是 CMCT 库的 `GemmType` 需要**编译期**的 Layout 类型（含编译期常量如 `_16`、`_256`），而 `MakeLayout` 需要**运行期**的具体数值（如 `CeilDiv(nSize, 16) * 16`）来填充动态维度。编译期常量（`Cmct::Gemm::_16` 等）表示 NZ 分形的固定 `k0/n0=16`，运行期值表示可变的 `k1/n1`。

---

## 6. TileShape 与 ProblemShape

### 6.1 TileShapeL1 / TileShapeL0

```cpp
// cmct_convertor.h:139-141
using ProblemShape = AscendC::Std::tuple<uint64_t, uint64_t, uint64_t>;          // (m, n, k)
using TileShapeL1 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>; // (m, n, ka, kb)
using TileShapeL0 = AscendC::Std::tuple<uint32_t, uint32_t, uint32_t>;           // (m, n, k)
```

| Shape | 元素数 | 含义 |
|---|---|---|
| `ProblemShape` | 3 | 整体 GEMM 的 (M, N, K)，运行时从 tiling 获取 |
| `TileShapeL1` | 4 | L1 级 tile：(m, n, ka, kb)，A/B 的 K tile 可不同 |
| `TileShapeL0` | 3 | L0 级 tile：(m, n, k)，L0 中 A/B 均为高比特，单一 k |

> **`TileShapeL1` 有 4 个元素**（`ka` ≠ `kb`）是因为 weight 在 L1 阶段仍是低比特（INT8/INT4/FP4），其 K 方向的 tile 大小（`kb`）可以比 A 矩阵（FP16，`ka`）更大——低比特 weight 在相同 L1 空间下可容纳更多 K 元素。到了 L0 阶段，weight 已反量化为 FP16/BF16，A/B 类型一致，故 `TileShapeL0` 只有单一 `k`。

`TileShapeL1` / `TileShapeL0` 的具体值不由 `cmct_convertor.h` 定义——它们由 CMCT 库内部根据 `DAV3510` 架构、dtype、`DispatchPolicy` 在编译期自动推导。CMCT 库会从 `TCubeTiling`（tiling 中的 `matmulTiling` 字段）读取 `baseM`/`baseN`/`baseK` 等运行时值，与编译期 `TileShape` 配合使用。

### 6.2 ProblemShape 的运行时填充

```cpp
// cmct_convertor.h:431
auto problemShape = AscendC::Std::make_tuple(tilingDataIn.mSize, tilingDataIn.nSize, tilingDataIn.kSize);
```

`ProblemShape` 是唯一在运行时从 tiling 获取的 shape，直接传入 `Kernel::Arguments`。

### 6.3 `WeightQuantBatchMatmulV2ASTilingDataParams` 字段全表

CMCT 路径的 TilingData 结构（`weight_quant_batch_matmul_v2_arch35_tiling_data.h:45-62`）共 16 个字段，`#pragma pack(8)` 8 字节对齐：

| 字段 | 类型 | 用途 | CMCT 路径使用方 |
|---|---|---|---|
| `cubeNumBlocksM` | `uint32_t` | M 方向分核数 | `BlockScheduler` 多核任务分配 |
| `cubeNumBlocksN` | `uint32_t` | N 方向分核数 | `BlockScheduler` 多核任务分配 |
| `hasBias` | `uint32_t` | 是否有 bias（0/1） | `BlockMmad` FixPipe 阶段 |
| `firstTailBlockCount` | `uint32_t` | 一级尾块数量 | `BlockSchedulerTailResplitExpanded` |
| `secondTailBlockCount` | `uint32_t` | 二级尾块数量 | `BlockSchedulerTailResplitExpanded` |
| `weightL2Cacheable` | `uint32_t` | weight 是否 L2 缓存友好（0/1） | L2 预取策略 |
| `mainBlockL1Size` | `uint32_t` | 主块 N 方向 L1 大小 | `BlockScheduler` 块遍历 |
| `firstTailBlockL1Size` | `uint32_t` | 一级尾块 N 方向 L1 大小 | `BlockScheduler` 块遍历 |
| `secondTailBlockL1Size` | `uint32_t` | 二级尾块 N 方向 L1 大小 | `BlockScheduler` 块遍历 |
| `aPreloadSize` | `uint32_t` | A 矩阵预加载大小（0=不预加载） | `KernelMatmulAPrefetchBAntiquant` A 预取 |
| `groupSize` | `uint64_t` | PerGroup 反量化分组大小 | `BlockPrologue`（`antiQuantGroupSize`） |
| `mainBlockCount` | `uint64_t` | 主块总数量 | `BlockSchedulerTailResplitExpanded` |
| `mSize` | `uint64_t` | GEMM 的 M 维 | `ProblemShape` + `layoutA`/`layoutC` |
| `kSize` | `uint64_t` | GEMM 的 K 维 | `ProblemShape` + `layoutA`/`layoutB`/`layoutScale` |
| `nSize` | `uint64_t` | GEMM 的 N 维 | `ProblemShape` + `layoutB`/`layoutC`/`layoutBias` |
| `matmulTiling` | `TCubeTiling` | 标准 matmul tiling（baseM/baseN/baseK/stepKa 等） | `BlockMmad` L0A/L0B/L0C tile 配置 |

> **`matmulTiling`（`TCubeTiling`）** 是 CANN 标准 matmul 库的 tiling 子结构，包含 `baseM`/`baseN`/`baseK`（L0 tile 大小）、`singleCoreM`/`singleCoreN`/`singleCoreK`（单核 tile）、`stepKa`/`stepKb`（K 方向步进）、`depthA1`/`depthB1`（L1 buffer 深度）、`dbL0A`/`dbL0B`/`dbL0C`（L0 双缓冲数）等字段。CMCT 库的 `BlockMmad` 从此结构读取 L0 级 tile 配置，与编译期 `TileShapeL0` 配合。
>
> **`weightL2Cacheable`**：控制 weight 的 L2 缓存预取策略。当 weight 在 GM 中的访问模式具有良好空间局部性时（如 ND 格式连续 N 块），启用 L2 缓存可减少 GM 带宽压力。kernel 主入口 `weight_quant_batch_matmul_v2.cpp:18` 的 `#define ENABLE_L2_CACHE` 全局启用 L2 缓存支持。

---

## 7. 端到端数据流

CMCT 转换器实例化的 `KernelMatmulAPrefetchBAntiquant` 内核编排以下数据流：

### 7.1 整体数据流

```
                         【AIV 侧：BlockPrologue — B 反量化】
GM(weight 低比特) ──MTE2──▶ AIV UB (weightInputLowBitUb)
                              │
GM(scale, offset) ──MTE2──▶ AIV UB (scaleUb / offsetUb)
                              │
                              ▼ V 管道 (Cast + Add + Mul)
                           AIV UB (highBitDataUb, FP16/BF16)
                              │
                              ▼ MTE3 管道
                           L1 (weightHighBitL1, P0/P1 双缓冲)
                              │
                    [跨核同步: CrossCoreSetFlag/WaitFlag]
                              │
                         【AIC 侧：BlockMmad — MMAD】
GM(x FP16) ──MTE2──▶ L1 (aF16L1, A 预加载) ──MTE1──▶ L0A(FP16)
                                                              │
                           L1 (weightHighBitL1) ──MTE1──▶ L0B(FP16) ─┤
                                                                      │
                                                                      ▼ MMAD
                                                                   L0C(FP32)
                                                                      │
                                                                      ▼ FIXP
                                                                   GM(y FP16/BF16)
```

### 7.2 「A Prefetch」的含义

内核名 `KernelMatmulAPrefetchBAntiquant` 中的 **「APrefetch」** 表示 A 矩阵预取策略：

- A 矩阵（左矩阵 x）在 N 块切换前被**预取**到 L1，使得 AIC 在 AIV 反量化 weight 的 prologue 期间不空等——先把 A 搬好，再等 B 反量化完成。
- 这对应 Host 侧 tiling 的 `aPreloadSize` 字段（`WeightQuantBatchMatmulV2ASTilingDataParams`），仅 TailResplit 高性能路径启用。
- A 预加载 + B 反量化 prologue 的**并行**是 CMCT 内核性能的关键：两核同时工作，A 的 MTE2 与 B 的 MTE2→V→MTE3 流水重叠。

### 7.3 「BAntiquant」的含义

**「BAntiquant」** 表示 B 矩阵（weight）的反量化由 `BlockPrologue` 托管：

- B 以低比特（INT8/INT4/FP8/FP4）从 GM 搬入 AIV UB。
- 在 V 管道内执行 `Cast(低比特→FP16/BF16) + [Add(offset)] + Mul(scale)` 三步反量化。
- 反量化后的 FP16/BF16 weight 经 MTE3 写入 L1，供 AIC 的 `BlockMmad` 读取。

### 7.4 `BlockSchedulerTailResplitExpanded` 的尾块调度

调度器实现 **N 轴三级尾块重切分**（与自研 BasicBlock 控制器逻辑一致，详见 [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md) §5）：

```
N 轴: |主块0|主块1|...|主块N|一级尾块0|...|一级尾块M|二级尾块0|...|二级尾块P|
       ←——— mainBlockCount ———→ ←— firstTailBlockCount —→ ←— secondTailBlockCount —→
```

#### 7.4.1 `ResplitTail()` 算法详解

Host 侧 `ResplitTail()`（`adaptive_split_tiling.cpp:556-612`）执行以下切分逻辑：

1. **主块大小**：`mainBlockL1Size = l1NMaxSize_`（950 默认 256）。NZ 4-bit 场景下 `mainBlockL1Size = l1NMaxSize_ / 16`，`nSize` 按 `CeilDiv(n, 16)` 折算（因 NZ 的 N1 维以 16 为粒度）。

2. **主块数量**：
   - 若 `mainBlockCountDefault >= cubeNumBlocksN` 或 `nSize % (mainL1Size * cubeNumBlocksN) == 0`：启用主块切分。
   - 当整除时 `mainBlockCount = mainBlockCountDefault`；否则 `mainBlockCount = floorAlign(mainBlockCountDefault, cubeNumBlocksN) - cubeNumBlocksN`（向下对齐到分核数再减一轮，留出空间给尾块）。
   - 否则 `mainBlockCount = 0`（全部走尾块）。

3. **尾块总数**：`tailSize = nSize - mainBlockCount * mainBlockL1Size`。若为 0 则无尾块。

4. **尾块分块数**：
   ```
   tailBlockCount = (mainBlockCountDefault >= cubeNumBlocksN) ? 2 * cubeNumBlocksN : cubeNumBlocksN
   ```
   主块数足够时分 2 轮（`2 * cubeNumBlocksN` 个尾块），否则分 1 轮（`cubeNumBlocksN` 个尾块）。

5. **一级/二级尾块**：
   - `firstTailBlockCount = tailBlockCount - tailSize % tailBlockCount`（数量为 `tailBlockCount - 余数`）
   - `firstTailBlockL1Size = tailSize / tailBlockCount`（向下取整）
   - `secondTailBlockCount = tailSize % tailBlockCount`（数量为余数）
   - `secondTailBlockL1Size = firstTailBlockL1Size + 1`（比一级尾块大 1，当 `tailSize % tailBlockCount > 0` 时；否则为 0）

> **设计意图**：尾块总数无法被核数整除时，将余数个块的大小 +1 分配为「二级尾块」，其余为「一级尾块」。这样多核轮流领取时尾波均衡——每核处理的块数差不超过 1。NZ 4-bit 场景下所有块大小最后乘以 `BLOCK_CUBE=16` 还原到实际 N 维粒度（`:586,609-610`）。

- **主块**：大小 `mainBlockL1Size`（= `l1NMaxSize_`，通常 256），数量 `mainBlockCount`。
- **一级尾块**：大小 `floor(tailSize / tailBlockCount)`，数量 `tailBlockCount - tailSize % tailBlockCount`。
- **二级尾块**：大小 `firstTailBlockL1Size + 1`（比一级尾块多 1），数量 `tailSize % tailBlockCount`。

多核按 `cubeNumBlocksN` 步长轮流领取块任务，尾波均衡。调度器从 `WeightQuantBatchMatmulV2ASTilingDataParams` 的 `mainBlockCount`/`firstTailBlockCount`/`secondTailBlockCount` 等字段读取切分信息。

#### 7.4.2 `ComputeTailResplitTiling()` vs `ComputeBasicTiling()`

两条 Host 侧路径的关键差异：

| 维度 | `ComputeTailResplitTiling()` | `ComputeBasicTiling()` |
|---|---|---|
| 调用前提 | `CheckHighPerfScene() == true` 且非 910-55 | 否则（含 910-55） |
| 尾块处理 | `ResplitTail()` 三级重切分（主块+一级尾+二级尾） | transB=true+非910-55 时调用 `ResplitTail()`；否则均匀切分 |
| 内轴 K 配置 | `SetInnerSize()` 按场景选 7 种 `Mte2Configuration` | 固定选择（transB+平台决定，见 §9.2.3） |
| baseN 重算 | `RecalculateBaseBlockSize()`（N 较小时扩大 baseN） | 无 |
| A 预加载 | `SetPreLoad()`（满足条件时设 `aPreloadSize`） | 无 |
| `mainBlockL1Size` | 可能为 0（全尾块场景） | `singleCoreN`（均匀切分）或 `l1NMaxSize_`（ResplitTail） |
| SUB_ALGORITHM | `N_FIRST_TAIL_RESPLIT` (2) | `N_FIRST_BASIC_BLOCK` (3) |

> 两条路径最终都通过 `InvokeKernel` 进入 CMCT 内核。`BlockSchedulerTailResplitExpanded` 调度器从 tiling data 读取 `mainBlockCount`/`firstTailBlockCount`/`secondTailBlockCount`——BasicBlock 路径下这些字段的值与 TailResplit 不同（通常 `mainBlockCount` 覆盖全部块，尾块为 0），但调度器的遍历逻辑通用。

---

## 8. 平台差异与编译条件

### 8.1 CMCT 路径的编译准入

CMCT 转换器仅在以下编译条件下被 include（`weight_quant_batch_matmul_v2.cpp:47-51`）：

```cpp
#if !defined(__DAV_310R6__) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
#if defined(A16) && (defined(WQBMMV2_S4) || (defined(WQBMMV2_S8) && defined(WEIGHT_ND)) || \
                     defined(WEIGHT_F8_INPUT) || defined(MICROSCALING))
#include "cmct_convertor.h"
using WeightQuantBatchMatmulV2::InvokeKernel;
#endif
#endif
```

| 条件 | 含义 |
|---|---|
| `!__DAV_310R6__` | 非 910-55（910-55 无 CMCT 库支持） |
| `!__FIXED_POINT_ONLY_CUBE_TO_L0C__` | 非定点 Cube→L0C 模式 |
| `A16` | x 为 FP16 或 BF16 |
| `WQBMMV2_S4` \|\| (`WQBMMV2_S8` && `WEIGHT_ND`) \|\| `WEIGHT_F8_INPUT` \|\| `MICROSCALING` | weight 为 INT4 / INT8-ND / FP8 / MX |

### 8.2 910-55（`__DAV_310R6__`）的特殊路径

910-55 **不走 CMCT 转换器**。主入口 `weight_quant_batch_matmul_v2.cpp` 的 `__DAV_310R6__` 分支（`:177-285`）使用 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 宏直接实例化自研的 `WeightQuantBatchMatmulV2BasicBlockController`：

```cpp
// weight_quant_batch_matmul_v2.cpp:177-232 (简化)
#elif defined(__DAV_310R6__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);  // 1:1 任务比
    if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK && ...) {
        INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL(
            DtypeBias, WeightQuantBatchMatmulV2BasicBlockController, wqmmCfg, VEC_ANTIQUANT_CONFIG_0);
    }
```

910-55 的差异：
- 任务比 `KERNEL_TYPE_MIX_AIC_1_1`（1 AIC : 1 AIV），`SUB_BLOCK_NUM=1`。
- 仅支持 `N_FIRST_BASIC_BLOCK`（无 TailResplit，因 `CheckHighPerfScene()` 恒返回 false）。
- 仅支持 `PER_CHANNEL` + `PER_TENSOR` 量化类型 + `ND` 格式 + 非 `TRANS_A`。
- 走自研控制器而非 CMCT 库。

### 8.3 `KERNEL_PARAMS` 宏

```cpp
// cmct_convertor.h:494
#define KERNEL_PARAMS x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace, tiling
```

此宏展开为 `InvokeKernel` 所需的全部 10 个 GM 地址参数，在主入口 `weight_quant_batch_matmul_v2.cpp:169` 使用：

```cpp
InvokeKernel<TEMPLATE_CUSTOM, TRANS_A, TRANS_B, ANTIQUANT_TYPE,
             HAS_ANTIQUANT_OFFSET, IS_BIAS_FP32, IS_WEIGHT_NZ>(KERNEL_PARAMS);
```

---

## 9. Tiling Key 与 CMCT 路径的映射

### 9.1 CMCT 路径的 Tiling Key 约束

CMCT 路径在 `arch35_tiling_key.h` 中注册了大量 `ASCENDC_TPL_ARGS_SEL` 条目，覆盖以下组合：

| `SUB_ALGORITHM` | `TEMPLATE_CUSTOM` | `ANTIQUANT_TYPE` | `IS_WEIGHT_NZ` | 典型场景 |
|---|---|---|---|---|
| `N_FIRST_TAIL_RESPLIT` (2) | `512_BUF_NUM_4` / `256_BUF_NUM_4` | MX | 1 | MX FP4 NZ 高性能 |
| `N_FIRST_TAIL_RESPLIT` (2) | `1024_BUF_NUM_2` | MX | 0 | MX FP4 ND 高性能 |
| `N_FIRST_TAIL_RESPLIT` (2) | `256_BUF_NUM_4` | PER_CHANNEL | 1 | W4 NZ PerChannel 高性能 |
| `N_FIRST_TAIL_RESPLIT` (2) | `512_BUF_NUM_4` | PER_GROUP | 1 | W4 NZ PerGroup 高性能 |
| `N_FIRST_TAIL_RESPLIT` (2) | `512_BUF_NUM_2`/`4`/`1024_BUF_NUM_2`/`256_BUF_NUM_4` | PER_CHANNEL | 0 | W8/S8 ND PerChannel 高性能 |
| `N_FIRST_BASIC_BLOCK` (3) | `256_BUF_NUM_4` | MX | 0/1 | MX 通用 |
| `N_FIRST_BASIC_BLOCK` (3) | `512_BUF_DEFAULT` | PER_TENSOR | 0 | W8/S8 ND PerTensor 通用 |
| `N_FIRST_BASIC_BLOCK` (3) | `256_BUF_NUM_4` | PER_CHANNEL | 0 | W8/S8/FP8 ND PerChannel 通用 |

### 9.2 `TEMPLATE_CUSTOM` 的 Host 侧选择

#### 9.2.1 `Mte2Configuration` 枚举

Host 侧 AS 求解器（`adaptive_split_tiling.cpp`）使用 `Mte2Configuration` 枚举（`op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.h:59-67`）选择 UB 流水参数，该枚举与 kernel 侧 `TEMPLATE_CUSTOM` 一一对应：

```cpp
enum class Mte2Configuration : uint32_t {
    MTE2_INNER_SIZE_512_BUF_NUM_2      = 0,  // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2
    MTE2_INNER_SIZE_512_BUF_NUM_4      = 1,  // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_4
    MTE2_INNER_SIZE_1024_BUF_NUM_2     = 2,  // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_1024_BUF_NUM_2
    MTE2_INNER_SIZE_256_BUF_NUM_4      = 3,  // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_256_BUF_NUM_4
    MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT = 4, // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT（W8/W4 非性能场景复用）
    MTE2_INNER_SIZE_256_BUF_NUM_2      = 5,  // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_256_BUF_NUM_2
    MTE2_INNER_SIZE_1024_BUF_NUM_4     = 6,  // → WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_1024_BUF_NUM_4
};
```

枚举值即为 tiling key 的 `TEMPLATE_CUSTOM` 字段值，经 `static_cast<uint32_t>` 后直接写入 tiling key。

#### 9.2.2 `SetInnerSize()` 决策树

`SetInnerSize()`（`adaptive_split_tiling.cpp:614-661`）按以下优先级决策 `mte2Config_`：

```
weightL1K = baseK * stepKb  （L1 上 K 方向总元素数）

1. IsWeight4Nz()（INT4/FP4 + NZ + !transB）？
   ├─ INT4 + PER_GROUP                → MTE2_INNER_SIZE_512_BUF_NUM_4  (TC=1)
   ├─ MX FP4 + weightL1K >= 512       → MTE2_INNER_SIZE_512_BUF_NUM_4  (TC=1)
   └─ 其他（INT4 PerChannel / MX 默认）→ MTE2_INNER_SIZE_256_BUF_NUM_4  (TC=3)

2. MX FP4 + ND（非 NZ）？
   └─                                → MTE2_INNER_SIZE_1024_BUF_NUM_2 (TC=2)

3. weightL1K >= 1024？
   └─                                → MTE2_INNER_SIZE_1024_BUF_NUM_2 (TC=2)

4. weightL1K >= 512？
   └─                                → MTE2_INNER_SIZE_512_BUF_NUM_4  (TC=1)

5. blockL1MaxSize / kSize 细分：
   ├─ kSize <= 256 * 4（=1024）       → MTE2_INNER_SIZE_256_BUF_NUM_4  (TC=3)
   │  （K 小，缩短内轴增加 buffer 数）
   ├─ blockL1MaxSize > l1NMaxSize/2   → MTE2_INNER_SIZE_512_BUF_NUM_2  (TC=0)
   │  （N 大，UB buffer 数无法增加）
   ├─ kSize <= 512 * 4（=2048）       → MTE2_INNER_SIZE_512_BUF_NUM_4  (TC=1)
   │  （N 小 K 小，增加 buffer 数提高载入频率）
   └─ else                            → MTE2_INNER_SIZE_1024_BUF_NUM_2 (TC=2)
      （N 小 K 大，增加内轴提高载入量）
```

> 其中 `blockL1MaxSize = max(mainBlockL1Size, firstTailBlockL1Size, secondTailBlockL1Size)`（实际处理的最大 N 块大小）。

#### 9.2.3 BasicBlock 路径的 `TEMPLATE_CUSTOM` 选择

BasicBlock 路径（`ComputeBasicTiling()`，`:797-828`）不调用 `SetInnerSize()`，而是按 `transB` 与平台选择：

| 条件 | `mte2Config_` | TC | 尾块处理 |
|---|---|---|---|
| transB=true + 非 910-55 | `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 4 | 调用 `ResplitTail()` 三级重切分 |
| transB=false + 非 910-55 | `MTE2_INNER_SIZE_256_BUF_NUM_4` | 3 | 均匀切分（`mainBlockL1Size=singleCoreN`） |
| 910-55 + transB=true | `MTE2_INNER_SIZE_512_BUF_NUM_2` | 0 | 均匀切分 |
| 910-55 + transB=false | `MTE2_INNER_SIZE_256_BUF_NUM_2` | 5 | 均匀切分 |

> **transB=true 的 BasicBlock 也调用 `ResplitTail()`**：非 910-55 平台上，即使走 BasicBlock 路径，只要 `transB=true` 仍会调用 `ResplitTail()` 做 N 轴三级重切分（`:800-802`）。差异在于不调用 `SetInnerSize()` 和 `RecalculateBaseBlockSize()`，且固定使用 TC=4。`transB=false` 时 N 为内轴，无法做重切分，走均匀切分逻辑（`:806-818`）。
>
> **TC=4 的 dtype 自适应**：`MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT`（TC=4）在 kernel 侧 `InvokeKernel` 中按 `B8` 标志决定 buf 数——8-bit weight 用 2 缓冲，4-bit 用 4 缓冲（见 §2.2）。这是因为 8-bit weight 的 UB 占用是 4-bit 的两倍。

> **`GetTilingKey()` 中的映射**（`:831-865`）：`templateCustom = static_cast<uint64_t>(mte2Config_)`，即 `Mte2Configuration` 枚举值直接作为 tiling key 的 `TEMPLATE_CUSTOM` 字段，经 `GET_TPL_TILING_KEY` 组装为 16 字段 tiling key。

选择逻辑总结：
1. TailResplit 路径：`SetInnerSize()` 按 `IsWeight4Nz`/`weightL1K`/`kSize`/`blockL1MaxSize` 在 7 种配置中选择最优。
2. BasicBlock 路径：按 `transB` 与平台在 4 种配置中选择，逻辑简单。
3. NZ 场景倾向 4 缓冲（`BUF_NUM_4`），ND 场景倾向 2 缓冲。
4. 4-bit weight 因占用小可用更大 inner size（1024）；8-bit weight 受限（512 或 256）。

---

## 10. CMCT 路径与自研路径的对照

| 维度 | CMCT 路径（`cmct_convertor.h`） | 自研 BasicBlock 路径（`n_first/basic_block_controller.h`） |
|---|---|---|
| **执行体** | CMCT 库 `KernelMatmulAPrefetchBAntiquant` | `WeightQuantBatchMatmulV2BasicBlockController` |
| **kernel 入口** | `InvokeKernel`（`cmct_convertor.h:467`） | `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 宏 |
| **调度器** | `BlockSchedulerTailResplitExpanded`（CMCT 库内） | `Process()` 自研三级遍历 |
| **反量化 prologue** | `BlockPrologue`（CMCT 库内托管） | `BasicBlockLibVectorAntiQuantCompute`（自研） |
| **MMAD 块** | `BlockMmad`（CMCT 库内） | `WeightQuantBatchMatmulV2CubeCompute`（自研） |
| **适用平台** | 950（`!__DAV_310R6__`） | 950 + 910-55 |
| **适用子路径** | TailResplit + BasicBlock（共用 `InvokeKernel`） | BasicBlock only（910-55） |
| **UB 布局** | `ConfigBAntiquantScmc` 5 特化（CMCT 库 `BAntiquantScmc`） | `GetBufferConfig` 5 种（自研 `UbBufferInfo`） |
| **VF 微核** | CMCT 库内（由 `BAntiquantScmc` 调度） | `basic_block_vf_nd/nz/mx.h`（自研 MicroAPI 微核） |
| **A 预加载** | `KernelMatmulAPrefetchBAntiquant` 内置 | `PreloadA()` 自研 |
| **跨核同步** | CMCT 库内 `CrossCoreSetFlag/WaitFlag` | 自研 `SetAivToAic/WaitAivToAic` |

> **关键理解**：CMCT 路径与自研 BasicBlock 路径在 **数据流与算法逻辑上完全等价**（AIV 反量化→L1→AIC MMAD 的 ping-pong 流水），差异仅在实现归属——CMCT 路径把 prologue/mmad/scheduler 托管给 CMCT 库，自研路径则全部手写。CMCT 路径的优势是代码复用与维护性（CMCT 库统一管理 matmul 内核），自研路径的优势是对 910-55 等无 CMCT 库平台的兼容性。

---

## 11. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `SUB_BLOCK_NUM` | 2 (950) / 1 (910-55) | `cmct_convertor.h:390-392` | AIV 子核数 |
| `DAV3510` | — | `Cmct::Gemm::Arch` | arch35 架构标识 |
| `QUADRUPLE_BUFFER_NUM` | 4 | `tool_arch35.h:42` | 四缓冲数 |
| `DOUBLE_BUFFER_NUM` | 2 | `tool_arch35.h:43` | 双缓冲数 |
| `L1_SIZE` | 512 | `tool_arch35.h:45` | L1/TSCM 容量（KB） |
| `MX_GROUPSIZE` | 32 | `tool_arch35.h:48` | MX 分组大小 |
| `VEC_MAX_ELEM_B16` | 128 | `tool_arch35.h:49` | B16 寄存器元素数 |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | int8 立方体路径 C0 |
| `SYNC_AIV_AIC_FLAG` | 8 | `tool_arch35.h:54` | AIV→AIC 通用 flag |
| `SYNC_AIC_AIV_FLAG` | 9 | `tool_arch35.h:55` | AIC→AIV 通用 flag |
| `FLAG_ID_MAX` | 16 | `tool_arch35.h:59` | flag 通道扩展基数 |

### CMCT 库常量（`Cmct::Gemm` 命名空间）

| 常量 | 含义 |
|---|---|
| `_1` / `_16` / `_256` | 编译期整数常量（`IntegralConstant`），用于 Layout 的编译期维度 |
| `KB_ELEM<T>` | dtype T 在 1KB 内的元素数 |
| `CeilAlign(a, b)` | 向上对齐：`(a + b - 1) / b * b` |
| `CeilDiv(a, b)` | 向上整除：`(a + b - 1) / b` |

---

## 12. 源码索引

### `cmct_convertor.h` 结构体与函数索引

| 结构体/函数 | 行号 | 作用 |
|---|---|---|
| `XWeightShape<InnerK, IsNz>` | `:35-50` | weight 编译期 shape（ND: `(outer,k)`；NZ: `(k1,n1,n0,k0)`） |
| `XWeightStride<InnerK, IsNz, ...>` | `:52-93` | weight 运行期 stride（ND/NZ × InnerK） |
| `ScaleOffsetStride<Trans, AntiquantType>` | `:95-133` | scale/offset 运行期 stride |
| `StrideBias` / `StrideC` | `:136-137` | bias / C 的 stride 别名 |
| `ProblemShape` / `TileShapeL1` / `TileShapeL0` | `:139-141` | 问题规模与 tile 形状 |
| `StrideXWeight<WeightNz, InnerK>` | `:143-169` | weight 编译期 stride |
| `StrideAntiquant<AntiquantType, InnerK>` | `:171-199` | scale/offset 编译期 stride |
| `XWeightShapeObj<IsNz>` | `:201-222` | weight 运行期 shape |
| `ScaleOffsetShapeObj<AntiquantType>` | `:224-251` | scale/offset 运行期 shape |
| `ScaleOffsetShape<trans, AntiquantType>` | `:253-271` | scale/offset 编译期 shape |
| `ConfigBAntiquantScmc` 主模板 | `:273-276` | prologue 配置主模板（无定义） |
| `ConfigBAntiquantScmc` 特化 #1 (NZ+Channel) | `:282-299` | NZ + PerChannel/PerTensor |
| `ConfigBAntiquantScmc` 特化 #2 (NZ+Group+INT4) | `:305-320` | NZ + PerGroup + INT4 |
| `ConfigBAntiquantScmc` 特化 #3 (ND+Channel/Tensor) | `:326-342` | ND + PerChannel/PerTensor |
| `ConfigBAntiquantScmc` 特化 #4 (ND+MX) | `:348-363` | ND + MX |
| `ConfigBAntiquantScmc` 特化 #5 (NZ+MX) | `:369-384` | NZ + MX |
| `ScmcKernel` | `:386-465` | 内核组装与执行 |
| `InvokeKernel` | `:467-491` | 入口函数：TemplateCustom→UB 参数映射 |
| `KERNEL_PARAMS` 宏 | `:494` | GM 地址参数宏 |

### `ScmcKernel` 内部组件索引

| 组件 | 行号 | 作用 |
|---|---|---|
| `SUB_BLOCK_NUM` | `:389-393` | AIV 子核数（平台相关） |
| `AType` / `BType` / `CType` / `BiasType` | `:395-413` | CMCT 类型封装（GemmType） |
| `DispatchPolicyMmad` | `:415` | MMAD 调度策略 |
| `BlockMmad` | `:416` | MMAD 块 |
| `DispatchPolicyPrologue` | `:418-420` | prologue 调度策略（5 特化之一） |
| `BlockPrologue` | `:421` | 反量化 prologue 块 |
| `Kernel` | `:423-424` | 顶层内核 `KernelMatmulAPrefetchBAntiquant` |
| `operator()` | `:426-464` | 运行时执行：解析 tiling→构造 Arguments→执行 |

### 关联文件索引

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | 主入口，`:164-176` CMCT 路径分派，`:47-51` CMCT include 条件 |
| `op_kernel/arch35/tool_arch35.h` | 平台常量、`CeilAlign`/`CeilDiv`、`DataCopyPad2D`、同步 flag |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | Tiling Key 16 字段、`TEMPLATE_CUSTOM` 7 种、CMCT 路径 `ASCENDC_TPL_ARGS_SEL` 注册 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2ASTilingDataParams`（CMCT 路径 TilingData） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | Host 侧 AS 求解器：`CheckHighPerfScene`(`:515`)、`ComputeTailResplitTiling`(`:542`)、`SetInnerSize`(`:614`)、`ResplitTail`(`:556`)、`ComputeBasicTiling`(`:797`)、`SetPreLoad`(`:779`)、`GetTilingKey`(`:831`) |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.h` | `Mte2Configuration` 枚举(`:59-67`)，与 `TEMPLATE_CUSTOM` 一一对应 |
| `op_kernel/arch35/n_first/basic_block_config.h` | `VecAntiQuantConfig` 结构、`GetNzBufferInfo`/`GetBufferConfig` 自研 UB 布局（与 CMCT `ConfigBAntiquantScmc` 对照） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | 自研 BasicBlock 控制器（910-55 与 950 非 CMCT 场景） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 自研 AIV 反量化驱动（BasicBlock/VCV 共用） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 自研 AIC MMAD 驱动 |

---

## 13. 设计要点总结

1. **CMCT 转换器 = 适配层**：`cmct_convertor.h` 不实现任何计算逻辑，仅把算子语义适配到 CMCT 库的模板类型系统，所有执行逻辑由 CMCT 库的 `KernelMatmulAPrefetchBAntiquant` 承担。

2. **编译期全特化**：8 个模板参数（`UbMte2InnerSize`/`UbMte2BufNum`/`TransA`/`TransB`/`AntiquantType`/`HasAntiquantOffset`/`IsBiasFp32`/`IsWeightNz`）在编译期穷举所有合法组合，每种组合生成一个专用的 kernel 二进制——零运行时分派开销。

3. **`ConfigBAntiquantScmc` 5 特化是核心**：按 `IsWeightNz × AntiquantType × dtype` 选择 prologue 的 UB 缓冲布局与 VF tile 形状。NZ 用 4 缓冲（提升 MTE3 写吞吐），ND 用 2 缓冲；MX 预留 scale cast 缓冲且无 offset；PerGroup+INT4 的 scale/offset 缓冲是其他的 4 倍。

4. **Shape/Stride 双轨设计**：编译期类型（`using Type = ...`）用于 `GemmType` 模板参数推导，运行期函数（`operator()`）用于 `MakeLayout` 填充动态维度。NZ 的 `k0=n0=16` 是编译期常量，`k1/n1` 是运行期 `CeilDiv`。

5. **`InvokeKernel` 的 TemplateCustom 映射**：7 种 `TEMPLATE_CUSTOM` 映射为 `(ubMte2InnerSize, ubMte2BufNum)` 组合。`TemplateCustom==4` 有 dtype 自适应逻辑（B8→2 缓冲，否则 4）。

6. **`ScmcKernel::operator()` 的运行时衔接**：从 `WeightQuantBatchMatmulV2ASTilingDataParams` 读取 `mSize`/`nSize`/`kSize`/`groupSize`，构造 `BlockMmad::Arguments`（ptrA/ptrC/ptrBias + layoutA/layoutC/layoutBias）与 `BlockPrologue::Arguments`（ptrB/ptrScale/ptrOffset + layoutB/layoutScale + antiQuantGroupSize），经 `Kernel::ToUnderlyingArguments` 转换后执行。

7. **CMCT 与自研 BasicBlock 等价**：两者数据流完全相同（AIV 反量化→L1→AIC MMAD ping-pong），差异仅在实现归属。CMCT 路径用于 950（有 CMCT 库），自研路径用于 910-55（无 CMCT 库）。

8. **910-55 不走 CMCT**：`__DAV_310R6__` 分支使用 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 宏直接实例化自研控制器，任务比 `MIX_AIC_1_1`，`SUB_BLOCK_NUM=1`。

9. **`CheckHighPerfScene()` 准入 4 场景**：TailResplit 高性能路径仅对 A16W8/W4 ND+transB+PerChannel、A16MX FP4 ND+transB、A16W4/MX FP4 NZ+!transB、A16W4 INT4 NZ+!transB+PerGroup 四类场景开放。910-55 恒返回 false。

10. **`ResplitTail()` 三级尾块均衡**：主块数量向下对齐到分核数后留出尾块空间，尾块按 `tailBlockCount`（1 或 2 倍核数）均分，余数个块大小 +1 作为二级尾块，保证多核尾波负载差不超过 1。

11. **`SetInnerSize()` 7 选 1 决策树**：TailResplit 路径按 `IsWeight4Nz` → `MX FP4 ND` → `weightL1K` → `kSize`/`blockL1MaxSize` 五级优先级选择 `Mte2Configuration`。BasicBlock 路径按 `transB`+平台固定选择。`Mte2Configuration` 枚举值即 tiling key 的 `TEMPLATE_CUSTOM` 字段。

12. **`aPreloadSize` A 预加载准入**：仅 TailResplit 路径且 `mSize < 512` 且 A 矩阵总大小 < 所有核 L1 容量之和时启用。A 预取与 B 反量化 prologue 并行是 CMCT 内核性能关键。

---

## 14. 相关文档

- [arch35 平台总览](arch35_overview.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)
- [arch35 N-first BasicBlock 基础块路径](arch35_basic_block.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)
- [arch35 跨核同步详细介绍](arch35_cross_core_sync.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
