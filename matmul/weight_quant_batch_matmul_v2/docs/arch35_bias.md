# arch35 平台 WeightQuantBatchMatmulV2 算子 Bias 处理详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上对 **bias（偏置）** 的完整处理机制，包括 bias 在算子公式中的定位、Tiling Key 两个 bias 字段与 `DtypeBias` 类型推导、`isBias` 与 `hasBias` 字段辨析、bias 数据类型与 `IS_BIAS_FP32`、六条 Tiling 路径的 bias 处理对照、各路径的 bias 搬运/存储/累加细节（L1 双缓冲、GM 直读、UB Y 反量化加 bias）、bias 与 K 无关的设计原理、bias 对 L1 空间与 tiling 的影响、bias 的 batch 维度处理，以及端到端 bias 数据流。
>
> **核心要点**：bias 是一个沿 N 轴的 1D 张量（形状 `(N,)`），在矩阵乘累加结果上做逐通道加法。arch35 上 bias 的处理因路径而异——**矢量核反量化路径**（RegBase / BasicBlock）把 bias 放在 L1 经 `SetBias` 交给 FixPipe 硬件累加；**FixPipe 反量化路径**（ASW / IterBatch）把 bias 留在 GM 经库托管 `SetBias` 由 FixPipe 累加；**VCV 路径**把 bias 放在 UB，在 AIV 的 Y 反量化微核中用向量 `Add` 指令累加（不经过 FixPipe）；**CMCT 路径**由库完全托管。理解 bias 在不同路径下的存储位置与累加时机是理解本算子输出后处理的关键。
>
> **关键注意**：tiling key `HAS_BIAS` 字段在 RegBase/AdaptiveSplit 路径恒为 `false`（硬编码），bias 有无由运行时 `matmulTiling.isBias` 控制；而 ASW/IterBatch 路径的 `HAS_BIAS` 动态赋值，参与编译期分派。详见 §3.4。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：主入口，`DtypeBias` 类型推导（`:156,178`）、FixPipe 兜底 `DTYPE_BIAS`（`:287-289`）、BF16+FP32 bias 宏处理（`:233-235`）、`HAS_BIAS`/`IS_BIAS_FP32` 模板参数分派
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：`HAS_BIAS`（`:163`）、`IS_BIAS_FP32`（`:165`）两个 tiling key 字段定义
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`WeightQuantBatchMatmulV2ASWTilingDataParams.hasBias`（`:88`，预留）、`WeightQuantBatchMatmulV2BatchParams.biasWithBatch`（`:82`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase bias L1 双缓冲、`GetBiasL1`、`SetBias`、bias 事件同步、L1 布局
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase 主循环 `Process`（bias 事件 ID 声明与传递）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW bias GM 直读、`SetBias`（`:217`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`：ASW `offsetBias` 计算（`:182-187`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`：IterBatch bias GM 直读、`SetBias`（`:146`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h`：IterBatch `offsetBias = 0`（`:253`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：BasicBlock bias L1 双缓冲、`CopyAAndBiasGmToL1`（`:263`）、`SetBias`（`:146`）、L1 布局（`:353-362`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：BasicBlock `UpdateGlobalAddr`（`:105`）、`ComputeBasicBlockAic`（`:237`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：`hasBias` 传递（`:59`）
> - `op_kernel/arch35/n_first/anti_quant_y_vf.h`：VCV Y 反量化 `AntiQuantYB32` 微核（bias 向量 Add，`:62-83`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：VCV bias UB buffer、`CopyKcScaleBiasGmToUb`（`:575`）、`AntiQuantYWithKc`（`:1107`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV `hasBias` 传递（`:120,133`）
> - `op_kernel/arch35/cmct_convertor.h`：CMCT `ptrBias`/`layoutBias`（`:436,442`）、`BiasType`（`:412`）
> - `op_host/op_tiling/arch35/`：各路径 tiling 中 `isBias` / `hasBias` / `isBiasFp32` / `biasWithBatch` 的设置。注意 RegBase（`:144`）与 AdaptiveSplit（`:850`）将 tiling key `hasBias` 硬编码为 false，ASW（`:394`）与 IterBatch（`:237`）动态赋值（见 §3.4）

---

## 1. Bias 在算子公式中的定位

### 1.1 计算公式中的 bias

`WeightQuantBatchMatmulV2` 的核心计算公式为：

$$
y = x @ \text{ANTIQUANT}(weight) + bias
$$

bias 是一个**沿 N 轴的一维张量**（形状 `(N,)`），在矩阵乘累加结果 $x @ \text{ANTIQUANT}(weight)$ 的每个元素 $(m, n)$ 上加 `bias[n]`。即 bias 对输出的每一列（N 通道）加同一个标量，沿 M 轴广播。

当存在输出量化时，bias 在量化之前累加：

$$
y = \big( x @ \text{ANTIQUANT}(weight) + bias \big) \times \text{quantScale} + \text{quantOffset}
$$

### 1.2 bias 的形状与语义

| 属性 | 值 |
|---|---|
| 形状 | `(N,)` — 1D，长度 = 右矩阵 weight 的 N 维 |
| 广播方向 | 沿 M 轴广播（每列加同一值） |
| 与 K 的关系 | **无关** — bias 不依赖 K 维，仅依赖 N |
| 与 batch 的关系 | 可选随 batch 变化（`biasWithBatch`） |
| 支持数据类型 | FLOAT16, FLOAT32, BF16 |
| 格式 | ND |

> **bias 与 K 无关**是 bias 处理的核心设计约束：bias 只需按 N 通道加载一次，在 K 方向的多轮累加中复用，无需每轮 K 重新搬运。这一特性贯穿所有路径的 bias 加载逻辑（详见 §8）。

### 1.3 bias 的可选性

bias 是**可选输入**。当用户未提供 bias 时，`HAS_BIAS = 0`，所有 bias 相关代码路径被 `if (isBias)` 守卫跳过，不分配 L1/UB 空间，不调用 `SetBias`，不影响计算。

---

## 2. Tiling Key 两个 bias 字段与 DtypeBias 类型推导

### 2.1 两个 bias tiling key 字段

arch35 的 16 字段 tiling key 中有**两个专门针对 bias 的布尔字段**（`arch35_tiling_key.h:160-165`）：

| 字段 | 位宽 | 允许值 | 含义 |
|---|---|---|---|
| `HAS_BIAS` | 1 bit | 0 / 1 | 是否存在 bias 输入 |
| `IS_BIAS_FP32` | 1 bit | 0 / 1 | bias 数据类型是否为 FP32（1=FP32，0=与 x 同类型） |

这两个字段作为**编译期模板参数**传入 kernel，使 bias 的存在性与数据类型在编译期确定，消除运行时分支。

### 2.2 DtypeBias 类型推导

主入口（`weight_quant_batch_matmul_v2.cpp`）根据 `IS_BIAS_FP32` 在编译期推导 bias 的 C++ 类型：

```cpp
using DtypeBias = AscendC::Std::conditional_t<IS_BIAS_FP32, float, DTYPE_X>;
```

- `IS_BIAS_FP32 = true` → `biasType = float`（FP32）
- `IS_BIAS_FP32 = false` → `biasType = DTYPE_X`（与左矩阵 x 同类型，FP16 或 BF16）

`DtypeBias` 随后作为模板参数 `biasType` 传入各路径的 Kernel 类：

```cpp
// RegBase
INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(DtypeBias, WeightQuantBatchMatmulV2RegBaseKernel, ...);
// ASW / IterBatch
INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL(WeightQuantBatchMatmulV2ASWKernel, ...);  // 用 DTYPE_BIAS
```

### 2.3 BF16 + IS_BIAS_FP32 的特殊宏处理

当 x 为 BF16 且 `IS_BIAS_FP32 = true` 时，主入口有一段特殊处理（`:233-235`）：

```cpp
#if defined(ORIG_DTYPE_X) && defined(DT_BF16) && ORIG_DTYPE_X == DT_BF16
#undef DTYPE_BIAS
#define DTYPE_BIAS float
    // 该分支处理A数据类型为BF16且bias为fp32的情况
```

这确保 BF16 场景下 bias 始终以 `float`（FP32）处理。FixPipe 路径（`#else` 分支）则在 `:287-289` 定义兜底：

```cpp
#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X
#endif
```

### 2.4 Host 侧 isBiasFp32 的判定

Host tiling 根据 bias 实际 dtype 判定 `IS_BIAS_FP32`。**各路径的判定公式并不完全一致**，需注意区分：

**ASW / IterBatch / AdaptiveSplit（BasicBlock/CMCT）路径**——带 `&& hasBias` 守卫：

```cpp
bool isBiasFp32 = (matmulInfoPtr_->biasDtype == ge::DT_FLOAT) && matmulInfoPtr_->hasBias;
```

即：bias dtype 为 `DT_FLOAT` 且确实存在 bias 时，`IS_BIAS_FP32 = true`。

**RegBase 路径**——**不含 `&& hasBias`**（`reg_base_tiling.cpp:145`）：

```cpp
bool isBiasFp32 = matmulInfoPtr_->biasDtype == ge::DT_FLOAT;
```

RegBase 仅检查 bias dtype 是否为 `DT_FLOAT`，不额外检查 `hasBias`。这是因为在 RegBase 路径中，tiling key 的 `HAS_BIAS` 字段恒为 `false`（见 §3.4），bias 的存在性完全由运行时字段 `matmulTiling.isBias` 控制，`IS_BIAS_FP32` 仅用于推导 `DtypeBias` 类型，不影响 bias 开关本身。

---

## 3. isBias 与 hasBias 字段辨析

arch35 的 bias 开关存在**两个容易混淆的字段**，分属不同结构体，语义不同：

### 3.1 `matmulTiling.isBias`（TCubeTiling）— 真正的 bias 开关

```cpp
struct TCubeTiling {
    int32_t isBias;  // 真正被 kernel 读取的 bias 开关
    ...
};
```

**所有路径的 kernel 代码均以 `tiling_->matmulTiling.isBias`（或 `matmulTiling->isBias`）判断是否启用 bias**：

| 路径 | 判断位置 | 代码 |
|---|---|---|
| RegBase | `reg_base_common.h:581,1916,2099,2184,2252,2286` | `if (tiling_->matmulTiling.isBias)` |
| BasicBlock | `cube_compute.h:314`（经 `isBias_` 成员） | `isBias_ = isBias;` ← 来自 `tilingData->hasBias` |
| ASW | `adaptive_sliding_window.h:127,216` | `if (static_cast<bool>(tiling_->matmulTiling.isBias))` |
| IterBatch | `iterbatch.h:105,145` | `if (block_.tilingData_->matmulTiling.isBias)` |

### 3.2 `WeightQuantBatchMatmulV2ASWTilingDataParams.hasBias` — 预留字段

```cpp
struct WeightQuantBatchMatmulV2ASWTilingDataParams {
    uint32_t hasBias = 0; // 预留参数，当前不支持有 Bias 的场景
    ...
};
```

> ⚠️ **此 `hasBias` 字段是历史遗留的预留位，当前 ASW/IterBatch 的 kernel 代码不读取它**。ASW/IterBatch 的 bias 开关由 `matmulTiling.isBias` 控制。源码注释「当前不支持有 Bias 的场景」已过时——FixPipe 路径**实际支持 bias**（ASW/IterBatch 的 tiling key `HAS_BIAS` 动态赋值 0 或 1，见 §3.4），只是不通过结构体顶部的 `hasBias` 字段传递。

### 3.3 `WeightQuantBatchMatmulV2ASTilingDataParams.hasBias` — BasicBlock 使用

BasicBlock（含 CMCT）路径的 `WeightQuantBatchMatmulV2ASTilingDataParams.hasBias` 字段**被实际使用**：

```cpp
// basic_block_controller.h:59
cubeCompute_.UpdateGlobalAddr(..., tilingData->hasBias, tilingData->weightL2Cacheable);
```

Host tiling（`adaptive_split_tiling.cpp:149`、`basic_block_tiling.cpp`）设置：

```cpp
tilingData_->hasBias = matmulInfoPtr_->hasBias;
```

> **小结**：BasicBlock/CMCT 路径用结构体 `hasBias` 字段；RegBase/ASW/IterBatch 路径用 `matmulTiling.isBias`。两者在 Host 侧均由 `matmulInfoPtr_->hasBias` 赋值，语义一致，只是传递通道不同。

### 3.4 Tiling Key `HAS_BIAS` 字段的路径差异（重要）

虽然 tiling key 注册表（`arch35_tiling_key.h`）中 `HAS_BIAS` 字段允许 0 或 1，但**各路径 Host tiling 在生成 tiling key 时的赋值方式并不一致**，这是一个容易误解的关键点：

| 路径 | tiling key `hasBias` 赋值 | 源码位置 | 含义 |
|---|---|---|---|
| **RegBase** | `bool hasBias = false;`（**硬编码 false**） | `reg_base_tiling.cpp:144` | tiling key 恒为 `HAS_BIAS=0` |
| **AdaptiveSplit（BasicBlock/CMCT）** | `bool hasBias = 0;`（**硬编码 false**） | `adaptive_split_tiling.cpp:850` | tiling key 恒为 `HAS_BIAS=0` |
| **ASW** | `bool hasBias = matmulInfoPtr_->hasBias;`（**动态**） | `adaptive_sliding_window_tiling.cpp:394` | tiling key 随实际 bias 有无变化 |
| **IterBatch** | `bool hasBias = matmulInfoPtr_->hasBias;`（**动态**） | `iterbatch_tiling.cpp:237` | tiling key 随实际 bias 有无变化 |

**这意味着**：

1. **RegBase / AdaptiveSplit 路径**：编译出的 kernel 二进制始终是 `HAS_BIAS=false` 特化版本。bias 的存在性完全由**运行时**字段 `matmulTiling.isBias`（`reg_base_tiling.cpp:233`、`adaptive_split_tiling.cpp:240`）控制——kernel 代码中所有 bias 分支均用 `if (tiling_->matmulTiling.isBias)` 运行时判断，而非 `if constexpr (HAS_BIAS)` 编译期判断。`HAS_BIAS` tiling key 字段在这两条路径中**实际未参与编译期分派**，仅 `IS_BIAS_FP32` 通过 `DtypeBias` 类型推导影响编译。

2. **ASW / IterBatch 路径**：tiling key 的 `HAS_BIAS` 字段动态赋值，`HAS_BIAS=0` 和 `HAS_BIAS=1` 对应不同的编译特化版本。主入口（`weight_quant_batch_matmul_v2.cpp`）中注册的 ASW 特化表明确包含 `HAS_BIAS=true` 的条目（如 `:319,339,359,369,379,409,419,429`），且这些条目的 `IS_BIAS_FP32` 恒为 `false`。

> **实践影响**：RegBase/BasicBlock 路径支持 bias 的方式是「`HAS_BIAS=false` 编译 + 运行时 `isBias` 开关」，因此 bias 有无不改变编译的二进制；ASW/IterBatch 路径则是「`HAS_BIAS` 参与编译期分派」，bias 有无选择不同的二进制。

---

## 4. Bias 的数据类型与 IS_BIAS_FP32

### 4.1 三种 bias 数据类型组合

| x 类型 | IS_BIAS_FP32 | biasType | 说明 |
|---|---|---|---|
| FP16 | false | FP16 | bias 与 x 同类型 |
| FP16 | true | FP32 | bias 为高精度 FP32 |
| BF16 | false | BF16 | bias 与 x 同类型 |
| BF16 | true | FP32 | bias 为 FP32（经 `#define DTYPE_BIAS float` 强制） |

### 4.2 bias 类型对 L1 布局的影响

bias 的数据类型影响 L1 中 bias buffer 的大小与偏移计算（`cube_compute.h:364-380`）：

```cpp
uint64_t biasL1Space = matmulTiling->isBias ? 4 * KB_UNIT : 0; // bias单块分配4K空间
```

- FP32 bias（4 字节）：`biasL1_` 偏移按 `sizeof(float)` 计算，`biasL1DbOffset_ = (aF16L1Space + biasL1Space) >> 1`
- FP16/BF16 bias（2 字节）：`biasL1_` 偏移按 `sizeof(biasType)` 计算，`biasL1DbOffset_ = aF16L1Space + biasL1Space`

> **为什么 bias L1 单块固定 4KB？** `baseN` 最大 128，FP32 时 128×4=512B，FP16 时 128×2=256B，均远小于 4KB。4KB 是按 bank 对齐的保守预留，兼顾双缓冲 ping/pong 两块的总空间需求与 bank 冲突规避。

### 4.3 bias 类型对 VCV 路径的影响

VCV 路径的 Y 反量化在 AIV 的 UB 中用向量指令做 bias 加法。`anti_quant_y_vf.h` 中 bias 寄存器固定为 `RegTensor<float>`（FP32），bias UB buffer 为 `LocalTensor<float>`。这是因为 VCV 的 Y 反量化中间结果是 FP32（INT32→FP32 后做乘加），bias 在 FP32 域累加精度最高，最后统一 cast 为输出类型。

---

## 5. 六条路径的 bias 处理总览

arch35 上 bias 的处理因 Tiling 路径而异，核心差异在于 **bias 的存储位置**与 **bias 的累加时机**：

| 路径 | bias 存储位置 | bias 累加位置 | 累加方式 | bias 模板参数来源 |
|---|---|---|---|---|
| **RegBase** | L1/TSCM（ping-pong 双缓冲） | FixPipe（L0C→GM） | `mmObj_.SetBias(L1 tensor)` | `DtypeBias` |
| **BasicBlock** | L1/TSCM（double buffer） | FixPipe（L0C→GM） | `mmObj_.SetBias(L1 tensor)` | `DtypeBias` |
| **VCV** | UB（FP32 buffer） | AIV Y 反量化（V 管道） | 向量 `Add` 指令（`AntiQuantYB32`） | `biasType` |
| **ASW** | GM（库托管） | FixPipe（L0C→GM） | `mm_.SetBias(GM tensor)` | `DTYPE_BIAS` |
| **IterBatch** | GM（库托管） | FixPipe（L0C→GM） | `mm_.SetBias(GM tensor)` | `DTYPE_BIAS` |
| **CMCT** | GM（库托管） | 库内部 BlockMmad | `ptrBias` + `layoutBias` | `DtypeBias` |

### 5.1 bias 累加位置分类

bias 的累加分为**两类截然不同的机制**：

**A. FixPipe 硬件累加**（RegBase / BasicBlock / ASW / IterBatch / CMCT）

bias 在 Cube 核的 FixPipe 管道（L0C→GM 输出阶段）由硬件自动累加。开发者只需通过 `SetBias` 把 bias 张量（L1 或 GM）交给 `MatmulImpl` 库，库在 FixPipe 配置 Bias Table，L0C 结果写回 GM 时硬件自动加 bias。

```
MMAD: L0A × L0B → L0C ──FixPipe(×scale, +bias, 类型转换)──▶ GM(y)
                                              ▲
                          SetBias(biasL1 / biasGm) ──┘ 硬件自动累加
```

**B. AIV 向量累加**（VCV）

VCV 路径的 L0C 存 INT32，由 AIV 做 Y 反量化（INT32→FP32→×scale→+bias→cast）。bias 在 AIV 的 V 管道用向量 `Add` 指令累加，**不经过 FixPipe 的 bias 通路**。

```
AIV V: Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → [Add(bias)] → Cast(FP16) → GM
                                                        ▲
                                    biasUb (FP32) ──────┘ 向量 Add
```

### 5.2 bias 存储位置分类

| 存储位置 | 路径 | biasMatmulType 的 TPosition | 说明 |
|---|---|---|---|
| **L1/TSCM** | RegBase, BasicBlock | `TPosition::TSCM` | bias 预取到 L1，FixPipe 从 L1 读 bias |
| **GM** | ASW, IterBatch, CMCT | `TPosition::GM` | bias 留在 GM，库内部管理 GM→L1→BiasTable |
| **UB** | VCV | （不经过 MatmulImpl） | bias 在 AIV UB，向量指令直接读 |

> **为什么 RegBase/BasicBlock 把 bias 放 L1，而 ASW/IterBatch 放 GM？** RegBase/BasicBlock 是 `MIX_AIC_1_2` 路径，AIC 显式管理 L1 布局（A/B/bias 三者手工分配 L1 偏移），bias 经 MTE2 预取到 L1 后经 `SetBias(L1Tensor)` 交给库。ASW/IterBatch 是 `AIC_ONLY` 路径，A/B/C 均为 `TPosition::GM`，库全权托管 GM→L0 搬运，bias 也保持 GM 由库内部管理，kernel 无需手动分配 L1 bias 空间。

---

## 6. RegBase 路径 bias 详细处理

RegBase 路径（`SUB_ALGORITHM = ANTI_REG_SCSC`）是矢量核反量化的 PerGroup 专用路径，bias 处理最为精细——采用 L1 ping-pong 双缓冲、专用事件同步、仅在首个 K 因子加载。源码：`weight_quant_batch_matmul_v2_reg_base_common.h`。

### 6.1 bias 的 MatmulType 定义

```cpp
using inputBiasType = MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>;
MatmulImpl<inputXType, inputWType, outputYType, inputBiasType, CFG_MDL> mmObj_;
```

- `TPosition::TSCM`：bias 位于 L1/TSCM，开发者负责把 bias 从 GM 搬到 L1。
- `CubeFormat::ND`：bias 为 ND 格式（1D）。
- `biasType`：由 `DtypeBias` 推导（FP32 或与 x 同类型）。

### 6.2 bias L1 双缓冲分配

#### 6.2.1 bias L1 数据大小

```cpp
biasL1DataSize_ = tiling_->matmulTiling.baseN;  // reg_base_common.h:488
```

bias 沿 N 轴，单块大小 = `baseN`（一个 N tile 的元素数）。

#### 6.2.2 bias ping-pong 深度

```cpp
biasPingPong_ = Min(nIter_, static_cast<int64_t>(DOUBLE_BUFFER));  // :522
```

- `nIter_`：单核 N 方向迭代数。
- `biasPingPong_` 取 `nIter_` 与 2 的最小值——N 迭代 ≥ 2 时双缓冲，仅 1 次时单缓冲。

#### 6.2.3 bias L1 buffer 分配（`InitBiasL1Buffer`，`:575-587`）

```cpp
__aicore__ inline void InitBiasL1Buffer(uint64_t offsetPing, uint64_t offsetPong) {
    if (tiling_->matmulTiling.isBias) {
        biasL1LocalBuf0_ = LocalTensor<biasType>(TPosition::TSCM, offsetPing, biasL1DataSize_);
        if (biasPingPong_ > 1) {
            biasL1LocalBuf1_ = LocalTensor<biasType>(TPosition::TSCM, offsetPong, biasL1DataSize_);
        }
    }
}
```

- `biasL1LocalBuf0_`（ping）与 `biasL1LocalBuf1_`（pong）在 L1 中分配，偏移由 L1 布局计算传入。
- 无 bias 时（`isBias = 0`）不分配，零开销。

#### 6.2.4 L1 布局中的 bias 位置

L1（512KB）的布局按 A/B 缓冲数动态规划，bias 放在 A/B 之后。源码注释展示了三种布局（`:608-616`）：

```
A16W4 (L1_4BUFFER, AL1 4 buffer):
  L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | AL1_P3 | BIAS_P1
  L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | AL1_P2 | BIAS_P0

A16W4 (AL1 2 buffer):
  L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | BIAS_P1
  L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | BIAS_P0

A16W4 (AL1 1 buffer):
  L1 (0~512KB):   BL1_P0 | BL1_P2 | AL1_P0 | BL1_P1 | BL1_P3 | BIAS_P0 | BIAS_P1
```

bias 的 L1 总预留空间在 `InitL1Buffer` 开头计算（`:593-597`）：

```cpp
l1Local_ = LocalTensor<xType>(TPosition::TSCM, 0,
    (L1_BUFFER_SIZE - tiling_->matmulTiling.isBias * tiling_->matmulTiling.baseN * sizeof(biasType)) / sizeof(xType));
```

即 L1 可用空间 = `512KB - isBias × baseN × sizeof(biasType)`。bias 占用从 A/B 可用空间中扣除。

### 6.3 bias 的 GM 绑定（`UpdateGlobalAddr`，`:468`）

```cpp
if ASCEND_IS_AIC {
    xGlobal_.SetGlobalBuffer(...);
    yGlobal_.SetGlobalBuffer(...);
    biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ biasType*>(bias));
}
```

bias 的 GM buffer 仅在 AIC 上绑定（AIV 不需要 bias）。

### 6.4 bias L1 加载（`GetBiasL1`，`:1910-1936`）

```cpp
__aicore__ inline void GetBiasL1(int64_t kFactorIdx, TEventID biasEventIdsMte1ToMte2[DOUBLE_BUFFER]) {
    if ASCEND_IS_AIC {
        if (!tiling_->matmulTiling.isBias || kFactorIdx != 0) {
            return;  // 无 bias 或非首个 K 因子，跳过
        }
        WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[biasIdx_]);

        int64_t biasOffset = nBlockOffset_ + curNL0Idx_ * biasL1DataSize_;
        DataCopyExtParams intriParams;
        DataCopyPadExtParams<biasType> padParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = baseUseN_ * sizeof(biasType);
        intriParams.srcStride = 0;
        if (biasIdx_ == 0) {
            DataCopyPad(biasL1LocalBuf0_, biasGlobal_[biasOffset], intriParams, padParams);
        } else {
            DataCopyPad(biasL1LocalBuf1_, biasGlobal_[biasOffset], intriParams, padParams);
        }

        SetFlag<HardEvent::MTE2_MTE1>(biasIdx_ + al1pingpong_);
        WaitFlag<HardEvent::MTE2_MTE1>(biasIdx_ + al1pingpong_);
    }
}
```

**关键设计**：

1. **仅在 `kFactorIdx == 0` 加载**：bias 与 K 无关，每个 N tile 只在首轮 K 加载一次，后续 K 轮复用 L1 中的 bias。
2. **`biasOffset = nBlockOffset_ + curNL0Idx_ × biasL1DataSize_`**：bias 按 N tile 偏移索引，`nBlockOffset_` 是核间 N 偏移，`curNL0Idx_` 是核内 N tile 索引。
3. **`DataCopyPad`**：带 padding 的 GM→L1 搬运，`blockLen = baseUseN_ × sizeof(biasType)`（实际有效 N 长度，尾块时 < baseN），pad 补齐到块对齐。
4. **ping-pong 选择**：`biasIdx_`（0 或 1）选择 `biasL1LocalBuf0_` 或 `biasL1LocalBuf1_`。
5. **HardEvent 同步**：`MTE1_MTE2`（等待上一轮 bias L1 消费完毕）→ 加载 → `MTE2_MTE1`（通知 bias L1 可用）。

### 6.5 bias 在 MMAD 中的设置（`IterateMatmulKNotFullloadNoReuse`，`:2099-2105`）

```cpp
if (tiling_->matmulTiling.isBias) {
    if (biasIdx_ == 0) {
        mmObj_.SetBias(biasL1LocalBuf0_);
    } else {
        mmObj_.SetBias(biasL1LocalBuf1_);
    }
}
mmObj_.SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_));
mmObj_.Iterate(kFactorIdx != 0);
```

`SetBias` 把 L1 中的 bias tensor 交给 `MatmulImpl` 库，库在 FixPipe 阶段从 L1 读 bias 写入 Bias Table，L0C→GM 时硬件自动加 bias。注意 `SetBias` 在每个 `kFactorIdx` 都调用，但库内部仅在首轮 K（`kFactorIdx == 0`）实际应用 bias（后续 K 轮的 `Iterate(true)` 为累加模式，不重复加 bias）。

### 6.6 bias 事件同步（`InitSync` / `PostProcess` / `EndSync`）

RegBase 为 bias 分配**专用的事件 ID**（独立于 A/B 的事件）：

**InitSync（`:2184-2194`）**：

```cpp
if (tiling_->matmulTiling.isBias) {
    if (biasPingPong_ == 1) {
        biasEventIdsMte1ToMte2[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
        SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
    } else {
        biasEventIdsMte1ToMte2[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
        biasEventIdsMte1ToMte2[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
        SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
        SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[1]);
    }
}
```

初始化时预发 `SetFlag`，使首个 bias 加载的 `WaitFlag` 不会阻塞。

**PostProcess（`:2286-2289`）**：

```cpp
if (tiling_->matmulTiling.isBias && kFactorIdx == kSingleCoreIterNum_ - 1) {
    SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[biasIdx_]);
    biasIdx_ = (biasIdx_ + 1) % biasPingPong_;
}
```

在**最后一个 K 因子**（`kFactorIdx == kSingleCoreIterNum_ - 1`）时推进 bias ping-pong index 并发同步 flag，为下一个 N tile 的 bias 加载做准备。

**EndSync（`:2252-2262`）**：

```cpp
if (tiling_->matmulTiling.isBias) {
    if (biasPingPong_ == 1) {
        WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
    } else {
        WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[1]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[0]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[1]);
    }
}
```

结束时等待所有 bias 事件完成并释放事件 ID。

### 6.7 RegBase 主循环中的 bias 流程（`reg_base.h:39-60`）

```cpp
void Process() {
    TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM];
    TEventID biasEventIdsMte1ToMte2[DOUBLE_BUFFER];          // bias 专用事件
    this->InitSync(eventIdsMte1ToMte2, biasEventIdsMte1ToMte2);
    while (this->IterMatmulOut()) {                           // 遍历 M/N tile
        for (int32_t kFactorIdx = 0; kFactorIdx < kSingleCoreIterNum_; kFactorIdx++) {
            this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);
            this->GetBL1(kFactorIdx);
            this->GetBiasL1(kFactorIdx, biasEventIdsMte1ToMte2);  // bias 加载（仅 kFactorIdx==0）
            this->IterateMatmul(kFactorIdx);                  // SetBias + MMAD + FixPipe
            this->PostProcess(kFactorIdx, ..., biasEventIdsMte1ToMte2);  // bias ping-pong 推进
        }
        this->GetTensorC();                                   // L0C→GM 输出
    }
    this->EndSync(..., biasEventIdsMte1ToMte2);               // bias 事件清理
}
```

---

## 7. N-first BasicBlock 路径 bias 详细处理

BasicBlock 路径（`SUB_ALGORITHM = N_FIRST_BASIC_BLOCK` / `N_FIRST_TAIL_RESPLIT`）的 bias 处理与 RegBase 类似（L1 存储 + FixPipe 累加），但采用更简洁的 double buffer 与统一的 `CopyAAndBiasGmToL1` 接口。源码：`n_first/weight_quant_batch_matmul_v2_cube_compute.h`。

### 7.1 bias 的 MatmulType 定义

```cpp
// basic_block.h:63
using MMImpl = MatmulImpl<...,
    MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>, CFG_MDL>;
WeightQuantBatchMatmulV2CubeCompute<xType, biasType, yType, wqmmConfig, MMImpl> cubeCompute_;
```

bias 同样为 `TPosition::TSCM`（L1），ND 格式。

### 7.2 bias L1 双缓冲分配（`Init`，`:348-407`）

```cpp
uint64_t biasL1Space = matmulTiling->isBias ? 4 * KB_UNIT : 0;  // bias单块分配4K空间
uint64_t aF16L1Offset = weightL1Space + biasL1Space;             // A要跳过WeightL1_P0 + Bias_P0
```

L1 布局（`cube_compute.h:350-363`）：

```
有 bias 时:
  L1 (0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(124KB) | AL1_P1(124KB) | Bias_P1(4KB) | WeightL1_P1(128KB)

无 bias 时:
  L1 (0~512KB): WeightL1_P0(128KB) | AL1_P0(128KB) | AL1_P1(128KB) | WeightL1_P1(128KB)
```

bias FP32 与非 FP32 的偏移计算不同（`:372-380`）：

```cpp
if constexpr (IsSameType<biasType, float>::value) {
    biasL1_ = LocalTensor<biasType>(TPosition::TSCM, (weightL1Space >> 1) * sizeof(biasType), ...);
    biasL1DbOffset_ = (aF16L1Space + biasL1Space) >> 1;
} else {
    biasL1_ = LocalTensor<biasType>(TPosition::TSCM, weightL1Space * sizeof(biasType), ...);
    biasL1DbOffset_ = aF16L1Space + biasL1Space;
}
```

- `biasL1DbOffset_`：bias double buffer 的步长，`SetBias` 时用 `(cvLoopIdx & 1) * biasL1DbOffset_` 选择 ping/pong。

### 7.3 bias GM 绑定（`UpdateGlobalAddr`，`:310-323`）

```cpp
void UpdateGlobalAddr(__gm__ xType* x, __gm__ yType* y, __gm__ biasType* bias,
                      __gm__ uint64_t* quantScale, const bool isBias) {
    isBias_ = isBias;
    xGlobal_.SetGlobalBuffer(x);
    yGlobal_.SetGlobalBuffer(y);
    if (isBias_) {
        biasGlobal_.SetGlobalBuffer(bias);
    }
    ...
}
```

`isBias_` 成员保存 bias 开关，由 `basic_block_controller.h:59` 从 `tilingData->hasBias` 传入。

### 7.4 bias L1 加载（`CopyAAndBiasGmToL1`，`:228-270`）

```cpp
void CopyAAndBiasGmToL1(const BasicBlockOffsetParam& param, int64_t kaGmOffset,
                        int64_t kbL1RealSize, int64_t biasRealN, uint64_t cvLoopIdx) {
    // ... A 矩阵搬运 ...

    // bias仅与n有关，与k无关，所以只需要拷贝一次
    if (isBias_ && kaGmOffset == 0) {
        DataCopy(biasL1_[(cvLoopIdx & 1) * biasL1DbOffset_], biasGlobal_[param.nOffset],
                 CeilAlign(biasRealN, static_cast<int64_t>(BLOCK_CUBE)));
    }

    SetFlag<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
    WaitFlag<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
}
```

**关键设计**：

1. **`kaGmOffset == 0` 守卫**：与 RegBase 的 `kFactorIdx == 0` 同理，bias 仅在首个 K 偏移加载。源码注释明确：「bias仅与n有关，与k无关，所以只需要拷贝一次」。
2. **`param.nOffset`**：bias 按 N tile 偏移索引。
3. **`CeilAlign(biasRealN, BLOCK_CUBE)`**：搬运长度对齐到 `BLOCK_CUBE`（16），保证 DataCopy 块对齐。
4. **`(cvLoopIdx & 1) * biasL1DbOffset_`**：ping-pong 选择，与 A 矩阵的 ping-pong 同步。

### 7.5 bias 在 MMAD 中的设置（`LaunchMatmul`，`:145-147`）

```cpp
if (isBias_) {
    mmObj_.SetBias(biasL1_[(cvLoopIdx & 1) * biasL1DbOffset_]);
}
mmObj_.SetTail(param.mL1Size, param.nL1Size, kbL1RealSize);
// ... 输出量化 SetQuantScalar/SetQuantVector ...
mmObj_.Iterate(kbOffset != 0);
```

`SetBias` 在每个 `cvLoopIdx` 调用，ping-pong 与 `CopyAAndBiasGmToL1` 一致。库内部仅在首轮 K 应用 bias。

### 7.6 BasicBlock AIC 主循环中的 bias 流程（`basic_block.h:229-247`）

```cpp
void ComputeBasicBlockAic(const BasicBlockOffsetParam& offsetParam) {
    for (uint64_t kbL1Offset = 0; kbL1Offset < offsetParam.kSize; kbL1Offset += offsetParam.kbL1Size, cvLoopIdx_++) {
        uint64_t kbL1RealSize = ...;
        cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);
        cubeCompute_.CopyAAndBiasGmToL1(offsetParam, kbL1Offset, kbL1RealSize, offsetParam.nL1Size, cvLoopIdx_);
        WaitAivToAic();
        cubeCompute_.LaunchMatmul(..., offsetParam, cvLoopIdx_);  // SetBias + MMAD
        cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);
        SetAicToAiv();
    }
    cubeCompute_.GetTensorC(offsetParam);  // L0C→GM 输出
}
```

---

## 8. VCV 路径 bias 详细处理（Y 反量化加 bias）

VCV 路径（BasicBlock 变体，NZ + INT8 输出）的 bias 处理**与众不同**——bias 不经过 FixPipe，而是在 AIV 的 Y 反量化微核中用向量 `Add` 指令累加。源码：`n_first/anti_quant_y_vf.h`、`n_first/weight_quant_batch_matmul_v2_vec_compute.h`。

### 8.1 VCV 的 Y 反量化公式

VCV 路径的 AIC MMAD 做 INT8×FP16→INT32，L0C 存 INT32。AIV 把 INT32 反量化为 FP16/BF16，bias 在此过程中累加：

$$
y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)
$$

### 8.2 bias 的 UB buffer（`vec_compute.h`）

```cpp
GlobalTensor<float> antiQuantYBiasGlobal_;               // GM bias（FP32）
LocalTensor<float> ubAntiQuantYBiasTotalBuffer_;         // UB bias（FP32）
bool hasBias_;
```

- bias 在 UB 中以 **FP32** 存储（`LocalTensor<float>`），与 Y 反量化的 FP32 中间结果匹配。
- `hasBias_` 成员由 `InitKCG(..., hasBias, ...)` 设置（`vec_compute.h:288`）。

UB buffer 分配（`InitKCG`，`:302`）：

```cpp
ubAntiQuantYBiasTotalBuffer_ = LocalTensor<float>(
    TPosition::LCM, highBitUbOffset + 112 * GetKBUnit<int8_t>(), ...);
```

bias UB buffer 位于 UB 的高地址区，与 perChannelScale、perTokenScale buffer 并列。

> **VCV bias 指针的跨核传递**：VCV 路径中 bias 指针仅在 **AIV** 侧有效。`vcv_basic_block.h:132-135` 中，AIC 侧调用 `cubeCompute_.UpdateGlobalAddr(x, nullptr, nullptr, nullptr, hasBias)` 传入 `bias=nullptr`（AIC 的 L0C 存 INT32，不经过 FixPipe bias 通路，仅需 `hasBias` 标志）；AIV 侧调用 `vecCompute_.UpdateGlobalAddr(..., bias, ...)` 传入真实 bias 指针。bias GM 绑定（`vec_compute.h:194`）由 `IsSameType<xType, int8_t>::value` 守卫——仅 VCV（INT8 输出）路径才绑定 bias GM。

### 8.3 bias 从 GM 搬到 UB（`CopyKcScaleBiasGmToUb`，`:548-584`，bias 部分 `:575-579`）

```cpp
void CopyKcScaleBiasGmToUb(uint64_t nRealL0Size, uint64_t mRealL0Size, uint64_t nOffset, ...) {
    // ... cScale, kScale 搬运 ...
    if (hasBias_) {
        DataCopyPad2D(ubAntiQuantYBiasTotalBuffer_[(ubMte2AntiquantYLoopIdx_ % UB_ANTI_QUANT_Y_BUFFER_NUM) * ...],
                      antiQuantYBiasGlobal_[nOffset], 1, nRealL0Size, nCopyLenAlign, nRealL0Size);
    }
}
```

- bias 按 `nOffset` 从 GM 读取，搬到 UB 的 ping-pong buffer（`UB_ANTI_QUANT_Y_BUFFER_NUM` 个缓冲）。
- `DataCopyPad2D`：2D 带 padding 搬运，`nRealL0Size` 为实际 N 长度。

### 8.4 bias 在 Y 反量化微核中的累加（`AntiQuantYB32`，`anti_quant_y_vf.h:46-92`）

```cpp
template <typename yType, bool hasBias>
__aicore__ inline void AntiQuantYB32(LocalAddressYParam<yType>& localAddressParam,
                                     uint64_t nRealL0Size, uint64_t nRealVRegSize,
                                     uint16_t ubLoopN, uint16_t ubLoopM) {
    RegTensor<int32_t> yOriginVreg;
    RegTensor<float> yVreg, antiQuantCScaleVreg, antiQuantKScaleVreg, biasVreg;
    RegTensor<yType> yF16Vreg;
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MaskPattern::ALL>();

    for (uint16_t nId = 0; nId < ubLoopN; nId++) {
        if constexpr (hasBias) {
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(
                biasVreg, localAddressParam.biasPhyAddr + nId * nRealVRegSize);   // 加载 bias
        }
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(
            antiQuantCScaleVreg, localAddressParam.cScalePhyAddr + nId * nRealVRegSize);

        for (uint16_t mId = 0; mId < ubLoopM; mId++) {
            // ... 加载 yOrigin, kScale ...
            MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);  // INT32→FP32
            MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                       // × cScale
            MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                       // × kScale
            if constexpr (hasBias) {
                MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll);                              // + bias
            }
            MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);             // FP32→FP16/BF16
            // ... store yF16Vreg ...
        }
    }
}
```

**关键设计**：

1. **`hasBias` 模板参数**：编译期决定是否生成 `Add` 指令，无 bias 时零开销（`if constexpr`）。
2. **bias 在 FP32 域累加**：`Add(yVreg, yVreg, biasVreg)` 在 FP32 寄存器中执行，精度最高，之后才 cast 为 FP16/BF16。
3. **bias 按 N 通道加载**：`biasVreg` 在 `nId` 循环外加载一次，在内层 `mId` 循环中复用（bias 沿 M 广播，每个 N 通道的 bias 对所有 M 行相同）。
4. **`DIST_NORM` 加载**：bias 以普通连续方式加载到寄存器（`LoadDist::DIST_NORM`），cScale 同理；kScale 用 `DIST_BRC_B32`（广播）。

### 8.5 bias 的物理地址传递（`AntiQuantYWithKc`，`vec_compute.h:1093-1120`，hasBias 分派 `:1107-1113`，bias 物理地址 `:1136-1139`）

```cpp
if (hasBias_) {
    AntiQuantYB32<yType, true>(addressParam, ...);   // hasBias=true
} else {
    AntiQuantYB32<yType, false>(addressParam, ...);  // hasBias=false
}
// ...
localAddressParam.biasPhyAddr = (__local_mem__ float*)ubAntiQuantYBiasTotalBuffer_.GetPhyAddr(
    (ubMte2AntiquantYLoopIdx_ % UB_ANTI_QUANT_Y_BUFFER_NUM) * ...);
```

bias 的 UB 物理地址通过 `LocalAddressYParam.biasPhyAddr` 传入微核。

> **VCV bias 与 FixPipe bias 的本质区别**：FixPipe bias 是「L0C INT32/FP32 → FixPipe 硬件 +bias → GM」，bias 由 Cube 核硬件加；VCV bias 是「L0C INT32 → AIV UB → 向量 Add +bias → GM」，bias 由 Vector 核软件加。VCV 路径因 L0C 存 INT32 且需 cScale×kScale 双 scale 反量化，FixPipe 硬件无法一次完成，故 bias 推迟到 AIV 的 Y 反量化阶段。

---

## 9. FixPipe ASW 路径 bias 详细处理

ASW 路径（`SUB_ALGORITHM = ASW`，FixPipe 反量化，batch=1）的 bias 留在 GM，由库托管搬运到 Bias Table，FixPipe 硬件累加。源码：`weight_quant_batch_matmul_v2_adaptive_sliding_window.h`、`weight_quant_batch_matmul_v2_asw_block.h`。

### 9.1 bias 的 MatmulType 定义

```cpp
using biasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, biasType>;
MatmulImpl<aType, bType, cType, biasMatmulType, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG> mm_;
```

- `TPosition::GM`：bias 位于 GM，库全权管理 GM→BiasTable 搬运，kernel 无需手动分配 L1 bias 空间。

### 9.2 bias GM 绑定（`UpdateGlobalAddr`，`:127-129`）

```cpp
if (static_cast<bool>(tiling_->matmulTiling.isBias)) {
    biasGlobal_.SetGlobalBuffer((__gm__ biasType*)bias);
}
```

### 9.3 bias 在 MMAD 中的设置（`SetMMParaAndCompute`，`:216-218`）

```cpp
if (tiling_->matmulTiling.isBias) {
    mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
}
mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);
mm_.Iterate();
mm_.GetTensorC(cGlobal_[block_.offset_.offsetC]);
```

`SetBias(biasGlobal_[offsetBias])` 把 GM 中偏移 `offsetBias` 处的 bias 交给库，库在 FixPipe 阶段读取。

### 9.4 bias 偏移计算（`asw_block.h:182-187`）

```cpp
offset_.offsetScale = nOffset;
if (tilingData_->matmulTiling.isBias) {
    offset_.offsetBias = nOffset;
    if (static_cast<bool>(tilingData_->params.biasWithBatch)) {
        offset_.offsetBias += offset_.batchCOffset * tilingData_->matmulTiling.N;
    }
}
```

- **`offsetBias = nOffset`**：bias 按 N tile 偏移索引。ASW 显式沿 M/N 切 tile，每个 tile 的 N 起点不同，须按 N 索引 bias。
- **`biasWithBatch`**：若 bias 随 batch 变化，叠加 `batchCOffset × N` 偏移（详见 §11）。

### 9.5 ASW batch>1 时的 bias

ASW 的 `ComputeBmmOptiLoop`（`:167-205`）在 batch>1 时逐 batch 调 `ComputeBasicOptiLoop`，每个 batch 内 `CalcGMOffset` 重新计算 `offsetBias`（含 `batchCOffset`），确保每个 batch 使用正确的 bias 偏移。

---

## 10. FixPipe IterBatch 路径 bias 详细处理

IterBatch 路径（`SUB_ALGORITHM = ITERATE_BATCH` / `ITERATE_BATCH_NO_BATCH_OUT`，FixPipe 反量化，batch>1）的 bias 同样留在 GM，但 `offsetBias` 恒为 0。源码：`weight_quant_batch_matmul_v2_iterbatch.h`、`weight_quant_batch_matmul_v2_iterbatch_block.h`。

### 10.1 bias 的 MatmulType 定义

```cpp
using biasMatmulType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, biasType>;
MatmulImpl<aType, bType, cType, biasMatmulType, mmCfg> mm_;
```

### 10.2 bias GM 绑定（`UpdateGlobalAddr`，`:105-107`）

```cpp
if (static_cast<bool>(tiling_->matmulTiling.isBias)) {
    biasGlobal_.SetGlobalBuffer((__gm__ biasType*)bias);
}
```

### 10.3 bias 在 MMAD 中的设置（`CalcMmWithBatch`，`:145-147`）

```cpp
if (block_.tilingData_->matmulTiling.isBias) {
    mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
}
mm_.SetTensorA(...);
mm_.SetTensorB(...);
mm_.SetBatchNum(block_.params_.batchANum, block_.params_.batchBNum);
mm_.IterateBatch(cGlobal_[block_.offset_.offsetC], ...);
```

### 10.4 bias 偏移恒为 0（`iterbatch_block.h:252-253`）

```cpp
offset_.offsetScale = 0;
offset_.offsetBias = 0;
```

**为什么 IterBatch 的 `offsetBias` 恒 0？**

IterBatch **不调用 `SetSingleShape`**，使用 `matmulTiling` 中的完整 M/N/Ka。每个 batch 的 GEMM 覆盖**整个 N 维**，PerChannel scale 与 bias 向量长度均为 N，始终从 `biasGlobal_[0]` 起读完整向量。这与 ASW「逐 N tile 读取 `bias[nOffset:nOffset+baseN]`」形成对比——ASW 由 kernel 显式管理 N tile，IterBatch 由库内部管理。

> **对照**：

> | 路径 | `offsetBias` | 原因 |
> |---|---|---|
> | **ASW** | `nOffset`（+ 可选 batch） | 显式沿 N 切 tile，每个 tile 的 N 起点不同 |
> | **IterBatch** | `0`（恒定） | 每次 `IterateBatch` 处理完整 N，不沿 N 切分 |

---

## 11. CMCT 路径 bias 详细处理

CMCT 路径（`SUB_ALGORITHM = N_FIRST_TAIL_RESPLIT`，CMCT 库托管）的 bias 由 CMCT 库完全托管。源码：`cmct_convertor.h`。

### 11.1 bias 的类型与参数传递

```cpp
using DtypeBias = AscendC::Std::conditional_t<IsBiasFp32, float, DTYPE_X>;  // :411
using BiasType = GemmType<DtypeBias, ...>;                                   // :412
using BlockMmad = BlockMmad<..., BiasType>;                                  // :416
```

### 11.2 bias 的参数结构（`:433-443`）

```cpp
typename BlockMmad::Arguments mmadArgs{
    .ptrA = x,
    .ptrC = y,
    .ptrBias = bias,                                              // bias 的 GM 指针
    .layoutA = ...,
    .layoutC = ...,
    .layoutBias = AscendC::MakeLayout(AscendC::MakeShape(tilingDataIn.nSize),   // 形状 (N,)
                                      AscendC::MakeStride(Cmct::Gemm::_1{}))};  // 步长 1（连续）
```

- `ptrBias = bias`：bias 的 GM 指针直接传入 CMCT 库。
- `layoutBias`：bias 布局为 1D `(N,)`，步长为 1（连续）。
- `StrideBias = tuple<_1>`（`:136`）：编译期步长常量，表示 bias 连续排列。

CMCT 库内部管理 bias 的搬运与累加，kernel 代码无需手动处理。

---

## 12. bias 与 K 无关的设计原理

所有路径的 bias 加载都遵循一个共同原则：**bias 仅在首个 K 因子加载，后续 K 轮复用**。

| 路径 | 守卫条件 | 代码位置 |
|---|---|---|
| RegBase | `kFactorIdx != 0 → return` | `reg_base_common.h:1916` |
| BasicBlock | `kaGmOffset == 0` | `cube_compute.h:263` |
| VCV | bias 与 K 完全无关（在 Y 反量化阶段加载） | `vec_compute.h:575` |
| ASW | bias 在 `SetMMParaAndCompute` 中按 tile 设置（K 由库内部累加） | `adaptive_sliding_window.h:217` |
| IterBatch | bias 在 `CalcMmWithBatch` 中按 batch 设置 | `iterbatch.h:146` |

**原理**：bias 是 1D 沿 N 的张量，与 K 维无关。矩阵乘的 K 维累加 $\sum_k x_{m,k} \times w_{k,n}$ 中，bias 在累加完成后一次性加上，而非每轮 K 加一次。因此：

1. **加载优化**：bias 只需按 N tile 加载一次到 L1/UB，避免每轮 K 重复搬运。
2. **累加正确性**：`MatmulImpl` 库的 `Iterate(true)`（累加模式）不会重复加 bias——库内部仅在首轮 K（非累加模式）应用 bias，后续 K 轮纯累加。
3. **ping-pong 推进时机**：bias 的 ping-pong index 在**最后一个 K 因子**推进（RegBase `PostProcess` 的 `kFactorIdx == kSingleCoreIterNum_ - 1`），而非每轮 K 推进。

---

## 13. bias 对 L1 空间与 tiling 的影响

bias 的存在会占用 L1 空间，从而影响 A/B 矩阵的可用 L1 与 tiling 的 baseM/baseN/baseK 求解。

### 13.1 RegBase 路径

```cpp
// L1 可用空间扣除 bias
(L1_BUFFER_SIZE - tiling_->matmulTiling.isBias * tiling_->matmulTiling.baseN * sizeof(biasType)) / sizeof(xType)
```

bias 占用 `baseN × sizeof(biasType)` 字节 L1 空间（ping-pong 两块共 `2 × baseN × sizeof(biasType)`）。

Host tiling 还通过 `matmulTiling.shareL1Size` 字段向库声明 bias 占用的 L1 空间（`reg_base_tiling.cpp:234-238`）：

```cpp
tilingData_->matmulTiling.shareL1Size = 0;
if (matmulInfoPtr_->hasBias) {
    tilingData_->matmulTiling.shareL1Size = tilingRes.l1Param.stepN * tilingRes.basicBlock.baseN *
                                            GetSizeByDataType(matmulInfoPtr_->biasDtype);
}
```

`shareL1Size` 告知 `MatmulImpl` 库 bias 预留的 L1 空间大小，使库在内部 L1 布局规划时扣除该区域，避免与 A/B 的 L1 buffer 冲突。

### 13.2 BasicBlock 路径

```cpp
uint64_t biasL1Space = matmulTiling->isBias ? 4 * KB_UNIT : 0;  // 每块 4KB
```

Host tiling（`basic_block_tiling.cpp:782-798`）在 L1 空间计算中包含 bias：

```cpp
int64_t biasBufferNum = std::min(BUFF_NUM_2, CeilDiv(basicBlockParam_.singleN, basicBlock.baseN));
return ... + static_cast<int64_t>(basicBlock.baseN * biasBufferNum * biasByteSize_);
```

### 13.3 AdaptiveSplit（CMCT）路径

bias 显著影响 tiling 的 M 上限与 L1 空间（`adaptive_split_tiling.cpp`）：

```cpp
constexpr uint64_t M_MAX_SIZE_WITH_BIAS_QUANT = 240UL;                // :42
constexpr uint64_t A_L1_MAX_SIZE_WITH_BIAS_QUANT = 240UL * 1024UL;   // :49
constexpr uint64_t L1_MAX_SIZE_WITH_BIAS_QUANT = 496UL * 1024UL;     // :51

if (matmulInfoPtr_->hasBias) {
    tilingData_->matmulTiling.singleCoreM = M_MAX_SIZE_WITH_BIAS_QUANT;  // :209
}
// ...
uint64_t aL1MaxSize = (matmulInfoPtr_->hasBias || ...) ? A_L1_MAX_SIZE_WITH_BIAS_QUANT : ...;  // :470
uint64_t l1Max = ((matmulInfoPtr_->hasBias || ...) ? L1_MAX_SIZE_WITH_BIAS_QUANT : ...);       // :494
```

- **有 bias 时**：`singleCoreM` 上限从默认值降到 240，A 的 L1 上限 240KB，总 L1 上限 496KB（为 bias 预留空间）。
- **无 bias 且非 INT8 输出时**：使用更大的 M 上限与 L1 上限。

### 13.4 ASW/IterBatch 路径

```cpp
uint64_t singleCoreBiasSize = matmulInfoPtr_->hasBias ? basicTiling_.baseN * biasDtypeSize : 0;  // ASW :226, IterBatch :101
```

bias 占用 `baseN × biasDtypeSize` 字节 L1 空间，在 L1 depth 计算中扣除（`adaptive_sliding_window_tiling.cpp:239-240`）。

---

## 14. bias 的 batch 维度处理

### 14.1 biasWithBatch 语义

`biasWithBatch`（`WeightQuantBatchMatmulV2BatchParams.biasWithBatch`）表示 bias 是否随 batch 维度变化：

- `biasWithBatch = 0`：所有 batch 共用同一份 bias（shape `(N,)`）。
- `biasWithBatch = 1`：每个 batch 有独立 bias（shape `(batch, N)`），需按 batch 偏移索引。

### 14.2 各路径的 batch bias 处理

| 路径 | biasWithBatch 支持 | 偏移计算 |
|---|---|---|
| **ASW** | ✓ | `offsetBias = nOffset + (biasWithBatch ? batchCOffset × N : 0)`（`asw_block.h:184-186`） |
| **IterBatch** | ✗（恒 0） | `offsetBias = 0`（`iterbatch_block.h:253`），每次处理完整 N |
| **RegBase/BasicBlock/VCV/CMCT** | — | 非 batch 路径或由库内部处理 |

### 14.3 ASW 的 biasWithBatch 实现

```cpp
// asw_block.h:182-187
if (tilingData_->matmulTiling.isBias) {
    offset_.offsetBias = nOffset;
    if (static_cast<bool>(tilingData_->params.biasWithBatch)) {
        offset_.offsetBias += offset_.batchCOffset * tilingData_->matmulTiling.N;
    }
}
```

当 `biasWithBatch = 1` 时，bias 偏移叠加 `batchCOffset × N`，使每个 batch 读取各自独立的 bias 段。Host tiling 设置（`adaptive_sliding_window_tiling.cpp:306`）：

```cpp
tilingData_->params.biasWithBatch = static_cast<uint64_t>(matmulInfoPtr_->biasWithBatch);
```

---

## 15. 端到端 bias 数据流

### 15.1 RegBase 路径 bias 数据流

```
1. GM(bias) ──DataCopyPad──▶ L1(biasL1LocalBuf0_/1_, ping-pong)
   │                            ▲
   │  仅 kFactorIdx==0 加载     │  MTE1_MTE2 / MTE2_MTE1 事件同步
   │  biasOffset = nBlockOffset + curNL0Idx * baseN
   │
2. mmObj_.SetBias(biasL1LocalBuf0_/1_)  ──▶ 库写入 Bias Table
3. mmObj_.Iterate()                     ──▶ MMAD: L0A×L0B→L0C
4. mmObj_.GetTensorC(yGlobal_)          ──▶ FixPipe: L0C + bias → GM(y)
                                            ▲ 硬件自动加 bias
```

### 15.2 BasicBlock 路径 bias 数据流

```
1. GM(bias) ──DataCopy──▶ L1(biasL1_, double buffer)
   │  仅 kaGmOffset==0 加载
   │  biasGlobal_[param.nOffset], 长度 CeilAlign(biasRealN, BLOCK_CUBE)
   │
2. mmObj_.SetBias(biasL1_[(cvLoopIdx & 1) * biasL1DbOffset_])  ──▶ 库写入 Bias Table
3. mmObj_.Iterate()     ──▶ MMAD: L0A×L0B→L0C
4. mmObj_.GetTensorC()  ──▶ FixPipe: L0C + bias → GM(y)
```

### 15.3 VCV 路径 bias 数据流

```
1. GM(bias, FP32) ──DataCopyPad2D──▶ UB(ubAntiQuantYBiasTotalBuffer_, FP32, ping-pong)
   │  按 nOffset 索引
   │
2. AIC: MMAD: L0A(FP16)×L0B(INT8)→L0C(INT32)
3. AIC: FixPipe: L0C(INT32) ──GetTensorC──▶ UB(ubOutputS32Buffer_, INT32)
4. [跨核同步] AIC SetFlag(3) → AIV WaitFlag
5. AIV V: AntiQuantYB32<hasBias>:
   ├─ DataCopy(biasVreg, biasPhyAddr)          // 加载 bias 到寄存器
   ├─ Cast(INT32→FP32)
   ├─ Mul(cScale) → Mul(kScale)
   ├─ Add(biasVreg)                             // + bias（向量 Add）
   └─ Cast(FP32→FP16/BF16) → store GM(y)
```

### 15.4 ASW 路径 bias 数据流

```
1. GM(bias) ──SetBias(biasGlobal_[offsetBias])──▶ 库托管 GM→BiasTable
   │  offsetBias = nOffset (+ biasWithBatch ? batchCOffset×N : 0)
   │
2. mm_.Iterate()      ──▶ MMAD: L0A(FP16)×L0B(INT8)→L0C(INT32)
3. mm_.GetTensorC()   ──▶ FixPipe: L0C×scale + bias → GM(y FP16)
                            ▲ 硬件自动加 bias
```

### 15.5 IterBatch 路径 bias 数据流

```
1. GM(bias) ──SetBias(biasGlobal_[0])──▶ 库托管 GM→BiasTable
   │  offsetBias = 0（恒定，完整 N）
   │
2. mm_.SetBatchNum(batchANum, batchBNum)
3. mm_.IterateBatch() ──▶ 多 batch MMAD→L0C(INT32)，一次 FixPipe→GM
                            ▲ FixPipe: L0C×scale + bias → GM(y FP16)
```

---

## 16. bias 处理各路径能力对照

| 能力 | RegBase | BasicBlock | VCV | ASW | IterBatch | CMCT |
|---|---|---|---|---|---|---|
| bias 存储 | L1 | L1 | UB | GM | GM | GM |
| bias 累加位置 | FixPipe | FixPipe | AIV V | FixPipe | FixPipe | 库内部 |
| bias 数据类型 | FP16/BF16/FP32 | FP16/BF16/FP32 | FP32 | FP16/BF16 | FP16/BF16 | FP16/BF16/FP32 |
| `IS_BIAS_FP32` 支持 | ✓ | ✓ | — | ✗ | ✗ | ✓ |
| bias ping-pong | ✓（L1） | ✓（L1） | ✓（UB） | — | — | — |
| `biasWithBatch` | — | — | — | ✓ | ✗ | — |
| bias K 复用 | ✓（kFactorIdx==0） | ✓（kaGmOffset==0） | ✓（Y 反量化阶段） | ✓（库内部） | ✓（库内部） | ✓（库内部） |
| 无 bias 零开销 | ✓（`isBias` 守卫） | ✓（`isBias_` 守卫） | ✓（`if constexpr`） | ✓（`isBias` 守卫） | ✓（`isBias` 守卫） | ✓（库内部） |
| Tiling Key `HAS_BIAS` | 恒 0（运行时 `isBias`） | 恒 0（运行时 `isBias`） | 恒 0（运行时 `isBias_`） | 0/1（编译期分派） | 0/1（编译期分派） | 恒 0（运行时 `isBias`） |
| Tiling Key `IS_BIAS_FP32` | 0/1 | 0/1 | — | 0 | 0 | 0/1 |

> **`HAS_BIAS` 字段说明**：RegBase / BasicBlock / CMCT 路径的 Host tiling 将 tiling key `HAS_BIAS` **硬编码为 false**（`reg_base_tiling.cpp:144`、`adaptive_split_tiling.cpp:850`），bias 有无由运行时字段 `matmulTiling.isBias` 控制（详见 §3.4）。ASW / IterBatch 路径的 tiling key `HAS_BIAS` **动态赋值**（`adaptive_sliding_window_tiling.cpp:394`、`iterbatch_tiling.cpp:237`），参与编译期特化分派。
>
> **`IS_BIAS_FP32` 支持说明**：从 tiling key 注册表（`arch35_tiling_key.h`）看，FixPipe 路径（ASW/IterBatch）的 `IS_BIAS_FP32` 恒为 0（`:605`），即 FixPipe 路径仅支持非 FP32 bias（与 x 同类型）。矢量核路径（RegBase/BasicBlock）的 `IS_BIAS_FP32` 可为 0 或 1（`:460,477,494,...`）。VCV 路径的 bias 在 UB 中固定为 FP32，不受 `IS_BIAS_FP32` 控制。

---

## 17. 关键源码索引

### 17.1 Tiling Key 与 Tiling Data

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | `HAS_BIAS`（`:163`）、`IS_BIAS_FP32`（`:165`）字段定义；FixPipe 路径 `HAS_BIAS` 0/1（`:604`）、`IS_BIAS_FP32` 恒 0（`:605`）；矢量核路径 `HAS_BIAS` 0/1、`IS_BIAS_FP32` 0/1（`:233,460,477,...`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2ASWTilingDataParams.hasBias`（`:88`，预留）、`WeightQuantBatchMatmulV2ASTilingDataParams.hasBias`（`:48`，BasicBlock 用）、`WeightQuantBatchMatmulV2BatchParams.biasWithBatch`（`:82`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | `DtypeBias` 推导（`:156,178`）、BF16+FP32 bias 宏处理（`:233-235`）、FixPipe 兜底 `DTYPE_BIAS`（`:287-289`）、`HAS_BIAS`/`IS_BIAS_FP32` 分派 |

### 17.2 RegBase 路径

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | `inputBiasType`（`:321`）、`biasGlobal_`（`:408`）、`biasL1LocalBuf0_/1_`（`:424-425`）、`biasL1DataSize_=baseN`（`:488`）、`biasPingPong_`（`:522`）、`InitBiasL1Buffer`（`:575-587`）、L1 布局含 BIAS（`:608-616`）、L1 空间扣除 bias（`:593-597`）、`GetBiasL1`（`:1910-1936`）、`SetBias`（`:2099-2105`）、`InitSync` bias 事件（`:2184-2194`）、`PostProcess` bias 推进（`:2286-2289`）、`EndSync` bias 清理（`:2252-2262`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h` | `Process` 主循环：`biasEventIdsMte1ToMte2` 声明（`:47`）、`GetBiasL1` 调用（`:53`）、`PostProcess` 传递（`:55`）、`EndSync` 传递（`:59`） |

### 17.3 BasicBlock 路径

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | `biasGlobal_`（`:88`）、`biasL1_`（`:95`）、`biasL1DbOffset_`（`:96`）、`isBias_`（`:76`）、`UpdateGlobalAddr`（`:309-323`）、`Init` bias L1 布局注释（`:350-363`）、bias L1 偏移计算（`:364-380`，FP32 与非 FP32 不同）、`CopyAAndBiasGmToL1`（`:228-270`，bias 加载 `:263-266`）、`LaunchMatmul` `SetBias`（`:145-147`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | `biasMatmulType`（`:63`）、`UpdateGlobalAddr`（`:99-110`）、`ComputeBasicBlockAic`（`:229-247`，调 `CopyAAndBiasGmToL1` `:237`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | `hasBias` 传递（`:59`） |

### 17.4 VCV 路径

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/n_first/anti_quant_y_vf.h` | `AntiQuantYB32<yType, hasBias>` 微核（`:46-92`），bias `DataCopy`（`:63-65`）、bias `Add`（`:81-83`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | `antiQuantYBiasGlobal_`（`:137`）、`ubAntiQuantYBiasTotalBuffer_`（`:147`）、`hasBias_`（`:152`）、`InitKCG` hasBias 设置（`:288`）、bias UB 分配（`:302-303`）、`CopyKcScaleBiasGmToUb`（`:548-584`，bias 搬运 `:575-579`）、`AntiQuantYWithKc`（`:1093-1120`，hasBias 模板分派 `:1107-1113`）、bias 物理地址（`:1136-1139`）、bias GM 绑定（`:194`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | `hasBias` 传递（`:120,133`）、AIC 侧 bias=nullptr（`:133`）、AIV 侧 bias 真实指针（`:135`）、`CopyKcScaleBiasGmToUb` 调用（`:175`） |

### 17.5 FixPipe 路径（ASW / IterBatch）

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | `biasGlobal_`（`:85`）、`biasMatmulType` GM（`:91`）、bias GM 绑定（`:127-129`）、`SetBias`（`:216-218`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h` | `ASWOffsetParam.offsetBias`（`:54`）、`CalcGMOffset` offsetBias 计算（`:182-187`，含 `biasWithBatch`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | `biasGlobal_`（`:63`）、`biasMatmulType` GM（`:69`）、bias GM 绑定（`:105-107`）、`SetBias`（`:145-147`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | `IterBatchOffsetParam.offsetBias`（`:63`）、`CalcGMOffset` offsetBias=0（`:252-253`） |

### 17.6 CMCT 路径

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/cmct_convertor.h` | `StrideBias`（`:136`）、`DtypeBias`/`BiasType`（`:411-412`）、`ptrBias`（`:436`）、`layoutBias`（`:442-443`）、`IsBiasFp32` 模板参数（`:387,467`） |

### 17.7 Host 侧 Tiling

| 文件 | 关键内容 |
|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | `isBias` 设置（`:233`）、`shareL1Size` bias L1 空间（`:234-238`）、biasDtypeBits（`:110-113`）、tiling key `hasBias` 硬编码 false（`:144`）、`isBiasFp32` 不含 `&&hasBias`（`:145`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | `hasBias`（`:59,149`）、`biasDtypeBits`（`:159-166`）、bias L1 空间计算（`:782-798`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | `M_MAX_SIZE_WITH_BIAS_QUANT=240`（`:42`）、`A_L1_MAX_SIZE_WITH_BIAS_QUANT=240KB`（`:49`）、`L1_MAX_SIZE_WITH_BIAS_QUANT=496KB`（`:51`）、`hasBias` 影响 tiling（`:208-209,292-293,457-458,470-471,494`）、tiling key `hasBias` 硬编码 0（`:850`）、`isBiasFp32`（`:851`）、`tilingData_->hasBias` 动态（`:149`）、`matmulTiling.isBias` 动态（`:240`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | `singleCoreBiasSize`（`:226`）、`hasBias`（`:284`）、`biasWithBatch`（`:306`）、`isBias`（`:328`）、tiling key `hasBias` 动态（`:394`）、`isBiasFp32`（`:395`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | `singleCoreBiasSize`（`:101`）、tiling key `hasBias` 动态（`:237`）、`isBiasFp32`（`:238`） |

---

## 18. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `HAS_BIAS` | 0 / 1 | `arch35_tiling_key.h:163` | tiling key 字段：是否存在 bias（RegBase/AdaptiveSplit 恒 0，ASW/IterBatch 动态，见 §3.4） |
| `IS_BIAS_FP32` | 0 / 1 | `arch35_tiling_key.h:165` | tiling key 字段：bias 是否为 FP32 |
| `DtypeBias` | `float` / `DTYPE_X` | `weight_quant_batch_matmul_v2.cpp:156,178` | bias C++ 类型（`conditional_t<IS_BIAS_FP32, float, DTYPE_X>`） |
| `biasL1DataSize_` | `baseN` | `reg_base_common.h:488` | RegBase bias L1 单块元素数 |
| `biasPingPong_` | `Min(nIter_, 2)` | `reg_base_common.h:522` | RegBase bias L1 双缓冲深度 |
| `biasL1Space` | `4 * KB_UNIT` (4KB) | `cube_compute.h:364` | BasicBlock bias L1 单块预留空间 |
| `biasL1DbOffset_` | — | `cube_compute.h:375,379` | BasicBlock bias L1 double buffer 步长（FP32 与非 FP32 不同） |
| `shareL1Size` | `stepN×baseN×biasDtypeSize` | `reg_base_tiling.cpp:236-237` | RegBase 向库声明的 bias L1 预留空间 |
| `M_MAX_SIZE_WITH_BIAS_QUANT` | 240 | `adaptive_split_tiling.cpp:42` | 有 bias 时 singleCoreM 上限 |
| `A_L1_MAX_SIZE_WITH_BIAS_QUANT` | 240KB | `adaptive_split_tiling.cpp:49` | 有 bias 时 A 矩阵 L1 上限 |
| `L1_MAX_SIZE_WITH_BIAS_QUANT` | 496KB | `adaptive_split_tiling.cpp:51` | 有 bias 时总 L1 上限 |
| `biasWithBatch` | 0 / 1 | `arch35_tiling_data.h:82` | bias 是否随 batch 变化 |
| `BIAS_TABLE_MAX_SIZE_910B` | 1024 | `tool.h:204` | Bias Table 最大容量（参考） |
| `BT_BLK_SIZE` | 64 | `tool.h:195` | Bias Table 块大小（C2，64B） |
| `UB_ANTI_QUANT_Y_BUFFER_NUM` | 2 | `vec_compute.h` | VCV Y 反量化（含 bias）UB buffer 数 |

---

## 19. 阅读建议

1. **先理解 bias 定位**：本文 §1 建立 bias 作为 1D 沿 N 张量、与 K 无关的核心认知。
2. **抓住两个 tiling key 字段**：§2 的 `HAS_BIAS` 与 `IS_BIAS_FP32` 是 bias 的编译期开关，`DtypeBias` 推导是类型系统的入口。
3. **辨析 isBias 与 hasBias**：§3 澄清两个容易混淆的字段——`matmulTiling.isBias` 是真正的开关，结构体 `hasBias` 字段仅 BasicBlock 用；§3.4 进一步揭示 tiling key `HAS_BIAS` 在 RegBase/AdaptiveSplit 路径恒为 false 的关键差异。
4. **理解两类累加机制**：§5 的 FixPipe 硬件累加 vs AIV 向量累加是 bias 处理的核心分野。
5. **按路径深入**：
   - RegBase（§6）：最精细的 bias L1 ping-pong + 专用事件同步。
   - BasicBlock（§7）：L1 double buffer + 统一搬运接口。
   - VCV（§8）：唯一的 AIV 向量 Add bias，理解 Y 反量化微核。
   - ASW/IterBatch（§9-10）：GM bias + 库托管，对比 `offsetBias` 的差异。
6. **理解设计原理**：§12 的「bias 与 K 无关」解释了所有路径的加载守卫；§13 的「bias 对 L1 的影响」解释了 tiling 的空间约束。
7. **结合专题文档**：
   - [arch35 FixPipe 详细介绍](arch35_fixpipe.md)：FixPipe 硬件的 bias 累加通路、Bias Table。
   - [arch35 反量化详细介绍](arch35_antiquant.md)：VCV Y 反量化的完整流程。
   - [arch35 L1 详细介绍](arch35_l1.md)：L1 布局中 bias 的位置规划。
   - [arch35 总览](arch35_overview.md)：算子公式、五条 Tiling 路径总览。

---

## 20. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)
- [arch35 自适应滑窗（ASW）详细介绍](arch35_adaptive_sliding_window.md)
- [arch35 IterBatch 多批量路径详细介绍](arch35_iterbatch.md)
- [arch35 输出量化详细介绍](arch35_output_dequant.md)
