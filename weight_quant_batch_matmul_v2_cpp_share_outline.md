# 从 WeightQuantBatchMatmulV2 看 C++ 编译期工程：模板、宏与高性能 Kernel 设计

> 面对多平台、多数据类型和多量化场景，如何既保留一套可维护的实现，又避免把配置判断留到运行时？本文以 `matmul/weight_quant_batch_matmul_v2` 为例，介绍一种“模板元编程 + 宏编程”的工程实践：用类型和常量描述配置，用宏生成实例，用编译期分支裁剪代码，最终得到一组面向具体场景的高性能 Kernel。
>
> 为突出设计思路，文中的部分代码省略了与主题无关的参数和实现细节，完整代码见文末路径。

## 一、从一个工程痛点开始

WeightQuantBatchMatmulV2 是一个权重量化矩阵乘算子。它需要同时支持多种输入形态：

- **激活类型**：FP16、BF16；
- **权重类型**：INT8、INT4、INT32、FP8、FP4、MXFP4；
- **量化模式**：Per-Tensor、Per-Channel、Per-Group；
- **数据格式**：ND、FRACTAL_NZ；
- **转置组合**：`transposeX`、`transposeWeight`；
- **硬件平台**：910B、A2/A3、950、960 等。

这些维度组合起来，会形成大量 Kernel 变体。更麻烦的是，不同变体之间的差异并不只是一个参数值：它们可能使用不同的数据搬运方式、UB 布局、反量化流程和硬件指令。

通常有两种直观的实现方式。

第一种是为每种组合单独写一个 Kernel。这样运行时路径很直接，但代码会迅速膨胀，大量相似逻辑散落在不同文件中，修复一个问题可能需要修改许多地方。

第二种是只写一个通用 Kernel，把数据格式、量化模式和转置方式都做成运行时 `if/else`。代码数量减少了，但每个 Kernel 都要携带所有场景的实现，既增加运行时判断，也增大指令缓存压力，还会限制编译器内联和常量优化的空间。

这个算子采用的是第三条路：

> **把能够在编译期确定的问题，尽量转化为编译期问题。**

具体来说：

- 用**模板元编程**表达配置和类型差异，让一份算法代码可以适配多种场景；
- 用**宏编程**声明并生成需要的模板实例，避免手工维护庞大的实例化矩阵；
- 用 **Tiling Key** 连接 Host 的场景选择与 Device 的编译产物；
- 对真正无法在编译期确定的热路径，再用 `likely` / `unlikely` 提供分支提示。

下面沿着这条链路，逐层拆解它的实现。

## 二、模板元编程：把配置变成编译期事实

模板元编程在这套实现中主要解决三个问题：如何传入一组配置，如何按配置裁剪代码，以及如何按类型选择计算策略。对应的核心工具分别是 NTTP、`if constexpr` 和类型萃取。

### 2.1 用 NTTP 传递一组配置

NTTP（Non-Type Template Parameter，非类型模板参数）是指模板参数不是一个类型，而是一个值，例如整数、枚举、指针或引用。

先看最简单的形式：

```cpp
template<int N>
struct FixedArray {
    int data[N];
};

FixedArray<128> arr;  // N=128 在编译期确定
```

这里的 `128` 不只是构造对象时传入的普通参数，而是类型的一部分。编译器在实例化 `FixedArray<128>` 时就已经知道数组大小，因此可以直接进行内存布局和边界计算。

如果把同样的思路用于算子配置，一种写法是把所有配置逐项放进模板参数列表：

```cpp
template<bool aTrans, bool bTrans, int antiQuantType, int weightFormat, ...>
class WeightQuantMatmulBasicBlock;
```

配置少时这种方式尚可接受；配置增多后，模板签名会变得冗长，调用处也难以阅读。每增加一个配置项，还要同步修改一串声明和实例化代码。

WeightQuantBatchMatmulV2 的做法是先把配置聚合为结构体，再通过 `const Config&` 形式的 NTTP 传入：

```cpp
// op_kernel/arch35/n_first/basic_block_config.h
struct WqmmConfig {
    bool aTrans;
    bool bTrans;
    QuantType antiQuantType;
    bool hasAntiQuantOffset;
    QuantType quantType;
    CubeFormat weightFormat;
};

struct VecAntiQuantConfig {
    uint64_t ubMte2BufferNum = 2;
    uint64_t ubMte2InnerSize = 512;
};

template <typename xType, typename wType, typename antiQuantScaleType,
          const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
class WeightQuantMatmulBasicBlock {
    // ...
};
```

这样处理带来三个直接收益。

第一，**配置仍然是编译期常量**。编译器可以基于 `wqmmConfig` 做内联、常量折叠和死代码消除，并没有因为聚合为结构体而退化成运行时配置。

第二，**模板签名更稳定**。新增配置项时通常只需扩展结构体，不必继续拉长模板参数列表。

第三，**配置具备了语义边界**。矩阵乘配置和 Vector 反量化配置分别由 `WqmmConfig`、`VecAntiQuantConfig` 表达，比一串无分组的可变参数更容易理解。

可以说，NTTP 在这里完成的是“配置对象化”：它没有减少配置本身，而是把配置组织成编译器和人都能清晰处理的形式。

### 2.2 用 `if constexpr` 裁剪不需要的路径

有了编译期配置，下一步是根据配置选择实现。

普通 `if` 在运行时求值。即使条件恰好来自某个固定配置，编译器也不一定能消除所有无效路径；而在模板中，普通 `if` 的各个分支通常还都必须通过语法和类型检查。

C++17 引入的 `if constexpr` 则在实例化时求值。在模板实例化场景中，未被选中的分支会被丢弃，只有选中的分支需要为该模板参数组合生成有效代码。

```cpp
template<typename T>
auto deref(T t) {
    if constexpr (std::is_pointer_v<T>) {
        return *t;   // 只有 T 是指针时才实例化
    } else {
        return t;    // 只有 T 不是指针时才实例化
    }
}
```

两者的区别可以概括为：

| 特性 | 普通 `if` | `if constexpr` |
|---|---|---|
| 条件求值时机 | 运行时 | 编译期 |
| 未选中的分支 | 仍参与常规编译流程 | 在模板实例化时被丢弃 |
| 对模板代码的要求 | 各分支通常都必须合法 | 只有选中的分支需要为当前实例合法 |
| 主要用途 | 运行时状态判断 | 编译期路径选择 |

在 WeightQuantBatchMatmulV2 中，不同量化模式和数据格式需要不同的 UB 布局与搬运策略。`GetBufferConfig` 将这些差异表达为编译期分支：

```cpp
template <typename xType, const WqmmConfig& wqmmConfig,
          const VecAntiQuantConfig& vecConfig>
__aicore__ constexpr UbBufferInfo GetBufferConfig()
{
    if constexpr (wqmmConfig.antiQuantType == QuantType::MX) {
        if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
            return GetMxFp4NdBufferInfo<vecConfig>();
        } else {
            return GetMxFp4NzBufferInfo<vecConfig>();
        }
    }

    if constexpr (wqmmConfig.weightFormat == CubeFormat::ND) {
        return GetNdBufferInfo<vecConfig>();
    } else {
        if constexpr (IsSameType<xType, int8_t>::value) {
            return GetS8S4NzBufferInfo<vecConfig>();
        } else {
            return GetNzBufferInfo<vecConfig>();
        }
    }
}
```

以一个普通 ND 实例为例，`antiQuantType` 和 `weightFormat` 都已在模板实例化时确定。编译器只需要保留 `GetNdBufferInfo<vecConfig>()` 对应的路径，MX、NZ 和 S8S4 的实现不需要进入这个实例。

这里最重要的不是少写了一两个运行时判断，而是**每个 Kernel 只携带自身场景需要的实现**。对于指令资源敏感的 NPU Kernel，这有助于控制代码体积、降低指令缓存压力，并为后续内联和常量优化创造条件。

需要注意的是，`if constexpr` 并不负责决定“运行时使用哪个 Kernel 二进制”。它负责的是：在某个模板实例内部，保留哪条实现路径。实例之间的选择由后文的 Tiling Key 和宏机制完成。

### 2.3 用类型萃取选择计算策略

配置值可以描述格式和量化模式，但还有一类差异来自 C++ 类型本身。例如，输入为 `half` 或其他类型时，反量化过程可能需要采用不同的计算精度。

类型萃取（Type Traits）用于在编译期查询类型属性，或建立类型之间的映射。标准库 `<type_traits>` 提供了常见能力：

```cpp
std::is_same_v<T, U>        // T 和 U 是否相同
std::is_pointer_v<T>        // T 是否为指针
std::remove_reference_t<T>  // 去掉引用
```

除了查询，我们还可以通过模板特化建立自定义映射。WeightQuantBatchMatmulV2 使用 `AntiQuantCalType` 集中描述反量化计算类型的选择：

```cpp
// op_kernel/weight_quant_batch_matmul_v2_common.h
// 默认：反量化使用 float 计算
template <class T>
struct AntiQuantCalType {
    using type = float;
};

// 特化：当 bias 是 half 时，反量化也使用 half
template <>
struct AntiQuantCalType<half> {
    using type = half;
};

// 使用处
using antiQuantCalType = typename AntiQuantCalType<biasType>::type;
```

如果没有这层萃取，类型决策很容易散落在算法主流程中：

```cpp
// 示意：不推荐把类型策略反复散落到主流程中
if constexpr (IsSameType<biasType, half>::value) {
    // 一条计算路径
} else {
    // 另一条计算路径
}
```

使用类型萃取后，主流程只关心 `antiQuantCalType`，类型对应关系集中在一处。新增类型时，优先增加特化，而不必修改所有使用点。这实际上是一种编译期的策略选择机制。

同样的思想也体现在硬件参数的编译期计算中：

```cpp
// op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h
constexpr static uint64_t C0_SIZE_A = AscendC::AuxGetC0Size<xType>();
constexpr static uint64_t C0_SIZE_W = AscendC::AuxGetC0Size<wType>();
constexpr static uint64_t HALF_L0A_ELEMS = 64 * 1024 / 2 / sizeof(xType);
constexpr static uint64_t HALF_L0C_ELEMS =
    AscendC::TOTAL_L0C_SIZE / 2 / sizeof(int32_t);
```

`xType`、`wType` 在实例化时已经确定，因此类型大小、C0 Size 以及 L0A/L0C 可容纳的元素数也可以提前计算。这些常量随后可用于数组大小、循环边界和地址偏移计算，不必在运行时重复求值。

### 2.4 三种技术如何协同

到这里，模板元编程的完整分工已经清晰：

```text
NTTP：提供编译期配置值
        ↓
if constexpr：根据配置裁剪实现路径
        ↓
类型萃取：根据类型选择计算策略
        ↓
constexpr：进一步固化硬件参数和地址计算
        ↓
生成面向特定场景的专用 Kernel 实例
```

这套机制解决了“单个实例内部如何写得通用、编得专用”的问题。但新的问题也随之而来：面对几十种配置组合，谁来声明和生成这些实例？这正是宏编程承担的工作。

## 三、宏编程：管理实例化矩阵

模板适合表达一份通用实现，但如果每个实例都手写声明和选择逻辑，代码仍然会迅速膨胀。宏在这里不是替代模板实现算法，而是充当**实例声明与代码生成工具**。

### 3.1 Tiling Key：建立 Host 与 Device 的契约

Host 和 Device 必须就“当前应该使用哪个 Kernel”达成一致。WeightQuantBatchMatmulV2 使用 `uint64_t` 类型的 Tiling Key，对平台、算法、量化类型、转置方式、bias 和格式等决策进行编码。

相关常量定义位于：

```cpp
// op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h
#define WQBMMV2_SOC_SUPPORT_MMAD_S8S4 3

#define WQBMMV2_ALGO_VECTOR_ANTIQUANT 0
#define WQBMMV2_ALGO_FIXPIPE_ANTIQUANT 2

#define WQBMMV2_SUB_ALGO_ASW 4
#define WQBMMV2_SUB_ALGO_ASW_VC 9

#define WQBMMV2_ANTIQUANT_TYPE_PER_TENSOR 1
#define WQBMMV2_ANTIQUANT_TYPE_PER_CHANNEL 2
#define WQBMMV2_ANTIQUANT_TYPE_PER_GROUP 3
```

可以把 Tiling Key 理解为一份紧凑的“场景身份证”：

```text
平台大类 | 算法大类 | 算法小类 | 量化类型 | 转置 | bias | 权重格式 | ...
```

这里展示的是逻辑字段，而不是具体位布局。真正的编码由模板宏和 `GET_TPL_TILING_KEY` 等机制完成。

它的价值在于，Host 不需要知道 Device 类模板的全部细节，Device 也不需要重新理解一遍输入 shape 和属性。双方只依赖一份显式、稳定的编码契约：

- Host 在 Tiling 阶段完成场景判断并生成 Key；
- 编译期通过宏注册合法参数组合，生成对应实例；
- 运行时根据 Key 找到匹配的 Kernel 编译产物，并传入相应的 Tiling Data。

因此，Tiling Key 不只是一个优化细节，而是 Host/Device 协同设计中的关键接口。两侧定义必须严格一致，否则可能出现选择错误，甚至无法匹配到已编译实例。

### 3.2 用 `ASCENDC_TPL_ARGS_DECL/SEL` 声明和选择实例

首先通过 `ASCENDC_TPL_ARGS_DECL` 声明模板参数空间，包括字段位宽和候选值：

```cpp
ASCENDC_TPL_ARGS_DECL(
    WeightQuantBatchMatmulV2,
    ASCENDC_TPL_UINT_DECL(
        SOC_VERSION_TYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
        WQBMMV2_SOC_RESERVED, WQBMMV2_SOC_SUPPORT_L0C_TO_OUT,
        WQBMMV2_SOC_SUPPORT_MMAD_S8S4, ...),
    ASCENDC_TPL_UINT_DECL(ALGORITHM, ASCENDC_TPL_3_BW, ...),
    ...
);
```

然后通过 `ASCENDC_TPL_ARGS_SEL` 选择一组具体参数。例如，ASW-VC 路径可以固定算法、转置方式、量化类型和权重格式：

```cpp
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
    ASCENDC_TPL_UINT_SEL(
        ALGORITHM, ..., WQBMMV2_ALGO_VECTOR_ANTIQUANT),
    ASCENDC_TPL_UINT_SEL(
        SUB_ALGORITHM, ..., WQBMMV2_SUB_ALGO_ASW_VC),
    ASCENDC_TPL_BOOL_SEL(TRANS_A, 0),
    ASCENDC_TPL_BOOL_SEL(TRANS_B, 0),
    ASCENDC_TPL_UINT_SEL(
        ANTIQUANT_TYPE, ..., WQBMMV2_ANTIQUANT_TYPE_PER_GROUP),
    ...
);
```

从工程角度看，这些宏承担了代码生成器的角色。新增一个受支持的场景时，主要工作是增加相应 selector，而不是复制一份 Kernel 类，再手工写出所有模板实例化语句。

宏并没有让多维组合自动变得无限可扩展。每增加一个实例，仍然会带来编译时间和二进制体积成本。因此，selector 应当只覆盖真实支持且经过验证的组合，而不是简单枚举参数空间的笛卡尔积。

### 3.3 在预处理阶段统一数据类型

还有一类差异发生在进入模板之前：框架层暴露的类型与硬件实现需要的类型可能不同。

例如，对外可能兼容 `DT_INT32` 表达某种权重输入，但 Device 内部希望统一按 `int4b_t` 处理。相关代码通过宏完成归一化：

```cpp
#if defined(ORIG_DTYPE_WEIGHT) && \
    ((defined(DT_INT4) && ORIG_DTYPE_WEIGHT == DT_INT4) || \
     (defined(DT_INT32) && ORIG_DTYPE_WEIGHT == DT_INT32))
#define WQBMMV2_S4
#undef DTYPE_WEIGHT
#define DTYPE_WEIGHT AscendC::int4b_t
#undef ORIG_DTYPE_WEIGHT
#define ORIG_DTYPE_WEIGHT DT_INT4
#endif
```

这段预处理逻辑把外部类型差异挡在模板实现之外。后续模板只需要面向统一的内部类型，不必反复判断框架最初使用的是 `DT_INT4` 还是兼容形式 `DT_INT32`。

至此，三类机制各自负责一层：

- 预处理宏统一输入类型并选择实例组合；
- 模板实例化确定具体类型和配置；
- `if constexpr` 在实例内部裁剪实现路径。

## 四、把完整链路串起来

现在用一个具体场景把前面的机制串联起来：`A16W4 + PerGroup + NZ + 无转置`。

### 4.1 从用户输入到专用 Kernel

完整流程如下：

```text
用户输入：dtype / format / groupSize / transpose
        ↓
Host Checker：校验输入和属性是否合法
        ↓
Host Tiling：选择算法，生成 Tiling Key 和 Tiling Data
        ↓
运行时调度：根据 Tiling Key 匹配对应的 Device 编译实例
        ↓
模板实例：类型与 WqmmConfig / VecAntiQuantConfig 已确定
        ↓
if constexpr：只保留当前实例需要的实现路径
        ↓
Kernel Init() / Process()：执行面向该场景的专用代码
```

在这个案例中：

1. Host 选择 `ASW_VC` 算法路径；
2. Tiling Key 中编码 `ALGORITHM=VECTOR_ANTIQUANT`、`SUB_ALGORITHM=ASW_VC`、`ANTIQUANT_TYPE=PER_GROUP` 等信息；
3. Device 对应实例固定 `TRANS_A=0`、`TRANS_B=0` 和 NZ 权重格式；
4. 实例化的 Kernel 类型类似 `WeightQuantBatchMatmulV2ASWVCKernel<half, int4b_t, ...>`；
5. 实例内部只保留 PerGroup + NZ 所需代码，PerChannel、ND 等无关路径被编译期剔除。

这里需要区分两个阶段：**宏与模板负责在编译期生成专用实例，Tiling Key 负责在运行时找到正确实例。**两者结合，才构成完整的选择机制。

### 4.2 为什么不是单纯增加模板参数

如果只用模板而不设计 Host/Device 契约，我们仍然需要解决“输入如何映射到实例”的问题；如果只生成 Tiling Key 而不控制实例化，又可能产生大量无人使用或无法维护的变体。

这套方案的关键不是某个孤立语法，而是三个设计决策彼此配合：

- 配置对象让实例内部可维护；
- 编译期分支让实例足够专用；
- 宏与 Tiling Key 让实例集合可声明、可选择、可生成。

## 五、编译产物与运行时调用链

理解这套方案，最有效的方式是分别观察编译期和运行时到底发生了什么。

### 5.1 编译期得到的是一组特化实例

以 `WeightQuantBatchMatmulV2ASWVCKernel` 为例，其类模板包含类型、转置、量化模式和融合操作等参数：

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans, QuantType antiQuantType,
          bool hasAntiQuantOffset, QuantType quantType, FusedOpType fusedOpType>
class WeightQuantBatchMatmulV2ASWVCKernel {
    // ...
};
```

ASW-VC selector 固定了大部分维度，只保留 `HAS_BIAS` 变化：

```cpp
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
    ASCENDC_TPL_UINT_SEL(
        ALGORITHM, ..., WQBMMV2_ALGO_VECTOR_ANTIQUANT),
    ASCENDC_TPL_UINT_SEL(
        SUB_ALGORITHM, ..., WQBMMV2_SUB_ALGO_ASW_VC),
    ASCENDC_TPL_BOOL_SEL(TRANS_A, 0),
    ASCENDC_TPL_BOOL_SEL(TRANS_B, 0),
    ASCENDC_TPL_UINT_SEL(
        ANTIQUANT_TYPE, ..., WQBMMV2_ANTIQUANT_TYPE_PER_GROUP),
    ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ..., WQBMMV2_QUANT_TYPE_NONE),
    ASCENDC_TPL_BOOL_SEL(HAS_ANTIQUANT_OFFSET, 0),
    ASCENDC_TPL_BOOL_SEL(HAS_BIAS, 0, 1),  // 仅此项变化
    ASCENDC_TPL_BOOL_SEL(IS_WEIGHT_NZ, 1),
    ASCENDC_TPL_TILING_STRUCT_SEL(
        wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams)
);
```

因此，对这一组特定 selector 而言，实际生成的是两个实例：无 bias 和有 bias，而不是把所有量化类型、格式和转置组合都塞进一个通用 Kernel。

每个实例内部，`if constexpr` 进一步完成裁剪：

```cpp
if constexpr (wqmmConfig.weightFormat == CubeFormat::ND) {
    // ND 路径：不会出现在 NZ 实例中
} else {
    // NZ 路径：只有这段代码被保留
}
```

最终得到的实例具有以下特点：

- 不包含与当前配置无关的格式和量化路径；
- 不需要在运行时判断 `weightFormat == ND`；
- 不依赖虚函数或函数指针来选择这些实现策略；
- 部分地址偏移、buffer 大小和循环边界可以在编译期确定。

这里所说的“专用”是指配置相关分支被消除，并不意味着 Kernel 中不存在任何运行时分支。shape 尾块、核间任务分配等运行时状态仍然需要普通分支处理。

### 5.2 Host：选择算法并生成 Tiling Key

当用户调用 `aclnnWeightQuantBatchMatmulV2` 时，Host 侧首先完成输入检查和 Tiling。以 ASW-VC 为例：

```cpp
// op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_vc_tiling.cpp
uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetTilingKey() const
{
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t algorithm = WQBMMV2_ALGO_VECTOR_ANTIQUANT;
    uint64_t subAlgorithm = WQBMMV2_SUB_ALGO_ASW_VC;
    bool transA = false;
    bool transB = false;
    uint64_t antiquantType =
        static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(QuantType::NONE);
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isWeightNz = true;

    return GET_TPL_TILING_KEY(
        socVersionType, subSocVersionType, antiquantScenario,
        algorithm, subAlgorithm, templateCustom, apiConstexpr,
        transA, transB, antiquantType, quantType,
        hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
}
```

Host 在这里承担两项不同职责：

- **决定怎么算**：校验 INT4 weight、FRACTAL_NZ、PerGroup、FP16 scale、无转置等条件，计算 `baseM`、`baseN`、`baseK` 和 L1 buffer 数等 Tiling 参数；
- **决定使用哪个实例**：把算法与配置编码为 `uint64_t tilingKey`。

随后，`tilingKey` 与 `tilingData` 一起参与 Device 侧调用。前者用于匹配实现，后者提供当前 shape 和分块策略等运行时数据。

### 5.3 Device：进入已确定的模板实例

Device 入口中的配置字段是编译期常量。以下代码只在 A16W4、NZ 等预处理条件成立时参与编译：

```cpp
// op_kernel/arch35/weight_quant_batch_matmul_v2.cpp
#if defined(A16) && defined(WQBMMV2_S4) && \
    defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT == FORMAT_FRACTAL_NZ)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    if constexpr (SOC_VERSION_TYPE == WQBMMV2_SOC_SUPPORT_MMAD_S8S4 &&
                  ALGORITHM == WQBMMV2_ALGO_VECTOR_ANTIQUANT &&
                  SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ASW_VC) {
        INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL(
            WeightQuantBatchMatmulV2ASWVCKernel,
            false, false, QuantType::PER_GROUP, false, QuantType::NONE);
    }
#endif
```

`SOC_VERSION_TYPE`、`ALGORITHM` 和 `SUB_ALGORITHM` 来自 `ASCENDC_TPL_ARGS_SEL` 注册的实例参数，不是运行时读取的普通变量。对匹配的实例，入口保留 ASW-VC 调用；对其他实例，这段路径不会成为有效实现。

因此，阅读这类入口代码时，不能把它理解为“一个通用函数在运行时遍历所有算法”。更准确的模型是：编译系统已经生成了多份入口特化，运行时先根据 Tiling Key 命中相应编译产物，入口内部再使用已固定的编译期参数。

### 5.4 宏展开后，运行时只剩对象构造与执行

`INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL` 展开后的核心逻辑可以简化为：

```cpp
GET_TILING_DATA_WITH_STRUCT(
    wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams,
    tilingDataIn, tiling);

WeightQuantBatchMatmulV2ASWVCKernel<
    DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y,
    false, false, QuantType::PER_GROUP,
    false, QuantType::NONE, FusedOpType::NONE> op;

op.Init(x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset,
        bias, y, workspace, &tilingDataIn);
op.Process();
```

此时运行时主要完成三件事：

1. 从 `tiling` 指针读取当前任务所需的 Tiling Data；
2. 构造一个模板参数已经完全确定的 Kernel 对象；
3. 调用 `Init()` 和 `Process()`，执行已经特化的代码。

换句话说，配置选择并没有消失，而是被拆分到了更合适的阶段：能在 Host Tiling 决定的，不留给 Device 重复判断；能在编译期消除的，不留给运行时分支。

### 5.5 三种实现方式的对比

| 实现方式 | 代码结构 | 主要代价 | 适用场景 |
|---|---|---|---|
| 纯运行时分支 | 一个 Kernel 包含多种场景路径 | 运行时判断、指令缓存压力，优化空间受限 | 场景较少、性能不敏感 |
| 纯手写特化 | 每种场景单独实现 | 重复代码多，维护成本高 | 场景极少且差异很大 |
| 模板 + 宏 + Tiling Key | 通用实现生成受控的特化实例 | 编译时间、二进制体积和契约维护成本 | 场景较多、性能敏感 |

本方案并不意味着“模板越多越好”。它真正的价值，是在运行时性能与代码可维护性之间建立了一个可控边界：算法主体复用，实例集合显式，运行时选择简单。

## 六、编译期优化之后，仍需处理运行时热路径

`if constexpr` 解决的是编译期路径选择，但 Kernel 仍会遇到只能由运行时状态决定的分支，例如是否存在尾块、Vector 核是否分到任务、向量长度是否对齐。

对于概率明确的运行时分支，可以使用 `likely` / `unlikely` 给编译器提供提示：

```cpp
if (likely(condition)) {
    // 大概率执行的路径
} else {
    // 小概率执行的路径
}

if (unlikely(condition)) {
    // 小概率执行的路径
}
```

它们通常封装自 GCC/Clang 的 `__builtin_expect`：

```cpp
#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
```

C++20 也提供了标准属性写法：

```cpp
if (condition) [[likely]] {
    // 主路径
} else [[unlikely]] {
    // 冷路径
}
```

这些提示不会改变程序语义，主要影响代码生成。编译器可以把热路径安排为顺序执行，把冷路径放到跳转分支，使主路径指令布局更连续，并可能进一步影响指令调度和内联决策。

### 6.1 算子中的典型场景

**尾块处理：大概率没有尾块**

```cpp
// op_kernel/weight_quant_batch_matmul_v2_weight_nz_performance_base.h
int nBL1Tail = nL0Size_ % nBubSize_;
if (likely(nBL1Tail == 0)) {
    return;
}
// 少数情况才执行复杂的尾块处理
```

**核间任务分配：大概率正常进入循环**

```cpp
// op_kernel/weight_quant_batch_matmul_v2_custom.h
if (likely(this->vecKDimIdx_ < this->tiling_->vecBlockDimK)) {
    // 当前 Vector 核有任务，正常执行反量化
}
```

**尾部 mask：大概率不需要特殊处理**

```cpp
if (unlikely(maskTail > 0)) {
    // 向量长度不对齐时执行特殊 mask 处理
}
```

### 6.2 与 `if constexpr` 搭配使用

两种机制并不冲突，它们作用于不同阶段：

```cpp
// 编译期已经确定是 PerGroup 场景
if constexpr (antiQuantType == QuantType::PER_GROUP) {
    // 运行时再根据 k 与 groupSize 的关系选择路径
    if (likely(k % groupSize == 0)) {
        // 主路径
    } else {
        // 尾 group 处理
    }
}
```

外层根据类型和配置裁剪实现，内层对保留下来的运行时分支提供热度提示。

使用 `likely` / `unlikely` 时应遵循三个原则：

- **不改变语义**：提示错误通常只影响性能，不应影响结果；
- **不要滥用**：概率接近 50/50 时，提示通常没有明确价值；
- **尽量有依据**：基于 profiling 数据或稳定的领域事实，而不是凭感觉标注。

## 七、这套方案真正可迁移的经验

WeightQuantBatchMatmulV2 的具体宏与硬件类型具有平台相关性，但下面的设计经验可以迁移到其他高性能算子或多变体系统中。

### 7.1 配置对象化，而不是无限增加模板参数

当多个配置总是共同出现时，用 `struct` 聚合，再通过 NTTP 传入。这样既能保留编译期优化，也能让接口更稳定、更有语义。

### 7.2 编译期分支与运行时分支分开处理

格式、量化类型和转置方式如果在实例化时已经确定，就应优先使用 `if constexpr`；shape 尾块等运行时状态则保留普通分支，必要时添加热度提示。不要试图用一种机制解决所有问题。

### 7.3 实例集合必须显式且受控

宏可以减少重复代码，但不能替代实例管理。每增加一个 selector，都应明确对应的支持场景、验证范围和编译成本，避免无意义地枚举全部组合。

### 7.4 Host/Device 契约要作为接口维护

Tiling Key 的字段定义、位宽和候选值，以及 Tiling Data 的结构布局，都是两侧共同依赖的接口。修改时需要同步检查 Host 生成逻辑、Device selector 和编译产物匹配关系；必要时使用 `#pragma pack` 等方式固定数据布局。

### 7.5 类型策略集中，算法主体复用

用类型萃取集中管理“类型到计算精度”等映射，避免相同判断散落各处。算法主体只依赖萃取后的结果，从而降低新增类型时的修改范围。

### 7.6 性能收益与工程成本一起评估

模板特化可能增加编译时间和代码体积，宏会降低部分代码的直观性，分支提示也需要事实依据。因此，这套方案最适合“变体多且性能敏感”的场景，而不是所有项目的默认答案。

## 八、总结

WeightQuantBatchMatmulV2 的核心设计，可以浓缩为一句话：

> **用一份通用实现表达算法，用编译期机制生成专用代码，用显式契约完成运行时选择。**

具体来说：

- NTTP 将配置变成编译期事实；
- `if constexpr` 消除实例内部的无效路径；
- 类型萃取集中管理类型相关的计算策略；
- 宏与 selector 管理实例化矩阵；
- Tiling Key 连接 Host 决策与 Device 编译产物；
- `likely` / `unlikely` 优化仍然保留的运行时热路径。

这套方案的价值不在于“使用了模板和宏”本身，而在于把不同问题放到了合适的阶段：类型和配置在编译期确定，算法和 shape 策略在 Host Tiling 阶段决定，真正动态的任务状态才留到运行时处理。

最终得到的不是一份包含所有分支的通用 Kernel，也不是一堆重复实现，而是一组来源统一、场景明确、路径精简的专用 Kernel。这正是模板与宏在高性能算子工程中的实际意义。

## 附录：关键代码位置

| 内容 | 文件路径 |
|---|---|
| 配置结构体与 UB 布局选择 | `op_kernel/arch35/n_first/basic_block_config.h` |
| 类型萃取 | `op_kernel/weight_quant_batch_matmul_v2_common.h` |
| 编译期硬件常量 | `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` |
| Tiling Key 定义与宏 | `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` |
| Kernel 入口 dispatch | `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` |
| Host 侧 Tiling 注册 | `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp` |
| ASW-VC Tiling Key 生成 | `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_vc_tiling.cpp` |
| ASW-VC Kernel 实现 | `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_vc.h` |
| `likely` / `unlikely` 使用示例 | `op_kernel/weight_quant_batch_matmul_v2_custom.h`、`op_kernel/weight_quant_batch_matmul_v2_weight_nz_performance_base.h` |
