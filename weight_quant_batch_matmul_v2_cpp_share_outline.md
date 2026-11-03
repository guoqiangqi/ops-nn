# C++ 编译期工程实战：一个量化 Matmul 算子的模板与宏设计

> **分享时长**：30 分钟  
> **目标听众**：具备 C++ 基础，对高性能计算、模板元编程或 NPU 算子开发感兴趣的工程师  
> **核心案例**：`matmul/weight_quant_batch_matmul_v2`  
> **分享目标**：展示如何用模板元编程 + 宏编程，把“多平台、多数据类型、多量化场景”的运行时复杂性转化为编译期确定性，实现一套代码生成多种高性能 Kernel。

---

## 一、开场：一个工程痛点（3 min）

### 1.1 场景：一个算子，几十种形态

WeightQuantBatchMatmulV2 需要同时支持：

- **激活类型**：FP16、BF16
- **权重类型**：INT8、INT4、INT32、FP8、FP4、MXFP4
- **量化模式**：Per-Tensor、Per-Channel、Per-Group
- **数据格式**：ND、FRACTAL_NZ
- **转置组合**：transposeX / transposeWeight
- **硬件平台**：910B、A2/A3、950、960 等

如果每种组合单独实现，Kernel 数量会爆炸；如果全部用运行时分支，性能会显著下降。

### 1.2 核心思路

> **把运行时问题转化为编译期问题。**

- **模板元编程**：让代码“写得下”——用类型和常量表达配置。
- **宏编程**：让实例“生得全”——自动生成所有需要的 Kernel 变体。

---

## 二、前置知识速览（5 min）

> 如果听众对这三个概念已经熟悉，可快速带过或跳过，把时间留给代码案例。

### 2.1 NTTP：非类型模板参数

**是什么**  
NTTP（Non-Type Template Parameter）指模板参数不是类型，而是一个**值**，例如整数、枚举、指针、引用，或 C++20 起的类类型对象。

**基本形式**
```cpp
template<int N>
struct FixedArray {
    int data[N];
};

FixedArray<128> arr;  // N=128 在编译期确定
```

**在本算子中的升级用法**  
把一组配置聚合成结构体，再用 `const Config&` 作为 NTTP：

```cpp
struct WqmmConfig {
    bool aTrans;
    bool bTrans;
    QuantType antiQuantType;
    CubeFormat weightFormat;
};

template <const WqmmConfig& wqmmConfig>
class WeightQuantMatmulBasicBlock { ... };
```

**为什么用 NTTP**
- 配置在**编译期**确定，编译器可内联、消除分支。
- 避免 `template<bool aTrans, bool bTrans, int antiQuantType, ...>` 这种冗长参数列表。
- 新增配置项时，只需扩展结构体，不改变模板签名。

### 2.2 if constexpr：编译期分支

**是什么**  
C++17 引入的语法，让 `if` 在**模板实例化时**求值。不满足的分支会被直接丢弃，不生成代码。

**与普通 if 的区别**

| 特性 | 普通 if | if constexpr |
|---|---|---|
| 求值时机 | 运行时 | 编译期 |
| 分支代码 | 都参与编译 | 不满足的分支被丢弃 |
| 对模板的影响 | 所有分支都必须合法 | 只有选中的分支需要合法 |

**基本形式**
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

**在本算子中的应用**
```cpp
if constexpr (wqmmConfig.weightFormat == CubeFormat::ND) {
    return GetNdBufferInfo<vecConfig>();
} else {
    return GetNzBufferInfo<vecConfig>();
}
```

**为什么重要**
- 不同数据格式/量化模式的实现差异很大，`if constexpr` 让每种 Kernel 只保留自己需要的代码。
- 减少指令缓存压力，避免无效分支预测。

### 2.3 类型萃取：编译期的类型查询与映射

**是什么**  
类型萃取（Type Traits）是一种在编译期**查询类型属性**或**建立类型间映射**的技术。标准库提供 `<type_traits>`，也可以通过模板特化自定义。

**标准库示例**
```cpp
std::is_same_v<T, U>        // T 和 U 是否相同
std::is_pointer_v<T>        // T 是否指针
std::remove_reference_t<T>  // 去掉引用
```

**自定义类型萃取示例**
```cpp
// 默认：反量化用 float 计算
template <class T>
struct AntiQuantCalType {
    using type = float;
};

// 特化：当 bias 是 half 时，反量化也用 half
template <>
struct AntiQuantCalType<half> {
    using type = half;
};

// 使用
using CalType = typename AntiQuantCalType<biasType>::type;
```

**为什么重要**
- 把“类型相关的决策”集中到一处，避免散落在代码各处的 `if/else`。
- 新增类型时只需增加一个特化，无需修改主逻辑。
- 是模板元编程中实现“策略选择”的常用手段。

### 2.4 三者的关系

```
NTTP 提供编译期配置值
        ↓
if constexpr 根据配置值裁剪代码路径
        ↓
类型萃取根据类型选择具体实现策略
        ↓
共同生成零运行时开销的专用 Kernel
```

---

## 三、模板元编程：把配置变成类型（10 min）

### 3.1 用 NTTP 传递配置对象（3 min）

**问题**：如果每个配置项都作为独立模板参数，参数列表会迅速膨胀。

**方案**：定义配置结构体，通过非类型模板参数（NTTP）传入。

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

**要点**：
- `const WqmmConfig&` 作为 NTTP，编译期确定。
- 配置聚合后，模板签名更清晰，新增配置项不破坏接口。
- 编译器可以基于这些常量做内联、死代码消除和常量折叠。

### 3.2 `if constexpr`：编译期分支消除（4 min）

**问题**：不同量化模式/数据格式需要完全不同的 UB 布局和搬运策略。

**方案**：用 `if constexpr` 在编译期选择路径。

```cpp
template <typename xType, const WqmmConfig& wqmmConfig, const VecAntiQuantConfig& vecConfig>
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

**要点**：
- 普通 `if`：所有分支都参与编译，运行时判断。
- `if constexpr`：不满足的分支在实例化时被丢弃，生成的代码更紧凑。
- 对 NPU Kernel 尤为重要：减少指令缓存压力和分支预测失败。

### 3.3 类型萃取与编译期常量（3 min）

**示例 1：类型萃取决定计算精度**

```cpp
// op_kernel/weight_quant_batch_matmul_v2_common.h
template <class T>
struct AntiQuantCalType {
    using type = float;
};

template <>
struct AntiQuantCalType<half> {
    using type = half;
};

// 使用处
using antiQuantCalType = typename AntiQuantCalType<biasType>::type;
```

**示例 2：编译期计算硬件参数**

```cpp
// op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h
constexpr static uint64_t C0_SIZE_A = AscendC::AuxGetC0Size<xType>();
constexpr static uint64_t C0_SIZE_W = AscendC::AuxGetC0Size<wType>();
constexpr static uint64_t HALF_L0A_ELEMS = 64 * 1024 / 2 / sizeof(xType);
constexpr static uint64_t HALF_L0C_ELEMS = AscendC::TOTAL_L0C_SIZE / 2 / sizeof(int32_t);
```

**要点**：
- 类型萃取让同一份算法代码适配不同精度路径。
- `constexpr` 把硬件相关计算提前到编译期，运行时零开销。
- 这些常量可直接用于数组大小、循环边界、地址偏移计算。

---

## 四、宏编程：管理实例化矩阵（8 min）

### 4.1 Tiling Key：把多维配置编码到一个整数（3 min）

**问题**：Host 和 Device 需要就“当前该用哪个 Kernel”达成一致。

**方案**：用 `uint64_t` Tiling Key 编码所有决策维度。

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

**要点**：
- Tiling Key 是 Host/Device 之间的“二进制契约”。
- 位域编码：平台大类、算法大类、算法小类、量化类型、转置、格式、bias 等。
- Host 在 Tiling 阶段生成 Key，Device 在编译期根据 Key 选择实例。

### 4.2 `ASCENDC_TPL_ARGS_DECL/SEL`：声明与选择（3 min）

**声明参数空间**：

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

**选择具体实例**：

```cpp
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
    ASCENDC_TPL_UINT_SEL(ALGORITHM, ..., WQBMMV2_ALGO_VECTOR_ANTIQUANT),
    ASCENDC_TPL_UINT_SEL(SUB_ALGORITHM, ..., WQBMMV2_SUB_ALGO_ASW_VC),
    ASCENDC_TPL_BOOL_SEL(TRANS_A, 0),
    ASCENDC_TPL_BOOL_SEL(TRANS_B, 0),
    ASCENDC_TPL_UINT_SEL(ANTIQUANT_TYPE, ..., WQBMMV2_ANTIQUANT_TYPE_PER_GROUP),
    ...
);
```

**要点**：
- 宏在这里承担“代码生成器”角色。
- 避免手写几十甚至上百个模板实例化语句。
- 新增场景时，只需增加 selector，不需要复制粘贴 Kernel 类。

### 4.3 编译期 dtype 重映射（2 min）

**问题**：框架层暴露的类型与硬件层需要的类型可能不一致。

**方案**：预处理阶段统一归一化。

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

**要点**：
- 对外兼容 `DT_INT32` 输入，对内统一使用 `int4b_t`。
- 模板层无需感知框架与硬件的类型差异。
- 宏在预处理阶段完成转换，不引入运行时成本。

---

## 五、模板与宏如何配合（2 min）

### 5.1 完整链路

```
用户输入（dtype / format / groupSize / transpose）
        ↓
Host Checker：校验参数合法性
        ↓
Host Tiling：选择模板，生成 Tiling Key + Tiling Data
        ↓
Device 宏：根据 Tiling Key 匹配 ASCENDC_TPL_ARGS_SEL
        ↓
模板实例化：WqmmConfig / VecAntiQuantConfig 确定
        ↓
if constexpr：裁剪出当前场景专属代码路径
        ↓
运行时：零分支、零虚函数、完全内联的 Kernel
```

### 5.2 一个具体案例

以 `A16W4 + PerGroup + NZ + 无转置` 为例：

- Host 选择 `ASW_VC` 模板，生成 `ALGORITHM=VECTOR_ANTIQUANT`、`SUB_ALGORITHM=ASW_VC`、`ANTIQUANT_TYPE=PER_GROUP` 的 Tiling Key。
- Device 匹配到 `MIX_AIC_1_1` + `TRANS_A=0` + `TRANS_B=0` 的 selector。
- 实例化 `WeightQuantBatchMatmulV2ASWVCKernel<half, int4b_t, ...>`。
- `if constexpr` 保留 PerGroup + NZ 路径，剔除 PerChannel/ND 等无关代码。

---

## 六、编译结果与运行时调用链

### 6.1 编译结果：一组特化的 Kernel 实例

模板元编程的编译产物不是“一个包含所有分支的通用 Kernel”，而是**一组编译期特化的具体 Kernel 实例**。每个实例对应一种确定的模板参数组合。

以 `WeightQuantBatchMatmulV2ASWVCKernel` 为例：

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans, QuantType antiQuantType,
          bool hasAntiQuantOffset, QuantType quantType, FusedOpType fusedOpType>
class WeightQuantBatchMatmulV2ASWVCKernel { ... };
```

ASW-VC 的 selector 固定了大部分维度，只保留 `HAS_BIAS` 变化：

```cpp
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
    ASCENDC_TPL_UINT_SEL(ALGORITHM, ..., WQBMMV2_ALGO_VECTOR_ANTIQUANT),
    ASCENDC_TPL_UINT_SEL(SUB_ALGORITHM, ..., WQBMMV2_SUB_ALGO_ASW_VC),
    ASCENDC_TPL_BOOL_SEL(TRANS_A, 0),
    ASCENDC_TPL_BOOL_SEL(TRANS_B, 0),
    ASCENDC_TPL_UINT_SEL(ANTIQUANT_TYPE, ..., WQBMMV2_ANTIQUANT_TYPE_PER_GROUP),
    ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ..., WQBMMV2_QUANT_TYPE_NONE),
    ASCENDC_TPL_BOOL_SEL(HAS_ANTIQUANT_OFFSET, 0),
    ASCENDC_TPL_BOOL_SEL(HAS_BIAS, 0, 1),          // 仅此项变化
    ASCENDC_TPL_BOOL_SEL(IS_WEIGHT_NZ, 1),
    ASCENDC_TPL_TILING_STRUCT_SEL(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams));
```

因此 ASW-VC 实际只生成 **2 个 Kernel 实例**（无 bias / 有 bias）。

每个实例内部，`if constexpr` 已经把不匹配的分支全部丢弃：

```cpp
if constexpr (wqmmConfig.weightFormat == CubeFormat::ND) {
    // ND 路径：不会出现在 NZ 实例中
} else {
    // NZ 路径：只有这段代码被保留
}
```

**编译产物特点**：
- 每个实例只包含自己场景需要的代码。
- 没有运行时分支判断 `weightFormat == ND`。
- 没有虚函数、没有函数指针间接调用。
- 地址偏移、buffer 大小、循环次数很多都在编译期确定。

### 6.2 Host 侧：生成 Tiling Key

当用户调用 `aclnnWeightQuantBatchMatmulV2` 时，Host 的 Tiling 模板根据输入特征选择实现路径，并把决策编码为 `uint64_t tilingKey`。

以 ASW-VC 为例：

```cpp
// op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_vc_tiling.cpp
uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetTilingKey() const
{
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t algorithm = WQBMMV2_ALGO_VECTOR_ANTIQUANT;
    uint64_t subAlgorithm = WQBMMV2_SUB_ALGO_ASW_VC;
    bool transA = false;
    bool transB = false;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(QuantType::NONE);
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isWeightNz = true;

    return GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario,
                              algorithm, subAlgorithm, templateCustom, apiConstexpr,
                              transA, transB, antiquantType, quantType,
                              hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
}
```

**Host 做的事**：
1. 校验输入：INT4 weight、FRACTAL_NZ、PerGroup、FP16 scale、无转置。
2. 计算 baseM/baseN/baseK、L1 buffer 数等，写入 Tiling Data。
3. 把“用哪个 Kernel”编码成 `uint64_t tilingKey`。
4. 把 `tilingKey` 和 `tilingData` 一起下发给 Device。

### 6.3 Device 侧：根据 Tiling Key 匹配入口

Device 的算子入口函数中，通过 `if constexpr` 匹配 Tiling Key 的各个字段：

```cpp
// op_kernel/arch35/weight_quant_batch_matmul_v2.cpp
#if defined(A16) && defined(WQBMMV2_S4) && defined(FORMAT_WEIGHT) && (FORMAT_WEIGHT == FORMAT_FRACTAL_NZ)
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

**关键点**：
- `SOC_VERSION_TYPE`、`ALGORITHM`、`SUB_ALGORITHM` 等不是运行时变量，而是**编译期常量**。
- 它们来自 `ASCENDC_TPL_ARGS_SEL` 注册的实例。
- 只有 Tiling Key 与当前实例完全匹配时，这个 `if constexpr` 分支才会被编译进去。

### 6.4 宏展开：构造对象并执行

`INVOKE_WEIGHT_QUANT_BMM_OP_ASWVC_IMPL` 宏展开后大致是：

```cpp
GET_TILING_DATA_WITH_STRUCT(
    wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams,
    tilingDataIn, tiling);

WeightQuantBatchMatmulV2ASWVCKernel<
    DTYPE_X, DTYPE_WEIGHT, DTYPE_BIAS, DTYPE_Y,
    false, false, QuantType::PER_GROUP, false, QuantType::NONE, FusedOpType::NONE> op;

op.Init(x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset,
        bias, y, workspace, &tilingDataIn);
op.Process();
```

**运行时只剩三件事**：
1. 从 `tiling` 指针读取 Tiling Data。
2. 构造一个**类型完全确定**的 Kernel 对象。
3. 调用 `Init()` 和 `Process()`，执行已经特化好的代码。

### 6.5 完整调用链总结

```
编译期：
  ASCENDC_TPL_ARGS_SEL 注册参数组合
          ↓
  模板实例化：生成多个具体 Kernel 类
          ↓
  if constexpr 裁剪：每个实例只保留专属代码路径
          ↓
  生成二进制：一组特化的 Kernel 函数

运行时：
  用户调用 aclnnWeightQuantBatchMatmulV2
          ↓
  Host Tiling：选择 ASW-VC，生成 tilingKey + tilingData
          ↓
  Device：根据 tilingKey 命中对应编译实例
          ↓
  if constexpr 匹配 SUB_ALGORITHM == ASW_VC
          ↓
  构造 WeightQuantBatchMatmulV2ASWVCKernel<...> op
          ↓
  op.Init() / op.Process()
          ↓
  执行零分支、零虚函数、完全内联的专用代码
```

### 6.6 方案对比

| 方式 | 代码结构 | 运行时开销 | 适用场景 |
|---|---|---|---|
| 纯运行时分支 | 一个 Kernel 里塞满 `if/else` | 分支预测、指令缓存压力、无法深度内联 | 场景少、性能不敏感 |
| 纯模板特化 | 每种场景手写一个 Kernel | 零分支，但代码量爆炸 | 场景极少 |
| **本方案：模板 + 宏** | 一份模板代码，宏生成多个特化实例 | 零分支，代码量可控 | **场景多、性能敏感** |

---

## 七、可迁移的工程经验

1. **配置对象化**  
   用 `struct` + NTTP 替代冗长的模板参数列表，提升可读性和可维护性。

2. **分支编译期化**  
   能在编译期确定的分支，优先用 `if constexpr`，不要留到运行时。

3. **实例生成自动化**  
   用宏 + Tiling Key 管理多维度 Kernel 变体，避免手工实例化和重复代码。

4. **Host/Device 契约显式化**  
   Tiling Key 和 Tiling Data 结构必须两侧严格一致，必要时用 `#pragma pack` 固定布局。

---

## 八、Q&A

---

## 附：关键代码位置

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
