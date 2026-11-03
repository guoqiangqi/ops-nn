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

## 二、模板元编程：把配置变成类型（12 min）

### 2.1 用 NTTP 传递配置对象（4 min）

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

### 2.2 `if constexpr`：编译期分支消除（4 min）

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

### 2.3 类型萃取与编译期常量（4 min）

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

## 三、宏编程：管理实例化矩阵（10 min）

### 3.1 Tiling Key：把多维配置编码到一个整数（4 min）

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

### 3.2 `ASCENDC_TPL_ARGS_DECL/SEL`：声明与选择（4 min）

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

### 3.3 编译期 dtype 重映射（2 min）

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

## 四、模板与宏如何配合（3 min）

### 4.1 完整链路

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

### 4.2 一个具体案例

以 `A16W4 + PerGroup + NZ + 无转置` 为例：

- Host 选择 `ASW_VC` 模板，生成 `ALGORITHM=VECTOR_ANTIQUANT`、`SUB_ALGORITHM=ASW_VC`、`ANTIQUANT_TYPE=PER_GROUP` 的 Tiling Key。
- Device 匹配到 `MIX_AIC_1_1` + `TRANS_A=0` + `TRANS_B=0` 的 selector。
- 实例化 `WeightQuantBatchMatmulV2ASWVCKernel<half, int4b_t, ...>`。
- `if constexpr` 保留 PerGroup + NZ 路径，剔除 PerChannel/ND 等无关代码。

---

## 五、可迁移的工程经验（2 min）

1. **配置对象化**  
   用 `struct` + NTTP 替代冗长的模板参数列表，提升可读性和可维护性。

2. **分支编译期化**  
   能在编译期确定的分支，优先用 `if constexpr`，不要留到运行时。

3. **实例生成自动化**  
   用宏 + Tiling Key 管理多维度 Kernel 变体，避免手工实例化和重复代码。

4. **Host/Device 契约显式化**  
   Tiling Key 和 Tiling Data 结构必须两侧严格一致，必要时用 `#pragma pack` 固定布局。

---

## 六、Q&A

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
