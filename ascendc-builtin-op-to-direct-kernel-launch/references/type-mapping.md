# 类型映射指南

本文档介绍如何管理 PyTorch 与自定义算子支持的多种数据类型组合。

## 1. c10::ScalarType 到自定义类型的映射

```cpp
// op_name.h

namespace OpNameNs {

// 自定义数据类型枚举
enum DsqDataType {
    DT_FLOAT = 0,
    DT_FLOAT16 = 1,
    DT_INT8 = 2,
    DT_INT32 = 3,
    DT_UINT8 = 4,
    DT_INT16 = 6,
    DT_UINT16 = 7,
    DT_UINT32 = 8,
    DT_INT64 = 9,
    DT_UINT64 = 10,
    DT_DOUBLE = 11,
    DT_BOOL = 12,
    DT_BF16 = 27,
    DT_MAX = 255
};

// c10::ScalarType 到 DsqDataType 的映射表
const std::map<c10::ScalarType, DsqDataType> scalarToDsqDataType = {
    {c10::ScalarType::Float, DT_FLOAT},
    {c10::ScalarType::Half, DT_FLOAT16},
    {c10::ScalarType::Char, DT_INT8},
    {c10::ScalarType::Byte, DT_UINT8},
    {c10::ScalarType::Short, DT_INT16},
    {c10::ScalarType::Int, DT_INT32},
    {c10::ScalarType::Long, DT_INT64},
    {c10::ScalarType::Double, DT_DOUBLE},
    {c10::ScalarType::Bool, DT_BOOL},
    {c10::ScalarType::BFloat16, DT_BF16},
};

// 类型转换函数
inline DsqDataType ConvertScalarTypeToDsqType(
    const std::string& func_name,
    const std::string& name,
    c10::ScalarType dtype)
{
    const auto iter = scalarToDsqDataType.find(dtype);
    TORCH_CHECK(iter != scalarToDsqDataType.end(),
        func_name << " " << name << " dtype not found");
    return iter->second;
}

} // namespace OpNameNs
```

---

## 2. 类型组合结构体

```cpp
// op_name.h

namespace OpNameNs {

// 类型组合结构体（根据算子需要定义字段）
struct TypeCombo {
    c10::ScalarType x;              // 输入 x 类型
    c10::ScalarType weight_scale;   // 可选输入 weight_scale 类型
    c10::ScalarType bias;           // 可选输入 bias 类型
    c10::ScalarType output_y;       // 输出 y 类型
    c10::ScalarType output_scale;   // 输出 scale 类型
};

} // namespace OpNameNs
```

---

## 3. 类型组合管理器

```cpp
// op_name.h

namespace OpNameNs {

class TypeComboManager {
public:
    // 从列表创建类型组合
    static std::vector<TypeCombo> createCombosFromLists(
        const std::vector<c10::ScalarType>& x_list,
        const std::vector<c10::ScalarType>& weight_scale_list,
        const std::vector<c10::ScalarType>& bias_list,
        const std::vector<c10::ScalarType>& output_y_list,
        const std::vector<c10::ScalarType>& output_scale_list)
    {
        std::vector<TypeCombo> combos;
        combos.reserve(x_list.size());

        for (size_t i = 0; i < x_list.size(); ++i) {
            combos.push_back({
                x_list[i],
                weight_scale_list[i],
                bias_list[i],
                output_y_list[i],
                output_scale_list[i]
            });
        }
        return combos;
    }

    // 检查单个 Tensor 类型
    template <typename TensorContainer>
    static bool checkTensorType(
        const TensorContainer& container,
        c10::ScalarType expected_type,
        const std::string& name = "curTensor",
        bool allow_empty = true)
    {
        // 处理 optional 类型
        if constexpr (std::is_same_v<TensorContainer, c10::optional<torch::Tensor>>) {
            if (!container.has_value()) {
                TORCH_CHECK(allow_empty, 
                    name << " is not provided but empty is not allowed");
                return allow_empty;
            }
            const auto& tensor = container.value();
            if (!tensor.defined()) {
                TORCH_CHECK(allow_empty, 
                    name << " tensor is not defined");
                return allow_empty;
            }
            return tensor.scalar_type() == expected_type;
        }
        // 处理普通 Tensor
        else if constexpr (std::is_same_v<TensorContainer, torch::Tensor>) {
            if (!container.defined()) {
                TORCH_CHECK(allow_empty, 
                    name << " tensor is not defined");
                return allow_empty;
            }
            return container.scalar_type() == expected_type;
        }
        // 处理 TensorList
        else if constexpr (std::is_same_v<TensorContainer, at::TensorList>) {
            if (container.empty()) {
                TORCH_CHECK(allow_empty, 
                    name << " tensor list is empty");
                return allow_empty;
            }
            for (size_t i = 0; i < container.size(); ++i) {
                if (container[i].scalar_type() != expected_type) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    // 查找匹配的类型组合
    static int findMatchingCombo(
        const std::vector<TypeCombo>& combos,
        const torch::Tensor& x,
        const c10::optional<torch::Tensor>& weight_scale,
        const c10::optional<torch::Tensor>& bias)
    {
        for (size_t i = 0; i < combos.size(); ++i) {
            const auto& combo = combos[i];
            if (checkTensorType(x, combo.x, "x", false) &&
                checkTensorType(weight_scale, combo.weight_scale, "weight_scale", true) &&
                checkTensorType(bias, combo.bias, "bias", true)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }
};

} // namespace OpNameNs
```

---

## 4. 使用示例

```cpp
// op_name.cpp

namespace ascend_ops {
namespace OpNameNs {

// 定义支持的类型组合
const std::vector<c10::ScalarType> SUPPORTED_DTYPE_X = {
    c10::ScalarType::Half,      // FP16
    c10::ScalarType::BFloat16,  // BF16
    c10::ScalarType::Half,      // FP16
    c10::ScalarType::BFloat16,  // BF16
};

const std::vector<c10::ScalarType> SUPPORTED_DTYPE_WEIGHT = {
    c10::ScalarType::Float,
    c10::ScalarType::Float,
    c10::ScalarType::Float,
    c10::ScalarType::Float,
};

const std::vector<c10::ScalarType> SUPPORTED_DTYPE_BIAS = {
    c10::ScalarType::Float,
    c10::ScalarType::Float,
    c10::ScalarType::Half,
    c10::ScalarType::BFloat16,
};

const std::vector<c10::ScalarType> SUPPORTED_DTYPE_OUT_Y = {
    c10::ScalarType::Char,  // INT8
    c10::ScalarType::Char,
    c10::ScalarType::Char,
    c10::ScalarType::Char,
};

const std::vector<c10::ScalarType> SUPPORTED_DTYPE_OUT_SCALE = {
    c10::ScalarType::Float,
    c10::ScalarType::Float,
    c10::ScalarType::Float,
    c10::ScalarType::Float,
};

// 获取支持的类型组合
const std::vector<TypeCombo>& getSupportedCombos()
{
    static const auto combos = TypeComboManager::createCombosFromLists(
        SUPPORTED_DTYPE_X,
        SUPPORTED_DTYPE_WEIGHT,
        SUPPORTED_DTYPE_BIAS,
        SUPPORTED_DTYPE_OUT_Y,
        SUPPORTED_DTYPE_OUT_SCALE);
    return combos;
}

// NPU 实现中使用类型组合
torch::Tensor op_name_npu(
    const torch::Tensor x,
    const c10::optional<torch::Tensor>& weight_scale,
    const c10::optional<torch::Tensor>& bias)
{
    // ... 参数校验
    
    // 类型匹配
    const auto& SUPPORTED_COMBOS = getSupportedCombos();
    int matched_index = TypeComboManager::findMatchingCombo(
        SUPPORTED_COMBOS, x, weight_scale, bias);
    TORCH_CHECK(matched_index != -1, "no match dtype combo");
    
    const auto& matched_combo = SUPPORTED_COMBOS[matched_index];
    c10::ScalarType yDtype = matched_combo.output_y;
    
    // ... 后续处理
}

} // namespace OpNameNs
} // namespace ascend_ops
```

---

## 5. 常见类型对照表

| PyTorch (c10::ScalarType) | 自定义枚举 (DsqDataType) | 说明 |
|--------------------------|-------------------------|------|
| `c10::ScalarType::Float` | `DT_FLOAT` | 32位浮点 |
| `c10::ScalarType::Half` | `DT_FLOAT16` | 16位浮点 (FP16) |
| `c10::ScalarType::BFloat16` | `DT_BF16` | BFloat16 |
| `c10::ScalarType::Char` | `DT_INT8` | 8位有符号整数 |
| `c10::ScalarType::Byte` | `DT_UINT8` | 8位无符号整数 |
| `c10::ScalarType::Short` | `DT_INT16` | 16位有符号整数 |
| `c10::ScalarType::Int` | `DT_INT32` | 32位有符号整数 |
| `c10::ScalarType::Long` | `DT_INT64` | 64位有符号整数 |
| `c10::ScalarType::Double` | `DT_DOUBLE` | 64位浮点 |
| `c10::ScalarType::Bool` | `DT_BOOL` | 布尔类型 |
