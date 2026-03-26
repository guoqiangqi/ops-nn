# 统一入口文件模板

本文档提供完整的统一入口文件（`{算子名}.cpp`）模板，包含四个核心模块。

## 1. 文件结构

```cpp
// csrc/op_name/ascend910b/op_name.cpp

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include <type_traits>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"
#include "op_name_tiling.h"
#include "op_kernel/op_name_impl.h"
#include "op_name.h"

namespace ascend_ops {
namespace OpNameNs {

// ==================== 1. Schema 注册 ====================
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("op_name(Tensor x, *, Tensor? weight_scale=None, "
          "Tensor? bias=None, bool activate_left=False, int quant_mode=0) -> Tensor");
}

// ==================== 2. Meta 函数 ====================
torch::Tensor op_name_meta(
    const torch::Tensor x,
    const c10::optional<torch::Tensor>& weight_scale,
    const c10::optional<torch::Tensor>& bias,
    bool activate_left,
    int64_t quant_mode)
{
    // 推导输出 Shape
    std::vector<int64_t> xShape = x.sizes().vec();
    std::vector<int64_t> yShape(xShape);
    
    // 最后一维减半
    yShape.back() = xShape.back() / 2;
    
    // 推导输出 Dtype
    c10::ScalarType yDtype = c10::ScalarType::Char;  // int8
    
    torch::Tensor yOutTensor = torch::empty(yShape,
        torch::dtype(yDtype).device(x.device()).layout(x.layout()));
    
    return yOutTensor;
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("op_name", &op_name_meta);
}

// ==================== 3. Kernel 实现 ====================
__global__ __aicore__ void OpNameKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM,
    __gm__ uint8_t* weightScaleGM,
    __gm__ uint8_t* yGM,
    OpNameTilingData tilingData)
{
    AscendC::TPipe pipe;
    OpNameImpl<half, float, int8_t, 1, 1> op;
    op.Init(xGM, weightScaleGM, yGM, &tilingData, &pipe);
    op.Process();
}

__global__ __aicore__ void OpNameKernelLaunch_STATIC_FLOAT16_XD(
    __gm__ uint8_t* xGM,
    __gm__ uint8_t* weightScaleGM,
    __gm__ uint8_t* yGM,
    OpNameTilingData tilingData)
{
    AscendC::TPipe pipe;
    OpNameImpl<half, float, int8_t, 1, 0> op;
    op.Init(xGM, weightScaleGM, yGM, &tilingData, &pipe);
    op.Process();
}

// ==================== 4. NPU 实现 ====================
torch::Tensor op_name_npu(
    const torch::Tensor x,
    const c10::optional<torch::Tensor>& weight_scale,
    const c10::optional<torch::Tensor>& bias,
    bool activate_left,
    int64_t quant_mode)
{
    // 4.1 参数校验
    checkTensorOnNPU(x, "x", false);
    checkTensorOnNPU(weight_scale, "weight_scale", true);
    checkTensorOnNPU(bias, "bias", true);
    
    // 4.2 类型匹配
    const auto& SUPPORTED_COMBOS = getSupportedCombos();
    int matched_index = TypeComboManager::findMatchingCombo(
        SUPPORTED_COMBOS, x, weight_scale, bias);
    TORCH_CHECK(matched_index != -1, "no match dtype combo");
    
    const auto& matched_combo = SUPPORTED_COMBOS[matched_index];
    c10::ScalarType yDtype = matched_combo.output_y;
    
    // 4.3 调用 Meta 函数获取输出 Tensor
    torch::Tensor yOutTensor = op_name_meta(x, weight_scale, bias, activate_left, quant_mode);
    
    // 4.4 准备 Tiling 参数
    std::vector<OpTensorDescTiling> inTensors;
    AddTensorDesc(x, "x", inTensors, false);
    AddTensorDesc(weight_scale, "weight_scale", inTensors, true);
    AddTensorDesc(bias, "bias", inTensors, true);
    
    std::string quant_mode_str = (quant_mode == 0) ? "static" : "dynamic";
    
    OpAttrTiling inAttrs = {
        .activate_left = activate_left,
        .quant_mode = quant_mode_str,
        .dst_type = 2,
        .round_mode = "rint",
        .activate_dim = -1
    };
    
    std::vector<OpTensorDescTiling> outTensors;
    outTensors.push_back(OpTensorDescTiling{
        .tShape = yOutTensor.sizes().vec(),
        .tDataType = ConvertScalarTypeToDsqType("main", "yOut", yDtype),
        .tIsNull = false
    });
    
    // 4.5 执行 Tiling
    OpNameTilingData tilingData;
    OpNameTiling opTiling(&tilingData);
    
    uint64_t tilingKey = 0;
    uint64_t workspaceSize = 0;
    uint64_t blockDim = 0;
    
    bool ret = opTiling.DoTiling(inTensors, inAttrs, outTensors, 
                                  tilingKey, workspaceSize, blockDim);
    TORCH_CHECK(ret, "OpNameTiling failed");
    
    std::cout << "INFO tilingKey:" << tilingKey 
              << " workspaceSize:" << workspaceSize 
              << " blockDim:" << blockDim << std::endl;
    
    // 4.6 分配 Workspace
    void* workspacePtr = nullptr;
    if (workspaceSize > 0) {
        auto aclRet = aclrtMalloc(&workspacePtr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        TORCH_CHECK(aclRet == ACL_SUCCESS, "allocate workspace failed");
    }
    
    // 4.7 获取 Stream 和设备指针
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    
    auto x_ptr = get_first_tensor_address<torch::Tensor>(matched_combo.x, x, false);
    auto weight_scale_ptr = get_first_tensor_address<c10::optional<torch::Tensor>>(
        matched_combo.weight_scale, weight_scale, true);
    auto y_out_ptr = get_first_tensor_address<torch::Tensor>(
        matched_combo.output_y, yOutTensor, false);
    
    // 4.8 使用 OpCommand 封装 Kernel Launch
    auto acl_call = [=]() mutable -> int {
        if (tilingKey == STATIC_FLOAT16_X) {
            OpNameKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(
                (uint8_t*)x_ptr,
                (uint8_t*)weight_scale_ptr,
                (uint8_t*)y_out_ptr,
                tilingData);
        } else if (tilingKey == STATIC_FLOAT16_XD) {
            OpNameKernelLaunch_STATIC_FLOAT16_XD<<<blockDim, nullptr, stream>>>(
                (uint8_t*)x_ptr,
                (uint8_t*)weight_scale_ptr,
                (uint8_t*)y_out_ptr,
                tilingData);
        } else {
            if (workspaceSize > 0) {
                aclrtFree(workspacePtr);
            }
            TORCH_CHECK(false, "unsupported tilingKey: %lu", tilingKey);
        }
        return 0;
    };
    
    at_npu::native::OpCommand::RunOpApiV2("OP_NAME", acl_call);
    
    // 4.9 释放 Workspace
    if (workspaceSize > 0) {
        aclrtFree(workspacePtr);
    }
    
    return yOutTensor;
}

// ==================== 5. NPU 注册 ====================
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("op_name", op_name_npu);
}

} // namespace OpNameNs
} // namespace ascend_ops
```

---

## 2. 多输出算子模板

```cpp
// Schema 定义（多输出）
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("op_name_multi_output(Tensor x, *, Tensor? weight_scale=None) -> (Tensor, Tensor)");
}

// Meta 函数（多输出）
std::tuple<torch::Tensor, torch::Tensor> op_name_multi_output_meta(
    const torch::Tensor x,
    const c10::optional<torch::Tensor>& weight_scale)
{
    std::vector<int64_t> xShape = x.sizes().vec();
    
    // y 输出
    std::vector<int64_t> yShape(xShape);
    yShape.back() = xShape.back() / 2;
    torch::Tensor yOutTensor = torch::empty(yShape,
        torch::dtype(c10::ScalarType::Char).device(x.device()).layout(x.layout()));
    
    // scale 输出
    std::vector<int64_t> scaleShape(xShape.begin(), xShape.end() - 1);
    torch::Tensor scaleOutTensor = torch::empty(scaleShape,
        torch::dtype(c10::ScalarType::Float).device(x.device()).layout(x.layout()));
    
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("op_name_multi_output", &op_name_multi_output_meta);
}

// NPU 实现（多输出）
std::tuple<torch::Tensor, torch::Tensor> op_name_multi_output_npu(
    const torch::Tensor x,
    const c10::optional<torch::Tensor>& weight_scale)
{
    // ... 参数校验和 Tiling
    
    // 调用 Meta 函数
    auto [yOutTensor, scaleOutTensor] = op_name_multi_output_meta(x, weight_scale);
    
    // ... Kernel Launch
    
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("op_name_multi_output", op_name_multi_output_npu);
}
```

---

## 3. CMakeLists.txt 模板

```cmake
# csrc/op_name/ascend910b/CMakeLists.txt
add_sources("--npu-arch=dav-2201")
```

---

## 4. 头文件模板（op_name.h）

```cpp
// csrc/op_name/ascend910b/op_name.h

#ifndef ASCEND_OPS_OP_NAME_H
#define ASCEND_OPS_OP_NAME_H

#include <ATen/ATen.h>
#include <vector>
#include <torch/all.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "op_name_tiling.h"

namespace ascend_ops {
namespace OpNameNs {

// 错误信息构建
inline std::string build_error_msg(
    const std::string& func_name, 
    const std::string& name, 
    const std::string& message)
{
    std::ostringstream oss;
    oss << func_name << " " << name << " " << message;
    return oss.str();
}

// 类型组合
struct TypeCombo {
    c10::ScalarType x;
    c10::ScalarType weight_scale;
    c10::ScalarType output_y;
};

// 类型映射表
const std::map<c10::ScalarType, DsqDataType> scalarToDsqDataType = {
    {c10::ScalarType::Float, DT_FLOAT},
    {c10::ScalarType::Half, DT_FLOAT16},
    {c10::ScalarType::Char, DT_INT8},
    {c10::ScalarType::Int, DT_INT32},
    {c10::ScalarType::Long, DT_INT64},
    {c10::ScalarType::BFloat16, DT_BF16},
};

// 类型转换
inline DsqDataType ConvertScalarTypeToDsqType(
    const std::string& func_name,
    const std::string& name,
    c10::ScalarType dtype)
{
    const auto iter = scalarToDsqDataType.find(dtype);
    TORCH_CHECK(iter != scalarToDsqDataType.end(),
        build_error_msg(func_name, name, "dtype not found"));
    return iter->second;
}

// NPU 设备检查
template <typename TensorType>
void checkTensorOnNPU(
    const TensorType& container,
    const std::string& name,
    bool allow_empty = false)
{
    const std::string func_name = "[checkTensorOnNPU]";
    
    if constexpr (std::is_same_v<TensorType, c10::optional<torch::Tensor>>) {
        if (!container.has_value()) {
            TORCH_CHECK(allow_empty, 
                build_error_msg(func_name, name, "is not provided but empty is not allowed"));
            return;
        }
        const auto& tensor = container.value();
        if (!tensor.defined()) {
            TORCH_CHECK(allow_empty,
                build_error_msg(func_name, name, "tensor is not defined"));
            return;
        }
        TORCH_CHECK(torch_npu::utils::is_npu(tensor),
            build_error_msg(func_name, name, "tensor must be on NPU device"));
    } else if constexpr (std::is_same_v<TensorType, torch::Tensor>) {
        if (!container.defined()) {
            TORCH_CHECK(allow_empty,
                build_error_msg(func_name, name, "tensor is not defined"));
            return;
        }
        TORCH_CHECK(torch_npu::utils::is_npu(container),
            build_error_msg(func_name, name, "tensor must be on NPU device"));
    }
}

// 获取 Tensor 地址
template <typename TensorType>
void* get_first_tensor_address(
    c10::ScalarType dataType,
    const TensorType& input,
    bool allow_empty = false)
{
    if constexpr (std::is_same_v<TensorType, c10::optional<torch::Tensor>>) {
        if (!input.has_value() || !input->defined()) {
            TORCH_CHECK(allow_empty, "tensor is empty but not allowed");
            return nullptr;
        }
        return input->data_ptr();
    } else if constexpr (std::is_same_v<TensorType, torch::Tensor>) {
        if (!input.defined()) {
            TORCH_CHECK(allow_empty, "tensor is not defined but not allowed");
            return nullptr;
        }
        return input.data_ptr();
    }
    return nullptr;
}

// 添加 Tensor 描述
template <typename TensorType>
void AddTensorDesc(
    const TensorType& atTensor,
    const std::string& name,
    std::vector<OpTensorDescTiling>& tensorDescList,
    bool allow_empty = false)
{
    const std::string func_name = "[AddTensorDesc]";
    
    if constexpr (std::is_same_v<TensorType, c10::optional<torch::Tensor>>) {
        if (!atTensor.has_value() || !atTensor->defined()) {
            tensorDescList.push_back(OpTensorDescTiling{
                .tShape = {},
                .tDataType = DT_MAX,
                .tIsNull = true
            });
            return;
        }
        const auto& tensor = atTensor.value();
        tensorDescList.push_back(OpTensorDescTiling{
            .tShape = tensor.sizes().vec(),
            .tDataType = ConvertScalarTypeToDsqType(func_name, name, tensor.scalar_type()),
            .tIsNull = false
        });
    } else if constexpr (std::is_same_v<TensorType, torch::Tensor>) {
        if (!atTensor.defined()) {
            TORCH_CHECK(allow_empty, 
                build_error_msg(func_name, name, "tensor is undefined but empty is not allowed"));
            tensorDescList.push_back(OpTensorDescTiling{
                .tShape = {},
                .tDataType = DT_MAX,
                .tIsNull = true
            });
            return;
        }
        tensorDescList.push_back(OpTensorDescTiling{
            .tShape = atTensor.sizes().vec(),
            .tDataType = ConvertScalarTypeToDsqType(func_name, name, atTensor.scalar_type()),
            .tIsNull = false
        });
    }
}

} // namespace OpNameNs
} // namespace ascend_ops

#endif // ASCEND_OPS_OP_NAME_H
```

---
