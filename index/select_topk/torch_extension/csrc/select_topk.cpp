/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <torch/extension.h>
#include <ATen/DeviceGuard.h>
#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include "aclnn_select_top_k.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace index {
namespace {
using OptionalTensor = c10::optional<at::Tensor>;
using OptionalScalar = c10::optional<at::Scalar>;
using OptionalInt = c10::optional<int64_t>;
using OptionalBool = c10::optional<bool>;
using Result = std::tuple<OptionalTensor, OptionalTensor>;
constexpr int64_t MAX_INPUT_RANK = 8; // 与 aclnnSelectTopK 的公开维数上限一致。
constexpr int64_t MAX_AXIS_SIZE = std::numeric_limits<int32_t>::max();
constexpr int64_t MAX_ADDRESS_ITEMS = std::numeric_limits<int64_t>::max() / sizeof(int64_t);

// PyBind 不直接支持 c10::Scalar 入参；按 Python 原类型转换，避免整数先转 double 丢失精度。
OptionalScalar ParseValueFill(const pybind11::object& value)
{
    if (value.is_none()) {
        return c10::nullopt;
    }
    if (pybind11::isinstance<pybind11::bool_>(value)) {
        return at::Scalar(value.cast<bool>());
    }
    if (pybind11::isinstance<pybind11::int_>(value)) {
        return at::Scalar(value.cast<int64_t>());
    }
    TORCH_CHECK(pybind11::isinstance<pybind11::float_>(value), "value_oob_fill_value must be real");
    return at::Scalar(value.cast<double>());
}

// 检查张量维度乘积，避免在创建输出前发生整数溢出。
int64_t CheckedProduct(int64_t left, int64_t right)
{
    TORCH_CHECK(right >= 0 && left >= 0 && (right == 0 || left <= std::numeric_limits<int64_t>::max() / right),
                "select_topk shape product overflows int64");
    return left * right;
}

// 区间张量允许单值广播或逐行指定，行顺序与 aclnn 的原轴布局一致。
void CheckBounds(const OptionalTensor& bounds, const at::Tensor& input, int64_t rows)
{
    if (!bounds.has_value()) {
        return;
    }
    TORCH_CHECK(
        bounds->device() == input.device() && bounds->scalar_type() == at::kInt && bounds->layout() == at::kStrided,
        "begin/end must be strided int32 tensors on input.device");
    TORCH_CHECK(bounds->numel() == 1 || bounds->numel() == rows,
                "begin/end must contain one element or one element per row");
}

// 仅接受能由非重叠正步长表示的输出，支持连续、转置及带行填充的缓冲。
void CheckOutputStrides(const at::Tensor& output)
{
    if (output.numel() == 0) {
        return;
    }
    std::vector<std::pair<int64_t, int64_t>> axes;
    for (int64_t i = 0; i < output.dim(); ++i) {
        if (output.size(i) > 1) {
            axes.emplace_back(output.stride(i), output.size(i));
        }
    }
    std::sort(axes.begin(), axes.end());
    int64_t extent = 1;
    for (const auto& [stride, size] : axes) {
        TORCH_CHECK(stride >= extent, "output_idx must have non-overlapping positive strides");
        const int64_t span = CheckedProduct(stride, size - 1);
        TORCH_CHECK(span <= std::numeric_limits<int64_t>::max() - extent, "output_idx storage span overflows int64");
        extent += span;
    }
}

// 在 NPU 写入前拒绝与输入或区间张量共享存储的输出，防止破坏尚未读取的数据。
void CheckOutputAliasing(const at::Tensor& input, const OptionalTensor& begin, const OptionalTensor& end,
                         const OptionalTensor& output)
{
    if (!output.has_value()) {
        return;
    }
    TORCH_CHECK(!output->is_alias_of(input), "output_idx must not alias input");
    for (const auto* bounds : {&begin, &end}) {
        TORCH_CHECK(!bounds->has_value() || !output->is_alias_of(bounds->value()),
                    "output_idx must not alias begin/end");
    }
}

// 统一参数校验并准备输出；Meta 与实际 NPU 调用采用相同形状和类型约束。
Result PrepareOutputs(const at::Tensor& input, int64_t topk, const OptionalTensor& begin, const OptionalTensor& end,
                      at::ScalarType indicesType, bool sortedIndex, const OptionalTensor& hint,
                      const OptionalTensor& outputIdx, const OptionalInt& offset, int64_t indexFill,
                      const OptionalScalar& valueFill, bool returnValue, const OptionalBool& abortWhenNan, int64_t dim,
                      bool returnIndices)
{
    TORCH_CHECK(!sortedIndex, "select_topk does not support sorted_index=True");
    TORCH_CHECK(!hint.has_value(), "select_topk does not support hint");
    TORCH_CHECK(!abortWhenNan.has_value(), "select_topk requires abort_when_nan_found=None (aclnn semantics)");
    TORCH_CHECK(returnValue || returnIndices, "select_topk must return values, indices, or both");
    TORCH_CHECK(returnIndices || !outputIdx.has_value(), "output_idx requires return_indices=True");
    TORCH_CHECK(input.dim() >= 1 && input.dim() <= MAX_INPUT_RANK, "select_topk supports ranks 1 through 8");
    TORCH_CHECK(dim >= -input.dim() && dim < input.dim(), "select_topk dim is out of range");
    TORCH_CHECK(topk >= 0 && topk <= MAX_AXIS_SIZE, "select_topk topk must be in [0, INT32_MAX]");
    TORCH_CHECK(input.layout() == at::kStrided, "select_topk requires a strided input");
    TORCH_CHECK(
        input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16 || input.scalar_type() == at::kFloat,
        "select_topk supports float16, bfloat16 and float32");
    TORCH_CHECK(indicesType == at::kInt || indicesType == at::kLong, "indices_type must be int32 or int64");
    TORCH_CHECK(!valueFill.has_value() || !valueFill->isComplex(), "value_oob_fill_value must be real");
    TORCH_CHECK(!at::GradMode::is_enabled() || !input.requires_grad(),
                "select_topk is forward-only; use torch.no_grad() for tensors requiring gradients");
    const int64_t axisDim = dim < 0 ? dim + input.dim() : dim;
    const int64_t axis = input.size(axisDim);
    TORCH_CHECK(axis <= MAX_AXIS_SIZE, "select_topk axis exceeds INT32_MAX");
    int64_t rows = 1;
    for (int64_t i = 0; i < input.dim(); ++i) {
        if (i != axisDim) {
            rows = CheckedProduct(rows, input.size(i));
        }
    }
    TORCH_CHECK(CheckedProduct(rows, axis) <= MAX_ADDRESS_ITEMS && CheckedProduct(rows, topk) <= MAX_ADDRESS_ITEMS,
                "select_topk address range overflows int64");
    const int64_t indexMin = indicesType == at::kInt ? std::numeric_limits<int32_t>::min() :
                                                       std::numeric_limits<int64_t>::min();
    const int64_t indexMax = indicesType == at::kInt ? std::numeric_limits<int32_t>::max() :
                                                       std::numeric_limits<int64_t>::max();
    const int64_t offsetValue = offset.value_or(0);
    TORCH_CHECK(offsetValue >= indexMin && offsetValue <= indexMax - std::max<int64_t>(axis - 1, 0),
                "output_idx_offset makes an original-axis index unrepresentable");
    TORCH_CHECK(indexFill >= indexMin && indexFill <= indexMax, "idx_oob_fill_value does not fit indices_type");
    CheckBounds(begin, input, rows);
    CheckBounds(end, input, rows);
    auto shape = input.sizes().vec();
    shape[axisDim] = topk;
    if (outputIdx.has_value()) {
        TORCH_CHECK(outputIdx->device() == input.device() && outputIdx->scalar_type() == indicesType &&
                        outputIdx->sizes() == at::IntArrayRef(shape) && outputIdx->layout() == at::kStrided,
                    "output_idx must match the output shape, indices_type and input.device");
        CheckOutputStrides(*outputIdx);
        CheckOutputAliasing(input, begin, end, outputIdx);
    }
    OptionalTensor values, indices;
    if (returnValue) {
        values = at::empty(shape, input.options());
    }
    if (returnIndices) {
        indices = outputIdx.has_value() ? *outputIdx : at::empty(shape, input.options().dtype(indicesType));
    }
    return {values, indices};
}

} // namespace

// 使用仓库公共 ACLNN_CMD 管理设备流、工作区和参数寿命，执行完整 L2 接口。
Result SelectTopK(const at::Tensor& input, int64_t topk, bool sorted, const OptionalTensor& begin,
                  const OptionalTensor& end, at::ScalarType indicesType, bool sortedIndex, const OptionalTensor& hint,
                  const OptionalTensor& outputIdx, const OptionalInt& offset, int64_t indexFill,
                  const pybind11::object& valueFillObject, bool returnValue, const OptionalBool& abortWhenNan,
                  int64_t dim, bool largest, bool returnIndices)
{
    TORCH_CHECK(torch_npu::utils::is_npu(input), "input must be on NPU device");
    at::DeviceGuard guard(input.device());
    const auto valueFill = ParseValueFill(valueFillObject);
    auto [values, indices] = PrepareOutputs(input, topk, begin, end, indicesType, sortedIndex, hint, outputIdx, offset,
                                            indexFill, valueFill, returnValue, abortWhenNan, dim, returnIndices);
    const aclDataType aclIndexType = indicesType == at::kInt ? ACL_INT32 : ACL_INT64;
    const int64_t order = sorted ? ACLNN_SELECT_TOP_K_ORDER_VALUE : ACLNN_SELECT_TOP_K_ORDER_NONE;
    const int64_t mode = returnValue ?
                             (returnIndices ? ACLNN_SELECT_TOP_K_OUTPUT_BOTH : ACLNN_SELECT_TOP_K_OUTPUT_VALUES) :
                             ACLNN_SELECT_TOP_K_OUTPUT_INDICES;
    const int64_t offsetValue = offset.value_or(0);
    const at::Scalar fill = valueFill.value_or(at::Scalar(-std::numeric_limits<float>::infinity()));
    ACLNN_CMD(aclnnSelectTopK, input, topk, dim, largest, aclIndexType, order, offsetValue, mode, begin, end, fill,
              indexFill, values, indices);
    return {values, indices};
}

// 返回真正解析到的 aclnn 符号归属库，供测试核对自定义算子的加载来源。
std::map<std::string, std::string> ApiSources()
{
    std::map<std::string, std::string> result;
    for (const char* name : {"aclnnSelectTopKGetWorkspaceSize", "aclnnSelectTopK"}) {
        void* address = GetOpApiFuncAddr(name);
        Dl_info info{};
        TORCH_CHECK(address != nullptr && dladdr(address, &info) != 0 && info.dli_fname != nullptr, "Cannot resolve ",
                    name, "; configure the matching custom NN/math packages first");
        result.emplace(name, info.dli_fname);
    }
    return result;
}
} // namespace index
} // namespace cann_ops_nn

// 向 OpBuilder 加载的模块导出设备入口及测试使用的实际 API 来源。
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("select_topk", &cann_ops_nn::index::SelectTopK, "在 NPU 上执行 SelectTopK");
    m.def("api_sources", &cann_ops_nn::index::ApiSources, "查询实际 ACLNN 库路径");
}
