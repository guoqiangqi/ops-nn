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

#include <limits>
#include <string>
#include <unordered_map>

#include "op_plugin/utils/op_api_common.h"

namespace cann_ops_nn {
namespace quant {
namespace {

constexpr int64_t X_DIM_NUM_MIN = 1;
constexpr int64_t X_DIM_NUM_MAX = 7;
constexpr int64_t MXSCALE_DIM_NUM_MIN = 2;
constexpr int64_t MXSCALE_DIM_NUM_MAX = 8;
constexpr int64_t DEFAULT_AXIS = -1;
constexpr int64_t DEFAULT_DST_TYPE = 15;
// The original C++ API maps explicit None to FLOAT4; its schema default is 292.
constexpr int64_t DEFAULT_SRC_TYPE = 296;
constexpr int64_t NUM_DIFFER = 268;
const int g_toAclOffset_ = 256;
const int SIZE_ = 8;

// These conversion tables follow mx_to_block_mx_quant's local adapter.
// torch_npu's OpPreparation/CalcuOpUtil conversion helpers are internal symbols
// and cannot be referenced by an extension loaded outside torch_npu.so.
static const std::unordered_map<const aclDataType, const at::ScalarType>
    ACL_TYPE_TO_SCALAR_TYPE_MAP_ = {
        {ACL_DT_UNDEFINED, at::ScalarType::Undefined},
        {ACL_FLOAT, at::ScalarType::Float},
        {ACL_FLOAT16, at::ScalarType::Half},
        {ACL_INT8, at::ScalarType::Char},
        {ACL_INT32, at::ScalarType::Int},
        {ACL_UINT8, at::ScalarType::Byte},
        {ACL_INT16, at::ScalarType::Short},
        {ACL_UINT16, at::ScalarType::UInt16},
        {ACL_UINT32, at::ScalarType::UInt32},
        {ACL_INT64, at::ScalarType::Long},
        {ACL_UINT64, at::ScalarType::UInt64},
        {ACL_DOUBLE, at::ScalarType::Double},
        {ACL_BOOL, at::ScalarType::Bool},
        {ACL_STRING, at::ScalarType::Undefined},
        {ACL_COMPLEX64, at::ScalarType::ComplexFloat},
        {ACL_COMPLEX128, at::ScalarType::ComplexDouble},
        {ACL_BF16, at::ScalarType::BFloat16},
        {ACL_INT4, at::ScalarType::Undefined},
        {ACL_UINT1, at::ScalarType::Undefined},
        {ACL_COMPLEX32, at::ScalarType::ComplexHalf},
        {ACL_HIFLOAT8, at::ScalarType::Byte},
        {ACL_FLOAT8_E5M2, at::ScalarType::Float8_e5m2},
        {ACL_FLOAT8_E4M3FN, at::ScalarType::Float8_e4m3fn},
        {ACL_FLOAT8_E8M0, at::ScalarType::Float8_e8m0fnu},
        {ACL_FLOAT6_E3M2, at::ScalarType::Byte},
        {ACL_FLOAT6_E2M3, at::ScalarType::Byte},
        {ACL_FLOAT4_E2M1, at::ScalarType::Byte},
        {ACL_FLOAT4_E1M2, at::ScalarType::Byte}};

at::ScalarType ConvertToScalarType_(const aclDataType data_type)
{
    auto iter = ACL_TYPE_TO_SCALAR_TYPE_MAP_.find(data_type);
    TORCH_CHECK(iter != ACL_TYPE_TO_SCALAR_TYPE_MAP_.end(),
                std::string("aclDataType:") + std::to_string(data_type) + " has not been supported");
    return iter->second;
}

at::ScalarType convert_to_scalar_type_(const aclDataType data_type)
{
    return ConvertToScalarType_(data_type);
}

inline aclDataType GetAclDataType_(const int64_t data_type)
{
    if (data_type >= g_toAclOffset_) {
        return static_cast<aclDataType>(data_type - g_toAclOffset_);
    }
    return ::ConvertType(static_cast<at::ScalarType>(data_type));
}

inline c10::SmallVector<int64_t, SIZE_> array_to_small_vector_(c10::IntArrayRef shape)
{
    c10::SmallVector<int64_t, SIZE_> shape_small_vec;
    for (uint64_t i = 0; i < shape.size(); ++i) {
        shape_small_vec.emplace_back(shape[i]);
    }
    return shape_small_vec;
}

} // namespace

at::Tensor anti_mx_quant(
    const at::Tensor& x,
    const at::Tensor& mxscale,
    c10::optional<int64_t> axis,
    c10::optional<int64_t> dst_type,
    c10::optional<int64_t> src_type)
{
    const int64_t axis_value = axis.has_value() ? axis.value() : DEFAULT_AXIS;
    const int64_t dst_type_value =
        dst_type.has_value() ? dst_type.value() : DEFAULT_DST_TYPE;
    const int64_t src_type_value =
        src_type.has_value() ? src_type.value() : DEFAULT_SRC_TYPE;

    TORCH_CHECK(x.sizes().size() >= X_DIM_NUM_MIN &&
                    x.sizes().size() <= X_DIM_NUM_MAX,
                "X dimNum should be between 1 and 7, got ",
                x.sizes().size());
    TORCH_CHECK(mxscale.sizes().size() >= MXSCALE_DIM_NUM_MIN &&
                    mxscale.sizes().size() <= MXSCALE_DIM_NUM_MAX,
                "Mxscale dimNum should be between 2 and 8, got ",
                mxscale.sizes().size());
    TORCH_CHECK(axis_value >= -1 * x.dim() && axis_value < x.dim(),
                "Param (axis) is out of x dimension range");

    auto y_shape = array_to_small_vector_(x.sizes());
    const aclDataType src_acltype = GetAclDataType_(src_type_value);
    const bool special_input_type =
        src_acltype == ACL_FLOAT4_E2M1 || src_acltype == ACL_FLOAT4_E1M2;
    if (special_input_type) {
        TORCH_CHECK(x.scalar_type() == at::ScalarType::Byte,
                    "When src_type is float4, x dtype must be uint8");
        TORCH_CHECK(
            y_shape[x.dim() - 1] <= std::numeric_limits<int64_t>::max() / 2,
            "When src_type is float4, unpacked last dimension exceeds int64 range");
        y_shape[x.dim() - 1] *= 2;
    } else {
        TORCH_CHECK(
            ((static_cast<int64_t>(x.scalar_type()) ==
              static_cast<int64_t>(static_cast<at::ScalarType>(src_type_value))) ||
             (static_cast<int64_t>(x.scalar_type()) + NUM_DIFFER == src_type_value)),
            "For float8, x dtype must be same as src_type, please check");
    }

    const aclDataType y_acltype = GetAclDataType_(dst_type_value);
    const at::ScalarType dtype = convert_to_scalar_type_(y_acltype);
    at::Tensor y = at::empty(y_shape, x.options().dtype(dtype));

    aclDataType x_acltype = ACL_FLOAT8_E4M3FN;
    if (src_acltype == ACL_FLOAT4_E2M1) {
        x_acltype = ACL_FLOAT4_E2M1;
    } else if (src_acltype == ACL_FLOAT4_E1M2) {
        x_acltype = ACL_FLOAT4_E1M2;
    } else if (src_acltype == ACL_FLOAT8_E5M2) {
        x_acltype = ACL_FLOAT8_E5M2;
    }

    TensorWrapper x_wrapper = {x, x_acltype};
    TensorWrapper mxscale_wrapper = {mxscale, ACL_FLOAT8_E8M0};
    const int64_t dst_acltype = static_cast<int64_t>(y_acltype);
    EXEC_NPU_CMD_EXT(aclnnAntiMxQuant, x_wrapper, mxscale_wrapper, axis_value,
                     dst_acltype, y);
    return y;
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("anti_mx_quant", &cann_ops_nn::quant::anti_mx_quant, "AntiMxQuant on NPU");
}
