/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <torch/extension.h>

#include "aclnnop/aclnn_anti_mx_quant.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {
namespace {

constexpr int64_t kDefaultAxis = -1;
constexpr int64_t kDefaultDstType = 15; // torch.bfloat16
// The original C++ API maps explicit None to FLOAT4; its schema default is 292.
constexpr int64_t kDefaultSrcType = 296;

// Local copies of the supported dtype mappings from torch_npu/csrc/custom_dtype/Init.h
// and framework/utils/CalcuOpUtil.cpp. OpPreparation's conversion methods and the
// underlying CalcuOpUtil methods are not exported by libtorch_npu.so.
aclDataType GetAntiMxQuantSrcType(int64_t src_type)
{
    switch (src_type) {
        case 23: // torch.float8_e5m2
        case 291: // torch_npu.float8_e5m2
            return ACL_FLOAT8_E5M2;
        case 24: // torch.float8_e4m3fn
        case 292: // torch_npu.float8_e4m3fn
            return ACL_FLOAT8_E4M3FN;
        case 296: // torch_npu.float4_e2m1fn_x2
            return ACL_FLOAT4_E2M1;
        case 297: // torch_npu.float4_e1m2fn_x2
            return ACL_FLOAT4_E1M2;
        default:
            TORCH_CHECK(false, "Unsupported src_type ", src_type);
    }
}

aclDataType GetAntiMxQuantDstType(int64_t dst_type)
{
    switch (dst_type) {
        case 5: // torch.float16
        case 257: // torch_npu.float16
            return ACL_FLOAT16;
        case 6: // torch.float32
        case 256: // torch_npu.float32
            return ACL_FLOAT;
        case 15: // torch.bfloat16
        case 283: // torch_npu.bfloat16
            return ACL_BF16;
        default:
            TORCH_CHECK(false,
                        "Parameter dst_type only supports torch.float16 (5), torch.float32 (6), "
                        "or torch.bfloat16 (15), got ",
                        dst_type);
    }
}

at::ScalarType GetAntiMxQuantDstScalarType(aclDataType dst_type)
{
    switch (dst_type) {
        case ACL_FLOAT16:
            return at::ScalarType::Half;
        case ACL_FLOAT:
            return at::ScalarType::Float;
        case ACL_BF16:
            return at::ScalarType::BFloat16;
        default:
            TORCH_CHECK(false, "Unsupported AntiMxQuant output ACL dtype ", static_cast<int>(dst_type));
    }
}

} // namespace

at::Tensor anti_mx_quant(
    const at::Tensor& x,
    const at::Tensor& mxscale,
    c10::optional<int64_t> axis,
    c10::optional<int64_t> dst_type,
    c10::optional<int64_t> src_type)
{
    TORCH_CHECK(x.defined(), "x must be defined");
    TORCH_CHECK(mxscale.defined(), "mxscale must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on NPU device");
    TORCH_CHECK(torch_npu::utils::is_npu(mxscale), "mxscale must be on NPU device");
    TORCH_CHECK(x.device() == mxscale.device(), "x and mxscale must be on the same NPU device");

    const int64_t axis_value = axis.value_or(kDefaultAxis);
    const int64_t dst_type_value = dst_type.value_or(kDefaultDstType);
    const int64_t src_type_value = src_type.value_or(kDefaultSrcType);

    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 7,
                "X dimNum should be between 1 and 7, got ",
                x.dim());
    TORCH_CHECK(mxscale.dim() >= 2 && mxscale.dim() <= 8,
                "Mxscale dimNum should be between 2 and 8, got ",
                mxscale.dim());
    TORCH_CHECK(axis_value >= -x.dim() && axis_value < x.dim(),
                "Param (axis) is out of x dimension range");
    TORCH_CHECK(mxscale.scalar_type() == at::ScalarType::Byte ||
                    mxscale.scalar_type() == at::ScalarType::Float8_e8m0fnu,
                "mxscale dtype must be uint8 or float8_e8m0fnu");

    const aclDataType x_acl_type = GetAntiMxQuantSrcType(src_type_value);
    const aclDataType y_acl_type = GetAntiMxQuantDstType(dst_type_value);
    const bool is_float4 = x_acl_type == ACL_FLOAT4_E2M1 || x_acl_type == ACL_FLOAT4_E1M2;
    if (is_float4) {
        TORCH_CHECK(x.scalar_type() == at::ScalarType::Byte,
                    "When src_type is float4, x dtype must be uint8");
        TORCH_CHECK(x.is_contiguous(), "When src_type is float4, x must be contiguous");
    } else {
        const at::ScalarType expected =
            x_acl_type == ACL_FLOAT8_E5M2 ? at::ScalarType::Float8_e5m2 : at::ScalarType::Float8_e4m3fn;
        TORCH_CHECK(x.scalar_type() == expected,
                    "For float8, x dtype must be same as src_type, please check");
    }

    auto y_shape = op_infer::array_to_small_vector(x.sizes());
    if (is_float4) {
        TORCH_CHECK(y_shape[x.dim() - 1] <= std::numeric_limits<int64_t>::max() / 2,
                    "When src_type is float4, unpacked last dimension exceeds int64 range");
        y_shape[x.dim() - 1] *= 2;
    }
    at::Tensor y = at::empty(y_shape, x.options().dtype(GetAntiMxQuantDstScalarType(y_acl_type)));

    // ACLNN_CMD resolves aclnnAntiMxQuant from the public libopapi_nn/libcust_opapi
    // symbol and uses TensorWrapper to preserve FLOAT4/E8M0 logical dtypes.
    TensorWrapper x_wrapper = {x, x_acl_type, is_float4 ? x.dim() - 1 : -1};
    TensorWrapper mxscale_wrapper = {mxscale, ACL_FLOAT8_E8M0};
    TensorWrapper y_wrapper = {y, y_acl_type};
    const int64_t dst_acl_type = static_cast<int64_t>(y_acl_type);
    ACLNN_CMD(aclnnAntiMxQuant, x_wrapper, mxscale_wrapper, axis_value, dst_acl_type, y_wrapper);
    return y;
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("anti_mx_quant", &cann_ops_nn::quant::anti_mx_quant, "AntiMxQuant on NPU");
}
