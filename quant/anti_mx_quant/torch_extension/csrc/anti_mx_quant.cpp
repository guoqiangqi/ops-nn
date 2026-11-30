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
#include "aclnnop/aclnn_anti_mx_quant_v2.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {
namespace {
constexpr int64_t kMxBlockSize = 32;
constexpr int64_t kNvFp4BlockSize = 16;
constexpr int64_t kFp8BlockSize64 = 64;
constexpr int64_t kFp4PackFactor = 2;
constexpr int64_t kMinXRank = 1;
constexpr int64_t kMaxXRank = 7;
constexpr int64_t kScaleAlign = 2;

constexpr int64_t kDstTypeFloat32 = 0;
constexpr int64_t kDstTypeFloat16 = 1;
constexpr int64_t kDstTypeBfloat16 = 27;

constexpr int64_t kXTypeFloat8E5m2 = 291;
constexpr int64_t kXTypeFloat8E4m3fn = 292;
constexpr int64_t kXTypeFloat4E2m1 = 296;
constexpr int64_t kXTypeFloat4E1m2 = 297;

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}

at::ScalarType GetOutputScalarType(int64_t dst_type)
{
    switch (dst_type) {
        case kDstTypeFloat32:
            return at::kFloat;
        case kDstTypeFloat16:
            return at::kHalf;
        case kDstTypeBfloat16:
            return at::kBFloat16;
        default:
            TORCH_CHECK(false, "dst_type must be 0 (float32), 1 (float16) or 27 (bfloat16), but got ", dst_type);
    }
}

aclDataType GetXDataType(const at::Tensor& x, int64_t x_type)
{
    if (x.scalar_type() == at::kByte) {
        TORCH_CHECK(x_type == kXTypeFloat4E2m1 || x_type == kXTypeFloat4E1m2,
                    "x_type must be 296 (float4_e2m1fn_x2) or 297 (float4_e1m2fn_x2) when x is uint8, but got ",
                    x_type);
        return x_type == kXTypeFloat4E1m2 ? ACL_FLOAT4_E1M2 : ACL_FLOAT4_E2M1;
    }
    if (x.scalar_type() == at::ScalarType::Float8_e4m3fn) {
        return ACL_FLOAT8_E4M3FN;
    }
    if (x.scalar_type() == at::ScalarType::Float8_e5m2) {
        return ACL_FLOAT8_E5M2;
    }
    TORCH_CHECK(false, "x dtype must be float8_e4m3fn, float8_e5m2 or uint8 (packed float4), but got ", x.scalar_type());
}

aclDataType GetScaleDataType(const at::Tensor& mxscale, int64_t block_size)
{
    if (mxscale.scalar_type() == at::ScalarType::Float8_e4m3fn) {
        return ACL_FLOAT8_E4M3FN;
    }
    if (mxscale.scalar_type() == at::ScalarType::Float8_e8m0fnu) {
        return ACL_FLOAT8_E8M0;
    }
    if (mxscale.scalar_type() == at::kByte) {
        // torch_npu returns NVFP4 E4M3FN scales as raw uint8 bytes; block_size
        // disambiguates them from E8M0 bytes.
        return block_size == kNvFp4BlockSize ? ACL_FLOAT8_E4M3FN : ACL_FLOAT8_E8M0;
    }
    TORCH_CHECK(false, "mxscale dtype must be float8_e8m0fnu, float8_e4m3fn or uint8, but got ",
                mxscale.scalar_type());
}

void CheckBlockSize(aclDataType x_acl_type, aclDataType scale_acl_type, int64_t block_size)
{
    if (scale_acl_type == ACL_FLOAT8_E4M3FN) {
        TORCH_CHECK(x_acl_type == ACL_FLOAT4_E2M1 && block_size == kNvFp4BlockSize,
                    "NVFP4 requires x=FLOAT4_E2M1 and block_size=16");
        return;
    }
    if (x_acl_type == ACL_FLOAT4_E2M1 || x_acl_type == ACL_FLOAT4_E1M2) {
        TORCH_CHECK(block_size == kMxBlockSize, "FLOAT4 x with FLOAT8_E8M0 scale requires block_size=32");
        return;
    }
    TORCH_CHECK(block_size == kMxBlockSize || block_size == kFp8BlockSize64,
                "FP8 x with FLOAT8_E8M0 scale requires block_size 32 or 64");
}

int64_t CeilDiv(int64_t value, int64_t factor) { return (value + factor - 1) / factor; }
} // namespace

at::Tensor anti_mx_quant(const at::Tensor& x, const at::Tensor& mxscale, int64_t axis, int64_t dst_type,
                         int64_t block_size, int64_t x_type)
{
    CheckNpuTensor(x, "x");
    CheckNpuTensor(mxscale, "mxscale");
    TORCH_CHECK(x.device() == mxscale.device(), "x and mxscale must be on the same device, but got ", x.device(),
                " and ", mxscale.device());
    TORCH_CHECK(x.dim() >= kMinXRank && x.dim() <= kMaxXRank, "x rank must be in [1, 7], but got ", x.dim());
    TORCH_CHECK(mxscale.dim() == x.dim() + 1, "mxscale rank must be x rank + 1, but got ", mxscale.dim());
    TORCH_CHECK(axis == -1 || axis == x.dim() - 1, "axis only supports -1 or rank(x)-1, but got ", axis);

    const aclDataType x_acl_type = GetXDataType(x, x_type);
    const aclDataType scale_acl_type = GetScaleDataType(mxscale, block_size);
    CheckBlockSize(x_acl_type, scale_acl_type, block_size);
    const at::ScalarType y_scalar_type = GetOutputScalarType(dst_type);

    const bool is_packed_fp4 = x_acl_type == ACL_FLOAT4_E2M1 || x_acl_type == ACL_FLOAT4_E1M2;
    const int64_t logical_last_dim = is_packed_fp4 ? x.size(-1) * kFp4PackFactor : x.size(-1);
    TORCH_CHECK(mxscale.size(-1) == kScaleAlign, "the last dim of mxscale must be 2, but got ", mxscale.size(-1));
    TORCH_CHECK(mxscale.size(-2) == CeilDiv(CeilDiv(logical_last_dim, block_size), kScaleAlign),
                "mxscale.shape[-2] must be ceil(ceil(x.shape[-1] / block_size) / 2), but got ", mxscale.size(-2));

    auto y_shape = op_infer::array_to_small_vector(x.sizes());
    y_shape.back() = logical_last_dim;
    at::Tensor y = at::empty(y_shape, x.options().dtype(y_scalar_type));

    TensorWrapper x_wrapper{x, x_acl_type};
    TensorWrapper scale_wrapper{mxscale, scale_acl_type};
    ACLNN_CMD(aclnnAntiMxQuantV2, x_wrapper, scale_wrapper, axis, dst_type, block_size, y);
    return y;
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("anti_mx_quant", &cann_ops_nn::quant::anti_mx_quant, "AntiMxQuant on NPU");
}
