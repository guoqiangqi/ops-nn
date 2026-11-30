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
#include "aclnnop/aclnn_anti_mx_quant.h"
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

constexpr int64_t kDstTypeFloat16 = 5;
constexpr int64_t kDstTypeFloat32 = 6;
constexpr int64_t kDstTypeBfloat16 = 15;

constexpr int64_t kSrcTypeFloat8E5m2 = 291;
constexpr int64_t kSrcTypeFloat8E4m3fn = 292;
constexpr int64_t kSrcTypeFloat4E2m1 = 296;
constexpr int64_t kSrcTypeFloat4E1m2 = 297;

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}

at::ScalarType GetOutputScalarType(int64_t dst_type)
{
    switch (dst_type) {
        case kDstTypeFloat16:
            return at::kHalf;
        case kDstTypeFloat32:
            return at::kFloat;
        case kDstTypeBfloat16:
            return at::kBFloat16;
        default:
            TORCH_CHECK(false, "dst_type must be 5 (float16), 6 (float32) or 15 (bfloat16), but got ", dst_type);
    }
}

aclDataType GetOutputAclType(int64_t dst_type)
{
    switch (dst_type) {
        case kDstTypeFloat16:
            return ACL_FLOAT16;
        case kDstTypeFloat32:
            return ACL_FLOAT;
        case kDstTypeBfloat16:
            return ACL_BF16;
        default:
            TORCH_CHECK(false, "dst_type must be 5 (float16), 6 (float32) or 15 (bfloat16), but got ", dst_type);
    }
}

bool IsFp4SrcType(int64_t src_type)
{
    return src_type == kSrcTypeFloat4E2m1 || src_type == kSrcTypeFloat4E1m2;
}

aclDataType GetXDataType(const at::Tensor& x, int64_t src_type)
{
    if (IsFp4SrcType(src_type)) {
        TORCH_CHECK(x.scalar_type() == at::kByte, "when src_type is float4, x dtype must be uint8, but got ",
                    x.scalar_type());
        TORCH_CHECK(x.is_contiguous(), "float4 x does not support non-contiguous tensor");
        return src_type == kSrcTypeFloat4E1m2 ? ACL_FLOAT4_E1M2 : ACL_FLOAT4_E2M1;
    }
    if (src_type == kSrcTypeFloat8E4m3fn) {
        TORCH_CHECK(x.scalar_type() == at::ScalarType::Float8_e4m3fn,
                    "for float8, x dtype must be same as src_type (float8_e4m3fn), but got ", x.scalar_type());
        return ACL_FLOAT8_E4M3FN;
    }
    if (src_type == kSrcTypeFloat8E5m2) {
        TORCH_CHECK(x.scalar_type() == at::ScalarType::Float8_e5m2,
                    "for float8, x dtype must be same as src_type (float8_e5m2), but got ", x.scalar_type());
        return ACL_FLOAT8_E5M2;
    }
    TORCH_CHECK(false, "src_type must be 291, 292, 296 or 297, but got ", src_type);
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

int64_t ResolveBlockSize(const at::Tensor& mxscale, const c10::optional<int64_t>& block_size)
{
    if (block_size.has_value()) {
        return block_size.value();
    }
    return mxscale.scalar_type() == at::ScalarType::Float8_e4m3fn ? kNvFp4BlockSize : kMxBlockSize;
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
                         int64_t src_type, const c10::optional<int64_t>& block_size)
{
    CheckNpuTensor(x, "x");
    CheckNpuTensor(mxscale, "mxscale");
    TORCH_CHECK(x.device() == mxscale.device(), "x and mxscale must be on the same device, but got ", x.device(),
                " and ", mxscale.device());
    TORCH_CHECK(x.dim() >= kMinXRank && x.dim() <= kMaxXRank, "x rank must be in [1, 7], but got ", x.dim());
    TORCH_CHECK(mxscale.dim() == x.dim() + 1, "mxscale rank must be x rank + 1, but got ", mxscale.dim());
    TORCH_CHECK(axis == -1 || axis == x.dim() - 1, "axis only supports -1 or rank(x)-1, but got ", axis);

    const aclDataType x_acl_type = GetXDataType(x, src_type);
    const int64_t effective_block_size = ResolveBlockSize(mxscale, block_size);
    const bool use_v2 = block_size.has_value();
    const aclDataType scale_acl_type = GetScaleDataType(mxscale, effective_block_size);
    CheckBlockSize(x_acl_type, scale_acl_type, effective_block_size);
    const at::ScalarType y_scalar_type = GetOutputScalarType(dst_type);
    const aclDataType y_acl_type = GetOutputAclType(dst_type);

    const bool is_packed_fp4 = IsFp4SrcType(src_type);
    const int64_t logical_last_dim = is_packed_fp4 ? x.size(-1) * kFp4PackFactor : x.size(-1);
    TORCH_CHECK(mxscale.size(-1) == kScaleAlign, "the last dim of mxscale must be 2, but got ", mxscale.size(-1));
    TORCH_CHECK(mxscale.size(-2) == CeilDiv(CeilDiv(logical_last_dim, effective_block_size), kScaleAlign),
                "mxscale.shape[-2] must be ceil(ceil(x.shape[-1] / block_size) / 2), but got ", mxscale.size(-2));

    auto y_shape = op_infer::array_to_small_vector(x.sizes());
    y_shape.back() = logical_last_dim;
    at::Tensor y = at::empty(y_shape, x.options().dtype(y_scalar_type));

    TensorWrapper x_wrapper{x, x_acl_type};
    TensorWrapper scale_wrapper{mxscale, scale_acl_type};
    static const bool v2_available = GetOpApiFuncAddr("aclnnAntiMxQuantV2") != nullptr;
    const int64_t v1_block_size = scale_acl_type == ACL_FLOAT8_E4M3FN ? kNvFp4BlockSize : kMxBlockSize;
    const bool v1_can_handle = effective_block_size == v1_block_size;
    if (use_v2 && v2_available) {
        ACLNN_CMD(aclnnAntiMxQuantV2, x_wrapper, scale_wrapper, axis, y_acl_type, effective_block_size, y);
    } else if (v1_can_handle) {
        ACLNN_CMD(aclnnAntiMxQuant, x_wrapper, scale_wrapper, axis, y_acl_type, y);
    } else {
        TORCH_CHECK(false, "aclnnAntiMxQuantV2 is required for block_size=", effective_block_size,
                    " with the current mxscale dtype");
    }
    return y;
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("anti_mx_quant", &cann_ops_nn::quant::anti_mx_quant, "AntiMxQuant on NPU");
}
