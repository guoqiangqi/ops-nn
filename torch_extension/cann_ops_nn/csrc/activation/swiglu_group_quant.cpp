/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace activation {
namespace {

constexpr int64_t DT_HIFLOAT8 = 34;
constexpr int64_t DT_FLOAT8_E5M2 = 35;
constexpr int64_t DT_FLOAT8_E4M3FN = 36;
constexpr int64_t DT_FLOAT8_E8M0 = 37;
constexpr int64_t DT_FLOAT4_E2M1 = 40;
constexpr int64_t DT_FLOAT4_E1M2 = 41;
constexpr int64_t BLOCK_QUANT = 0;
constexpr int64_t MX_QUANT = 1;
constexpr int64_t HIFP8_DYNAMIC_QUANT = 3;
constexpr int64_t BLOCK_SIZE = 128;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t FP4_PACK_NUM = 2;

bool IsFp4Type(int64_t dstType)
{
    return dstType == DT_FLOAT4_E2M1 || dstType == DT_FLOAT4_E1M2;
}

int64_t GetEffectiveDstType(int64_t dstType, int64_t quantMode)
{
    return quantMode == HIFP8_DYNAMIC_QUANT ? DT_HIFLOAT8 : dstType;
}

aclDataType ToAclDataType(int64_t dstType)
{
    switch (dstType) {
        case DT_HIFLOAT8:
            return ACL_HIFLOAT8;
        case DT_FLOAT8_E5M2:
            return ACL_FLOAT8_E5M2;
        case DT_FLOAT8_E4M3FN:
            return ACL_FLOAT8_E4M3FN;
        case DT_FLOAT4_E2M1:
            return ACL_FLOAT4_E2M1;
        case DT_FLOAT4_E1M2:
            return ACL_FLOAT4_E1M2;
        default:
            TORCH_CHECK(false, "unsupported dst_type: ", dstType);
    }
}

at::ScalarType OutputScalarType(int64_t dstType)
{
    switch (dstType) {
        case DT_FLOAT8_E5M2:
            return at::ScalarType::Float8_e5m2;
        case DT_FLOAT8_E4M3FN:
            return at::ScalarType::Float8_e4m3fn;
        case DT_HIFLOAT8:
        case DT_FLOAT4_E2M1:
        case DT_FLOAT4_E1M2:
            return at::ScalarType::Byte;
        default:
            TORCH_CHECK(false, "unsupported dst_type: ", dstType);
    }
}

std::vector<int64_t> GetYShape(const at::Tensor& x, int64_t dstType)
{
    TORCH_CHECK(x.dim() > 0, "x rank should be greater than 0.");
    TORCH_CHECK(x.size(-1) >= 256 && x.size(-1) % 256 == 0,
                "x last dim should be greater than or equal to 256 and divisible by 256.");
    std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end());
    const int64_t swigluLastDim = shape.back() / 2;
    shape.back() = IsFp4Type(dstType) ? (swigluLastDim + FP4_PACK_NUM - 1) / FP4_PACK_NUM : swigluLastDim;
    return shape;
}

std::vector<int64_t> GetYOriginShape(const at::Tensor& x)
{
    std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end());
    shape.back() /= 2;
    return shape;
}

std::vector<int64_t> GetYScaleShape(
    const at::Tensor& x, const c10::optional<at::Tensor>& groupIndex, int64_t quantMode)
{
    const int64_t swigluLastDim = x.size(-1) / 2;
    if (quantMode == HIFP8_DYNAMIC_QUANT) {
        return {groupIndex.has_value() ? groupIndex.value().size(0) : 1};
    }

    std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end() - 1);
    if (quantMode == MX_QUANT) {
        const int64_t scaleCol = (swigluLastDim + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE;
        shape.push_back((scaleCol + 1) / 2);
        shape.push_back(2);
    } else {
        shape.push_back((swigluLastDim + BLOCK_SIZE - 1) / BLOCK_SIZE);
    }
    return shape;
}

void CheckAttrs(int64_t dstType, int64_t quantMode, int64_t blockSize, bool roundScale, bool outputOrigin)
{
    TORCH_CHECK(!outputOrigin, "output_origin must be false.");
    TORCH_CHECK(dstType == DT_HIFLOAT8 || dstType == DT_FLOAT8_E5M2 || dstType == DT_FLOAT8_E4M3FN ||
                    dstType == DT_FLOAT4_E2M1 || dstType == DT_FLOAT4_E1M2,
                "unsupported dst_type: ", dstType);
    TORCH_CHECK(quantMode == BLOCK_QUANT || quantMode == MX_QUANT || quantMode == HIFP8_DYNAMIC_QUANT,
                "unsupported quant_mode: ", quantMode);
    TORCH_CHECK(quantMode != HIFP8_DYNAMIC_QUANT || dstType == DT_HIFLOAT8 || dstType == DT_FLOAT8_E5M2 ||
                    dstType == DT_FLOAT8_E4M3FN,
                "quant_mode=3 only supports HIFLOAT8 or FP8 dst_type.");
    TORCH_CHECK(!IsFp4Type(dstType) || quantMode == MX_QUANT, "FP4 dst_type requires quant_mode=1.");
    TORCH_CHECK(quantMode != MX_QUANT || roundScale, "round_scale should be true when quant_mode=1.");
    if (quantMode == BLOCK_QUANT) {
        TORCH_CHECK(blockSize == 0 || blockSize == BLOCK_SIZE, "block_size should be 0 or 128 when quant_mode=0.");
    } else if (quantMode == MX_QUANT) {
        TORCH_CHECK(blockSize == 0 || blockSize == MX_BLOCK_SIZE, "block_size should be 0 or 32 when quant_mode=1.");
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> SwigluGroupQuant(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& groupIndex,
    const c10::optional<at::Tensor>& scale,
    int64_t dstType,
    int64_t quantMode,
    int64_t blockSize,
    bool roundScale,
    double clampLimit,
    double dstTypeMax,
    bool outputOrigin)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on NPU device.");
    CheckAttrs(dstType, quantMode, blockSize, roundScale, outputOrigin);
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
                "x dtype should be float16, bfloat16 or float32.");
    if (weight.has_value()) {
        TORCH_CHECK(weight.value().scalar_type() == at::kFloat, "weight dtype should be float32.");
    }
    if (groupIndex.has_value()) {
        TORCH_CHECK(groupIndex.value().scalar_type() == at::kLong, "group_index dtype should be int64.");
    }
    if (scale.has_value()) {
        TORCH_CHECK(scale.value().scalar_type() == at::kFloat, "scale dtype should be float32.");
    }

    const int64_t effectiveDstType = GetEffectiveDstType(dstType, quantMode);
    auto y = at::empty(GetYShape(x, effectiveDstType), x.options().dtype(OutputScalarType(effectiveDstType)));
    auto yScaleDtype = (quantMode == MX_QUANT) ? at::ScalarType::Float8_e8m0fnu : at::ScalarType::Float;
    auto yScale = at::empty(GetYScaleShape(x, groupIndex, quantMode), x.options().dtype(yScaleDtype));
    auto yOrigin = at::empty(GetYOriginShape(x), x.options());

    TensorWrapper yWrapper{y, ToAclDataType(effectiveDstType)};
    TensorWrapper yScaleWrapper{yScale, quantMode == MX_QUANT ? ACL_FLOAT8_E8M0 : ACL_FLOAT};
    ACLNN_CMD(aclnnSwigluGroupQuant, x, weight, groupIndex, scale, dstType, quantMode, blockSize, roundScale,
              clampLimit, dstTypeMax, outputOrigin, yWrapper, yScaleWrapper, yOrigin);
    return std::make_tuple(y, yScale);
}

}  // namespace activation
}  // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_quant", &cann_ops_nn::activation::SwigluGroupQuant, "SwigluGroupQuant on NPU");
}
