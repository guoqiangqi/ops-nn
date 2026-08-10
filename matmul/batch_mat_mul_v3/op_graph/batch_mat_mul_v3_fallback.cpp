/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_mat_mul_v3_fallback.cpp
 * \brief
 */

#include <cstring>
#include <vector>
#include "op_fallback.h"

#ifdef __cplusplus
extern "C" {
#endif

namespace fallback {
using namespace ge;
using namespace gert;
constexpr size_t kBmmInputSelf = 0;
constexpr size_t kBmmInputMat2 = 1;
constexpr size_t kBmmInputBias = 2;
constexpr size_t kBmmOutput = 0;
constexpr size_t kBmmDimNum = 3;
constexpr size_t kMmDimNum = 2;
constexpr float kBetaValue = 1.0f;
constexpr float kAlphaValue = 1.0f;
constexpr int64_t OP_IMPL_MODE_ENABLE_HF32 = 0x40;

static aclTensor* ConvertMmType(const gert::Tensor* ge_tensor, bool transpose)
{
    if (ge_tensor == nullptr) {
        return nullptr;
    }
    auto gert_shape = ge_tensor->GetStorageShape();
    if (gert_shape.GetDimNum() <= 1) {
        return ConvertType(ge_tensor);
    }

    static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
    OP_CHECK_IF(aclCreateTensor == nullptr, OP_LOGE("aclnnfallback", "aclCreateTensor nullptr"), return nullptr);

    void* device_addr = (void*)ge_tensor->GetAddr();
    auto dataType = GetConvertType(ge_tensor);

    std::vector<int64_t> shape;
    for (size_t i = 0; i < gert_shape.GetDimNum(); ++i) {
        shape.push_back(gert_shape.GetDim(i));
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    auto viewShape = shape;
    if (transpose) {
        auto dimM = shape.size() - 2;
        auto dimN = shape.size() - 1;
        auto swap = strides[dimN];
        strides[dimN] = strides[dimM];
        strides[dimM] = swap;
        viewShape[dimN] = shape[dimM];
        viewShape[dimM] = shape[dimN];
    }

    aclTensor* out = aclCreateTensor(viewShape.data(), shape.size(), dataType, strides.data(), 0,
                                     aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), device_addr);
    OP_CHECK_IF(out == nullptr, OP_LOGE("aclnnfallback", "out nullptr"), return nullptr);
    return out;
}

static inline bool IsMatMulV3Hf32Enabled(OpExecuteContext* host_api_ctx)
{
    const char* nodeType = host_api_ctx->GetNodeType();
    if (nodeType != nullptr && strcmp(nodeType, "MatMulV3") == 0) {
        const auto attrs = host_api_ctx->GetAttrs();
        if (attrs == nullptr) {
            OP_LOGE("aclnnfallback", "Get attrs of MatMulV3 failed");
            return false;
        }
        const int64_t* opImplModePtr = attrs->GetAttrPointer<int64_t>(3);
        if (opImplModePtr == nullptr) {
            OP_LOGE("aclnnfallback", "Get opImplMode of MatMulV3 failed");
            return false;
        }
        int64_t opImplMode = *opImplModePtr;
        OP_LOGD("aclnnfallback", "MatMulV3 opImplMode: %ld", opImplMode);
        return (opImplMode & OP_IMPL_MODE_ENABLE_HF32) != 0;
    }
    return false;
}

static int8_t GetMathType(OpExecuteContext* host_api_ctx)
{
    const bool enableHf32ByOpImplMode = IsMatMulV3Hf32Enabled(host_api_ctx);
    const char* ge_allow_hf32 = host_api_ctx->GetAllowHf32();
    if (ge_allow_hf32 == nullptr) {
        OP_LOGE("aclnnfallback", "Get allow_hf32 failed");
        return enableHf32ByOpImplMode ? 3 : 1; // 3:USE_HF32 1:ALLOW_FP32_DOWN_PRECISION
    }
    const bool enableHf32ByGlobalOption = (strcmp(ge_allow_hf32, "01") == 0 || strcmp(ge_allow_hf32, "11") == 0);
    bool allowHf32 = enableHf32ByOpImplMode || enableHf32ByGlobalOption;

    int32_t precision_mode = host_api_ctx->GetPrecisionMode();
    bool allowFp32ToFp16 = (precision_mode == 1);

    uint8_t cubeMathTypeCode = (static_cast<uint8_t>(allowHf32) << 1) + static_cast<uint8_t>(allowFp32ToFp16);
    switch (cubeMathTypeCode) {
        case 0b00:
            return 0; // KEEP_DTYPE
        case 0b01:
            return 2; // USE_FP16
        case 0b10:
            return 3; // USE_HF32
        default:
            return 1; // ALLOW_FP32_DOWN_PRECISION
    }
}

static graphStatus BatchMatmulExecuteFunc(OpExecuteContext* host_api_ctx)
{
    OP_CHECK_IF(host_api_ctx == nullptr, OP_LOGE("aclnnfallback", "host_api_ctx is null"), return GRAPH_FAILED);

    auto self_ge = host_api_ctx->GetInputTensor(kBmmInputSelf);
    OP_CHECK_IF(self_ge == nullptr, OP_LOGE("aclnnfallback", "self_ge is null"), return GRAPH_FAILED);
    auto mat2_ge = host_api_ctx->GetInputTensor(kBmmInputMat2);
    OP_CHECK_IF(mat2_ge == nullptr, OP_LOGE("aclnnfallback", "mat2_ge is null"), return GRAPH_FAILED);
    auto bias_ge = host_api_ctx->GetOptionalInputTensor(kBmmInputBias);
    auto out_ge = host_api_ctx->GetOutputTensor(kBmmOutput);
    OP_CHECK_IF(out_ge == nullptr, OP_LOGE("aclnnfallback", "out_ge is null"), return GRAPH_FAILED);

    auto attrs = host_api_ctx->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE("aclnnfallback", "attrs is null"), return GRAPH_FAILED);
    auto transSelf = *(attrs->GetAttrPointer<bool>(0));
    auto transMat2 = *(attrs->GetAttrPointer<bool>(1));
    auto self_acl = ConvertMmType(self_ge, transSelf);
    OP_CHECK_IF(self_acl == nullptr, OP_LOGE("aclnnfallback", "self_acl is null"), return GRAPH_FAILED);
    auto mat2_acl = ConvertMmType(mat2_ge, transMat2);
    OP_CHECK_IF(mat2_acl == nullptr, OP_LOGE("aclnnfallback", "mat2_acl is null"), return GRAPH_FAILED);
    auto bias_acl = ConvertType(bias_ge);

    auto cubeMathType = GetMathType(host_api_ctx);
    size_t selfDimNum = self_ge->GetStorageShape().GetDimNum();
    size_t mat2DimNum = mat2_ge->GetStorageShape().GetDimNum();
    if (bias_acl != nullptr) {
        auto beta_acl = ConvertScalarType(kBetaValue);
        auto alpha_acl = ConvertScalarType(kAlphaValue);
        OP_CHECK_IF(beta_acl == nullptr, OP_LOGE("aclnnfallback", "beta_acl is null"), return GRAPH_FAILED);
        OP_CHECK_IF(alpha_acl == nullptr, OP_LOGE("aclnnfallback", "alpha_acl is null"), return GRAPH_FAILED);
        auto api_ret = GRAPH_FAILED;
        if (selfDimNum == kMmDimNum && mat2DimNum == kMmDimNum) {
            api_ret = EXEC_OPAPI_CMD(aclnnAddmm, bias_acl, self_acl, mat2_acl, beta_acl, alpha_acl, out_ge,
                                     cubeMathType);
            OP_CHECK_IF(api_ret != GRAPH_SUCCESS, OP_LOGE("aclnnfallback", "aclnnAddmm api_ret faild:%d", api_ret),
                        return GRAPH_FAILED);
        } else if (selfDimNum == kBmmDimNum && mat2DimNum == kBmmDimNum) {
            api_ret = EXEC_OPAPI_CMD(aclnnBaddbmm, bias_acl, self_acl, mat2_acl, beta_acl, alpha_acl, out_ge,
                                     cubeMathType);
            OP_CHECK_IF(api_ret != GRAPH_SUCCESS, OP_LOGE("aclnnfallback", "aclnnBaddbmm api_ret faild:%d", api_ret),
                        return GRAPH_FAILED);
        } else {
            OP_LOGE("aclnnfallback", "aclnn support 2 or 3 dim, but self:%zu, mat:%zu.", selfDimNum, mat2DimNum);
        }
        return api_ret;
    }
    if (selfDimNum == kBmmDimNum && mat2DimNum == kBmmDimNum) {
        auto api_ret = EXEC_OPAPI_CMD(aclnnBatchMatMul, self_acl, mat2_acl, out_ge, cubeMathType);
        OP_CHECK_IF(api_ret != GRAPH_SUCCESS, OP_LOGE("aclnnfallback", "aclnnMatmul api_ret faild:%d", api_ret),
                    return GRAPH_FAILED);
        return GRAPH_SUCCESS;
    }
    auto api_ret = EXEC_OPAPI_CMD(aclnnMatmul, self_acl, mat2_acl, out_ge, cubeMathType);
    OP_CHECK_IF(api_ret != GRAPH_SUCCESS, OP_LOGE("aclnnfallback", "aclnnBatchMatMul api_ret faild:%d", api_ret),
                return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

IMPL_OP(BatchMatMulV3).OpExecuteFunc(BatchMatmulExecuteFunc);

} // namespace fallback

#ifdef __cplusplus
}
#endif
