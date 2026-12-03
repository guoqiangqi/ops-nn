/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_gemm_symm.h"

#include <cstdint>
#include <cstring>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/muls.h"
#include "level0/zero_op.h"
#include "gemm_symm.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

using namespace op;

namespace {
constexpr float kDefaultScale = 1.0F;
constexpr size_t kMinRank = 2;
constexpr size_t kMaxRank = 6;
constexpr size_t kFullMaxRank = 3;

enum class SymmMode {
    FULL,    // Y = alpha * (A @ B) + beta * C, output symmetric [..., m, m].
    INPLACE, // C = alpha * (A_sym @ B) + beta * C, symmetric input, dense output.
};

const char* const kSymmTypeFull = "full";
const char* const kSymmTypeInplace = "inplace";
const char* const kFillModeFull = "full";
const char* const kFillModeUp = "up";
const char* const kFillModeLow = "low";
const char* const kSideLeft = "left";

struct GemmSymmParams {
    const aclTensor* a{nullptr};
    const aclTensor* b{nullptr};
    const aclTensor* c{nullptr};
    aclTensor* y{nullptr};
    const aclScalar* alphaOptional{nullptr};
    const aclScalar* betaOptional{nullptr};
    bool transposeA{false};
    bool transposeB{false};
    const char* symmType{nullptr};
    const char* fillMode{nullptr};
    const char* side{nullptr};
    int8_t cubeMathType{0};
};

float ReadScale(const aclScalar* scalar, float fallback) { return scalar == nullptr ? fallback : scalar->ToFloat(); }

const char* ResolveSymmType(const char* symmType) { return symmType == nullptr ? kSymmTypeFull : symmType; }

const char* ResolveFillMode(const char* fillMode) { return fillMode == nullptr ? kFillModeUp : fillMode; }

const char* ResolveSide(const char* side) { return side == nullptr ? kSideLeft : side; }

aclnnStatus ResolveMode(const GemmSymmParams& params, SymmMode& mode)
{
    const char* symmType = ResolveSymmType(params.symmType);
    if (std::strcmp(symmType, kSymmTypeFull) == 0) {
        mode = SymmMode::FULL;
        return ACLNN_SUCCESS;
    }
    if (std::strcmp(symmType, kSymmTypeInplace) == 0) {
        mode = SymmMode::INPLACE;
        return ACLNN_SUCCESS;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "symmType supports \"full\" and \"inplace\", got %s.", symmType);
    return ACLNN_ERR_PARAM_INVALID;
}

int64_t LogicalM(const aclTensor* tensor, bool transposed)
{
    const auto& shape = tensor->GetViewShape();
    const int64_t rank = shape.GetDimNum();
    return transposed ? shape.GetDim(rank - 1) : shape.GetDim(rank - 2);
}

int64_t LogicalK(const aclTensor* tensor, bool transposed)
{
    const auto& shape = tensor->GetViewShape();
    const int64_t rank = shape.GetDimNum();
    return transposed ? shape.GetDim(rank - 2) : shape.GetDim(rank - 1);
}

aclnnStatus CheckCommon(const GemmSymmParams& params)
{
    OP_CHECK_NULL(params.a, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(params.b, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(params.y, return ACLNN_ERR_PARAM_NULLPTR);
    const auto dtype = params.a->GetDataType();
    if ((dtype != DataType::DT_FLOAT16 && dtype != DataType::DT_BF16) || params.b->GetDataType() != dtype ||
        params.y->GetDataType() != dtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "GemmSymm supports float16 and bfloat16, and a, b, y must match.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t rank = params.a->GetViewShape().GetDimNum();
    if (rank < static_cast<int64_t>(kMinRank) || rank > static_cast<int64_t>(kMaxRank) ||
        params.b->GetViewShape().GetDimNum() != rank || params.y->GetViewShape().GetDimNum() != rank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "a, b and y must have the same rank within the range [2, 6].");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const float beta = ReadScale(params.betaOptional, kDefaultScale);
    if (beta != 0.0F && params.c == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "c is required when beta is not 0.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (params.c != nullptr && (params.c->GetDataType() != dtype || params.c->GetViewShape().GetDimNum() != rank)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "c must match a in dtype and rank.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.cubeMathType < 0 || params.cubeMathType > 4) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cubeMathType supports 0, 1, 2, 3 and 4.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "GemmSymm only supports Ascend950.");
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckFullParams(const GemmSymmParams& params)
{
    const int64_t rank = params.a->GetViewShape().GetDimNum();
    if (rank > static_cast<int64_t>(kFullMaxRank)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "symmType \"full\" supports rank 2 or 3 only, got %ld.", rank);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const char* fillMode = params.fillMode;
    if (fillMode != nullptr && std::strcmp(fillMode, kFillModeFull) != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "fillMode must be nullptr or \"full\" when symmType is \"full\".");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t m = LogicalM(params.a, params.transposeA);
    const int64_t k = LogicalK(params.a, params.transposeA);
    const int64_t batch = rank == 3 ? params.a->GetViewShape().GetDim(0) : 1;
    if (m <= 0 || m > INT32_MAX || k < 0 || k > INT32_MAX || batch < 0 || batch > INT32_MAX) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "m must be in [1, %d], k and batch must be in [0, %d], got m=%ld, k=%ld, batch=%ld.", INT32_MAX,
                INT32_MAX, m, k, batch);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (LogicalK(params.b, !params.transposeB) != k || LogicalM(params.b, !params.transposeB) != m ||
        LogicalM(params.y, false) != m || LogicalK(params.y, false) != m ||
        (rank == 3 && (params.b->GetViewShape().GetDim(0) != batch || params.y->GetViewShape().GetDim(0) != batch))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "b or y shape does not match a.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.c != nullptr && (LogicalM(params.c, false) != m || LogicalK(params.c, false) != m ||
                                (rank == 3 && params.c->GetViewShape().GetDim(0) != batch))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "c must be [..., m, m] and match the batch of a.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckInplaceParams(const GemmSymmParams& params)
{
    if (params.transposeA || params.transposeB) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "transpose is not supported when symmType is \"inplace\".");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const char* side = ResolveSide(params.side);
    if (std::strcmp(side, kSideLeft) != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "side supports \"left\" only for symmType \"inplace\", got %s.", side);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const char* fillMode = ResolveFillMode(params.fillMode);
    if (std::strcmp(fillMode, kFillModeUp) != 0 && std::strcmp(fillMode, kFillModeLow) != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "fillMode must be \"up\" or \"low\" when symmType is \"inplace\", got %s.",
                fillMode);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& aShape = params.a->GetViewShape();
    const auto& bShape = params.b->GetViewShape();
    const auto& yShape = params.y->GetViewShape();
    const int64_t rank = aShape.GetDimNum();
    const int64_t m = aShape.GetDim(rank - 2);
    const int64_t n = bShape.GetDim(rank - 1);
    if (aShape.GetDim(rank - 1) != m || bShape.GetDim(rank - 2) != m || yShape.GetDim(rank - 2) != m ||
        yShape.GetDim(rank - 1) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "symmType \"inplace\" requires a [..., m, m] and b/y [..., m, n], got m %ld, n %ld.", m, n);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (m < 0 || n < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the m/n axes must not be negative, got m %ld, n %ld.", m, n);
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (int64_t i = 0; i + static_cast<int64_t>(kMinRank) < rank; ++i) {
        if (bShape.GetDim(i) != aShape.GetDim(i) || yShape.GetDim(i) != aShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the leading axes of a, b and y must be the same.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (params.c != nullptr) {
        const auto& cShape = params.c->GetViewShape();
        if (cShape.GetDim(rank - 2) != m || cShape.GetDim(rank - 1) != n) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "c must be [..., m, n] when symmType is \"inplace\".");
            return ACLNN_ERR_PARAM_INVALID;
        }
        for (int64_t i = 0; i + static_cast<int64_t>(kMinRank) < rank; ++i) {
            if (cShape.GetDim(i) != aShape.GetDim(i)) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "the leading axes of c must match a.");
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(const GemmSymmParams& params, SymmMode& mode)
{
    auto ret = CheckCommon(params);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = ResolveMode(params, mode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    if (mode == SymmMode::FULL) {
        ret = CheckFullParams(params);
    } else {
        ret = CheckInplaceParams(params);
    }
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus BuildFullGraph(const GemmSymmParams& params, float alpha, float beta, aclOpExecutor* executor)
{
    auto aContig = l0op::Contiguous(params.a, executor);
    auto bContig = l0op::Contiguous(params.b, executor);
    CHECK_RET(aContig != nullptr && bContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* cContig = nullptr;
    if (params.c != nullptr) {
        cContig = l0op::Contiguous(params.c, executor);
        CHECK_RET(cContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto yContig = l0op::Contiguous(params.y, executor);
    CHECK_RET(yContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::GemmSymm(aContig, bContig, cContig, yContig, alpha, beta, params.transposeA, params.transposeB,
                                 "full", params.fillMode, params.side, params.cubeMathType, executor);
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result, params.y, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus BuildInplaceGraph(const GemmSymmParams& params, float alpha, float beta, aclOpExecutor* executor)
{
    auto aContig = l0op::Contiguous(params.a, executor);
    auto bContig = l0op::Contiguous(params.b, executor);
    CHECK_RET(aContig != nullptr && bContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* cContig = nullptr;
    if (params.c != nullptr) {
        cContig = l0op::Contiguous(params.c, executor);
        CHECK_RET(cContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto yContig = l0op::Contiguous(params.y, executor);
    CHECK_RET(yContig != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Empty tensor: the output [..., m, n] has no element, nothing to do.
    const auto& aShape = params.a->GetViewShape();
    const auto& bShape = params.b->GetViewShape();
    const int64_t rank = aShape.GetDimNum();
    const int64_t m = aShape.GetDim(rank - 2);
    const int64_t n = bShape.GetDim(rank - 1);
    int64_t batch = 1;
    for (int64_t i = 0; i + static_cast<int64_t>(kMinRank) < rank; ++i) {
        batch *= aShape.GetDim(i);
    }
    if (m == 0 || n == 0 || batch == 0) {
        return ACLNN_SUCCESS;
    }

    if (alpha == 0.0F) {
        // A_sym @ B is the zero matrix: the result is beta * C.
        if (beta != 0.0F) {
            auto scaled = l0op::Muls(cContig, beta, executor);
            CHECK_RET(scaled != nullptr, ACLNN_ERR_INNER_NULLPTR);
            CHECK_RET(l0op::ViewCopy(scaled, params.y, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            // beta == 0: C is not read (NaN/Inf in C must not propagate).
            auto zeros = l0op::ZerosLike(yContig, executor);
            CHECK_RET(zeros != nullptr, ACLNN_ERR_INNER_NULLPTR);
            CHECK_RET(l0op::ViewCopy(zeros, params.y, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        return ACLNN_SUCCESS;
    }

    auto inplaceResult = l0op::GemmSymm(aContig, bContig, cContig, yContig, alpha, beta, false, false, "inplace",
                                        ResolveFillMode(params.fillMode), ResolveSide(params.side), 0, executor);
    CHECK_RET(inplaceResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(inplaceResult, params.y, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus BuildGraph(const GemmSymmParams& params, aclOpExecutor* executor)
{
    SymmMode mode = SymmMode::FULL;
    auto ret = CheckParams(params, mode);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    const float alpha = ReadScale(params.alphaOptional, kDefaultScale);
    const float beta = ReadScale(params.betaOptional, kDefaultScale);
    if (mode == SymmMode::INPLACE) {
        return BuildInplaceGraph(params, alpha, beta, executor);
    }
    return BuildFullGraph(params, alpha, beta, executor);
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnGemmSymmGetWorkspaceSize(const aclTensor* a, const aclTensor* b, const aclTensor* c, aclTensor* y,
                                          const aclScalar* alphaOptional, const aclScalar* betaOptional,
                                          bool transposeA, bool transposeB, const char* symmType, const char* fillMode,
                                          const char* side, int8_t cubeMathType, uint64_t* workspaceSize,
                                          aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnGemmSymm, DFX_IN(a, b, c, alphaOptional, betaOptional, cubeMathType), DFX_OUT(y));
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = BuildGraph(GemmSymmParams{a, b, c, y, alphaOptional, betaOptional, transposeA, transposeB, symmType,
                                         fillMode, side, cubeMathType},
                          uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGemmSymm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGemmSymm);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
