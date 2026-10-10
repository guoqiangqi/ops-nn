/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_confidence_head_fused.h"
#include <limits>
#include "confidence_head_fused.h"
#include "level0/contiguous.h"
#include "level0/view_copy.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

using namespace op;

namespace {
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr int64_t MAX_DIM = std::numeric_limits<uint32_t>::max();

bool CheckTensor(const aclTensor* tensor, DataType dtype, size_t rank, const char* name)
{
    if (tensor->GetDataType() != dtype || tensor->GetViewShape().GetDimNum() != rank ||
        tensor->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s has an invalid dtype, rank or format.", name);
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        int64_t dim = tensor->GetViewShape().GetDim(i);
        if (dim < 0 || dim > MAX_DIM) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s dimensions must be in [0, UINT32_MAX].", name);
            return false;
        }
    }
    return true;
}

bool CheckOptionalScalar(const aclTensor* tensor, const char* name)
{
    return tensor == nullptr ||
           (CheckTensor(tensor, DataType::DT_FLOAT, 1, name) && tensor->GetViewShape().GetDim(0) == 1);
}

aclnnStatus CheckParams(const aclTensor* hidden, const aclTensor* weight, const aclTensor* markovEmb,
                        const aclTensor* temperature, const aclTensor* clampLow, const aclTensor* clampHigh,
                        const aclTensor* out)
{
    if (hidden == nullptr || weight == nullptr || out == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "hidden, weight and out must not be null.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    auto soc = GetCurrentPlatformInfo().GetSocVersion();
    if (soc != SocVersion::ASCEND950 && soc != SocVersion::ASCEND350) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ConfidenceHeadFused only supports Ascend950 and Ascend350.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckTensor(hidden, DataType::DT_BF16, MATRIX_DIM_NUM, "hidden") ||
        !CheckTensor(weight, DataType::DT_BF16, 1, "weight") || !CheckTensor(out, DataType::DT_FLOAT, 1, "out") ||
        (markovEmb != nullptr && !CheckTensor(markovEmb, DataType::DT_BF16, MATRIX_DIM_NUM, "markovEmb")) ||
        !CheckOptionalScalar(temperature, "temperature") || !CheckOptionalScalar(clampLow, "clampLow") ||
        !CheckOptionalScalar(clampHigh, "clampHigh")) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    int64_t n = hidden->GetViewShape().GetDim(0);
    int64_t kEmbed = hidden->GetViewShape().GetDim(1);
    int64_t kMarkov = markovEmb == nullptr ? 0 : markovEmb->GetViewShape().GetDim(1);
    if (kEmbed > MAX_DIM - kMarkov || weight->GetViewShape().GetDim(0) != kEmbed + kMarkov ||
        out->GetViewShape().GetDim(0) != n || (markovEmb != nullptr && markovEmb->GetViewShape().GetDim(0) != n)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Expected hidden[N,K1], markovEmb[N,K2], weight[K1+K2] and out[N].");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

const aclTensor* MakeContiguous(const aclTensor* input, aclOpExecutor* executor)
{
    // Empty reductions are consumed by the vector-only kernel path.
    return input == nullptr || input->IsEmpty() ? input : l0op::Contiguous(input, executor);
}
} // namespace

aclnnStatus aclnnConfidenceHeadFusedGetWorkspaceSize(const aclTensor* hidden, const aclTensor* weight,
                                                     const aclTensor* markovEmb, const aclTensor* temperature,
                                                     const aclTensor* clampLow, const aclTensor* clampHigh,
                                                     const aclTensor* out, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnConfidenceHeadFused, DFX_IN(hidden, weight, markovEmb, temperature, clampLow, clampHigh),
                   DFX_OUT(out));
    if (workspaceSize == nullptr || executor == nullptr) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto ret = CheckParams(hidden, weight, markovEmb, temperature, clampLow, clampHigh, out);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    if (out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    auto hiddenContiguous = MakeContiguous(hidden, uniqueExecutor.get());
    auto weightContiguous = MakeContiguous(weight, uniqueExecutor.get());
    auto markovContiguous = MakeContiguous(markovEmb, uniqueExecutor.get());
    auto temperatureContiguous = MakeContiguous(temperature, uniqueExecutor.get());
    auto lowContiguous = MakeContiguous(clampLow, uniqueExecutor.get());
    auto highContiguous = MakeContiguous(clampHigh, uniqueExecutor.get());
    if (hiddenContiguous == nullptr || weightContiguous == nullptr ||
        (markovEmb != nullptr && markovContiguous == nullptr) ||
        (temperature != nullptr && temperatureContiguous == nullptr) ||
        (clampLow != nullptr && lowContiguous == nullptr) || (clampHigh != nullptr && highContiguous == nullptr)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    auto result = l0op::ConfidenceHeadFused(hiddenContiguous, weightContiguous, markovContiguous, temperatureContiguous,
                                            lowContiguous, highContiguous, uniqueExecutor.get());
    if (result == nullptr || l0op::ViewCopy(result, out, uniqueExecutor.get()) == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnConfidenceHeadFused(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnConfidenceHeadFused);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
