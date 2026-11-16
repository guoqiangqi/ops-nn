/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_top_k_top_p_sample.h"
#include "log/log.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

using namespace op;

namespace {
OP_TYPE_REGISTER(TopKTopPSample);

constexpr char OP_NAME[] = "aclnnTopKTopPSample";
constexpr int64_t MAX_VOCAB_SIZE = 1 << 20;
const std::initializer_list<DataType> LOGITS_DTYPES = {DataType::DT_FLOAT16, DataType::DT_BF16};

bool CheckShape(const aclTensor* tensor, const char* name, const Shape& expected)
{
    if (tensor->GetViewShape() == expected) {
        return true;
    }
    OP_LOGE_FOR_INVALID_SHAPE(OP_NAME, name, ToString(tensor->GetViewShape()).GetString(),
                              ToString(expected).GetString());
    return false;
}

aclnnStatus CheckParams(const aclTensor* logits, const aclTensor* topK, const aclTensor* topP, const aclTensor* q,
                        const aclTensor* logitsSelectIdx, const aclTensor* logitsTopKPSelect)
{
    OP_CHECK_NULL(logits, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(topK, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(topP, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(logitsSelectIdx, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(logitsTopKPSelect, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_DTYPE_NOT_SUPPORT(logits, LOGITS_DTYPES, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(topK, DataType::DT_INT32, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(topP, logits->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(logitsSelectIdx, DataType::DT_INT64, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(logitsTopKPSelect, DataType::DT_FLOAT, return ACLNN_ERR_PARAM_INVALID);

    const auto& logitsShape = logits->GetViewShape();
    if (logitsShape.GetDimNum() != 2 || logitsShape.GetDim(0) <= 0 || logitsShape.GetDim(1) <= 0 ||
        logitsShape.GetDim(1) > MAX_VOCAB_SIZE) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(OP_NAME, "logits", ToString(logitsShape).GetString(),
                                              "expected [batch, vocab] with batch > 0 and 0 < vocab <= 1048576");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (q != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(q, DataType::DT_FLOAT, return ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckShape(q, "q", logitsShape), ACLNN_ERR_PARAM_INVALID);
    }

    const Shape batchShape{logitsShape.GetDim(0)};
    CHECK_RET(CheckShape(topK, "topK", batchShape), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(topP, "topP", batchShape), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(logitsSelectIdx, "logitsSelectIdx", batchShape), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(logitsTopKPSelect, "logitsTopKPSelect", logitsShape), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
aclnnStatus LaunchTopKTopPSample(const aclTensor* logits, const aclTensor* topK, const aclTensor* topP,
                                 const aclTensor* q, float eps, bool isNeedLogits, int64_t topKGuess,
                                 const aclTensor* logitsSelectIdx, const aclTensor* logitsTopKPSelect,
                                 aclOpExecutor* executor)
{
    return ADD_TO_LAUNCHER_LIST_AICORE(TopKTopPSample, OP_INPUT(logits, topK, topP, q),
                                       OP_OUTPUT(logitsSelectIdx, logitsTopKPSelect),
                                       OP_ATTR(eps, isNeedLogits, topKGuess));
}
} // namespace

aclnnStatus aclnnTopKTopPSampleGetWorkspaceSize(const aclTensor* logits, const aclTensor* topK, const aclTensor* topP,
                                                const aclTensor* q, double eps, bool isNeedLogits, int64_t topKGuess,
                                                const aclTensor* logitsSelectIdx, const aclTensor* logitsTopKPSelect,
                                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnTopKTopPSample, DFX_IN(logits, topK, topP, q, eps, isNeedLogits, topKGuess),
                   DFX_OUT(logitsSelectIdx, logitsTopKPSelect));

    auto ret = CheckParams(logits, topK, topP, q, logitsSelectIdx, logitsTopKPSelect);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto opExecutor = uniqueExecutor.get();
    const auto logitsContiguous = l0op::Contiguous(logits, opExecutor);
    const auto topKContiguous = l0op::Contiguous(topK, opExecutor);
    const auto topPContiguous = l0op::Contiguous(topP, opExecutor);
    const auto qContiguous = q == nullptr ? nullptr : l0op::Contiguous(q, opExecutor);
    CHECK_RET(logitsContiguous != nullptr && topKContiguous != nullptr && topPContiguous != nullptr &&
                  (q == nullptr || qContiguous != nullptr),
              ACLNN_ERR_INNER_NULLPTR);

    ret = LaunchTopKTopPSample(logitsContiguous, topKContiguous, topPContiguous, qContiguous, static_cast<float>(eps),
                               isNeedLogits, topKGuess, logitsSelectIdx, logitsTopKPSelect, opExecutor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnTopKTopPSample(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnTopKTopPSample);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
