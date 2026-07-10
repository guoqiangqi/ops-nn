/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_embedding_dense_grad.cpp
 * @brief Hand-written ACLNN L2 for EmbeddingDenseGrad.
 *
 * Why this file exists (do not delete it and fall back to the autogen'd L2):
 * the kernel accumulates into `out` with SetAtomicAdd and never clears it. It used to rely on
 * the MemSet that the framework injects for `Output("out").InitValue(0)` + `SetNeedAtomic(true)`.
 * On the autogen'd L2 path that MemSet's length is pinned to the out size of the *first* call in
 * the process, so a later, larger `out` keeps caller residue and the atomic-add accumulates onto
 * garbage. Here we zero `out` explicitly before launching, exactly as the upstream reference
 * implementation index/embedding_dense_grad_v2 does.
 */

#include "aclnn_embedding_dense_grad.h"
#include "embedding_dense_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "level0/zero_op.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> GRAD_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> INDICES_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT32};

static aclnnStatus CheckParams(const aclTensor* grad, const aclTensor* sortIndices, const aclTensor* out,
                               int64_t numWeights)
{
    OP_CHECK_NULL(grad, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(sortIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK_DTYPE_NOT_SUPPORT(grad, GRAD_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(sortIndices, INDICES_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, GRAD_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(numWeights > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "numWeights must be positive, got %ld.", numWeights),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnEmbeddingDenseGradGetWorkspaceSize(const aclTensor* grad, const aclTensor* sortIndices,
                                                    int64_t numWeights, int64_t paddingIdx, bool scaleGradByFreq,
                                                    const aclTensor* out, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnEmbeddingDenseGrad, DFX_IN(grad, sortIndices, numWeights, paddingIdx, scaleGradByFreq),
                   DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(grad, sortIndices, out, numWeights);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Empty input: gradient of an empty batch is an all-zero table.
    if (grad->IsEmpty() || sortIndices->IsEmpty()) {
        auto zeroOut = l0op::ZerosLike(out, uniqueExecutor.get());
        CHECK_RET(zeroOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto emptyViewCopy = l0op::ViewCopy(zeroOut, out, uniqueExecutor.get());
        CHECK_RET(emptyViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto indicesContiguous = l0op::Contiguous(sortIndices, uniqueExecutor.get());
    CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // The kernel only atomic-adds into rows that `sortIndices` hits, so every element of the
    // accumulation buffer must already be zero. Zeroing it here — rather than leaning on the
    // framework-injected MemSet — is what keeps a second, larger call in the same process correct.
    auto zeroOut = l0op::ZerosLike(out, uniqueExecutor.get());
    CHECK_RET(zeroOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::EmbeddingDenseGradAiCore(gradContiguous, indicesContiguous, zeroOut, numWeights, paddingIdx,
                                                 scaleGradByFreq, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnEmbeddingDenseGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnEmbeddingDenseGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
