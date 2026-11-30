/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "inplace_cross_entropy_sum_exp_and_index_logit.h"
#include "aclnn_inplace_cross_entropy_sum_exp_and_index_logit.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

aclnnStatus InplaceCrossEntropySumExpAndIndexLogitCommonProcess(
    aclTensor* vocabParallelLogits, const aclTensor* target, const aclTensor* globalLogitsMax, int64_t vocabStartIndex,
    int64_t vocabEndIndex, const aclTensor* predictedLogits, const aclTensor* sumExpLogits,
    const aclTensor* targetOffset, const aclTensor* targetMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_COND(vocabParallelLogits != nullptr, ACLNN_ERR_PARAM_NULLPTR, "vocabParallelLogits is nullptr.");
    CHECK_COND(target != nullptr, ACLNN_ERR_PARAM_NULLPTR, "target is nullptr.");
    CHECK_COND(globalLogitsMax != nullptr, ACLNN_ERR_PARAM_NULLPTR, "globalLogitsMax is nullptr.");
    CHECK_COND(predictedLogits != nullptr, ACLNN_ERR_PARAM_NULLPTR, "predictedLogits is nullptr.");
    CHECK_COND(sumExpLogits != nullptr, ACLNN_ERR_PARAM_NULLPTR, "sumExpLogits is nullptr.");
    CHECK_COND(targetOffset != nullptr, ACLNN_ERR_PARAM_NULLPTR, "targetOffset is nullptr.");
    CHECK_COND(targetMask != nullptr, ACLNN_ERR_PARAM_NULLPTR, "targetMask is nullptr.");
    CHECK_COND(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR, "workspaceSize is nullptr.");
    CHECK_COND(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "executor is nullptr.");

    // 4 个出参的 shape 必须与 target 逐维一致（exp 不在其中，它是 logits 的原地写入）。
    //   出参容量不足时 kernel 仍按 target 元素数写回，会越界写相邻显存，必须在第一段拒绝。
    OP_CHECK_SHAPE_NOT_EQUAL(predictedLogits, target, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(sumExpLogits, target, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(targetOffset, target, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(targetMask, target, return ACLNN_ERR_PARAM_INVALID);

    // 4 个出参由 kernel 按连续 [N] 写回，非连续视图会写错位置（文档「非连续Tensor」列为不支持），第一段显式拒绝。
    //   vocabParallelLogits 不在其中：原地写入走 CreateView 保留 stride，支持非连续。
    CHECK_COND(IsContiguous(predictedLogits), ACLNN_ERR_PARAM_INVALID, "predictedLogits must be contiguous.");
    CHECK_COND(IsContiguous(sumExpLogits), ACLNN_ERR_PARAM_INVALID, "sumExpLogits must be contiguous.");
    CHECK_COND(IsContiguous(targetOffset), ACLNN_ERR_PARAM_INVALID, "targetOffset must be contiguous.");
    CHECK_COND(IsContiguous(targetMask), ACLNN_ERR_PARAM_INVALID, "targetMask must be contiguous.");

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // vocabParallelLogits：CreateView 零拷贝保留非连续 stride（不支持转连续，原地语义需要）
    aclTensor* logitsRef = uniqueExecutor->CreateView(
        vocabParallelLogits, vocabParallelLogits->GetViewShape(), vocabParallelLogits->GetStorageShape(),
        vocabParallelLogits->GetViewStrides(), vocabParallelLogits->GetViewOffset());
    CHECK_COND(logitsRef != nullptr, ACLNN_ERR_INNER_NULLPTR, "CreateView for vocabParallelLogits failed.");

    // target / globalLogitsMax 是只读小张量，直接转连续
    target = l0op::Contiguous(target, uniqueExecutor.get());
    CHECK_COND(target != nullptr, ACLNN_ERR_INNER_NULLPTR, "Contiguous target failed.");

    globalLogitsMax = l0op::Contiguous(globalLogitsMax, uniqueExecutor.get());
    CHECK_COND(globalLogitsMax != nullptr, ACLNN_ERR_INNER_NULLPTR, "Contiguous globalLogitsMax failed.");

    // 输出（predicted / sum_exp / offset / mask）由调用方分配，连续性已在上方校验；
    // exp 不单独分配 —— 它被折叠成 logitsRef 本身（in-place 输出）
    bool ok = l0op::InplaceCrossEntropySumExpAndIndexLogit(logitsRef, target, globalLogitsMax, vocabStartIndex,
                                                           vocabEndIndex, predictedLogits, sumExpLogits, targetOffset,
                                                           targetMask, uniqueExecutor.get());
    // l0op 内部 AddToLauncherList 失败即 tiling 阶段校验不过，对外返回 tiling 专用码而非泛化的 INNER
    CHECK_RET(ok, ACLNN_ERR_INNER_TILING_ERROR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
    aclTensor* vocabParallelLogits, const aclTensor* target, const aclTensor* globalLogitsMax, int64_t vocabStartIndex,
    int64_t vocabEndIndex, const aclTensor* predictedLogits, const aclTensor* sumExpLogits,
    const aclTensor* targetOffset, const aclTensor* targetMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInplaceCrossEntropySumExpAndIndexLogit,
                   DFX_IN(vocabParallelLogits, target, globalLogitsMax, vocabStartIndex, vocabEndIndex),
                   DFX_OUT(predictedLogits, sumExpLogits, targetOffset, targetMask));
    return InplaceCrossEntropySumExpAndIndexLogitCommonProcess(
        vocabParallelLogits, target, globalLogitsMax, vocabStartIndex, vocabEndIndex, predictedLogits, sumExpLogits,
        targetOffset, targetMask, workspaceSize, executor);
}

aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogit(void* workspace, uint64_t workspaceSize,
                                                        aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceCrossEntropySumExpAndIndexLogit);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
