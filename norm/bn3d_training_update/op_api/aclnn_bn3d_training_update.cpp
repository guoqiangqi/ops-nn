/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_bn3d_training_update.cpp
 * \brief
 */
#include "aclnn_bn3d_training_update.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "bn3d_training_update.h"
#include "aclnn/aclnn_base.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif
namespace {
constexpr int IDX_Y = 0;
constexpr int IDX_MEAN_OUT = 1;
constexpr int IDX_VARIANCE_OUT = 2;
constexpr int IDX_BATCH_MEAN = 3;
constexpr int IDX_BATCH_VARIANCE = 4;

static inline bool CheckNotNull(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum,
                                const aclTensor* scale, const aclTensor* offset, const aclTensor* mean,
                                const aclTensor* variance, const aclTensor* yOut, const aclTensor* meanOutOut,
                                const aclTensor* varianceOutOut, const aclTensor* batchMeanOut,
                                const aclTensor* batchVarianceOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(sum, return false);
    OP_CHECK_NULL(squareSum, return false);
    OP_CHECK_NULL(scale, return false);
    OP_CHECK_NULL(offset, return false);
    OP_CHECK_NULL(mean, return false);
    OP_CHECK_NULL(variance, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(meanOutOut, return false);
    OP_CHECK_NULL(varianceOutOut, return false);
    OP_CHECK_NULL(batchMeanOut, return false);
    OP_CHECK_NULL(batchVarianceOut, return false);
    return true;
}
} // namespace

aclnnStatus aclnnBn3dTrainingUpdateGetWorkspaceSize(
    const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* scale,
    const aclTensor* offset, const aclTensor* mean, const aclTensor* variance, double factor, double epsilon,
    const aclTensor* yOut, const aclTensor* meanOutOut, const aclTensor* varianceOutOut,
    const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnBn3dTrainingUpdate,
                   DFX_IN(x, sum, squareSum, scale, offset, mean, variance, factor, epsilon),
                   DFX_OUT(yOut, meanOutOut, varianceOutOut, batchMeanOut, batchVarianceOut));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    CHECK_RET(CheckNotNull(x, sum, squareSum, scale, offset, mean, variance, yOut, meanOutOut, varianceOutOut,
                           batchMeanOut, batchVarianceOut),
              ACLNN_ERR_PARAM_NULLPTR);

    if (x->IsEmpty() || sum->IsEmpty() || squareSum->IsEmpty() || scale->IsEmpty() || offset->IsEmpty() ||
        mean->IsEmpty() || variance->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 将输入转换成连续的tensor
    auto xCont = l0op::Contiguous(x, uniqueExecutor.get());
    auto sumCont = l0op::Contiguous(sum, uniqueExecutor.get());
    auto squareSumCont = l0op::Contiguous(squareSum, uniqueExecutor.get());
    auto scaleCont = l0op::Contiguous(scale, uniqueExecutor.get());
    auto offsetCont = l0op::Contiguous(offset, uniqueExecutor.get());
    auto meanCont = l0op::Contiguous(mean, uniqueExecutor.get());
    auto varianceCont = l0op::Contiguous(variance, uniqueExecutor.get());
    CHECK_RET(xCont != nullptr && sumCont != nullptr && squareSumCont != nullptr && scaleCont != nullptr &&
                  offsetCont != nullptr && meanCont != nullptr && varianceCont != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    // 执行L0算子
    auto outs = l0op::Bn3dTrainingUpdate(xCont, sumCont, squareSumCont, scaleCont, offsetCont, meanCont,
                                         varianceCont, factor, epsilon, uniqueExecutor.get());
    CHECK_RET(outs[IDX_Y] != nullptr && outs[IDX_MEAN_OUT] != nullptr && outs[IDX_VARIANCE_OUT] != nullptr &&
                  outs[IDX_BATCH_MEAN] != nullptr && outs[IDX_BATCH_VARIANCE] != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    // 将计算结果拷贝到输出tensor上
    auto viewCopyYResult = l0op::ViewCopy(outs[IDX_Y], yOut, uniqueExecutor.get());
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyMeanResult = l0op::ViewCopy(outs[IDX_MEAN_OUT], meanOutOut, uniqueExecutor.get());
    CHECK_RET(viewCopyMeanResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyVarianceResult = l0op::ViewCopy(outs[IDX_VARIANCE_OUT], varianceOutOut, uniqueExecutor.get());
    CHECK_RET(viewCopyVarianceResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyBatchMeanResult = l0op::ViewCopy(outs[IDX_BATCH_MEAN], batchMeanOut, uniqueExecutor.get());
    CHECK_RET(viewCopyBatchMeanResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyBatchVarianceResult = l0op::ViewCopy(outs[IDX_BATCH_VARIANCE], batchVarianceOut,
                                                      uniqueExecutor.get());
    CHECK_RET(viewCopyBatchVarianceResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBn3dTrainingUpdate(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBn3dTrainingUpdate);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
