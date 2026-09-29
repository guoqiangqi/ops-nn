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
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_quant_matmul_situ_quant_weight_nz.h"
#include "quant_matmul_situ_quant_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include <dlfcn.h>
#include "securec.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/make_op_executor.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "quant_matmul_situ_quant.h"
#include "quant_matmul_situ_quant_check.h"
#include "util/math_util.h"

using namespace op;
using namespace QBMMSituQuant;
using Ops::NN::FormatString;
using Ops::NN::SwapLastTwoDimValue;

namespace {

constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr const char* API_NAME = "aclnnQuantMatmulSituQuantWeightNzGetWorkspaceSize";

static aclnnStatus PreProcessOriginalShape(const aclTensor* x1, const aclTensor* x1Scale, const aclTensor* x2Scale)
{
    // original shape must be set before contiguous
    if (x1 != nullptr) {
        x1->SetOriginalShape(x1->GetViewShape());
        OP_LOGD("x1 original shape set to view shape.");
    }

    if (x1Scale != nullptr) {
        x1Scale->SetOriginalShape(x1Scale->GetViewShape());
        OP_LOGD("x1Scale original shape set to view shape.");
    }

    if (x2Scale != nullptr) {
        x2Scale->SetOriginalShape(x2Scale->GetViewShape());
        OP_LOGD("x2Scale original shape set to view shape.");
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus aclnnQuantMatmulSituQuantWeightNzGetWorkspaceSizeCommon(
    QBMMSituQuant::QuantMatmulSituQuantWeightNzParams& params, aclOpExecutor* executor)
{
    auto x2ScaleNd = QuantMatmulSituQuantAclnnCheck::SetTensorToNDFormat(params.x2Scale);
    CHECK_RET(x2ScaleNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    params.x2Scale = x2ScaleNd;
    auto x1ScaleNd = QuantMatmulSituQuantAclnnCheck::SetTensorToNDFormat(params.x1Scale);
    CHECK_RET(x1ScaleNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    params.x1Scale = x1ScaleNd;

    if (params.bias != nullptr) {
        auto biasNd = QuantMatmulSituQuantAclnnCheck::SetTensorToNDFormat(params.bias);
        CHECK_RET(biasNd != nullptr, ACLNN_ERR_INNER_NULLPTR);
        params.bias = biasNd;
    }

    auto reformatedX1 = QuantMatmulSituQuantAclnnCheck::SetTensorToNDFormat(params.x1);
    CHECK_RET(reformatedX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    params.x1 = reformatedX1;
    CHECK_RET(QuantMatmulSituQuantAclnnCheck::TensorContiguousProcess(params.x1, params.transposeX1, executor),
              ACLNN_ERR_INNER_NULLPTR);
    if (params.bias != nullptr) {
        bool biasTransposeValue = false;
        CHECK_RET(
            QuantMatmulSituQuantAclnnCheck::TensorContiguousProcess(params.bias, biasTransposeValue, executor),
            ACLNN_ERR_INNER_NULLPTR);
    }
    CHECK_RET(MxScaleContiguousProcess(params.x1Scale, params.transposeX1, executor), ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(MxScaleContiguousProcess(params.x2Scale, params.transposeX2, executor), ACLNN_ERR_INNER_NULLPTR);

    // 设置x2的OriginalShape为它的ViewShape
    auto retNZProcess = QuantMatmulSituQuantAclnnCheck::WeightNZCaseProcess(params.x2, params.transposeX2,
                                                                                  executor);
    CHECK_RET(retNZProcess == ACLNN_SUCCESS, retNZProcess);

    GetTranspose(params, params.transposeX1, params.transposeX2);

    // Invoke l0 operator QuantMatmulSituQuant for calculation.
    auto quantMatmulSituQuantResults = l0op::QuantMatmulSituQuant(
        params.x1, params.x2, params.bias, params.x1Scale, params.x2Scale, params.transposeX1, params.transposeX2,
        params.groupSize, params.situType, params.activateLeft, params.beta, params.linearBeta, params.y_dtype,
        params.quantMode, params.roundMode, params.scaleAlg, params.dstTypeMax, executor);

    auto yComputeOut = std::get<IDX_0>(quantMatmulSituQuantResults);
    auto yScaleComputeOut = std::get<IDX_1>(quantMatmulSituQuantResults);

    // 校验输出不为空
    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(yScaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将结果拷贝到输出tensor
    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, params.y, executor);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyYScaleResult = l0op::ViewCopy(yScaleComputeOut, params.yScale, executor);
    CHECK_RET(viewCopyYScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif
aclnnStatus aclnnQuantMatmulSituQuantWeightNzGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1ScaleOptional, const aclTensor* x2Scale,
    const aclTensor* biasOptional, bool transposeX1, bool transposeX2, int64_t groupSize, const char* situType,
    bool activateLeft, double beta, double linearBeta, char* quantMode, char* roundMode, int64_t scaleAlg,
    double dstTypeMax, aclTensor* y,
    aclTensor* yScale,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnQuantMatmulSituQuantWeightNz,
                   DFX_IN(x1, x2, x1ScaleOptional, x2Scale, biasOptional, transposeX1, transposeX2, groupSize,
                          situType, activateLeft, beta, linearBeta, quantMode, roundMode, scaleAlg, dstTypeMax),
                   DFX_OUT(y, yScale));


    CHECK_RET(x1 != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    auto y_dtype = x1->GetDataType();
    QBMMSituQuant::QuantMatmulSituQuantWeightNzParams params{
        x1,          x2,        x1ScaleOptional, x2Scale, biasOptional, y,         yScale,   transposeX1,
        transposeX2, groupSize, situType,         activateLeft, beta,      linearBeta, y_dtype,   quantMode,
        roundMode,   scaleAlg,  dstTypeMax};

    CHECK_RET(CheckNotNull(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_NULLPTR);

    // 空tensor 处理
    if (params.x1->IsEmpty() || params.x2->IsEmpty() || (params.x1Scale != nullptr && params.x1Scale->IsEmpty()) ||
        (params.x2Scale != nullptr && params.x2Scale->IsEmpty()) ||
        (params.bias != nullptr && params.bias->IsEmpty()) || params.y->IsEmpty() || params.yScale->IsEmpty()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            API_NAME, "x1, x2, x1Scale, x2Scale, bias, y, yScale",
            Ops::NN::FormatString(
                "%s, %s, %s, %s, %s, %s, %s", op::ToString(x1->GetViewShape()).GetString(),
                op::ToString(x2->GetViewShape()).GetString(),
                params.x1Scale != nullptr ? op::ToString(params.x1Scale->GetViewShape()).GetString() : "null",
                op::ToString(x2Scale->GetViewShape()).GetString(),
                params.bias != nullptr ? op::ToString(params.bias->GetViewShape()).GetString() : "null",
                op::ToString(params.y->GetViewShape()).GetString(),
                op::ToString(params.yScale->GetViewShape()).GetString())
                .c_str(),
            Ops::NN::FormatString("The shapes of %s cannot be %s", "x1, x2, x1Scale, x2Scale, bias, y, yScale", "empty")
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Step 1: 设置original_shape（必须在Contiguous之前）
    aclnnStatus ret;
    ret = PreProcessOriginalShape(params.x1, params.x1Scale, params.x2Scale);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    CHECK_RET(x2 != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    params.transposeX2 = GetTransposeAttrValue(x2, transposeX2, false);

    op::Shape weightNzShape = QuantMatmulSituQuantAclnnCheck::GetWeightNzShape(x2, params.transposeX2);
    if (!QuantMatmulSituQuantAclnnCheck::CheckWeightNzStorageShape(weightNzShape, x2->GetStorageShape())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "x2'format only support NZ, but now x2's format is not NZ(Ascend affinity format). \
            aclnnCalculateMatmulWeightSizeV2 and aclnnTransMatmulWeight can be used to convert the input format from ND to Ascend \
            affinity format.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    auto executorPtr = uniqueExecutor.get();
    CHECK_RET(executorPtr != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    x2 = QuantMatmulSituQuantAclnnCheck::SetTensorToNZFormat(x2, weightNzShape, executorPtr);
    CHECK_RET(x2 != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    params.x2 = x2;

    ret = aclnnQuantMatmulSituQuantWeightNzGetWorkspaceSizeCommon(params, executorPtr);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Standard syntax, get the size of workspace needed during computation.
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQuantMatmulSituQuantWeightNz(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQuantMatmulSituQuantWeightNz);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in QuantMatmulSituQuantWeightNz launch aicore.");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
