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
#include "aclnn_quant_matmul_activation_quant_weight_nz.h"
#include "quant_matmul_activation_quant_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include <dlfcn.h>
#include "securec.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "quant_matmul_activation_quant.h"
#include "quant_matmul_common_check.h"
#include "util/math_util.h"

using namespace op;
using namespace QBMMActivationQuant;

namespace {
struct MatmulShapeInfo {
    int64_t mDim;
    int64_t kDim;
    int64_t nDim;
    int64_t yRefMDim;
    int64_t yRefNDim;
};

constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;

static aclnnStatus CheckParams(const QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params)
{
    OP_LOGD("QuantMatmulActivationQuantWeightNz does not check params now.");

    return ACLNN_SUCCESS;
}
static aclnnStatus PreProcessOriginalShape(
    const aclTensor* x1, const aclTensor* x1Scale, const aclTensor* x2Scale)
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

static inline bool MxScaleContiguousProcess(const aclTensor*& mxScaleTensor, aclOpExecutor* executor)
{
    if (mxScaleTensor == nullptr || mxScaleTensor->GetViewShape().GetDimNum() < MX_SCALE_MAX_DIM) {
        OP_LOGD("MX scale no need to do contiguous process.");
        return true;
    }
    auto transposeFlag = false;
    int64_t dimNum = mxScaleTensor->GetViewShape().GetDimNum();
    int64_t lastDim = mxScaleTensor->GetViewShape().GetDim(dimNum - 1);
    int64_t lastSecondDim = mxScaleTensor->GetViewShape().GetDim(dimNum - PENULTIMATE_DIM);
    int64_t lastThirdDim = mxScaleTensor->GetViewShape().GetDim(dimNum - 3);    // 3: 倒数第3维
    if (mxScaleTensor->GetViewStrides()[dimNum - 3] == lastDim &&   // 3: 倒数第3维
        mxScaleTensor->GetViewStrides()[dimNum - PENULTIMATE_DIM] == lastDim * lastThirdDim) {
        int64_t tmpNxD = lastDim * lastSecondDim * lastThirdDim;
        transposeFlag = true;
        // 4: batch维度从倒数第4维起
        for (int64_t batchDim = dimNum - 4; batchDim >= 0; batchDim--) {
            if (mxScaleTensor->GetViewStrides()[batchDim] != tmpNxD) {
                transposeFlag = false;
                break;
            }
            tmpNxD *= mxScaleTensor->GetViewShape().GetDim(batchDim);
        }
        if (lastSecondDim == 1 && lastThirdDim == 1) {
            transposeFlag = false;
        }
    }

    OP_LOGI("MxScaleContiguousProcess", 
        "transposeFlag: %s, shape: [%ld, %ld, %ld]",
        transposeFlag ? "true (CreateView)" : "false (Contiguous)",
        mxScaleTensor->GetViewShape().GetDim(0),
        mxScaleTensor->GetViewShape().GetDim(1),
        mxScaleTensor->GetViewShape().GetDim(2));

    if (transposeFlag) {
        op::Shape swapedShape = mxScaleTensor->GetViewShape();
        swapedShape.SetDim(dimNum - PENULTIMATE_DIM, lastThirdDim);
        swapedShape.SetDim(dimNum - 3, lastSecondDim);  // 3: 倒数第3维
        mxScaleTensor = executor->CreateView(mxScaleTensor, swapedShape, mxScaleTensor->GetViewOffset());
    } else {
        mxScaleTensor = l0op::Contiguous(mxScaleTensor, executor);
    }
    CHECK_RET(mxScaleTensor != nullptr, false);
    return true;
}

static void PrintTensorShapes(const aclTensor* tensor, const char* tensorName)
{
    if (tensor == nullptr) {
        OP_LOGD("PrintTensorShapes: tensor is nullptr");
        return;
    }
    
    // ViewShape
    auto viewShape = tensor->GetViewShape();
    std::string viewShapeStr = "[";
    for (size_t i = 0; i < viewShape.GetDimNum(); ++i) {
        viewShapeStr += std::to_string(viewShape.GetDim(i));
        if (i < viewShape.GetDimNum() - 1) viewShapeStr += ", ";
    }
    viewShapeStr += "]";
    OP_LOGD("PrintTensorShapes: %s ViewShape = %s", tensorName, viewShapeStr.c_str());
    
    // StorageShape
    auto storageShape = tensor->GetStorageShape();
    std::string storageShapeStr = "[";
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        storageShapeStr += std::to_string(storageShape.GetDim(i));
        if (i < storageShape.GetDimNum() - 1) storageShapeStr += ", ";
    }
    storageShapeStr += "]";
    OP_LOGD("PrintTensorShapes: %s StorageShape = %s", tensorName, storageShapeStr.c_str());
    
    // OriginalShape
    auto originalShape = tensor->GetOriginalShape();
    std::string originalShapeStr = "[";
    for (size_t i = 0; i < originalShape.GetDimNum(); ++i) {
        originalShapeStr += std::to_string(originalShape.GetDim(i));
        if (i < originalShape.GetDimNum() - 1) originalShapeStr += ", ";
    }
    originalShapeStr += "]";
    OP_LOGD("PrintTensorShapes: %s OriginalShape = %s", tensorName, originalShapeStr.c_str());

    // Format
    auto viewFormat = tensor->GetViewFormat();
    auto storageFormat = tensor->GetStorageFormat();
    auto originalFormat = tensor->GetOriginalFormat();
    OP_LOGD("PrintTensorShapes: %s ViewFormat = %d, StorageFormat = %d, OriginalFormat = %d", 
            tensorName, 
            static_cast<int32_t>(viewFormat),
            static_cast<int32_t>(storageFormat),
            static_cast<int32_t>(originalFormat));
}

static aclnnStatus aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSizeCommon(
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams& params, aclOpExecutor* executor)
{
    params.x2Scale = SetTensorToNDFormat(params.x2Scale);
    params.x1Scale = SetTensorToNDFormat(params.x1Scale);

    TensorContiguousProcess(params.x1, params.transposeX1, executor);
    MxScaleContiguousProcess(params.x1Scale, executor);
    MxScaleContiguousProcess(params.x2Scale, executor);

    // 设置x2的OriginalShape为它的ViewShape
    auto retNZProcess = WeightNZCaseProcess(params.x2, params.transposeX2, executor);
    CHECK_RET(retNZProcess == ACLNN_SUCCESS, retNZProcess);

    PrintTensorShapes(params.x2, "params.x2");

    // 固定写法，参数检查
    auto ret = CheckParams(params);
    CHECK_RET(ret == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    // Invoke l0 operator QuantMatmulActivationQuant for calculation.
    auto quantMatmulActivationQuantResults = l0op::QuantMatmulActivationQuant(
        params.x1, params.x2, params.x1Scale, params.x2Scale, params.bias, params.transposeX1, params.transposeX2,
        params.groupSize, params.activationType, params.quantMode, params.roundMode, params.scaleAlg, params.dstTypeMax, executor);
    
    auto yComputeOut = std::get<IDX_0>(quantMatmulActivationQuantResults);
    auto yScaleComputeOut = std::get<IDX_1>(quantMatmulActivationQuantResults);
        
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
aclnnStatus aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale, const aclTensor* x2Scale, const aclTensor* bias,
    aclTensor* y, aclTensor* yScale, bool transposeX1, bool transposeX2, int64_t groupSize, const char* activationType,
    const char* quantMode, const char* roundMode, int64_t scaleAlg, double dstTypeMax, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    QBMMActivationQuant::QuantMatmulActivationQuantWeightNzParams params{x1, x2, x1Scale, x2Scale, bias, y, yScale, transposeX1, transposeX2, groupSize, activationType, quantMode, roundMode, scaleAlg, dstTypeMax};

    L2_DFX_PHASE_1(
        aclnnQuantMatmulActivationQuantWeightNz,
        DFX_IN(
            x1, x2, x1Scale, x2Scale, bias, transposeX1, transposeX2, groupSize, activationType, quantMode, roundMode, scaleAlg,
            dstTypeMax),
        DFX_OUT(y, yScale));

    PrintTensorShapes(params.x2, "params.x2");

    // Step 1: 设置original_shape（必须在Contiguous之前）
    auto ret = PreProcessOriginalShape(params.x1, params.x1Scale, params.x2Scale);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 暂时先用x2的StorageShape，不执行GetWeightNzShape
    // op::Shape weightNzShape = GetWeightNzShape(x2, transposeX2, isA8W4Float(x1, x2));
    op::Shape weightNzShape = x2->GetStorageShape();
//     if (!CheckWeightNzStorageShape(weightNzShape, x2->GetStorageShape())) {
//       OP_LOGE(ACLNN_ERR_PARAM_INVALID,
//               "x2'format only support NZ, but now x2's format is not NZ(Ascend affinity format). \
// aclnnCalculateMatmulWeightSizeV2 and aclnnTransMatmulWeight can be used to convert the input format from ND to Ascend \
// affinity format.");
//       return ACLNN_ERR_PARAM_INVALID;
//     }

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    x2 = SetTensorToNZFormat(x2, weightNzShape, uniqueExecutor.get());
    params.x2 = x2;
    PrintTensorShapes(params.x2, "params.x2");
    PrintTensorShapes(x2, "x2");

    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    ret = aclnnQuantMatmulActivationQuantWeightNzGetWorkspaceSizeCommon(params, executorPtr);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    PrintTensorShapes(params.y, "params.y");
    PrintTensorShapes(params.yScale, "params.yScale");

    // Standard syntax, get the size of workspace needed during computation.
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQuantMatmulActivationQuantWeightNz(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQuantMatmulActivationQuantWeightNz);
    CHECK_COND(
        CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
        "This is an error in QuantMatmulActivationQuantWeightNz launch aicore.");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
