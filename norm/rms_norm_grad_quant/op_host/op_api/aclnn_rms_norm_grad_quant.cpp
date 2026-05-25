/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"

#include "rms_norm_grad_quant.h"
#include "aclnn_rms_norm_grad_quant.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace RmsNormGradQuantACLNN {
constexpr int32_t IDX_DX = 0;
constexpr int32_t IDX_DGAMMA = 1;
constexpr size_t MIN_DIM_DY = 2;
constexpr size_t MAX_DIM_DY = 8;
constexpr size_t MIN_DIM_GAMMA = 1;
constexpr size_t MAX_DIM_GAMMA = 7;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DY_X = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_RSTD = {op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_GAMMA = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_SCALES_X = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_ZERO_POINT_X = {op::DataType::DT_INT32};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DX_NO_QUANT = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DX_QUANT = {
    op::DataType::DT_HIFLOAT8, op::DataType::DT_INT8};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DGAMMA = {op::DataType::DT_FLOAT};

static bool CheckNotNull(
    const aclTensor* dy, const aclTensor* x, const aclTensor* rstd, const aclTensor* gamma,
    const aclTensor* dxOut, const aclTensor* dgammaOut)
{
    OP_CHECK_NULL(dy, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(rstd, return false);
    OP_CHECK_NULL(gamma, return false);
    OP_CHECK_NULL(dxOut, return false);
    OP_CHECK_NULL(dgammaOut, return false);
    return true;
}

static bool CheckDtypeValid(
    const aclTensor* dy, const aclTensor* x, const aclTensor* rstd, const aclTensor* gamma,
    const aclTensor* scalesXOptional, const aclTensor* zeroPointXOptional,
    const aclTensor* dxOut, const aclTensor* dgammaOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(dy, DTYPE_SUPPORT_LIST_DY_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST_DY_X, return false);
    OP_CHECK_DTYPE_NOT_SAME(dy, x, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(rstd, DTYPE_SUPPORT_LIST_RSTD, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, DTYPE_SUPPORT_LIST_GAMMA, return false);

    if (scalesXOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scalesXOptional, DTYPE_SUPPORT_LIST_SCALES_X, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(dxOut, DTYPE_SUPPORT_LIST_DX_QUANT, return false);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(dxOut, DTYPE_SUPPORT_LIST_DX_NO_QUANT, return false);
    }

    if (zeroPointXOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPointXOptional, DTYPE_SUPPORT_LIST_ZERO_POINT_X, return false);
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(dgammaOut, DTYPE_SUPPORT_LIST_DGAMMA, return false);
    return true;
}

static bool CheckShapeDim(
    const aclTensor* dy, const aclTensor* x, const aclTensor* rstd, const aclTensor* gamma,
    const aclTensor* scalesXOptional, const aclTensor* zeroPointXOptional,
    const aclTensor* dxOut, const aclTensor* dgammaOut)
{
    // dy/x: 2-8 dims
    OP_CHECK_MAX_DIM(dy, MAX_DIM_DY, return false);
    OP_CHECK_MIN_DIM(dy, MIN_DIM_DY, return false);
    OP_CHECK_MAX_DIM(x, MAX_DIM_DY, return false);
    OP_CHECK_MIN_DIM(x, MIN_DIM_DY, return false);

    // rstd/gamma: 1-7 dims
    OP_CHECK_MAX_DIM(rstd, MAX_DIM_GAMMA, return false);
    OP_CHECK_MIN_DIM(rstd, MIN_DIM_GAMMA, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_DIM_GAMMA, return false);
    OP_CHECK_MIN_DIM(gamma, MIN_DIM_GAMMA, return false);

    // dxOut shape = dy shape
    OP_CHECK_MAX_DIM(dxOut, MAX_DIM_DY, return false);
    OP_CHECK_MIN_DIM(dxOut, MIN_DIM_DY, return false);

    // dgammaOut shape = gamma shape
    OP_CHECK_MAX_DIM(dgammaOut, MAX_DIM_GAMMA, return false);
    OP_CHECK_MIN_DIM(dgammaOut, MIN_DIM_GAMMA, return false);

    // dy and x shapes must be equal
    OP_CHECK_SHAPE_NOT_EQUAL(dy, x, return false);

    // optional inputs: scalesX/zeroPointX shape = [1]
    if (scalesXOptional != nullptr) {
        OP_CHECK(
            scalesXOptional->GetViewShape().GetDimNum() == 1 && scalesXOptional->GetViewShape().GetDim(0) == 1,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The shape of scalesX should be [1]."),
            return false);
    }
    if (zeroPointXOptional != nullptr) {
        OP_CHECK(
            zeroPointXOptional->GetViewShape().GetDimNum() == 1 && zeroPointXOptional->GetViewShape().GetDim(0) == 1,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The shape of zeroPointX should be [1]."),
            return false);
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* dy, const aclTensor* x, const aclTensor* rstd, const aclTensor* gamma,
    const aclTensor* scalesXOptional, const aclTensor* zeroPointXOptional,
    const aclTensor* dxOut, const aclTensor* dgammaOut)
{
    CHECK_RET(CheckNotNull(dy, x, rstd, gamma, dxOut, dgammaOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(
        CheckDtypeValid(dy, x, rstd, gamma, scalesXOptional, zeroPointXOptional, dxOut, dgammaOut),
        ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
        CheckShapeDim(dy, x, rstd, gamma, scalesXOptional, zeroPointXOptional, dxOut, dgammaOut),
        ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace RmsNormGradQuantACLNN

static const aclTensor* GetTensorContiguous(const aclTensor* opt, aclOpExecutor* executor)
{
    if (opt == nullptr) {
        return nullptr;
    }
    return l0op::Contiguous(opt, executor);
}

aclnnStatus aclnnRmsNormGradQuantGetWorkspaceSize(
    const aclTensor* dy, const aclTensor* x, const aclTensor* rstd, const aclTensor* gamma,
    const aclTensor* scalesXOptional, const aclTensor* zeroPointXOptional,
    char* quantMode, bool divMode, int64_t dstType,
    const aclTensor* dxOut, const aclTensor* dgammaOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    OP_LOGD("Enter aclnnRmsNormGradQuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(
        aclnnRmsNormGradQuant,
        DFX_IN(dy, x, rstd, gamma, scalesXOptional, zeroPointXOptional, quantMode, divMode, dstType),
        DFX_OUT(dxOut, dgammaOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = RmsNormGradQuantACLNN::CheckParams(
        dy, x, rstd, gamma, scalesXOptional, zeroPointXOptional, dxOut, dgammaOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // a = 0, r != 0 时下放到算子进行计算，其他情况aclnn直接处理
    auto gammaShape = gamma->GetViewShape();
    auto gammaDimNum = gamma->GetViewShape().GetDimNum();
    for (int64_t i = 0; i < static_cast<int64_t>(gammaDimNum); ++i) {
        if (gammaShape.GetDim(i) == 0) {
            OP_LOGW("Got empty tensor in aclnnAddRmsNormDynamicMxQuant!");
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    }

    // Convert inputs to contiguous
    auto dyCont = l0op::Contiguous(dy, uniqueExecutor.get());
    auto xCont = l0op::Contiguous(x, uniqueExecutor.get());
    auto rstdCont = l0op::Contiguous(rstd, uniqueExecutor.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutor.get());
    CHECK_RET(dyCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(xCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(rstdCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto scalesXCont = GetTensorContiguous(scalesXOptional, uniqueExecutor.get());
    auto zeroPointXCont = GetTensorContiguous(zeroPointXOptional, uniqueExecutor.get());

    // Call L0 operator
    int32_t dstTypeInt = static_cast<int32_t>(dstType);

    // 创建输出Tensor
    aclTensor* dx_output = uniqueExecutor.get()->AllocTensor(dxOut->GetViewShape(), dxOut->GetDataType(), dxOut->GetViewFormat());
    aclTensor* dgamma_output = uniqueExecutor.get()->AllocTensor(dgammaOut->GetViewShape(), dgammaOut->GetDataType(), dgammaOut->GetViewFormat());

    auto outs = l0op::RmsNormGradQuant(
        dyCont, xCont, rstdCont, gammaCont, scalesXCont, zeroPointXCont,
        quantMode, divMode, dstTypeInt, dx_output, dgamma_output, uniqueExecutor.get());
    aclTensor* dxCompute = std::get<RmsNormGradQuantACLNN::IDX_DX>(outs);
    aclTensor* dgammaCompute = std::get<RmsNormGradQuantACLNN::IDX_DGAMMA>(outs);
    CHECK_RET(dxCompute != nullptr && dgammaCompute != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // ViewCopy results to output tensors
    auto viewCopyDx = l0op::ViewCopy(dxCompute, const_cast<aclTensor*>(dxOut), uniqueExecutor.get());
    CHECK_RET(viewCopyDx != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyDgamma = l0op::ViewCopy(dgammaCompute, const_cast<aclTensor*>(dgammaOut), uniqueExecutor.get());
    CHECK_RET(viewCopyDgamma != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnRmsNormGradQuantGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNormGradQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRmsNormGradQuant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
