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
#include "op_api/op_api_def.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/aclnn_util.h"

#include "add_rms_norm_dynamic_mx_quant.h"
#include "aclnn_add_rms_norm_dynamic_mx_quant.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace AddRmsNormDynamicMxQuantACLNN {
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
constexpr int IDX_3 = 3;
const size_t MIN_SUPPORT_DIMS_NUMS = 1;
const size_t MAX_SUPPORT_DIMS_NUMS = 7;
const size_t MIN_MXSCALE_DIMS_NUMS = 2;
const size_t MAX_MXSCALE_DIMS_NUMS = 8;

// x1, x2 支持的数据类型
static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// gamma, beta 支持的数据类型
static const std::initializer_list<op::DataType> GAMMA_BETA_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// yOut 支持的量化数据类型
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT4_E2M1, op::DataType::DT_FLOAT4_E1M2,
    op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E5M2};

static bool CheckNotNull(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
    aclTensor* yOut, aclTensor* xOut, aclTensor* mxscaleOut, bool outputRstd, aclTensor* rstdOut)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(gamma, return false);
    // beta 是可选输入，不校验nullptr
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(xOut, return false);
    OP_CHECK_NULL(mxscaleOut, return false);
    // rstdOut 根据 outputRstd 决定是否校验
    if (outputRstd) {
        OP_CHECK_NULL(rstdOut, return false);
    }
    return true;
}

static bool CheckDtypeValid(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
    aclTensor* yOut, aclTensor* xOut, aclTensor* mxscaleOut, bool outputRstd, aclTensor* rstdOut)
{
    // 1. 检查输入数据类型
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, GAMMA_BETA_DTYPE_SUPPORT_LIST, return false);
    if (nullptr != beta) {
        OP_CHECK_DTYPE_NOT_SUPPORT(beta, GAMMA_BETA_DTYPE_SUPPORT_LIST, return false);
    }

    // 2. 检查输入数据类型一致性：x1, x2 必须一致
    OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);

    // 3. 检查 gamma 类型：要么与 x1 一致，要么是 FLOAT32
    auto x1Dtype = x1->GetDataType();
    auto gammaDtype = gamma->GetDataType();
    if (gammaDtype != x1Dtype && gammaDtype != op::DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma dtype must be same as x1 or FLOAT32, but got %s",
                op::ToString(gammaDtype).GetString());
        return false;
    }

    // 4. 检查 beta 类型：与 gamma 一致
    if (nullptr != beta) {
        auto betaDtype = beta->GetDataType();
        if (betaDtype != gammaDtype) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta dtype must be same as gamma, but got beta=%s, gamma=%s",
                    op::ToString(betaDtype).GetString(), op::ToString(gammaDtype).GetString());
            return false;
        }
    }

    // 5. 检查输出数据类型
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, Y_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(xOut, x1, return false);

    // mxscaleOut 必须是 FLOAT8_E8M0
    OP_CHECK_DTYPE_NOT_MATCH(mxscaleOut, op::DataType::DT_FLOAT8_E8M0, return false);

    // rstdOut 必须是 FLOAT
    if (outputRstd) {
        OP_CHECK_DTYPE_NOT_MATCH(rstdOut, op::DataType::DT_FLOAT, return false);
    }

    return true;
}

static bool CheckShapeDim(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
    aclTensor* yOut, aclTensor* xOut, aclTensor* mxscaleOut, bool outputRstd, aclTensor* rstdOut)
{
    // 1. 检查维度范围 1-7
    OP_CHECK_MIN_DIM(x1, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(x1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(x2, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(x2, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(gamma, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_SUPPORT_DIMS_NUMS, return false);

    if (nullptr != beta) {
        OP_CHECK_MIN_DIM(beta, MIN_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MAX_DIM(beta, MAX_SUPPORT_DIMS_NUMS, return false);
        // gamma 和 beta shape 必须一致
        OP_CHECK_SHAPE_NOT_EQUAL(gamma, beta, return false);
    }

    // 2. 检查输出维度
    OP_CHECK_MIN_DIM(yOut, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(yOut, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(xOut, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(xOut, MAX_SUPPORT_DIMS_NUMS, return false);

    // mxscaleOut 维度范围 2-8，且必须比 x1 多一维
    OP_CHECK_MIN_DIM(mxscaleOut, MIN_MXSCALE_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(mxscaleOut, MAX_MXSCALE_DIMS_NUMS, return false);
    size_t x1DimNum = x1->GetViewShape().GetDimNum();
    size_t mxscaleDimNum = mxscaleOut->GetViewShape().GetDimNum();
    if (mxscaleDimNum != x1DimNum + 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "mxscaleOut dim num must be x1 dim num + 1, but got mxscaleOut dim=%zu, x1 dim=%zu",
                mxscaleDimNum, x1DimNum);
        return false;
    }

    if (outputRstd) {
        OP_CHECK_MIN_DIM(rstdOut, MIN_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MAX_DIM(rstdOut, MAX_SUPPORT_DIMS_NUMS, return false);
    }

    // 3. 检查 x1 与 x2, yOut, xOut shape一致
    OP_CHECK_SHAPE_NOT_EQUAL(x1, x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, yOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, xOut, return false);

    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
    aclTensor* yOut, aclTensor* xOut, aclTensor* mxscaleOut, bool outputRstd, aclTensor* rstdOut)
{
    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(x1, x2, gamma, beta, yOut, xOut, mxscaleOut, outputRstd, rstdOut),
              ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入/输出的数据类型是否合法
    CHECK_RET(CheckDtypeValid(x1, x2, gamma, beta, yOut, xOut, mxscaleOut, outputRstd, rstdOut),
              ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入/输出的shape大小
    CHECK_RET(CheckShapeDim(x1, x2, gamma, beta, yOut, xOut, mxscaleOut, outputRstd, rstdOut),
              ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static aclnnStatus ComputeAddRmsNormDynamicMxQuant(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
    double epsilon, int64_t scaleAlg, char* roundMode, int64_t dstType, bool outputRstd, int64_t yType,
    aclTensor* yOut, aclTensor* xOut, aclTensor* mxscaleOut, aclTensor* rstdOut, aclOpExecutor* executor)
{
    auto addRmsNormDynamicMxQuantOuts = l0op::AddRmsNormDynamicMxQuant(
        x1, x2, gamma, beta, epsilon, scaleAlg, roundMode, dstType, outputRstd, yType, executor);

    auto yComputeOut = std::get<IDX_0>(addRmsNormDynamicMxQuantOuts);
    auto xComputeOut = std::get<IDX_1>(addRmsNormDynamicMxQuantOuts);
    auto mxscaleComputeOut = std::get<IDX_2>(addRmsNormDynamicMxQuantOuts);
    auto rstdComputeOut = std::get<IDX_3>(addRmsNormDynamicMxQuantOuts);

    // 校验输出不为空
    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(xComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(mxscaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将结果拷贝到输出tensor
    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, yOut, executor);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyXResult = l0op::ViewCopy(xComputeOut, xOut, executor);
    CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyMxscaleResult = l0op::ViewCopy(mxscaleComputeOut, mxscaleOut, executor);
    CHECK_RET(viewCopyMxscaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (outputRstd) {
        CHECK_RET(rstdComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyRstdResult = l0op::ViewCopy(rstdComputeOut, rstdOut, executor);
        CHECK_RET(viewCopyRstdResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

} // namespace AddRmsNormDynamicMxQuantACLNN

aclnnStatus aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta, double epsilon,
    int64_t scaleAlg, char* roundMode, int64_t dstType, bool outputRstd, aclTensor* yOut, aclTensor* xOut,
    aclTensor* mxscaleOut, aclTensor* rstdOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnAddRmsNormDynamicMxQuant,
                   DFX_IN(x1, x2, gamma, beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
                   DFX_OUT(yOut, xOut, mxscaleOut, rstdOut));

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    auto ret = AddRmsNormDynamicMxQuantACLNN::CheckParams(
        x1, x2, gamma, beta, yOut, xOut, mxscaleOut, outputRstd, rstdOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    int64_t yType = yOut->GetDataType();

    // 固定写法，将输入转换成连续的tensor，可选输入不做判空校验
    auto x1Cont = l0op::Contiguous(x1, uniqueExecutor.get());
    auto x2Cont = l0op::Contiguous(x2, uniqueExecutor.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutor.get());
    if (beta == nullptr) {
        auto betaCont = nullptr;
    } else {
        auto betaCont = l0op::Contiguous(beta, uniqueExecutor.get());
    }

    CHECK_RET(x1Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    ret = AddRmsNormDynamicMxQuantACLNN::ComputeAddRmsNormDynamicMxQuant(
        x1Cont, x2Cont, gammaCont, betaCont, epsilon, scaleAlg, roundMode, dstType,
        outputRstd, yType, yOut, xOut, mxscaleOut, rstdOut, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormDynamicMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddRmsNormDynamicMxQuant);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
