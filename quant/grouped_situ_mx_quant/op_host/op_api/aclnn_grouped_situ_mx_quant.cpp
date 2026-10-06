/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grouped_situ_mx_quant.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"
#include "aclnnInner_grouped_situ_mx_quant.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t MIN_DIM_NUM = 1;
constexpr size_t MAX_DIM_NUM = 8;
constexpr int64_t SPLIT_NUM = 2;       // x last dim = 2 * EPR (gate/up halves)
constexpr int64_t MX_BLOCK_SIZE = 32;  // MXFP8 group_size, fixed
constexpr int64_t SCALE_ALIGN_NUM = 2; // mxscale last axis interleave factor
// Whole-row kernel domain: EPR must be a multiple of 256 and
// at most 3072, i.e. x last dim must be a multiple of 512 and at most 6144.
constexpr int64_t EPR_MULTIPLE = 256;
constexpr int64_t EPR_MAX = 3072;

static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> TOKEN_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT64};
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E4M3FN};
static const std::initializer_list<op::DataType> SCALE_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E8M0};

static bool CheckNotNull(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                         const aclTensor* mxScaleOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(expertTokens, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(mxScaleOut, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                            const aclTensor* mxScaleOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(expertTokens, TOKEN_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, Y_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mxScaleOut, SCALE_DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                        const aclTensor* mxScaleOut)
{
    // torch_npu对3/4/5维连续Tensor会推导NCL/NCHW/NCDHW格式标签，其连续存储与ND字节布局一致，
    // 属于等效线性格式，均需放行；分形等非线性存储格式仍拦截
    const auto isLinearFormat = [](op::Format format) {
        return format == op::Format::FORMAT_ND || format == op::Format::FORMAT_NCL ||
               format == op::Format::FORMAT_NCHW || format == op::Format::FORMAT_NCDHW;
    };
    if (!isLinearFormat(x->GetStorageFormat()) || !isLinearFormat(expertTokens->GetStorageFormat()) ||
        !isLinearFormat(yOut->GetStorageFormat()) || !isLinearFormat(mxScaleOut->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "x, expertTokens, yOut and mxScaleOut only support linear formats (ND/NCL/NCHW/NCDHW), but got x: %s, "
                "expertTokens: %s, yOut: %s, mxScaleOut: %s.",
                op::ToString(x->GetStorageFormat()).GetString(),
                op::ToString(expertTokens->GetStorageFormat()).GetString(),
                op::ToString(yOut->GetStorageFormat()).GetString(),
                op::ToString(mxScaleOut->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

static bool HasUnknownDim(const op::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

static bool CheckShape(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                       const aclTensor* mxScaleOut)
{
    if (x->IsEmpty() || expertTokens->IsEmpty() || yOut->IsEmpty() || mxScaleOut->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "x, expertTokens, yOut and mxScaleOut do not support empty tensor, x: %s, expertTokens: %s, "
                "yOut: %s, mxScaleOut: %s.",
                op::ToString(x->GetViewShape()).GetString(), op::ToString(expertTokens->GetViewShape()).GetString(),
                op::ToString(yOut->GetViewShape()).GetString(), op::ToString(mxScaleOut->GetViewShape()).GetString());
        return false;
    }

    OP_CHECK_MIN_DIM(x, MIN_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(x, MAX_DIM_NUM, return false);

    const op::Shape& xShape = x->GetViewShape();
    const int64_t lastDim = xShape.GetDim(xShape.GetDimNum() - 1);
    // Whole-row quant closure: EPR = lastDim/2 must be a multiple of 256 and at
    // most 3072 (last dim even / multiple of 512 / at most 6144 all covered).
    if (lastDim <= 0 || lastDim % SPLIT_NUM != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The last dimension of x must be positive and even, but got %ld.", lastDim);
        return false;
    }
    const int64_t epr = lastDim / SPLIT_NUM;
    if (epr % EPR_MULTIPLE != 0 || epr > EPR_MAX) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "EPR (x last dim / 2 = %ld) must be a multiple of 256 and not exceed 3072 "
                "(i.e. x last dim must be a multiple of 512 and not exceed 6144).",
                epr);
        return false;
    }

    op::Shape expectedYShape;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        expectedYShape.AppendDim(xShape.GetDim(i));
    }
    expectedYShape.AppendDim(epr);

    const int64_t groupCount = (epr + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE;
    const int64_t scaleNum = (groupCount + SCALE_ALIGN_NUM - 1) / SCALE_ALIGN_NUM;
    op::Shape expectedScaleShape = expectedYShape;
    expectedScaleShape.SetDim(expectedScaleShape.GetDimNum() - 1, scaleNum);
    expectedScaleShape.AppendDim(SCALE_ALIGN_NUM);

    // 含未知维(-1/-2)的动态shape无法精确比较，交由执行阶段推导校验
    if (!HasUnknownDim(xShape)) {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(yOut, expectedYShape, return false);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(mxScaleOut, expectedScaleShape, return false);
    }
    return true;
}

static bool CheckScalarParams(double beta, double alpha)
{
    if (beta <= 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta must be greater than 0, but got %f.", beta);
        return false;
    }
    if (alpha <= 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha must be greater than 0, but got %f.", alpha);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* expertTokens, double beta, double alpha,
                               const aclTensor* yOut, const aclTensor* mxScaleOut)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x, expertTokens, yOut, mxScaleOut), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查host侧标量参数：beta/alpha
    CHECK_RET(CheckScalarParams(beta, alpha), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入/输出的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(x, expertTokens, yOut, mxScaleOut), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查format是否符合要求
    CHECK_RET(CheckFormat(x, expertTokens, yOut, mxScaleOut), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查shape/空tensor是否符合约束（含确定性shape类校验：末维偶数、%512、<=6144）
    CHECK_RET(CheckShape(x, expertTokens, yOut, mxScaleOut), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnGroupedSituMxQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* expertTokens, double beta,
                                                    double alpha, bool highPrecision, const aclTensor* yOut,
                                                    const aclTensor* mxScaleOut, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto ret = CheckParams(x, expertTokens, beta, alpha, yOut, mxScaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return aclnnInnerGroupedSituMxQuantGetWorkspaceSize(x, expertTokens, beta, alpha, highPrecision, yOut, mxScaleOut,
                                                        workspaceSize, executor);
}

aclnnStatus aclnnGroupedSituMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    return aclnnInnerGroupedSituMxQuant(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
