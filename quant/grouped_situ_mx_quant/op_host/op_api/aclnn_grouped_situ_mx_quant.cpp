/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t MIN_DIM_NUM = 1;
constexpr int64_t SPLIT_NUM = 2;
// MXFP8 group size; mxscale last axis interleave factor
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t SCALE_ALIGN_NUM = 2;
constexpr int64_t SCALE_GROUP_SIZE = MX_BLOCK_SIZE * SCALE_ALIGN_NUM;
// whole-row chunk cap (tiling fail-fasts beyond it)
constexpr int64_t MAX_EPR = 3072;

static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> EXPERT_TOKENS_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT64};
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E4M3FN};
static const std::initializer_list<op::DataType> MXSCALE_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E8M0};

static bool CheckNotNull(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                         const aclTensor* mxscaleOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(expertTokens, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(mxscaleOut, return false);
    return true;
}

static bool CheckScalarParams(double beta, double alpha)
{
    if (beta <= 0.0) {
        const std::string reason = (("beta must be greater than 0, but got " + std::to_string(beta) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0026",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_value", "reason"}),
                                  (std::vector<const char*>{"beta", "aclnnGroupedSituMxQuant",
                                                            (std::to_string(beta)).c_str(), reason.c_str()}));
        return false;
    }
    if (alpha <= 0.0) {
        const std::string reason = (("alpha must be greater than 0, but got " + std::to_string(alpha) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0026",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_value", "reason"}),
                                  (std::vector<const char*>{"alpha", "aclnnGroupedSituMxQuant",
                                                            (std::to_string(alpha)).c_str(), reason.c_str()}));
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                            const aclTensor* mxscaleOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(expertTokens, EXPERT_TOKENS_DTYPE_SUPPORT_LIST, return false);
    // y is always e4m3fn and mxscale is always e8m0 (fixed dtypes)
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, Y_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mxscaleOut, MXSCALE_DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* expertTokens, const aclTensor* yOut,
                        const aclTensor* mxscaleOut)
{
    // torch_npu对3/4/5维连续Tensor会推导NCL/NCHW/NCDHW格式标签，其连续存储与ND字节布局一致，
    // 属于等效线性格式，均需放行；分形等非线性存储格式仍拦截
    const auto isLinearFormat = [](op::Format format) {
        return format == op::Format::FORMAT_ND || format == op::Format::FORMAT_NCL ||
               format == op::Format::FORMAT_NCHW || format == op::Format::FORMAT_NCDHW;
    };
    if (!isLinearFormat(x->GetStorageFormat()) || !isLinearFormat(expertTokens->GetStorageFormat()) ||
        !isLinearFormat(yOut->GetStorageFormat()) || !isLinearFormat(mxscaleOut->GetStorageFormat())) {
        const std::string reason = ((
            "x, expertTokens, yOut and mxscaleOut only support linear formats (ND/NCL/NCHW/NCDHW), but got x: " +
            std::string(op::ToString(x->GetStorageFormat()).GetString()) +
            ", expertTokens: " + std::string(op::ToString(expertTokens->GetStorageFormat()).GetString()) +
            ", yOut: " + std::string(op::ToString(yOut->GetStorageFormat()).GetString()) +
            ", mxscaleOut: " + std::string(op::ToString(mxscaleOut->GetStorageFormat()).GetString()) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0018", (std::vector<const char*>{"param_names", "op_name", "incorrect_formats", "reason"}),
            (std::vector<const char*>{"x,expertTokens,yOut,mxscaleOut", "aclnnGroupedSituMxQuant",
                                      (std::string(op::ToString(x->GetStorageFormat()).GetString()) + "," +
                                       op::ToString(expertTokens->GetStorageFormat()).GetString() + "," +
                                       op::ToString(yOut->GetStorageFormat()).GetString() + "," +
                                       op::ToString(mxscaleOut->GetStorageFormat()).GetString())
                                          .c_str(),
                                      reason.c_str()}));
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
                       const aclTensor* mxscaleOut)
{
    if (x->IsEmpty() || yOut->IsEmpty() || mxscaleOut->IsEmpty()) {
        const std::string reason = (("x, yOut and mxscaleOut do not support empty tensor, x: " +
                                     std::string(op::ToString(x->GetViewShape()).GetString()) + ", yOut: " +
                                     std::string(op::ToString(yOut->GetViewShape()).GetString()) + ", mxscaleOut: " +
                                     std::string(op::ToString(mxscaleOut->GetViewShape()).GetString()) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0010",
                                  (std::vector<const char*>{"param_names", "op_name", "incorrect_shapes", "reason"}),
                                  (std::vector<const char*>{"x,yOut,mxscaleOut", "aclnnGroupedSituMxQuant",
                                                            (std::string(op::ToString(x->GetViewShape()).GetString()) +
                                                             "," + op::ToString(yOut->GetViewShape()).GetString() +
                                                             "," + op::ToString(mxscaleOut->GetViewShape()).GetString())
                                                                .c_str(),
                                                            reason.c_str()}));
        return false;
    }

    // recipes caliber: rank >= 1 without the 8-dim cap
    OP_CHECK_MIN_DIM(x, MIN_DIM_NUM, return false);

    if (expertTokens->IsEmpty()) {
        const std::string reason = (("expertTokens must be a non-empty int64 tensor, but got shape " +
                                     std::string(op::ToString(expertTokens->GetViewShape()).GetString()) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0010", (std::vector<const char*>{"param_names", "op_name", "incorrect_shapes", "reason"}),
            (std::vector<const char*>{"expertTokens", "aclnnGroupedSituMxQuant",
                                      std::string(op::ToString(expertTokens->GetViewShape()).GetString()).c_str(),
                                      reason.c_str()}));
        return false;
    }

    // recipes caliber: last dim must be positive and even; EPR <= 3072 (chunk cap)
    const op::Shape& xShape = x->GetViewShape();
    const int64_t lastDim = xShape.GetDim(xShape.GetDimNum() - 1);
    if (lastDim <= 0 || lastDim % SPLIT_NUM != 0) {
        const std::string reason = (("The last dimension of x must be positive and divisible by 2, but got " +
                                     std::to_string(lastDim) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0015",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
                                  (std::vector<const char*>{"x", "aclnnGroupedSituMxQuant",
                                                            (std::to_string(lastDim)).c_str(), reason.c_str()}));
        return false;
    }
    const int64_t epr = lastDim / SPLIT_NUM;
    if (epr > MAX_EPR) {
        const std::string reason = (("EPR (x last dim / 2) must not exceed " + std::to_string(MAX_EPR) +
                                     " (whole-row chunk cap), but got " + std::to_string(epr) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0015", (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
            (std::vector<const char*>{"x", "aclnnGroupedSituMxQuant", (std::to_string(epr)).c_str(), reason.c_str()}));
        return false;
    }

    op::Shape expectedYShape;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        expectedYShape.AppendDim(xShape.GetDim(i));
    }
    expectedYShape.AppendDim(epr);

    op::Shape expectedMxScaleShape = expectedYShape;
    const int64_t scaleNum = (epr + SCALE_GROUP_SIZE - 1) / SCALE_GROUP_SIZE;
    expectedMxScaleShape.SetDim(expectedMxScaleShape.GetDimNum() - 1, scaleNum);
    expectedMxScaleShape.AppendDim(SCALE_ALIGN_NUM);

    // 含未知维(-1/-2)的动态shape无法精确比较，交由执行阶段推导校验
    if (!HasUnknownDim(xShape)) {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(yOut, expectedYShape, return false);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(mxscaleOut, expectedMxScaleShape, return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* expertTokens, double beta, double alpha,
                               const aclTensor* yOut, const aclTensor* mxscaleOut)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x, expertTokens, yOut, mxscaleOut), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查host侧标量参数：beta/alpha
    CHECK_RET(CheckScalarParams(beta, alpha), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入/输出的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(x, expertTokens, yOut, mxscaleOut), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查format是否符合要求
    CHECK_RET(CheckFormat(x, expertTokens, yOut, mxscaleOut), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查shape/空tensor是否符合约束
    CHECK_RET(CheckShape(x, expertTokens, yOut, mxscaleOut), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnGroupedSituMxQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* expertTokens, double beta,
                                                    double alpha, bool highPrecision, const aclTensor* yOut,
                                                    const aclTensor* mxscaleOut, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto ret = CheckParams(x, expertTokens, beta, alpha, yOut, mxscaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return aclnnInnerGroupedSituMxQuantGetWorkspaceSize(x, expertTokens, beta, alpha, highPrecision, yOut, mxscaleOut,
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
