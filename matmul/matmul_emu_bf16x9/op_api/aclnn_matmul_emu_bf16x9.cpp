/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_matmul_emu_bf16x9.h"
#include "matmul_emu_bf16x9.h"
#include "aclnn_kernels/contiguous.h"
#include <climits>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"

using namespace op;
using namespace Ops::NN;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
static const char* const kOpName = "aclnnMatmulEmuBf16x9GetWorkspaceSize";
static constexpr size_t DIM_LEN = 2;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};

static bool CheckNotNull(const aclTensor* x, const aclTensor* w, const aclTensor* y)
{
    OP_CHECK(x != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "x", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "x", "null").c_str()),
             return false);
    OP_CHECK(w != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "w", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "w", "null").c_str()),
             return false);
    OP_CHECK(y != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "y", "nullptr",
                                                   FormatString("The value of %s cannot be %s", "y", "null").c_str()),
             return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* w, const aclTensor* y)
{
    auto fmtX = ge::GetPrimaryFormat(x->GetStorageFormat());
    auto fmtW = ge::GetPrimaryFormat(w->GetStorageFormat());
    auto fmtY = ge::GetPrimaryFormat(y->GetStorageFormat());
    OP_CHECK(
        fmtX == ge::FORMAT_ND && fmtW == ge::FORMAT_ND && fmtY == ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(kOpName, "x, w, y",
                                                FormatString("%d, %d, %d", static_cast<int32_t>(fmtX),
                                                             static_cast<int32_t>(fmtW), static_cast<int32_t>(fmtY))
                                                    .c_str(),
                                                FormatString("The formats of %s must be %s", "x, w, y", "ND").c_str()),
        return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* w, const aclTensor* y)
{
    OP_CHECK(
        CheckType(x->GetDataType(), DTYPE_SUPPORT_LIST),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            kOpName, "x", op::ToString(x->GetDataType()).GetString(),
            FormatString("The dtype of %s must be in %s", "x", op::ToString(DTYPE_SUPPORT_LIST).GetString()).c_str()),
        return false);
    OP_CHECK(
        CheckType(w->GetDataType(), DTYPE_SUPPORT_LIST),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            kOpName, "w", op::ToString(w->GetDataType()).GetString(),
            FormatString("The dtype of %s must be in %s", "w", op::ToString(DTYPE_SUPPORT_LIST).GetString()).c_str()),
        return false);
    OP_CHECK(
        w->GetDataType() == x->GetDataType(),
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(kOpName, "x, w",
                                               FormatString("%s, %s", op::ToString(x->GetDataType()).GetString(),
                                                            op::ToString(w->GetDataType()).GetString())
                                                   .c_str(),
                                               FormatString("The dtypes of %s must be the same", "x and w").c_str()),
        return false);

    OP_CHECK(
        CheckType(y->GetDataType(), Y_DTYPE_SUPPORT_LIST),
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            kOpName, "y", op::ToString(y->GetDataType()).GetString(),
            FormatString("The dtype of %s must be in %s", "y", op::ToString(Y_DTYPE_SUPPORT_LIST).GetString()).c_str()),
        return false);
    return true;
}

static bool CheckBiasValid(const aclTensor* bias, int64_t n)
{
    OP_CHECK(bias->GetViewShape().GetDimNum() <= DIM_LEN,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 kOpName, "bias", FormatString("%zu", bias->GetViewShape().GetDimNum()).c_str(),
                 FormatString("The shape dim of %s must be <= %zu", "bias", DIM_LEN).c_str()),
             return false);
    int64_t biasNum = 1;
    const auto& biasShape = bias->GetViewShape();
    for (size_t i = 0; i < biasShape.GetDimNum(); ++i) {
        biasNum *= biasShape[i];
    }
    OP_CHECK(biasNum == n,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 kOpName, "bias element count", FormatString("%ld", biasNum).c_str(),
                 FormatString("The value of %s must be %ld", "bias element count", n).c_str()),
             return false);
    OP_CHECK(
        bias->GetDataType() == op::DataType::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "bias", op::ToString(bias->GetDataType()).GetString(),
                                              FormatString("The dtype of %s must be %s", "bias", "float32").c_str()),
        return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* w, const aclTensor* bias, const aclTensor* y)
{
    OP_CHECK(x->GetViewShape().GetDimNum() == DIM_LEN,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 kOpName, "x", FormatString("%zu", x->GetViewShape().GetDimNum()).c_str(),
                 FormatString("The shape dim of %s must be %zu", "x", DIM_LEN).c_str()),
             return false);
    OP_CHECK(w->GetViewShape().GetDimNum() == DIM_LEN,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 kOpName, "w", FormatString("%zu", w->GetViewShape().GetDimNum()).c_str(),
                 FormatString("The shape dim of %s must be %zu", "w", DIM_LEN).c_str()),
             return false);
    OP_CHECK(y->GetViewShape().GetDimNum() == DIM_LEN,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 kOpName, "y", FormatString("%zu", y->GetViewShape().GetDimNum()).c_str(),
                 FormatString("The shape dim of %s must be %zu", "y", DIM_LEN).c_str()),
             return false);

    const auto& xShape = x->GetViewShape();
    const auto& wShape = w->GetViewShape();
    const auto& yShape = y->GetViewShape();

    bool transposeX = Ops::NN::IsTransposeLastTwoDims(x);
    bool transposeW = Ops::NN::IsTransposeLastTwoDims(w);
    int64_t m = transposeX ? xShape[1] : xShape[0];
    int64_t k = transposeX ? xShape[0] : xShape[1];
    int64_t wK = transposeW ? wShape[1] : wShape[0];
    int64_t n = transposeW ? wShape[0] : wShape[1];

    OP_CHECK(m > 0 && m <= static_cast<int64_t>(INT32_MAX) && n > 0 && n <= static_cast<int64_t>(INT32_MAX) && k > 0 &&
                 k <= static_cast<int64_t>(INT32_MAX),
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 kOpName, "m, k, n", FormatString("%ld, %ld, %ld", m, k, n).c_str(),
                 FormatString("The values of %s must be in range %s", "m, k, n", "(0, INT32_MAX]").c_str()),
             return false);

    OP_CHECK(k == wK,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "x K, w K", FormatString("%ld, %ld", k, wK).c_str(),
                                                   FormatString("The value of %s must match %s", "x K", "w K").c_str()),
             return false);

    constexpr int64_t ALIGN_EIGHT = 8;
    OP_CHECK(m % ALIGN_EIGHT == 0 && n % ALIGN_EIGHT == 0 && k % ALIGN_EIGHT == 0,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 kOpName, "m, k, n", FormatString("%ld, %ld, %ld", m, k, n).c_str(),
                 FormatString("The values of %s must be multiples of %ld", "m, k, n", ALIGN_EIGHT).c_str()),
             return false);

    OP_CHECK(
        yShape[0] == m && yShape[1] == n,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(kOpName, "y", op::ToString(yShape).GetString(),
                                              FormatString("The shape of %s must be [%ld, %ld]", "y", m, n).c_str()),
        return false);

    if (bias != nullptr && !CheckBiasValid(bias, n)) {
        return false;
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* w, const aclTensor* bias, const aclTensor* y)
{
    CHECK_RET(CheckNotNull(x, w, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, w, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, w, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, w, bias, y), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnMatmulEmuBf16x9GetWorkspaceSize(const aclTensor* x, const aclTensor* w, const aclTensor* bias,
                                                 const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMatmulEmuBf16x9, DFX_IN(x, w, bias, y), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, w, bias, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    bool transposeX = Ops::NN::IsTransposeLastTwoDims(x);
    bool transposeW = Ops::NN::IsTransposeLastTwoDims(w);

    // 转置视图保持 dn 语义交给 kernel 的 dn 装载路径; 非转置仅做连续化。
    auto contiguousX = x;
    if (transposeX) {
        contiguousX = uniqueExecutor->CreateView(x, Ops::NN::SwapLastTwoDimValue(x->GetViewShape()),
                                                 x->GetViewOffset());
        CHECK_RET(contiguousX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        contiguousX = l0op::Contiguous(x, uniqueExecutor.get());
        CHECK_RET(contiguousX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto contiguousW = w;
    if (transposeW) {
        contiguousW = uniqueExecutor->CreateView(w, Ops::NN::SwapLastTwoDimValue(w->GetViewShape()),
                                                 w->GetViewOffset());
        CHECK_RET(contiguousW != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        contiguousW = l0op::Contiguous(w, uniqueExecutor.get());
        CHECK_RET(contiguousW != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto contiguousBias = bias;
    if (bias != nullptr) {
        contiguousBias = l0op::Contiguous(bias, uniqueExecutor.get());
        CHECK_RET(contiguousBias != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto outDtype = op::DataType::DT_FLOAT;

    auto result = l0op::MatmulEmuBf16x9(contiguousX, contiguousW, contiguousBias, outDtype, transposeX, transposeW,
                                        uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(result, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMatmulEmuBf16x9(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMatmulEmuBf16x9);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
