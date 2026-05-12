/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_rotate_quant.h"
#include "rotate_quant.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
static constexpr int64_t INT4_NUMS_IN_INT32_SPACE = 8;
static constexpr int64_t DIM_MIN = 2;
static constexpr int64_t N_DIM_ALIGNMENT = 8;
static constexpr double ZERO = 0.0;
static constexpr double SIX = 6.0;
static constexpr double TWELVE = 12.0;

static const std::initializer_list<op::DataType> EMPTY_LIST = {};

static const std::initializer_list<op::DataType> IN_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_BF16, op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST_INT = {
    op::DataType::DT_INT32, op::DataType::DT_INT8};

static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST_MXFP4 = {
    op::DataType::DT_FLOAT4_E2M1};

static const std::initializer_list<op::DataType> SCALE_DTYPE_SUPPORT_LIST_INT = {
    op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> SCALE_DTYPE_SUPPORT_LIST_MXFP4 = {
    op::DataType::DT_FLOAT8_E8M0};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_IN_SUPPORT_DTYPES = {
    {NpuArch::DAV_C220, &IN_DTYPE_SUPPORT_LIST}, {NpuArch::DAV_3510, &IN_DTYPE_SUPPORT_LIST}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_OUT_SUPPORT_DTYPES_INT = {
    {NpuArch::DAV_C220, &OUT_DTYPE_SUPPORT_LIST_INT}, {NpuArch::DAV_3510, &OUT_DTYPE_SUPPORT_LIST_INT}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_OUT_SUPPORT_DTYPES_MXFP4 = {
    {NpuArch::DAV_3510, &OUT_DTYPE_SUPPORT_LIST_MXFP4}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_SCALE_SUPPORT_DTYPES_INT = {
    {NpuArch::DAV_C220, &SCALE_DTYPE_SUPPORT_LIST_INT}, {NpuArch::DAV_3510, &SCALE_DTYPE_SUPPORT_LIST_INT}};

static const std::map<NpuArch, const std::initializer_list<op::DataType>*> SOC_SCALE_SUPPORT_DTYPES_MXFP4 = {
    {NpuArch::DAV_3510, &SCALE_DTYPE_SUPPORT_LIST_MXFP4}};

static const std::initializer_list<op::DataType>& GetDtypeSupportList(
    const std::map<NpuArch, const std::initializer_list<op::DataType>*>& socSupportDtypes)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    auto found = socSupportDtypes.find(curArch);
    if (found != socSupportDtypes.end()) {
        return *(found->second);
    }
    OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "support for arch %u is not implemented", static_cast<uint32_t>(curArch));
    return EMPTY_LIST;
}

static bool CheckNotNull(
    const aclTensor* x, const aclTensor* rotation, const aclTensor* alpha, const aclTensor* yOut, const aclTensor* scaleOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(rotation, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(scaleOut, return false);
    return true;
}

static bool CheckDtypeValid(
    const aclTensor* x, const aclTensor* rotation, const aclTensor* yOut, const aclTensor* scaleOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, GetDtypeSupportList(SOC_IN_SUPPORT_DTYPES), return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(rotation, GetDtypeSupportList(SOC_IN_SUPPORT_DTYPES), return false);
    OP_CHECK_DTYPE_NOT_SAME(x, rotation, return false);

    auto yDtype = yOut->GetDataType();
    if (yDtype == op::DataType::DT_FLOAT4_E2M1) {
        auto outList = GetDtypeSupportList(SOC_OUT_SUPPORT_DTYPES_MXFP4);
        auto scaleList = GetDtypeSupportList(SOC_SCALE_SUPPORT_DTYPES_MXFP4);
        OP_CHECK(
            std::find(outList.begin(), outList.end(), yDtype) != outList.end(),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor yOut should be in dtype support list %s", op::ToString(outList).GetString()),
            return false);
        OP_CHECK(
            std::find(scaleList.begin(), scaleList.end(), scaleOut->GetDataType()) != scaleList.end(),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor scaleOut should be in dtype support list %s", op::ToString(scaleList).GetString()),
            return false);
    } else {
        auto outList = GetDtypeSupportList(SOC_OUT_SUPPORT_DTYPES_INT);
        auto scaleList = GetDtypeSupportList(SOC_SCALE_SUPPORT_DTYPES_INT);
        OP_CHECK(
            std::find(outList.begin(), outList.end(), yDtype) != outList.end(),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor yOut should be in dtype support list %s", op::ToString(outList).GetString()),
            return false);
        OP_CHECK(
            std::find(scaleList.begin(), scaleList.end(), scaleOut->GetDataType()) != scaleList.end(),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Tensor scaleOut should be in dtype support list %s", op::ToString(scaleList).GetString()),
            return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* rotation, const aclTensor* yOut, const aclTensor* scaleOut)
{
    auto xShape = x->GetViewShape();
    auto rotShape = rotation->GetViewShape();
    auto yShape = yOut->GetViewShape();
    auto scaleShape = scaleOut->GetViewShape();
    auto yDtype = yOut->GetDataType();

    auto xDimNum = xShape.GetDimNum();
    OP_CHECK(xDimNum == DIM_MIN, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x tensor should be 2D."), return false);
    auto rotDimNum = rotShape.GetDimNum();
    OP_CHECK(rotDimNum == DIM_MIN, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rotation tensor should be 2D."), return false);

    int64_t M = xShape.GetDim(0);
    int64_t N = xShape.GetDim(1);
    int64_t K = rotShape.GetDim(0);
    int64_t K2 = rotShape.GetDim(1);

    OP_CHECK(K == K2, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rotation matrix must be a square matrix."), return false);
    OP_CHECK(K > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "K must be greater than 0."), return false);
    OP_CHECK(N % K == 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "N must be divisible by K."), return false);

    if (yDtype == op::DataType::DT_FLOAT4_E2M1) {
        OP_CHECK(yShape.GetDimNum() == DIM_MIN, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut tensor should be 2D."), return false);
        OP_CHECK(yShape.GetDim(0) == M, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut dim0 should equal M."), return false);
        OP_CHECK(yShape.GetDim(1) == N, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut dim1 should equal N."), return false);
        OP_CHECK(scaleShape.GetDimNum() == 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut tensor should be 1D."), return false);
        OP_CHECK(scaleShape.GetDim(0) == M, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut dim0 should equal M."), return false);
    } else if (yDtype == op::DataType::DT_INT8) {
        OP_CHECK(N % N_DIM_ALIGNMENT == 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "N must be divisible by 8 for INT8 output."), return false);
        OP_CHECK(yShape.GetDimNum() == DIM_MIN, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut tensor should be 2D."), return false);
        OP_CHECK(yShape.GetDim(0) == M, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut dim0 should equal M."), return false);
        OP_CHECK(yShape.GetDim(1) == N, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut dim1 should equal N for INT8 output."), return false);
        OP_CHECK(scaleShape.GetDimNum() == 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut tensor should be 1D."), return false);
        OP_CHECK(scaleShape.GetDim(0) == M, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut dim0 should equal M."), return false);
    } else if (yDtype == op::DataType::DT_INT32) {
        OP_CHECK(N % N_DIM_ALIGNMENT == 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "N must be divisible by 8 for INT32 output."), return false);
        OP_CHECK(yShape.GetDimNum() == DIM_MIN, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut tensor should be 2D."), return false);
        OP_CHECK(yShape.GetDim(0) == M, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut dim0 should equal M."), return false);
        OP_CHECK(yShape.GetDim(1) == N / INT4_NUMS_IN_INT32_SPACE, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut dim1 should equal N/8 for INT32 output."), return false);
        OP_CHECK(scaleShape.GetDimNum() == 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut tensor should be 1D."), return false);
        OP_CHECK(scaleShape.GetDim(0) == M, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleOut dim0 should equal M."), return false);
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* rotation, const aclTensor* yOut, const aclTensor* scaleOut)
{
    auto xFormat = x->GetStorageFormat();
    auto rotFormat = rotation->GetStorageFormat();
    auto yFormat = yOut->GetStorageFormat();
    auto scaleFormat = scaleOut->GetStorageFormat();
    bool noSupportFormat = ((xFormat == Format::FORMAT_FRACTAL_NZ) || (rotFormat == Format::FORMAT_FRACTAL_NZ) ||
                            (yFormat == Format::FORMAT_FRACTAL_NZ) || (scaleFormat == Format::FORMAT_FRACTAL_NZ));
    if (noSupportFormat) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "RotateQuant currently only supports ND format.");
        return false;
    }
    return true;
}

static bool CheckAlphaDtype(const aclTensor* alpha, const aclTensor* x)
{
    if (alpha == nullptr) {
        return true;
    }
    OP_CHECK_DTYPE_NOT_SAME(x, alpha, return false);
    auto alphaShape = alpha->GetViewShape();
    OP_CHECK(alphaShape.GetDimNum() == 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha tensor should be 1D."), return false);
    OP_CHECK(alphaShape.GetDim(0) == 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha tensor shape should be (1,)."), return false);
    return true;
}

static bool CheckAxisValid(int64_t axis)
{
    OP_CHECK(axis >= -2 && axis <= 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "axis must be in range [-2, 1], axis [%ld].", axis), return false);
    return true;
}

static bool CheckScaleAlgValid(int64_t scaleAlg, const aclTensor* yOut)
{
    OP_CHECK(scaleAlg >= 0 && scaleAlg <= 2, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleAlg must be in range [0, 2], scaleAlg [%ld].", scaleAlg), return false);
    if (yOut->GetDataType() == op::DataType::DT_FLOAT4_E2M1) {
        OP_CHECK(scaleAlg == 0 || scaleAlg == 2, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleAlg must be 0 or 2 for MXFP4 output."), return false);
    }
    return true;
}

static bool CheckDstTypeMaxValid(float dstTypeMax)
{
    OP_CHECK(dstTypeMax == ZERO || (dstTypeMax >= SIX && dstTypeMax <= TWELVE),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstTypeMax must be 0 or in range [6, 12], dstTypeMax [%f].", dstTypeMax),
             return false);
    return true;
}

static bool CheckTransValid(bool trans)
{
    OP_CHECK(trans == false, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "trans must be false."), return false);
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* x, const aclTensor* rotation, const aclTensor* alpha, const aclTensor* yOut, const aclTensor* scaleOut)
{
    CHECK_RET(CheckNotNull(x, rotation, alpha, yOut, scaleOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, rotation, yOut, scaleOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, rotation, yOut, scaleOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, rotation, yOut, scaleOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAlphaDtype(alpha, x), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus Int42Int32PackedTensor(const aclTensor* y, const aclTensor*& outTensor, aclOpExecutor* executor)
{
    auto viewShape = y->GetViewShape();
    auto viewShapeDim = viewShape.GetDimNum();
    viewShape[viewShapeDim - 1] /= INT4_NUMS_IN_INT32_SPACE;
    auto outTemp = executor->CreateView(y, viewShape, y->GetViewOffset());
    CHECK_RET(outTemp != nullptr, ACLNN_ERR_INNER_NULLPTR);
    outTemp->SetDataType(DataType::DT_INT32);
    outTensor = outTemp;
    OP_LOGD("RotateQuant output real dtype is int4, pack to int32 to out.");
    return ACLNN_SUCCESS;
}

}; // namespace

aclnnStatus aclnnRotateQuantGetWorkspaceSize(
    const aclTensor* x, const aclTensor* rotation, const aclTensor* alpha, int64_t* axis,
    char* round_mode, int64_t* scale_alg, float* dst_type_max, bool* trans,
    aclTensor* yOut, aclTensor* scaleOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRotateQuant, DFX_IN(x, rotation, alpha), DFX_OUT(yOut, scaleOut));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, rotation, alpha, yOut, scaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    int64_t axisValue = (axis != nullptr) ? *axis : -1;
    CHECK_RET(CheckAxisValid(axisValue), ACLNN_ERR_PARAM_INVALID);

    const char* roundModeValue = (round_mode != nullptr) ? round_mode : "rint";

    int64_t scaleAlgValue = (scale_alg != nullptr) ? *scale_alg : 0;
    CHECK_RET(CheckScaleAlgValid(scaleAlgValue, yOut), ACLNN_ERR_PARAM_INVALID);

    float dstTypeMaxValue = (dst_type_max != nullptr) ? *dst_type_max : 0.0f;
    CHECK_RET(CheckDstTypeMaxValid(dstTypeMaxValue), ACLNN_ERR_PARAM_INVALID);

    bool transValue = (trans != nullptr) ? *trans : false;
    CHECK_RET(CheckTransValid(transValue), ACLNN_ERR_PARAM_INVALID);

    if (x->IsEmpty() || rotation->IsEmpty() || yOut->IsEmpty() || scaleOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto rotContiguous = l0op::Contiguous(rotation, uniqueExecutor.get());
    CHECK_RET(rotContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* alphaContiguous = nullptr;
    if (alpha != nullptr) {
        alphaContiguous = l0op::Contiguous(alpha, uniqueExecutor.get());
        CHECK_RET(alphaContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto yDtype = yOut->GetDataType();
    int64_t dstDtype = static_cast<int64_t>(yDtype);

    std::tuple<aclTensor*, aclTensor*> result = l0op::RotateQuant(
        xContiguous, rotContiguous, alphaContiguous, axisValue, roundModeValue, scaleAlgValue,
        dstTypeMaxValue, transValue, dstDtype, yOut, scaleOut, uniqueExecutor.get());

    const aclTensor* y = std::get<0>(result);
    const aclTensor* scale = std::get<1>(result);
    CHECK_RET(y != nullptr && scale != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* yTensor = y;
    if (yDtype == op::DataType::DT_INT32) {
        ret = Int42Int32PackedTensor(y, yTensor, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }

    auto yResult = l0op::ViewCopy(yTensor, yOut, uniqueExecutor.get());
    CHECK_RET(yResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto scaleResult = l0op::ViewCopy(scale, scaleOut, uniqueExecutor.get());
    CHECK_RET(scaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRotateQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRotateQuant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
