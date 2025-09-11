/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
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

#include "add_rms_norm_quant.h"
#include "aclnn_add_rms_norm_quant_v2.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace AddRmsNormQuantV2ACLNN {
constexpr int IDX_2 = 2;
constexpr int IDX_1 = 1;
constexpr int IDX_0 = 0;
const size_t MIN_SUPPORT_DIMS_NUMS = 1;
const uint64_t INT32_MAX_LIMIT = 2147483647;
const int64_t SIZE_MIN_LIMIT_310P = 32;

static const std::initializer_list<op::DataType> ASCEND910_95_DTYPE_SUPPORT_LIST_ZEROPOINT = {
    op::DataType::DT_INT32, op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT = {
    op::DataType::DT_INT32, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X = {
    op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE = {
    op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static bool CheckInputNotNull(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1)
{
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(scales1, return false);
    OP_CHECK_NULL(gamma, return false);
    return true;
}

static bool CheckOutputNotNull(aclTensor* y1Out, aclTensor* y2Out, const aclTensor* xOut)
{
    OP_CHECK_NULL(y1Out, return false);
    OP_CHECK_NULL(y2Out, return false);
    OP_CHECK_NULL(xOut, return false);
    return true;
}

static bool CheckInputDtypeValid(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(scales1, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    return true;
}

static bool CheckXDtypeValid910BC(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* betaOptional, aclTensor* xOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    if (nullptr != betaOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(betaOptional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    return true;
}

static bool CheckScalesZerosDtypeValid910BC(
    const aclTensor* scales1Optional, const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional,
    const aclTensor* zeroPoints2Optional)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(scales1Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE, return false);
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(
            zeroPoints2Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(
            zeroPoints1Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }

    if (nullptr != scales2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scales2Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE, return false);
    }
    return true;
}

static bool CheckOptionalParamDtypeValid(
    const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
    const aclTensor* betaOptional)
{
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints2Optional, ASCEND910_95_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints1Optional, ASCEND910_95_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }

    if (nullptr != scales2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scales2Optional, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }

    if (nullptr != betaOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(betaOptional, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    return true;
}

static bool CheckOutputDtypeValid(aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, ASCEND910_95_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_MATCH(y2Out, op::DataType::DT_INT8, return false); // Mandatory output
    OP_CHECK_DTYPE_NOT_MATCH(y1Out, op::DataType::DT_INT8, return false);
    return true;
}

static bool CheckOutputDtypeValid910BC(aclTensor* y1Out, aclTensor* y2Out)
{
    OP_CHECK_DTYPE_NOT_MATCH(y2Out, op::DataType::DT_INT8, return false); // Mandatory output
    OP_CHECK_DTYPE_NOT_MATCH(y1Out, op::DataType::DT_INT8, return false);
    return true;
}

static bool CheckInputShapeDim(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1)
{
    OP_CHECK_MAX_DIM(x2, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(x1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(scales1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_SUPPORT_DIMS_NUMS, return false);

    OP_CHECK_MIN_DIM(x2, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(x1, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(scales1, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(gamma, MIN_SUPPORT_DIMS_NUMS, return false);

    CHECK_RET(CheckDims(x2), false);
    CHECK_RET(CheckDims(x1), false);
    CHECK_RET(CheckDims(scales1), false);
    CHECK_RET(CheckDims(gamma), false);
    return true;
}

static bool CheckOptionalParamShapeDim(
    const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
    const aclTensor* betaOptional)
{
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_MAX_DIM(zeroPoints2Optional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(zeroPoints2Optional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(zeroPoints2Optional), false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_MAX_DIM(zeroPoints1Optional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(zeroPoints1Optional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(zeroPoints1Optional), false);
    }
    if (nullptr != scales2Optional) {
        OP_CHECK_MAX_DIM(scales2Optional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(scales2Optional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(scales2Optional), false);
    }
    if (nullptr != betaOptional) {
        OP_CHECK_MAX_DIM(betaOptional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(betaOptional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(betaOptional), false);
    }
    return true;
}

static bool CheckOutputShapeDim(aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut)
{
    OP_CHECK_MAX_DIM(xOut, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(y2Out, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(y1Out, MAX_SUPPORT_DIMS_NUMS, return false);

    OP_CHECK_MIN_DIM(xOut, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(y2Out, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(y1Out, MIN_SUPPORT_DIMS_NUMS, return false);

    CHECK_RET(CheckDims(xOut), false);
    CHECK_RET(CheckDims(y1Out), false);
    CHECK_RET(CheckDims(y2Out), false);
    return true;
}

static bool CheckShapeSameWithX(
    const aclTensor* x1, const aclTensor* x2, aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut)
{
    OP_CHECK_SHAPE_NOT_EQUAL(x1, x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, y1Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, y2Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, xOut, return false);

    return true;
}

static bool CheckShapeSameWithGamma(
    const aclTensor* gamma, const aclTensor* scales1, const aclTensor* scales2Optional,
    const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional)
{
    OP_CHECK_SHAPE_NOT_EQUAL(gamma, scales1, return false);
    if (nullptr != scales2Optional) {
        OP_CHECK_SHAPE_NOT_EQUAL(gamma, scales2Optional, return false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_SHAPE_NOT_EQUAL(gamma, zeroPoints1Optional, return false);
    }
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_SHAPE_NOT_EQUAL(gamma, zeroPoints2Optional, return false);
    }
    return true;
}

static bool IsSocVersion310P()
{
    if (op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND310P) {
        return true;
    }
    return false;
}

static bool IsSocVersion910BC_310P()
{
    if (op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND910B ||
        op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND910_93 ||
        op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND310P) {
        return true;
    }
    return false;
}

static inline bool CheckShapeGammaX(const aclTensor* x1, const aclTensor* gamma) {
    const auto& xShape = x1->GetViewShape();
    const auto& gammaShape = gamma->GetViewShape();
    int64_t gammaDimNum = gammaShape.GetDimNum();
    int64_t xDimNum = xShape.GetDimNum();
    int64_t formerDimNum = xDimNum - gammaDimNum;
    // gamma的dim必须小于x的dim
    if(formerDimNum < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's dim %ld should not greater than x1 tensor's dim %ld.", gammaDimNum, xDimNum);
        return false;
    }
    int64_t totalGammaNum = 1;
    for(int64_t i = 0; i < gammaDimNum; i++) {
        // gamma和x的shape后N维，每一维对应的大小应该相等
        if (xShape.GetDim(formerDimNum + i) != gammaShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's shape dim %ld is %ld, is not equal to x1 %ld.", i, gammaShape.GetDim(i), xShape.GetDim(formerDimNum + i));
            return false;
        } else {
            totalGammaNum = totalGammaNum * gammaShape.GetDim(i);
        }
    }
        
    if(IsSocVersion310P()) {
        if (totalGammaNum < SIZE_MIN_LIMIT_310P) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's size %ld is smaller than %ld.", totalGammaNum, SIZE_MIN_LIMIT_310P);
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1,
    const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
    const aclTensor* betaOptional, aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut)
{
    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(CheckInputNotNull(x1, x2, gamma, scales1), ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckOutputNotNull(y1Out, y2Out, xOut), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入/输出的shape最大不超过8维，最小1维，每个维度的值不能大于int32
    CHECK_RET(CheckInputShapeDim(x1, x2, gamma, scales1), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
        CheckOptionalParamShapeDim(scales2Optional, zeroPoints1Optional, zeroPoints2Optional, betaOptional),
        ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOutputShapeDim(y1Out, y2Out, xOut), ACLNN_ERR_PARAM_INVALID);

    if (IsSocVersion910BC_310P()) {
        // 3. 检查输入/输出的数据类型是否合法
        CHECK_RET(
            CheckScalesZerosDtypeValid910BC(scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional),
            ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckXDtypeValid910BC(x1, x2, gamma, betaOptional, xOut), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOutputDtypeValid910BC(y1Out, y2Out), ACLNN_ERR_PARAM_INVALID);

        // 4. 检查输入输出shape的一致性
        CHECK_RET(CheckShapeSameWithX(x1, x2, y1Out, y2Out, xOut), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(
            CheckShapeSameWithGamma(gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional),
            ACLNN_ERR_PARAM_INVALID);
        if (nullptr != betaOptional) {
            OP_CHECK_SHAPE_NOT_EQUAL(gamma, betaOptional, return ACLNN_ERR_PARAM_INVALID);
        }
        // 检查x和gamma的shape关系
        CHECK_RET(CheckShapeGammaX(x1, gamma), ACLNN_ERR_PARAM_INVALID);
    } else {
        // 2. 检查输入/输出的数据类型是否合法
        CHECK_RET(CheckInputDtypeValid(x1, x2, gamma, scales1), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(
            CheckOptionalParamDtypeValid(scales2Optional, zeroPoints1Optional, zeroPoints2Optional, betaOptional),
            ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOutputDtypeValid(y1Out, y2Out, xOut), ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ComputeAddRmsNormQuant(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1,
    const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
    const aclTensor* betaOptional, int64_t axis, double epsilon, bool divMode, aclTensor* y1Out, aclTensor* y2Out,
    aclTensor* xOut, aclOpExecutor* executor)
{
    aclTensor* xKernelOut = nullptr;
    aclTensor* y2KernelOut = nullptr;
    aclTensor* y1KernelOut = nullptr;
    bool hasY2 = (nullptr != scales2Optional);

    auto addRmsNormQuantRes = l0op::AddRmsNormQuant(
        x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional, betaOptional, axis, epsilon,
        divMode, executor);

    y2KernelOut = std::get<AddRmsNormQuantV2ACLNN::IDX_1>(addRmsNormQuantRes);
    y1KernelOut = std::get<AddRmsNormQuantV2ACLNN::IDX_0>(addRmsNormQuantRes);
    xKernelOut = std::get<AddRmsNormQuantV2ACLNN::IDX_2>(addRmsNormQuantRes);

    // 不支持空Tensor
    CHECK_RET(xKernelOut != nullptr && y2KernelOut != nullptr && y1KernelOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将 y1ComputeOut 结果拷贝到 y1 上
    auto Y1ViewCopyResult = l0op::ViewCopy(y1KernelOut, y1Out, executor);
    CHECK_RET(Y1ViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 传了scales2的时候才拷贝y2
    if (hasY2) {
        // 将 y2KernelOut 结果拷贝到 y2 上
        auto viewCopyY2Result = l0op::ViewCopy(y2KernelOut, y2Out, executor);
        CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 将 xKernelOut 结果拷贝到 x 上
    auto viewCopyXResult = l0op::ViewCopy(xKernelOut, xOut, executor);
    CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static const aclTensor* GetTensorContiguous(const aclTensor* inTensor, aclOpExecutor* executor)
{
    if (nullptr == inTensor) {
        return nullptr;
    }
    return l0op::Contiguous(inTensor, executor);
}
} // namespace AddRmsNormQuantV2ACLNN

aclnnStatus aclnnAddRmsNormQuantV2GetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1,
    const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
    const aclTensor* betaOptional, int64_t axis, double epsilon, bool divMode, aclTensor* y1Out, aclTensor* y2Out,
    aclTensor* xOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnAddRmsNormQuantV2GetWorkspaceSize.");
    L2_DFX_PHASE_1(
        aclnnAddRmsNormQuantV2,
        DFX_IN(
            x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional, betaOptional, axis,
            epsilon, divMode),
        DFX_OUT(y1Out, y2Out, xOut));

    // 创建OpExecutor
    auto uniqueExecutorForV2 = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutorForV2.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    auto ret = AddRmsNormQuantV2ACLNN::CheckParams(
        x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional, betaOptional, y1Out, y2Out,
        xOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 支持空tensor
    bool anyEmptyTensor = x1->IsEmpty() || gamma->IsEmpty() || y2Out->IsEmpty();
    if (anyEmptyTensor) {
        OP_LOGW("Got empty tensor in aclnnAddRmsNormQuantV2!");
        *workspaceSize = 0;
        uniqueExecutorForV2.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的tensor，可选输入不做判空校验
    auto x1Cont = l0op::Contiguous(x1, uniqueExecutorForV2.get());
    auto x2Cont = l0op::Contiguous(x2, uniqueExecutorForV2.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutorForV2.get());

    CHECK_RET(x1Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto s1Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguous(scales1, uniqueExecutorForV2.get());
    auto s2Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguous(scales2Optional, uniqueExecutorForV2.get());
    auto z1Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguous(zeroPoints1Optional, uniqueExecutorForV2.get());
    auto z2Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguous(zeroPoints2Optional, uniqueExecutorForV2.get());
    auto betaCont = AddRmsNormQuantV2ACLNN::GetTensorContiguous(betaOptional, uniqueExecutorForV2.get());

    ret = AddRmsNormQuantV2ACLNN::ComputeAddRmsNormQuant(
        x1Cont, x2Cont, gammaCont, s1Cont, s2Cont, z1Cont, z2Cont, betaCont, axis, epsilon, divMode, y1Out, y2Out, xOut,
        uniqueExecutorForV2.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutorForV2->GetWorkspaceSize();
    uniqueExecutorForV2.ReleaseTo(executor);
    OP_LOGD("Finish aclnnAddRmsNormQuantV2GetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddRmsNormQuantV2);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
