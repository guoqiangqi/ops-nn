/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "aclnn_kernels/reshape.h"

#include "aclnn_add_layer_norm_quant_v2.h"
#include "norm/add_layer_norm_quant/op_host/op_api/add_layer_norm_quant.h"
#include "add_layer_norm_quant_v2.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace AddLayerNormQuantV2ACLNN {
constexpr int IDX_2 = 2;
constexpr int IDX_1 = 1;
constexpr int IDX_0 = 0;
constexpr int IDX_3 = 3;
constexpr int IDX_4 = 4;
constexpr int IDX_5 = 5;
const size_t MIN_SUPPORT_DIMS_NUMS = 1;
const uint64_t INT32_MAX_LIMIT = 2147483647;
const int64_t SIZE_MIN_LIMIT_310P = 32;
const size_t DIM_TWO = 2;

struct AddLayerNormQuantV2InputTensor {
    const aclTensor* x1;
    const aclTensor* x2;
    const aclTensor* gamma;
    const aclTensor* betaOptional;
    const aclTensor* biasOptional;
    const aclTensor* scales1;
    const aclTensor* scales2Optional;
    const aclTensor* zeroPoints1Optional;
    const aclTensor* zeroPoints2Optional;
};

struct AddLayerNormQuantV2OutputTensor {
    aclTensor* y1Out;
    aclTensor* y2Out;
    aclTensor* xOut;
    aclTensor* layernormRes;
    aclTensor* outScales1Out;
    aclTensor* outScales2Out;
};

struct ParamStruct {
    int64_t axis;
    double epsilon;
    bool divMode;
};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST_ZEROPOINT = {
    op::DataType::DT_INT32, op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE = {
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
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(scales1, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    return true;
}

static bool CheckXDtypeValid910BC(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* betaOptional, const aclTensor* xOut)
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
    const aclTensor* betaOptional, const aclTensor* biasOptional)
{
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints2Optional, ASCEND950_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints1Optional, ASCEND950_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }

    if (nullptr != scales2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scales2Optional, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }

    if (nullptr != betaOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(betaOptional, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }

    if (nullptr != biasOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(biasOptional, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    return true;
}

static bool CheckOutputDtypeValid(const aclTensor* y1Out, const aclTensor* y2Out, const aclTensor* xOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_MATCH(y2Out, op::DataType::DT_INT8, return false);
    OP_CHECK_DTYPE_NOT_MATCH(y1Out, op::DataType::DT_INT8, return false);
    return true;
}

static bool CheckOutputDtypeValid910BC(const aclTensor* y1Out, const aclTensor* y2Out)
{
    OP_CHECK_DTYPE_NOT_MATCH(y2Out, op::DataType::DT_INT8, return false);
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
    const aclTensor* betaOptional, const aclTensor* biasOptional)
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
    if (nullptr != biasOptional) {
        OP_CHECK_MAX_DIM(biasOptional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(biasOptional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(biasOptional), false);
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
    const aclTensor* x1, const aclTensor* x2, const aclTensor* y1Out, const aclTensor* y2Out, const aclTensor* xOut)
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

static inline bool IsRegbasePlatform()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    return Ops::NN::AclnnUtil::IsRegbase(curArch);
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
    if(formerDimNum < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's dim %ld should not greater than x1 tensor's dim %ld.", gammaDimNum, xDimNum);
        return false;
    }
    int64_t totalGammaNum = 1;
    for(int64_t i = 0; i < gammaDimNum; i++) {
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
    AddLayerNormQuantV2InputTensor& inputTensor, AddLayerNormQuantV2OutputTensor& outputTensor)
{
    CHECK_RET(CheckInputNotNull(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1),
    ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckOutputNotNull(outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut),
    ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckInputShapeDim(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1),
    ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOptionalParamShapeDim(inputTensor.scales2Optional, inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional, inputTensor.betaOptional, inputTensor.biasOptional),
    ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOutputShapeDim(outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut),
    ACLNN_ERR_PARAM_INVALID);

    if(IsSocVersion910BC_310P()) {
        CHECK_RET(CheckScalesZerosDtypeValid910BC(inputTensor.scales1, inputTensor.scales2Optional, inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckXDtypeValid910BC(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.betaOptional, outputTensor.xOut), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOutputDtypeValid910BC(outputTensor.y1Out, outputTensor.y2Out), ACLNN_ERR_PARAM_INVALID);

        CHECK_RET(CheckShapeSameWithX(inputTensor.x1, inputTensor.x2, outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckShapeSameWithGamma(inputTensor.gamma, inputTensor.scales1, inputTensor.scales2Optional, inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional), ACLNN_ERR_PARAM_INVALID);
        if(nullptr != inputTensor.betaOptional) {
            OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.betaOptional, return ACLNN_ERR_PARAM_INVALID);
        }
        CHECK_RET(CheckShapeGammaX(inputTensor.x1, inputTensor.gamma), ACLNN_ERR_PARAM_INVALID);
    } else {
        CHECK_RET(CheckInputDtypeValid(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1),
        ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOptionalParamDtypeValid(inputTensor.scales2Optional, inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional, inputTensor.betaOptional, inputTensor.biasOptional),
        ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOutputDtypeValid(outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut),
        ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static bool SimpleCheckNotNull(
    AddLayerNormQuantV2InputTensor& inputTensor, AddLayerNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_NULL(inputTensor.x1, return false);
    OP_CHECK_NULL(inputTensor.x2, return false);
    OP_CHECK_NULL(inputTensor.gamma, return false);
    OP_CHECK_NULL(inputTensor.scales1, return false);
    OP_CHECK_NULL(outputTensor.y1Out, return false);
    OP_CHECK_NULL(outputTensor.y2Out, return false);
    return true;
}

static bool CheckDtypeValidV2(AddLayerNormQuantV2InputTensor& inputTensor, AddLayerNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.x1, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.x2, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.gamma, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.scales1, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE, return false);
    if (nullptr != inputTensor.betaOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.betaOptional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    if (nullptr != inputTensor.biasOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.biasOptional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    if (nullptr != inputTensor.zeroPoints1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.zeroPoints1Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }

    OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.gamma, return false);

    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.y1Out, op::DataType::DT_INT8, return false);
    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.y2Out, op::DataType::DT_INT8, return false);
    if (nullptr != outputTensor.layernormRes) {
        OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.layernormRes, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.xOut, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    return true;
}

static bool CheckShapeDimV2(AddLayerNormQuantV2InputTensor& inputTensor, AddLayerNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_MAX_DIM(inputTensor.x1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.x2, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.gamma, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.scales1, MAX_SUPPORT_DIMS_NUMS, return false);
    if (nullptr != inputTensor.betaOptional) {
        OP_CHECK_MAX_DIM(inputTensor.betaOptional, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != inputTensor.biasOptional) {
        OP_CHECK_MAX_DIM(inputTensor.biasOptional, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != inputTensor.zeroPoints1Optional) {
        OP_CHECK_MAX_DIM(inputTensor.zeroPoints1Optional, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != inputTensor.scales2Optional) {
        OP_CHECK_MAX_DIM(inputTensor.scales2Optional, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != inputTensor.zeroPoints2Optional) {
        OP_CHECK_MAX_DIM(inputTensor.zeroPoints2Optional, MAX_SUPPORT_DIMS_NUMS, return false);
    }

    OP_CHECK_MIN_DIM(inputTensor.x1, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(inputTensor.x2, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(inputTensor.gamma, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(inputTensor.scales1, MIN_SUPPORT_DIMS_NUMS, return false);

    CHECK_RET(CheckDims(inputTensor.x1), false);
    CHECK_RET(CheckDims(inputTensor.x2), false);
    CHECK_RET(CheckDims(inputTensor.gamma), false);
    CHECK_RET(CheckDims(inputTensor.scales1), false);

    OP_CHECK_MAX_DIM(outputTensor.y1Out, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(outputTensor.y2Out, MAX_SUPPORT_DIMS_NUMS, return false);
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_MAX_DIM(outputTensor.xOut, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != outputTensor.layernormRes) {
        OP_CHECK_MAX_DIM(outputTensor.layernormRes, MAX_SUPPORT_DIMS_NUMS, return false);
    }

    OP_CHECK_MIN_DIM(outputTensor.y1Out, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(outputTensor.y2Out, MIN_SUPPORT_DIMS_NUMS, return false);
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_MIN_DIM(outputTensor.xOut, MIN_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != outputTensor.layernormRes) {
        OP_CHECK_MIN_DIM(outputTensor.layernormRes, MIN_SUPPORT_DIMS_NUMS, return false);
    }

    CHECK_RET(CheckDims(outputTensor.y1Out), false);
    CHECK_RET(CheckDims(outputTensor.y2Out), false);
    if (nullptr != outputTensor.xOut) {
        CHECK_RET(CheckDims(outputTensor.xOut), false);
    }
    if (nullptr != outputTensor.layernormRes) {
        CHECK_RET(CheckDims(outputTensor.layernormRes), false);
    }
    return true;
}

static bool CheckShapeV2(AddLayerNormQuantV2InputTensor& inputTensor, AddLayerNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, inputTensor.x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.y1Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.y2Out, return false);
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.xOut, return false);
    }
    if (nullptr != outputTensor.layernormRes) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.layernormRes, return false);
    }

    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.scales1, return false);
    if (nullptr != inputTensor.scales2Optional) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.scales2Optional, return false);
    }
    if (nullptr != inputTensor.zeroPoints1Optional) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.zeroPoints1Optional, return false);
    }
    if (nullptr != inputTensor.zeroPoints2Optional) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.zeroPoints2Optional, return false);
    }
    if (nullptr != inputTensor.betaOptional) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.betaOptional, return false);
    }
    if (nullptr != inputTensor.biasOptional) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.biasOptional, return false);
    }
    CHECK_RET(CheckShapeGammaX(inputTensor.x1, inputTensor.gamma), false);
    return true;
}

aclnnStatus ComputeAddLayerNormQuantV2(AddLayerNormQuantV2InputTensor& inputTensor, AddLayerNormQuantV2OutputTensor& outputTensor,
                ParamStruct& paramStruct, aclOpExecutor* executor)
{
    if (!SimpleCheckNotNull(inputTensor, outputTensor)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    CHECK_RET(CheckDtypeValidV2(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeDimV2(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeV2(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);

    bool isRegbase = IsRegbasePlatform();
    bool hasY2 = (nullptr != inputTensor.scales2Optional);

    if (isRegbase) {
        OP_LOGD("Regbase platform, use AddLayerNormQuant kernel (arch35).");
        auto addLayerNormQuantRes = l0op::AddLayerNormQuant(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.betaOptional,
                                                            inputTensor.biasOptional, inputTensor.scales1, inputTensor.scales2Optional,
                                                            inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional, "static",
                                                            paramStruct.epsilon, false, paramStruct.divMode, executor);

        auto y1KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_0>(addLayerNormQuantRes);
        auto y2KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_1>(addLayerNormQuantRes);
        auto xKernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_2>(addLayerNormQuantRes);
        auto outScales1KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_3>(addLayerNormQuantRes);
        auto outScales2KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_4>(addLayerNormQuantRes);

        CHECK_RET(y1KernelOut != nullptr && y2KernelOut != nullptr && xKernelOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto Y1ViewCopyResult = l0op::ViewCopy(y1KernelOut, outputTensor.y1Out, executor);
        CHECK_RET(Y1ViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

        if (hasY2) {
            auto viewCopyY2Result = l0op::ViewCopy(y2KernelOut, outputTensor.y2Out, executor);
            CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        auto viewCopyXResult = l0op::ViewCopy(xKernelOut, outputTensor.xOut, executor);
        CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

        if (nullptr != outputTensor.outScales1Out && nullptr != outScales1KernelOut) {
            auto viewCopyOutScales1Result = l0op::ViewCopy(outScales1KernelOut, outputTensor.outScales1Out, executor);
            CHECK_RET(viewCopyOutScales1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        if (nullptr != outputTensor.outScales2Out && nullptr != outScales2KernelOut) {
            auto viewCopyOutScales2Result = l0op::ViewCopy(outScales2KernelOut, outputTensor.outScales2Out, executor);
            CHECK_RET(viewCopyOutScales2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    } else {
        OP_LOGD("Non-Regbase platform, use AddLayerNormQuantV2 kernel.");
        auto addLayerNormQuantV2Res = l0op::AddLayerNormQuantV2(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.betaOptional,
                                                                inputTensor.biasOptional, inputTensor.scales1, inputTensor.scales2Optional,
                                                                inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional,
                                                                paramStruct.epsilon, paramStruct.divMode, executor);

        auto y1KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_0>(addLayerNormQuantV2Res);
        auto y2KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_1>(addLayerNormQuantV2Res);
        auto xKernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_2>(addLayerNormQuantV2Res);
        auto layernormResKernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_3>(addLayerNormQuantV2Res);
        auto outScales1KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_4>(addLayerNormQuantV2Res);
        auto outScales2KernelOut = std::get<AddLayerNormQuantV2ACLNN::IDX_5>(addLayerNormQuantV2Res);

        CHECK_RET(y1KernelOut != nullptr && y2KernelOut != nullptr && xKernelOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto Y1ViewCopyResult = l0op::ViewCopy(y1KernelOut, outputTensor.y1Out, executor);
        CHECK_RET(Y1ViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

        if (hasY2) {
            auto viewCopyY2Result = l0op::ViewCopy(y2KernelOut, outputTensor.y2Out, executor);
            CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        auto viewCopyXResult = l0op::ViewCopy(xKernelOut, outputTensor.xOut, executor);
        CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

        if (nullptr != outputTensor.layernormRes && nullptr != layernormResKernelOut) {
            auto viewCopyLayernormResResult = l0op::ViewCopy(layernormResKernelOut, outputTensor.layernormRes, executor);
            CHECK_RET(viewCopyLayernormResResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        if (nullptr != outputTensor.outScales1Out && nullptr != outScales1KernelOut) {
            auto viewCopyOutScales1Result = l0op::ViewCopy(outScales1KernelOut, outputTensor.outScales1Out, executor);
            CHECK_RET(viewCopyOutScales1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        if (nullptr != outputTensor.outScales2Out && nullptr != outScales2KernelOut) {
            auto viewCopyOutScales2Result = l0op::ViewCopy(outScales2KernelOut, outputTensor.outScales2Out, executor);
            CHECK_RET(viewCopyOutScales2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    return ACLNN_SUCCESS;
}

} // namespace AddLayerNormQuantV2ACLNN

aclnnStatus aclnnAddLayerNormQuantV2GetWorkspaceSize(
    const aclTensor *x1, const aclTensor *x2, const aclTensor *gamma,
    const aclTensor *scales1, const aclTensor *scales2Optional,
    const aclTensor *zeroPoints1Optional, const aclTensor *zeroPoints2Optional,
    const aclTensor *betaOptional, const aclTensor *biasOptional,
    int64_t axis, double epsilon, bool divMode,
    aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut, aclTensor* layerNormOut,
    aclTensor* outScales1Out, aclTensor* outScales2Out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gamma, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scales1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y1Out, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y2Out, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(xOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(outScales1Out, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(outScales2Out, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);

    AddLayerNormQuantV2ACLNN::AddLayerNormQuantV2InputTensor inputTensor;
    inputTensor.x1 = x1;
    inputTensor.x2 = x2;
    inputTensor.gamma = gamma;
    inputTensor.betaOptional = betaOptional;
    inputTensor.biasOptional = biasOptional;
    inputTensor.scales1 = scales1;
    inputTensor.scales2Optional = scales2Optional;
    inputTensor.zeroPoints1Optional = zeroPoints1Optional;
    inputTensor.zeroPoints2Optional = zeroPoints2Optional;

    AddLayerNormQuantV2ACLNN::AddLayerNormQuantV2OutputTensor outputTensor;
    outputTensor.y1Out = y1Out;
    outputTensor.y2Out = y2Out;
    outputTensor.xOut = xOut;
    outputTensor.layernormRes = layerNormOut;
    outputTensor.outScales1Out = outScales1Out;
    outputTensor.outScales2Out = outScales2Out;

    AddLayerNormQuantV2ACLNN::ParamStruct paramStruct;
    paramStruct.axis = axis;
    paramStruct.epsilon = epsilon;
    paramStruct.divMode = divMode;

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = AddLayerNormQuantV2ACLNN::ComputeAddLayerNormQuantV2(inputTensor, outputTensor, paramStruct, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    *executor = uniqueExecutor.release();
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddLayerNormQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    OP_CHECK_NULL(workspace, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);

    auto ret = executor->RunKernel((char*)workspace, workspaceSize, stream);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
