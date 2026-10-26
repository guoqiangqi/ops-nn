/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn/aclnn_base.h"
#include "op_api/op_api_def_nn.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "op_common/log/log.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"

#include "aclnn_add_rms_norm_quant_v2.h"
#include "norm/add_rms_norm_quant/op_host/op_api/add_rms_norm_quant.h"

using namespace op;
#ifdef __cplusplus
template <typename ExecutorPtr>
static void SetWorkspaceAndRelease(ExecutorPtr& uniqueExecutor, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
}

extern "C" {
#endif

namespace AddRmsNormQuantV2ACLNN {
constexpr int IDX_2 = 2;
constexpr int IDX_1 = 1;
constexpr int IDX_0 = 0;
constexpr int IDX_3 = 3;
const size_t MIN_SUPPORT_DIMS_NUMS = 1;
const uint64_t INT32_MAX_LIMIT = 2147483647;
const int64_t SIZE_MIN_LIMIT_310P = 32;
const size_t DIM_TWO = 2;
// 结构化日志宏（OP_LOGE_FOR_*/OP_LOGE_WITH_*）的 entityName 参数来源
constexpr const char* OP_NAME = "aclnnAddRmsNormQuantV2";

struct AddRmsNormQuantV2InputTensor {
    const aclTensor* x1;
    const aclTensor* x2;
    const aclTensor* gamma;
    const aclTensor* betaOptional;
    const aclTensor* scales1;
    const aclTensor* scales2Optional;
    const aclTensor* zeroPoints1Optional;
    const aclTensor* zeroPoints2Optional;
};

struct AddRmsNormQuantV2OutputTensor {
    aclTensor* y1Out;
    aclTensor* y2Out;
    aclTensor* resOut;
    aclTensor* xOut;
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

static const std::initializer_list<op::DataType> ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X = {op::DataType::DT_FLOAT16,
                                                                                              op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE = {
    op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST_Y = {
    op::DataType::DT_INT8, op::DataType::DT_HIFLOAT8, op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN};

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

static bool IsRegbase() { return Ops::NN::AclnnUtil::IsRegbase(); }

static bool CheckInputNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                              const aclTensor* scales1)
{
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(scales1, return false);
    OP_CHECK_NULL(gamma, return false);
    return true;
}

static bool CheckOutputNotNull(aclTensor* y1Out, aclTensor* y2Out, const aclTensor* xOut, const aclTensor* resOut)
{
    OP_CHECK_NULL(y1Out, return false);
    OP_CHECK_NULL(y2Out, return false);
    OP_CHECK_NULL(xOut, return false);
    if (nullptr != resOut) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The rmsNormOut tensor should be nullptr in computeV1.");
        return false;
    }
    return true;
}

static bool CheckInputDtypeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                 const aclTensor* scales1)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(scales1, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    return true;
}

static bool CheckXDtypeValid910BC(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                  const aclTensor* betaOptional, const aclTensor* xOut)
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

static bool CheckScalesZerosDtypeValid910BC(const aclTensor* scales1Optional, const aclTensor* scales2Optional,
                                            const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(scales1Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE, return false);
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints2Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT,
                                   return false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints1Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT,
                                   return false);
    }

    if (nullptr != scales2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scales2Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE, return false);
    }
    return true;
}

static bool CheckOptionalParamDtypeValid(const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional,
                                         const aclTensor* zeroPoints2Optional, const aclTensor* betaOptional)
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
    return true;
}

static bool CheckOutputDtypeValid(const aclTensor* y1Out, const aclTensor* y2Out, const aclTensor* xOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    if (IsRegbase()) {
        OP_CHECK_DTYPE_NOT_SUPPORT(y2Out, ASCEND950_DTYPE_SUPPORT_LIST_Y, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(y1Out, ASCEND950_DTYPE_SUPPORT_LIST_Y, return false);
    } else {
        OP_CHECK_DTYPE_NOT_MATCH(y2Out, op::DataType::DT_INT8, return false);
        OP_CHECK_DTYPE_NOT_MATCH(y1Out, op::DataType::DT_INT8, return false);
    }
    return true;
}

static bool CheckOutputDtypeValid910BC(const aclTensor* y1Out, const aclTensor* y2Out)
{
    OP_CHECK_DTYPE_NOT_MATCH(y2Out, op::DataType::DT_INT8, return false); // Mandatory output
    OP_CHECK_DTYPE_NOT_MATCH(y1Out, op::DataType::DT_INT8, return false);
    return true;
}

static bool CheckInputShapeDim(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                               const aclTensor* scales1)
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

static bool CheckOptionalParamShapeDim(const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional,
                                       const aclTensor* zeroPoints2Optional, const aclTensor* betaOptional)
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

static bool CheckShapeSameWithX(const aclTensor* x1, const aclTensor* x2, const aclTensor* y1Out,
                                const aclTensor* y2Out, const aclTensor* xOut)
{
    OP_CHECK_SHAPE_NOT_EQUAL(x1, x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, y1Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, y2Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, xOut, return false);

    return true;
}

static bool CheckShapeSameWithGamma(const aclTensor* gamma, const aclTensor* scales1, const aclTensor* scales2Optional,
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

static inline bool CheckGammaShapeX(const aclTensor* x1, const op::Shape& gammaShape)
{
    const auto& xShape = x1->GetViewShape();
    int64_t gammaDimNum = gammaShape.GetDimNum();
    int64_t xDimNum = xShape.GetDimNum();
    int64_t formerDimNum = xDimNum - gammaDimNum;
    // gamma的dim必须小于x的dim
    if (formerDimNum < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's dim %ld should not greater than x1 tensor's dim %ld.",
                gammaDimNum, xDimNum);
        return false;
    }
    int64_t totalGammaNum = 1;
    for (int64_t i = 0; i < gammaDimNum; i++) {
        // gamma和x的shape后N维，每一维对应的大小应该相等
        if (xShape.GetDim(formerDimNum + i) != gammaShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's shape dim %ld is %ld, is not equal to x1 %ld.", i,
                    gammaShape.GetDim(i), xShape.GetDim(formerDimNum + i));
            return false;
        } else {
            totalGammaNum = totalGammaNum * gammaShape.GetDim(i);
        }
    }

    if (IsSocVersion310P()) {
        if (totalGammaNum < SIZE_MIN_LIMIT_310P) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The gamma tensor's size %ld is smaller than %ld.", totalGammaNum,
                    SIZE_MIN_LIMIT_310P);
            return false;
        }
    }
    return true;
}

static inline bool CheckShapeGammaX(const aclTensor* x1, const aclTensor* gamma)
{
    return CheckGammaShapeX(x1, gamma->GetViewShape());
}

static aclnnStatus CheckParams(AddRmsNormQuantV2InputTensor& inputTensor, AddRmsNormQuantV2OutputTensor& outputTensor)
{
    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(CheckInputNotNull(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1),
              ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckOutputNotNull(outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut, outputTensor.resOut),
              ACLNN_ERR_PARAM_NULLPTR);

    // 3. 检查输入/输出的shape大小
    CHECK_RET(CheckInputShapeDim(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOptionalParamShapeDim(inputTensor.scales2Optional, inputTensor.zeroPoints1Optional,
                                         inputTensor.zeroPoints2Optional, inputTensor.betaOptional),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOutputShapeDim(outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut), ACLNN_ERR_PARAM_INVALID);

    if (IsSocVersion910BC_310P()) {
        // 3. 检查输入/输出的数据类型是否合法
        CHECK_RET(CheckScalesZerosDtypeValid910BC(inputTensor.scales1, inputTensor.scales2Optional,
                                                  inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional),
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckXDtypeValid910BC(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.betaOptional,
                                        outputTensor.xOut),
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOutputDtypeValid910BC(outputTensor.y1Out, outputTensor.y2Out), ACLNN_ERR_PARAM_INVALID);

        // 4. 检查输入输出shape的一致性
        CHECK_RET(CheckShapeSameWithX(inputTensor.x1, inputTensor.x2, outputTensor.y1Out, outputTensor.y2Out,
                                      outputTensor.xOut),
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckShapeSameWithGamma(inputTensor.gamma, inputTensor.scales1, inputTensor.scales2Optional,
                                          inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional),
                  ACLNN_ERR_PARAM_INVALID);
        if (nullptr != inputTensor.betaOptional) {
            OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.betaOptional, return ACLNN_ERR_PARAM_INVALID);
        }
        // 检查x和gamma的shape关系
        CHECK_RET(CheckShapeGammaX(inputTensor.x1, inputTensor.gamma), ACLNN_ERR_PARAM_INVALID);
    } else {
        // 2. 检查输入/输出的数据类型是否合法
        CHECK_RET(CheckInputDtypeValid(inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1),
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOptionalParamDtypeValid(inputTensor.scales2Optional, inputTensor.zeroPoints1Optional,
                                               inputTensor.zeroPoints2Optional, inputTensor.betaOptional),
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckOutputDtypeValid(outputTensor.y1Out, outputTensor.y2Out, outputTensor.xOut),
                  ACLNN_ERR_PARAM_INVALID);

        // 950: shape consistency checks
        CHECK_RET(CheckShapeSameWithX(inputTensor.x1, inputTensor.x2, outputTensor.y1Out, outputTensor.y2Out,
                                      outputTensor.xOut),
                  ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckShapeGammaX(inputTensor.x1, inputTensor.gamma), ACLNN_ERR_PARAM_INVALID);
        if (nullptr != inputTensor.betaOptional) {
            OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.gamma, inputTensor.betaOptional, return ACLNN_ERR_PARAM_INVALID);
        }
        if (nullptr != outputTensor.resOut) {
            OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.resOut, return ACLNN_ERR_PARAM_INVALID);
        }
    }
    return ACLNN_SUCCESS;
}

static bool SimpleCheckNotNull(AddRmsNormQuantV2InputTensor& inputTensor, AddRmsNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_NULL(inputTensor.x1, return false);
    OP_CHECK_NULL(inputTensor.x2, return false);
    OP_CHECK_NULL(inputTensor.gamma, return false);
    OP_CHECK_NULL(inputTensor.scales1, return false);
    OP_CHECK_NULL(outputTensor.y1Out, return false);
    OP_CHECK_NULL(outputTensor.y2Out, return false);
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        OP_CHECK_NULL(outputTensor.xOut, return false);
    }
    return true;
}

// 量化参数的"等效类型"：非空路径在进入 CheckParamsV2（经 PreprocessV2Inputs）前，已由
// TransformRegbaseQuantParams 按以下规则完成类型换算（regbase 且 x1 为 FP16/BF16 时：
// zeroPoints1 INT8 -> INT32；scales1 为 FP16 且需要 FP32 时提升为 FP32），CheckDtypeValidV2
// 实际校验的是换算后的类型。空 Tensor 早退分支复用 CheckParamsV2 时不创建 executor 算子，
// 本函数以相同规则做纯 dtype 等效计算，保证空/非空接受面一致（既有 ARNQV2_compat_*_empty*
// 空用例的 z8/s16 量化参数组合不回归，A-05/A-06）。对非 regbase 路径 SpecialTransform 已在
// 早退判断前完成换算（inputTensorOri 即换算后状态），返回原始 dtype 即可。
struct EffectiveQuantDtypes {
    op::DataType scales1Dtype;
    op::DataType zeroPoints1Dtype;
};

static EffectiveQuantDtypes GetEffectiveQuantDtypes(const AddRmsNormQuantV2InputTensor& inputTensor)
{
    EffectiveQuantDtypes effDtypes{inputTensor.scales1->GetDataType(), op::DataType::DT_UNDEFINED};
    if (inputTensor.zeroPoints1Optional != nullptr) {
        effDtypes.zeroPoints1Dtype = inputTensor.zeroPoints1Optional->GetDataType();
    }
    if (!IsRegbase()) {
        return effDtypes;
    }
    const op::DataType xDtype = inputTensor.x1->GetDataType();
    if (xDtype != op::DataType::DT_FLOAT16 && xDtype != op::DataType::DT_BF16) {
        return effDtypes;
    }
    const auto isNonFp16 = [](const aclTensor* tensor) {
        return tensor != nullptr && tensor->GetDataType() != op::DataType::DT_FLOAT16;
    };
    const bool needFp32Scale = xDtype == op::DataType::DT_BF16 || isNonFp16(inputTensor.scales2Optional) ||
                               isNonFp16(inputTensor.zeroPoints1Optional) || isNonFp16(inputTensor.zeroPoints2Optional);
    if (effDtypes.scales1Dtype == op::DataType::DT_FLOAT16 && needFp32Scale) {
        effDtypes.scales1Dtype = op::DataType::DT_FLOAT;
    }
    if (effDtypes.zeroPoints1Dtype == op::DataType::DT_INT8) {
        effDtypes.zeroPoints1Dtype = op::DataType::DT_INT32;
    }
    return effDtypes;
}

static bool CheckCommonDtypeRelationV2(const AddRmsNormQuantV2InputTensor& inputTensor,
                                       const AddRmsNormQuantV2OutputTensor& outputTensor,
                                       const EffectiveQuantDtypes& effDtypes)
{
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.gamma, return false);
    OP_CHECK_DTYPE_NOT_SAME(outputTensor.y1Out, outputTensor.y2Out, return false);
    if (inputTensor.betaOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.betaOptional, return false);
    }
    if (inputTensor.scales2Optional != nullptr) {
        // scales1 按等效类型比较（见 GetEffectiveQuantDtypes）
        if (effDtypes.scales1Dtype != inputTensor.scales2Optional->GetDataType()) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                OP_NAME, "scales1 and scales2Optional",
                std::string(op::ToString(effDtypes.scales1Dtype).GetString()) + " vs " +
                    op::ToString(inputTensor.scales2Optional->GetDataType()).GetString(),
                "they must have the same dtype");
            return false;
        }
    }
    if (inputTensor.zeroPoints1Optional != nullptr && inputTensor.zeroPoints2Optional != nullptr) {
        // zeroPoints1 按等效类型比较（见 GetEffectiveQuantDtypes）
        if (effDtypes.zeroPoints1Dtype != inputTensor.zeroPoints2Optional->GetDataType()) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                OP_NAME, "zeroPoints1Optional and zeroPoints2Optional",
                std::string(op::ToString(effDtypes.zeroPoints1Dtype).GetString()) + " vs " +
                    op::ToString(inputTensor.zeroPoints2Optional->GetDataType()).GetString(),
                "they must have the same dtype");
            return false;
        }
    }
    if (outputTensor.xOut != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, outputTensor.xOut, return false);
    }
    if (outputTensor.resOut != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, outputTensor.resOut, return false);
    }
    return true;
}

static bool CheckRegbaseDtypeCombinationV2(const aclTensor* x1, const op::DataType scales1Dtype,
                                           const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
                                           const op::DataType zeroPoints1Dtype)
{
    const op::DataType xDtype = x1->GetDataType();
    const bool hasZeroPoints = (zeroPoints1Optional != nullptr) || (zeroPoints2Optional != nullptr);
    // zeroPoints1 使用等效类型（见 GetEffectiveQuantDtypes）；zeroPoints2 无换算规则，使用原始 dtype
    const op::DataType zeroPointsDtype = (zeroPoints1Optional != nullptr) ?
                                             zeroPoints1Dtype :
                                             ((zeroPoints2Optional != nullptr) ? zeroPoints2Optional->GetDataType() :
                                                                                 op::DataType::DT_UNDEFINED);

    if (xDtype == op::DataType::DT_FLOAT) {
        if (scales1Dtype != op::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "scales1", op::ToString(scales1Dtype).GetString(), "FLOAT32");
            return false;
        }
        if (hasZeroPoints && zeroPointsDtype != op::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "zeroPoints", op::ToString(zeroPointsDtype).GetString(), "FLOAT32");
            return false;
        }
        return true;
    }

    if (!(scales1Dtype == xDtype || scales1Dtype == op::DataType::DT_FLOAT)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            OP_NAME, "scales1", op::ToString(scales1Dtype).GetString(),
            "when x1 is FLOAT16 or BFLOAT16, scales1 must have the same dtype as x1 or be FLOAT32");
        return false;
    }
    if (!hasZeroPoints) {
        return true;
    }
    if (scales1Dtype == op::DataType::DT_FLOAT) {
        if (!(zeroPointsDtype == op::DataType::DT_FLOAT || zeroPointsDtype == op::DataType::DT_INT32)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                OP_NAME, "zeroPoints", op::ToString(zeroPointsDtype).GetString(),
                "when scales1 is FLOAT32, zeroPoints must be FLOAT32 or INT32 on Ascend 950");
            return false;
        }
    } else if (zeroPointsDtype != xDtype) {
        OP_LOGE_FOR_INVALID_DTYPE(OP_NAME, "zeroPoints", op::ToString(zeroPointsDtype).GetString(),
                                  op::ToString(xDtype).GetString());
        return false;
    }
    return true;
}

aclnnStatus ComputeAddRmsNormQuantV1(AddRmsNormQuantV2InputTensor& inputTensor,
                                     AddRmsNormQuantV2OutputTensor& outputTensor, ParamStruct& paramStruct,
                                     aclOpExecutor* executor)
{
    auto ret = CheckParams(inputTensor, outputTensor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    aclTensor* xKernelOut = nullptr;
    aclTensor* y2KernelOut = nullptr;
    aclTensor* y1KernelOut = nullptr;
    bool hasY2 = (nullptr != inputTensor.scales2Optional);

    int dstType = IsRegbase() ? static_cast<int>(outputTensor.y1Out->GetDataType()) :
                                static_cast<int>(op::DataType::DT_INT8);

    auto addRmsNormQuantRes = l0op::AddRmsNormQuant(
        inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.scales1, inputTensor.scales2Optional,
        inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional, inputTensor.betaOptional, paramStruct.axis,
        paramStruct.epsilon, paramStruct.divMode, dstType, executor);

    y2KernelOut = std::get<AddRmsNormQuantV2ACLNN::IDX_1>(addRmsNormQuantRes);
    y1KernelOut = std::get<AddRmsNormQuantV2ACLNN::IDX_0>(addRmsNormQuantRes);
    xKernelOut = std::get<AddRmsNormQuantV2ACLNN::IDX_2>(addRmsNormQuantRes);

    // 不支持空Tensor
    CHECK_RET(xKernelOut != nullptr && y2KernelOut != nullptr && y1KernelOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将 y1ComputeOut 结果拷贝到 y1 上
    auto Y1ViewCopyResult = l0op::ViewCopy(y1KernelOut, outputTensor.y1Out, executor);
    CHECK_RET(Y1ViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 传了scales2的时候才拷贝y2
    if (hasY2) {
        // 将 y2KernelOut 结果拷贝到 y2 上
        auto viewCopyY2Result = l0op::ViewCopy(y2KernelOut, outputTensor.y2Out, executor);
        CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 将 xKernelOut 结果拷贝到 x 上
    auto viewCopyXResult = l0op::ViewCopy(xKernelOut, outputTensor.xOut, executor);
    CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static bool CheckDtypeValidV2For910BAnd310P(AddRmsNormQuantV2InputTensor& inputTensor,
                                            AddRmsNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.x1, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.x2, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.gamma, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.scales1, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_SCALE, return false);
    if (nullptr != inputTensor.betaOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.betaOptional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    if (nullptr != inputTensor.zeroPoints1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.zeroPoints1Optional, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_ZEROPOINT,
                                   return false);
    }

    OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(inputTensor.x1, inputTensor.gamma, return false);

    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.y1Out, op::DataType::DT_INT8, return false);
    OP_CHECK_DTYPE_NOT_MATCH(outputTensor.y2Out, op::DataType::DT_INT8, return false); // Mandatory output
    if (nullptr != outputTensor.resOut) {
        OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.resOut, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.xOut, ASCEND910BC_AND_310P_DTYPE_SUPPORT_LIST_X, return false);
    }
    return true;
}

static bool CheckDtypeValidV2(AddRmsNormQuantV2InputTensor& inputTensor, AddRmsNormQuantV2OutputTensor& outputTensor)
{
    if (!IsRegbase()) {
        return CheckDtypeValidV2For910BAnd310P(inputTensor, outputTensor);
    }
    // 量化参数按"等效类型"校验（见 GetEffectiveQuantDtypes 说明）：非空路径进入本函数前
    // TransformRegbaseQuantParams 已完成相同规则的换算，本函数对换算后类型校验、语义不变；
    // 空 Tensor 早退分支（未换算）复用本函数时按相同规则纯计算等效类型。
    const EffectiveQuantDtypes effDtypes = GetEffectiveQuantDtypes(inputTensor);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.x1, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.x2, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.gamma, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.scales1, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    if (nullptr != inputTensor.betaOptional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.betaOptional, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    if (nullptr != inputTensor.zeroPoints1Optional &&
        !op::CheckType(effDtypes.zeroPoints1Dtype, ASCEND950_DTYPE_SUPPORT_LIST_ZEROPOINT)) {
        OP_LOGE_WITH_INVALID_INPUT_DTYPE(OP_NAME, "zeroPoints1Optional",
                                         op::ToString(effDtypes.zeroPoints1Dtype).GetString(),
                                         op::ToString(ASCEND950_DTYPE_SUPPORT_LIST_ZEROPOINT).GetString());
        return false;
    }
    if (nullptr != inputTensor.scales2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.scales2Optional, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    if (nullptr != inputTensor.zeroPoints2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor.zeroPoints2Optional, ASCEND950_DTYPE_SUPPORT_LIST_ZEROPOINT,
                                   return false);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.y1Out, ASCEND950_DTYPE_SUPPORT_LIST_Y, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.y2Out, ASCEND950_DTYPE_SUPPORT_LIST_Y, return false);
    if (nullptr != outputTensor.resOut) {
        OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.resOut, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_DTYPE_NOT_SUPPORT(outputTensor.xOut, ASCEND950_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    CHECK_RET(CheckCommonDtypeRelationV2(inputTensor, outputTensor, effDtypes), false);
    CHECK_RET(CheckRegbaseDtypeCombinationV2(inputTensor.x1, effDtypes.scales1Dtype, inputTensor.zeroPoints1Optional,
                                             inputTensor.zeroPoints2Optional, effDtypes.zeroPoints1Dtype),
              false);
    return true;
}

static bool CheckShapeDimV2(AddRmsNormQuantV2InputTensor& inputTensor, AddRmsNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK_MAX_DIM(inputTensor.x1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.x2, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.gamma, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(inputTensor.scales1, MAX_SUPPORT_DIMS_NUMS, return false);
    if (nullptr != inputTensor.betaOptional) {
        OP_CHECK_MAX_DIM(inputTensor.betaOptional, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    if (nullptr != inputTensor.zeroPoints1Optional) {
        OP_CHECK_MAX_DIM(inputTensor.zeroPoints1Optional, MAX_SUPPORT_DIMS_NUMS, return false);
    }
    OP_CHECK_MAX_DIM(outputTensor.y1Out, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.y1Out, return false);
    if (nullptr != outputTensor.y2Out) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.y2Out, return false);
    }
    if (nullptr != outputTensor.resOut) {
        OP_CHECK_MAX_DIM(outputTensor.resOut, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.resOut, return false);
    }
    if (nullptr != outputTensor.xOut) {
        OP_CHECK_MAX_DIM(outputTensor.xOut, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.xOut, return false);
    }
    return true;
}

static aclnnStatus CheckParamsV2(AddRmsNormQuantV2InputTensor& inputTensor, AddRmsNormQuantV2OutputTensor& outputTensor,
                                 int64_t& mode)
{
    if (IsRegbase()) {
        // 950: beta and resOut are independent, mode only depends on beta
        if (inputTensor.betaOptional != nullptr) {
            mode = 1;
        } else {
            mode = 0;
        }
    } else {
        // 910B/910_93/310P: beta and resOut are mutually exclusive
        if (inputTensor.betaOptional != nullptr && outputTensor.xOut != nullptr && outputTensor.resOut == nullptr) {
            mode = 1;
        } else if (outputTensor.xOut == nullptr && outputTensor.resOut != nullptr &&
                   inputTensor.betaOptional == nullptr) {
            mode = 0;
        } else {
            CHECK_RET(false, ACLNN_ERR_PARAM_NULLPTR);
        }
    }

    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(SimpleCheckNotNull(inputTensor, outputTensor), ACLNN_ERR_PARAM_NULLPTR);

    // 1. 检查输入/输出的数据类型是否合法
    CHECK_RET(CheckDtypeValidV2(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);

    // 2. 检查输入/输出的shape大小
    CHECK_RET(CheckShapeDimV2(inputTensor, outputTensor), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static inline bool IsLeadingSingleton2D(const aclTensor* tensor)
{
    return tensor != nullptr && tensor->GetViewShape().GetDimNum() == DIM_TWO && tensor->GetViewShape().GetDim(0) == 1;
}

static aclnnStatus PreprocessV2Inputs(AddRmsNormQuantV2InputTensor& inputTensor,
                                      AddRmsNormQuantV2OutputTensor& outputTensor, int64_t& mode,
                                      aclOpExecutor* executor)
{
    auto ret = CheckParamsV2(inputTensor, outputTensor, mode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Compatibility: historical V2 treats (1, N) gamma/beta as aliases of (N).
    if (IsLeadingSingleton2D(inputTensor.gamma)) {
        const op::Shape normalizedGammaShape({inputTensor.gamma->GetViewShape().GetDim(1)});
        CHECK_RET(CheckGammaShapeX(inputTensor.x1, normalizedGammaShape), ACLNN_ERR_PARAM_INVALID);
        auto gammaReshape = l0op::Reshape(inputTensor.gamma, normalizedGammaShape, executor);
        CHECK_RET(gammaReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);
        inputTensor.gamma = gammaReshape;
    } else {
        CHECK_RET(CheckShapeGammaX(inputTensor.x1, inputTensor.gamma), ACLNN_ERR_PARAM_INVALID);
    }

    if (IsLeadingSingleton2D(inputTensor.betaOptional)) {
        const op::Shape normalizedBetaShape({inputTensor.betaOptional->GetViewShape().GetDim(1)});
        auto betaReshape = l0op::Reshape(inputTensor.betaOptional, normalizedBetaShape, executor);
        CHECK_RET(betaReshape != nullptr, ACLNN_ERR_INNER_NULLPTR);
        inputTensor.betaOptional = betaReshape;
    }
    return ACLNN_SUCCESS;
}

// 一致空判定所用的 BC 后缀比较：gamma 各维逐一等于 x1 末尾 rank(gamma) 维，与 regbase tiling 的
// NormCheck::CheckShapeBC(x1, gamma)（后缀语义）同构。不复用 CheckGammaShapeX：其 310P 最小
// 元素数限制属非空计算路径的平台约束，不应改变空路径早退接受面（一致空在 310P 上同样早退）。
static bool CheckEmptyGammaSuffixX(const aclTensor* x1, const op::Shape& gammaShape)
{
    const op::Shape& x1Shape = x1->GetViewShape();
    const int64_t x1DimNum = static_cast<int64_t>(x1Shape.GetDimNum());
    const int64_t gammaDimNum = static_cast<int64_t>(gammaShape.GetDimNum());
    if (gammaDimNum > x1DimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(OP_NAME, "gamma", std::to_string(gammaDimNum) + "D",
                                                 "gamma dim num " + std::to_string(gammaDimNum) +
                                                     " must not be greater than x1 dim num " +
                                                     std::to_string(x1DimNum));
        return false;
    }
    for (int64_t i = 0; i < gammaDimNum; i++) {
        if (x1Shape.GetDim(x1DimNum - gammaDimNum + i) != gammaShape.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(OP_NAME, "gamma", std::to_string(gammaDimNum) + "D",
                                                     "gamma dim " + std::to_string(i) + " is " +
                                                         std::to_string(gammaShape.GetDim(i)) +
                                                         ", but the corresponding x1 trailing dim is " +
                                                         std::to_string(x1Shape.GetDim(x1DimNum - gammaDimNum + i)));
            return false;
        }
    }
    return true;
}

// 一致空判定：空触发（x1/gamma/y2Out 任一为空）时，要求全部耦合 tensor 的形状关系与"非空路径
// 合法约束"同构：x1 必空（gamma 空或 y2Out 空 + x1 非空均非一致空）；主 tensor 逐维同形
// （y2Out 无条件参与，文档要求 y2Out 与 y1Out 同形；xOut/resOut 为可选输出，present 时与 x1
// 同形）；gamma/beta 先做历史 (1,N)->(N,) 别名的纯 shape 归一化（不建 executor 算子），gamma
// 与 x1 判 BC 后缀、beta 与归一化 gamma 精确同形；量化参数组内一致（gamma~scales1 末维相等且
// 元素数相等，present 的 scales2/zeroPoints1/zeroPoints2 与 scales1 精确同形）。不满足则按非法
// 输入拒绝（ACLNN_ERR_PARAM_INVALID），空 Tensor 不豁免形状约束。纯 view shape 校验：不读取
// 任何输入数值、不创建 executor 算子。rank 为 0 的 gamma/scales1 按 tiling EnsureNotScalar 的
// 标量语义视作末维 1（标量 = 单元素向量）。
static bool CheckEmptyConsistentV2(const AddRmsNormQuantV2InputTensor& inputTensor,
                                   const AddRmsNormQuantV2OutputTensor& outputTensor)
{
    OP_CHECK(inputTensor.x1->IsEmpty(),
             OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                 OP_NAME, "x1", op::ToString(inputTensor.x1->GetViewShape()).GetString(),
                 "x1 must be an empty tensor for consistent-empty input when any trigger tensor is empty"),
             return false);
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, inputTensor.x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.y1Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.y2Out, return false);
    if (outputTensor.xOut != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.xOut, return false);
    }
    if (outputTensor.resOut != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.x1, outputTensor.resOut, return false);
    }

    op::Shape gammaShape = inputTensor.gamma->GetViewShape();
    if (IsLeadingSingleton2D(inputTensor.gamma)) {
        gammaShape = op::Shape({inputTensor.gamma->GetViewShape().GetDim(1)});
    }
    CHECK_RET(CheckEmptyGammaSuffixX(inputTensor.x1, gammaShape), false);
    if (inputTensor.betaOptional != nullptr) {
        op::Shape betaShape = inputTensor.betaOptional->GetViewShape();
        if (IsLeadingSingleton2D(inputTensor.betaOptional)) {
            betaShape = op::Shape({inputTensor.betaOptional->GetViewShape().GetDim(1)});
        }
        if (betaShape != gammaShape) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                OP_NAME, "beta and gamma",
                std::string(op::ToString(betaShape).GetString()) + " vs " + op::ToString(gammaShape).GetString(),
                "beta must have the same shape as the normalized gamma for consistent-empty input");
            return false;
        }
    }

    const op::Shape& scales1Shape = inputTensor.scales1->GetViewShape();
    const int64_t gammaLastDim = gammaShape.GetDimNum() > 0 ? gammaShape.GetDim(gammaShape.GetDimNum() - 1) : 1;
    const int64_t scales1LastDim = scales1Shape.GetDimNum() > 0 ? scales1Shape.GetDim(scales1Shape.GetDimNum() - 1) : 1;
    if (gammaLastDim != scales1LastDim || gammaShape.GetShapeSize() != scales1Shape.GetShapeSize()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            OP_NAME, "gamma and scales1",
            std::string(op::ToString(gammaShape).GetString()) + " vs " + op::ToString(scales1Shape).GetString(),
            "gamma's last dim and shape size must be equal to scales1 for consistent-empty input");
        return false;
    }
    if (inputTensor.scales2Optional != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.scales1, inputTensor.scales2Optional, return false);
    }
    if (inputTensor.zeroPoints1Optional != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.scales1, inputTensor.zeroPoints1Optional, return false);
    }
    if (inputTensor.zeroPoints2Optional != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(inputTensor.scales1, inputTensor.zeroPoints2Optional, return false);
    }
    return true;
}

aclnnStatus ComputeAddRmsNormQuantV2(AddRmsNormQuantV2InputTensor& inputTensor,
                                     AddRmsNormQuantV2OutputTensor& outputTensor, ParamStruct& paramStruct,
                                     aclOpExecutor* executor)
{
    int64_t mode = 0; // 0为postRmsNormQuant，1为preRmsNormQuant
    auto ret = PreprocessV2Inputs(inputTensor, outputTensor, mode, executor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    aclTensor* y1ComputeOut = nullptr;
    aclTensor* resComputeOut = nullptr;
    aclTensor* xComputeOut = nullptr;

    int dstType = IsRegbase() ? static_cast<int>(outputTensor.y1Out->GetDataType()) :
                                static_cast<int>(op::DataType::DT_INT8);

    auto AddRmsNormQuantV2Outs = l0op::AddRmsNormQuantV2(
        inputTensor.x1, inputTensor.x2, inputTensor.gamma, inputTensor.betaOptional, inputTensor.scales1,
        inputTensor.scales2Optional, inputTensor.zeroPoints1Optional, inputTensor.zeroPoints2Optional,
        outputTensor.xOut, outputTensor.resOut, mode, paramStruct.epsilon, paramStruct.divMode, dstType, executor);
    y1ComputeOut = std::get<IDX_0>(AddRmsNormQuantV2Outs);
    auto y2ComputeOut = std::get<IDX_1>(AddRmsNormQuantV2Outs);
    xComputeOut = std::get<IDX_2>(AddRmsNormQuantV2Outs);
    resComputeOut = std::get<IDX_3>(AddRmsNormQuantV2Outs);

    // 将 y1ComputeOut 结果拷贝到 y1 上
    auto viewCopyY1Result = l0op::ViewCopy(y1ComputeOut, outputTensor.y1Out, executor);
    CHECK_RET(viewCopyY1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将 y2ComputeOut 结果拷贝到 y2 上（仅当 y2 是真正计算结果而非 dummy 时）
    if (outputTensor.y2Out != nullptr && y2ComputeOut != nullptr &&
        y2ComputeOut->GetViewShape() == outputTensor.y2Out->GetViewShape()) {
        auto viewCopyY2Result = l0op::ViewCopy(y2ComputeOut, outputTensor.y2Out, executor);
        CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (outputTensor.xOut != nullptr) {
        // 将 xComputeOut 结果拷贝到 x 上
        auto viewCopyXResult = l0op::ViewCopy(xComputeOut, outputTensor.xOut, executor);
        CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (outputTensor.resOut != nullptr) {
        // 将 resComputeOut 结果拷贝到 resOut 上
        auto viewCopyResResult = l0op::ViewCopy(resComputeOut, outputTensor.resOut, executor);
        CHECK_RET(viewCopyResResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    return ACLNN_SUCCESS;
}

const aclTensor* GetTensorContiguousV2(const aclTensor* opt, aclOpExecutor* executor)
{
    if (nullptr == opt) {
        return nullptr;
    }
    return l0op::Contiguous(opt, executor);
}

bool CheckSupportV2(const AddRmsNormQuantV2InputTensor& inputTensor, const AddRmsNormQuantV2OutputTensor& outputTensor,
                    const ParamStruct& paramStruct)
{
    if (!IsSocVersion910BC_310P() && !IsRegbase()) {
        return false;
    }

    // 950: V2 kernel与V1共用regbase kernel，完整支持所有输入组合，无需回退V1
    if (IsRegbase()) {
        return true;
    }

    // Legacy platforms (910B/910_93/310P): V2 kernel有功能限制
    if (inputTensor.zeroPoints2Optional != nullptr || inputTensor.scales2Optional != nullptr ||
        paramStruct.divMode == false) {
        OP_LOGD("Go addRmsNormQuantV1 because z2/s2/divMode are not supported.");
        return false;
    }
    if (inputTensor.gamma->GetViewShape().GetDimNum() == 1 && inputTensor.gamma->GetViewShape().GetDim(0) == 1 &&
        inputTensor.betaOptional == nullptr && outputTensor.resOut == nullptr) {
        OP_LOGD("Go addRmsNormQuantV1 because gamma/beta/rmsNormOut are not supported.");
        return false;
    }

    bool isGammaOk = ((inputTensor.gamma->GetViewShape().GetDimNum() == DIM_TWO &&
                       inputTensor.gamma->GetViewShape().GetDim(0) == 1 &&
                       inputTensor.gamma->GetViewShape().GetDim(1) ==
                           inputTensor.x1->GetViewShape().GetDim(inputTensor.x1->GetViewShape().GetDimNum() - 1)) ||
                      (inputTensor.gamma->GetViewShape().GetDimNum() == 1 &&
                       inputTensor.gamma->GetViewShape().GetDim(0) ==
                           inputTensor.x1->GetViewShape().GetDim(inputTensor.x1->GetViewShape().GetDimNum() - 1)));
    bool isScales1OK = inputTensor.scales1->GetViewShape().GetDimNum() == 1 &&
                       inputTensor.scales1->GetViewShape().GetDim(0) == 1;
    bool iszeroPoints1OK = inputTensor.zeroPoints1Optional != nullptr &&
                           inputTensor.zeroPoints1Optional->GetViewShape().GetDimNum() == 1 &&
                           inputTensor.zeroPoints1Optional->GetViewShape().GetDim(0) == 1;
    bool isBetaOk = (inputTensor.betaOptional == nullptr && outputTensor.resOut != nullptr &&
                     outputTensor.xOut == nullptr) ||
                    (inputTensor.betaOptional != nullptr && outputTensor.resOut == nullptr &&
                     outputTensor.xOut != nullptr);
    if (isGammaOk && isScales1OK && iszeroPoints1OK && isBetaOk) {
        return true;
    }
    return false;
}

static aclnnStatus TransformRegbaseQuantParams(AddRmsNormQuantV2InputTensor& inputTensor, aclOpExecutor* executor)
{
    if (!IsRegbase()) {
        return ACLNN_SUCCESS;
    }
    const auto xDtype = inputTensor.x1->GetDataType();
    if (xDtype != op::DataType::DT_FLOAT16 && xDtype != op::DataType::DT_BF16) {
        return ACLNN_SUCCESS;
    }
    CHECK_RET(inputTensor.scales1 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const auto isNonFp16 = [](const aclTensor* tensor) {
        return tensor != nullptr && tensor->GetDataType() != op::DataType::DT_FLOAT16;
    };
    // Keep native FP16 tuples unchanged; only promote the first scale when needed.
    const bool needFp32Scale = xDtype == op::DataType::DT_BF16 || isNonFp16(inputTensor.scales2Optional) ||
                               isNonFp16(inputTensor.zeroPoints1Optional) || isNonFp16(inputTensor.zeroPoints2Optional);
    if (inputTensor.scales1->GetDataType() == op::DataType::DT_FLOAT16 && needFp32Scale) {
        auto scales1Cast = l0op::Cast(inputTensor.scales1, op::DataType::DT_FLOAT, executor);
        CHECK_RET(scales1Cast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        inputTensor.scales1 = scales1Cast;
    }
    if (inputTensor.zeroPoints1Optional != nullptr &&
        inputTensor.zeroPoints1Optional->GetDataType() == op::DataType::DT_INT8) {
        auto zeroPoints1Cast = l0op::Cast(inputTensor.zeroPoints1Optional, op::DataType::DT_INT32, executor);
        CHECK_RET(zeroPoints1Cast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        inputTensor.zeroPoints1Optional = zeroPoints1Cast;
    }
    // Existing validation still checks the effective types of both quantization paths.
    return ACLNN_SUCCESS;
}

void SpecialTransform(AddRmsNormQuantV2InputTensor& inputTensor, aclOpExecutor* executor)
{
    if (IsRegbase()) {
        return;
    }
    if (inputTensor.scales1 != nullptr && inputTensor.scales1->GetDataType() == op::DataType::DT_FLOAT16) {
        auto scales1Cast = l0op::Cast(inputTensor.scales1, op::DataType::DT_FLOAT, executor);
        inputTensor.scales1 = scales1Cast;
    }
    if (inputTensor.zeroPoints1Optional != nullptr &&
        inputTensor.zeroPoints1Optional->GetDataType() == op::DataType::DT_INT8) {
        auto zeroPoints1Cast = l0op::Cast(inputTensor.zeroPoints1Optional, op::DataType::DT_INT32, executor);
        inputTensor.zeroPoints1Optional = zeroPoints1Cast;
    }
}
} // namespace AddRmsNormQuantV2ACLNN

static bool HandleEmptyTensorV2(bool anyEmptyTensor, uint64_t* workspaceSize)
{
    if (!anyEmptyTensor) {
        return false;
    }
    OP_LOGW("Got empty tensor in aclnnAddRmsNormQuantV2!");
    *workspaceSize = 0;
    return true;
}

static aclnnStatus ToContiguousInputsV2(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                        aclOpExecutor* executor, const aclTensor*& x1Cont, const aclTensor*& x2Cont,
                                        const aclTensor*& gammaCont)
{
    x1Cont = l0op::Contiguous(x1, executor);
    x2Cont = l0op::Contiguous(x2, executor);
    gammaCont = l0op::Contiguous(gamma, executor);
    CHECK_RET(x1Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormQuantV2GetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                                   const aclTensor* scales1, const aclTensor* scales2Optional,
                                                   const aclTensor* zeroPoints1Optional,
                                                   const aclTensor* zeroPoints2Optional, const aclTensor* betaOptional,
                                                   int64_t axis, double epsilon, bool divMode, aclTensor* y1Out,
                                                   aclTensor* y2Out, aclTensor* xOut, aclTensor* rmsNormOut,
                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnAddRmsNormQuantV2GetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnAddRmsNormQuantV2,
                   DFX_IN(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional,
                          betaOptional, axis, epsilon, divMode),
                   DFX_OUT(y1Out, y2Out, xOut, rmsNormOut));

    // 创建OpExecutor
    auto uniqueExecutorForV2 = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutorForV2.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    AddRmsNormQuantV2ACLNN::AddRmsNormQuantV2InputTensor inputTensorOri = {
        x1, x2, gamma, betaOptional, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional};
    AddRmsNormQuantV2ACLNN::AddRmsNormQuantV2OutputTensor outputTensor = {y1Out, y2Out, rmsNormOut, xOut};
    CHECK_RET(AddRmsNormQuantV2ACLNN::SimpleCheckNotNull(inputTensorOri, outputTensor), ACLNN_ERR_PARAM_NULLPTR);
    AddRmsNormQuantV2ACLNN::SpecialTransform(inputTensorOri, uniqueExecutorForV2.get());

    // 支持空tensor：空触发时先执行 CheckParamsV2 纯校验（与 V1"先检查后早退"顺序对齐，空 Tensor
    // 不豁免 dtype/rank/mode 组合检查，量化参数按等效类型校验、见 GetEffectiveQuantDtypes），再执行
    // 一致空校验，全部通过才早退；不一致空组合按非法输入拒绝
    bool anyEmptyTensor = x1->IsEmpty() || gamma->IsEmpty() || y2Out->IsEmpty();
    if (anyEmptyTensor) {
        int64_t emptyMode = 0; // 0为postRmsNormQuant，1为preRmsNormQuant；早退路径不消费mode
        auto paramRet = AddRmsNormQuantV2ACLNN::CheckParamsV2(inputTensorOri, outputTensor, emptyMode);
        CHECK_RET(paramRet == ACLNN_SUCCESS, paramRet);
        CHECK_RET(AddRmsNormQuantV2ACLNN::CheckEmptyConsistentV2(inputTensorOri, outputTensor),
                  ACLNN_ERR_PARAM_INVALID);
        if (HandleEmptyTensorV2(anyEmptyTensor, workspaceSize)) {
            uniqueExecutorForV2.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    }

    // 固定写法，将输入转换成连续的tensor，可选输入不做判空校验
    const aclTensor* x1Cont = nullptr;
    const aclTensor* x2Cont = nullptr;
    const aclTensor* gammaCont = nullptr;
    auto contRet = ToContiguousInputsV2(x1, x2, gamma, uniqueExecutorForV2.get(), x1Cont, x2Cont, gammaCont);
    CHECK_RET(contRet == ACLNN_SUCCESS, contRet);

    auto biasCont = AddRmsNormQuantV2ACLNN::GetTensorContiguousV2(betaOptional, uniqueExecutorForV2.get());
    auto s1Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguousV2(inputTensorOri.scales1, uniqueExecutorForV2.get());
    auto s2Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguousV2(scales2Optional, uniqueExecutorForV2.get());
    auto z1Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguousV2(inputTensorOri.zeroPoints1Optional,
                                                                uniqueExecutorForV2.get());
    auto z2Cont = AddRmsNormQuantV2ACLNN::GetTensorContiguousV2(zeroPoints2Optional, uniqueExecutorForV2.get());

    AddRmsNormQuantV2ACLNN::AddRmsNormQuantV2InputTensor inputTensor = {x1Cont, x2Cont, gammaCont, biasCont,
                                                                        s1Cont, s2Cont, z1Cont,    z2Cont};
    auto transformRet = AddRmsNormQuantV2ACLNN::TransformRegbaseQuantParams(inputTensor, uniqueExecutorForV2.get());
    CHECK_RET(transformRet == ACLNN_SUCCESS, transformRet);

    AddRmsNormQuantV2ACLNN::ParamStruct paramStruct = {axis, epsilon, divMode};
    if (AddRmsNormQuantV2ACLNN::CheckSupportV2(inputTensor, outputTensor, paramStruct)) {
        OP_LOGD("Enter ComputeAddRmsNormQuantV2 ...");
        auto ret = AddRmsNormQuantV2ACLNN::ComputeAddRmsNormQuantV2(inputTensor, outputTensor, paramStruct,
                                                                    uniqueExecutorForV2.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    } else if (outputTensor.xOut != nullptr) {
        OP_LOGD("Enter ComputeAddRmsNormQuantV1 ...");
        auto ret = AddRmsNormQuantV2ACLNN::ComputeAddRmsNormQuantV1(inputTensor, outputTensor, paramStruct,
                                                                    uniqueExecutorForV2.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    } else {
        CHECK_RET(outputTensor.xOut != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    }

    // 获取计算过程中需要使用的workspace大小
    SetWorkspaceAndRelease(uniqueExecutorForV2, workspaceSize, executor);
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
