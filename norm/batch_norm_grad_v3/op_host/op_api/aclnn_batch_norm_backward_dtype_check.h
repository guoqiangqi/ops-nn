/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_BATCH_NORM_BACKWARD_DTYPE_CHECK_H
#define ACLNN_BATCH_NORM_BACKWARD_DTYPE_CHECK_H

#include <cstddef>
#include <initializer_list>

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"

namespace BatchNormBackwardDtypeCheck {

using op::CheckType;

constexpr size_t GRAD_WEIGHT_INDEX = 1;
constexpr size_t GRAD_BIAS_INDEX = 2;

inline bool CheckInput(const aclTensor* gradOut, const aclTensor* input,
                       const std::initializer_list<op::DataType>& supportList)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gradOut, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(input, supportList, return false);
    OP_CHECK_DTYPE_NOT_SAME(input, gradOut, return false);
    return true;
}

inline bool CheckGradOutputs(const aclTensor* gradInput, const aclTensor* gradWeight, const aclTensor* gradBias,
                             const aclBoolArray* outputMask, const std::initializer_list<op::DataType>& supportList)
{
    if ((*outputMask)[0]) {
        OP_CHECK_DTYPE_NOT_SUPPORT(gradInput, supportList, return false);
    }
    if ((*outputMask)[GRAD_WEIGHT_INDEX]) {
        OP_CHECK_DTYPE_NOT_SUPPORT(gradWeight, supportList, return false);
    }
    if ((*outputMask)[GRAD_BIAS_INDEX]) {
        OP_CHECK_DTYPE_NOT_SUPPORT(gradBias, supportList, return false);
    }
    return true;
}

inline bool CheckGradOutputsNotNull(const aclTensor* gradInput, const aclTensor* gradWeight, const aclTensor* gradBias,
                                    const aclBoolArray* outputMask)
{
    if ((*outputMask)[0]) {
        OP_CHECK_NULL(gradInput, return false);
    }
    if ((*outputMask)[GRAD_WEIGHT_INDEX]) {
        OP_CHECK_NULL(gradWeight, return false);
    }
    if ((*outputMask)[GRAD_BIAS_INDEX]) {
        OP_CHECK_NULL(gradBias, return false);
    }
    return true;
}

inline bool CheckOptionalInputs(const aclTensor* weight, const aclTensor* runningMean, const aclTensor* runningVar,
                                const aclTensor* saveMean, const aclTensor* saveInvstd,
                                const std::initializer_list<op::DataType>& supportList)
{
    if (weight != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(weight, supportList, return false);
    }
    if (runningMean != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(runningMean, supportList, return false);
    }
    if (runningVar != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(runningVar, supportList, return false);
    }
    if (saveMean != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(saveMean, supportList, return false);
    }
    if (saveInvstd != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(saveInvstd, supportList, return false);
    }
    return true;
}

inline bool CheckOptionalInputShapes(int dimC, const aclTensor* weight, const aclTensor* runningMean,
                                     const aclTensor* runningVar)
{
    if (weight != nullptr && (weight->GetViewShape().GetDimNum() != 1 || weight->GetViewShape()[0] != dimC)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Dim of weight should be one and shape is channel num of input[%d], but got [%s].", dimC,
                op::ToString(weight->GetViewShape()).GetString());
        return false;
    }
    if (runningMean != nullptr &&
        (runningMean->GetViewShape().GetDimNum() != 1 || runningMean->GetViewShape()[0] != dimC)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Dim of runningMean should be one and shape is channel num of input[%d], but got [%s].", dimC,
                op::ToString(runningMean->GetViewShape()).GetString());
        return false;
    }
    if (runningVar != nullptr &&
        (runningVar->GetViewShape().GetDimNum() != 1 || runningVar->GetViewShape()[0] != dimC)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Dim of runningVar should be one and shape is channel num of input[%d], but got [%s].", dimC,
                op::ToString(runningVar->GetViewShape()).GetString());
        return false;
    }
    return true;
}

} // namespace BatchNormBackwardDtypeCheck

#endif
