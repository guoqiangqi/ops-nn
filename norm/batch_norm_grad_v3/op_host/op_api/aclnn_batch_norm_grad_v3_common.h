/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_BATCH_NORM_GRAD_V3_COMMON_H_
#define ACLNN_BATCH_NORM_GRAD_V3_COMMON_H_

#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "norm/norm_common/op_host/op_api/norm_tensor_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"

namespace AclnnBatchNormGradV3 {
using op::CheckType;

constexpr size_t GRAD_WEIGHT_INDEX = 1;
constexpr size_t GRAD_BIAS_INDEX = 2;
constexpr size_t MIN_BN_DIMS = 2;
constexpr int FILL_ZERO = 0;
constexpr int FILL_ONE = 1;

inline bool CheckMaskOutputNotNullCommon(
    const aclTensor* gradInput, const aclTensor* gradWeight, const aclTensor* gradBias, const aclBoolArray* outputMask)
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

inline bool CheckDtypeValidCommon(
    const aclTensor* gradOut, const aclTensor* input, const std::initializer_list<op::DataType>& supportList)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gradOut, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(input, supportList, return false);
    OP_CHECK_DTYPE_NOT_SAME(input, gradOut, return false);
    return true;
}

inline bool CheckGradDtypeValidCommon(
    const aclTensor* gradInput, const aclTensor* gradWeight, const aclTensor* gradBias, const aclBoolArray* outputMask,
    const std::initializer_list<op::DataType>& supportList)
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

inline bool CheckOtherDtypeValidCommon(
    const aclTensor* weight, const aclTensor* runningMean, const aclTensor* runningVar, const aclTensor* saveMean,
    const aclTensor* saveInvstd, const std::initializer_list<op::DataType>& supportList)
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

inline bool CheckBatchNormGradDtypesCommon(
    const aclTensor* gradOut, const aclTensor* input, const aclTensor* gradInput, const aclTensor* gradWeight,
    const aclTensor* gradBias, const aclBoolArray* outputMask, const aclTensor* weight, const aclTensor* runningMean,
    const aclTensor* runningVar, const aclTensor* saveMean, const aclTensor* saveInvstd,
    const std::initializer_list<op::DataType>& supportList)
{
    CHECK_RET(CheckDtypeValidCommon(gradOut, input, supportList), false);
    CHECK_RET(CheckGradDtypeValidCommon(gradInput, gradWeight, gradBias, outputMask, supportList), false);
    return CheckOtherDtypeValidCommon(weight, runningMean, runningVar, saveMean, saveInvstd, supportList);
}

inline bool CheckFormatMatchCommon(
    const aclTensor* gradOut, const aclTensor* input, const aclTensor* gradInput, const aclBoolArray* outputMask)
{
    if (gradOut->GetStorageFormat() != input->GetStorageFormat()) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Format of gradOut and input should be equal, gradOut [%s], input [%s].",
            op::ToString(gradOut->GetStorageFormat()).GetString(), op::ToString(input->GetStorageFormat()).GetString());
        return false;
    }
    if ((*outputMask)[0] && gradOut->GetStorageFormat() != gradInput->GetStorageFormat()) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Format of gradOut and gradInput should be equal, gradOut [%s], gradInput [%s].",
            op::ToString(gradOut->GetStorageFormat()).GetString(),
            op::ToString(gradInput->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

inline bool CheckPrivateFormatCommon(const aclTensor* gradOut, const aclTensor* input)
{
    if (op::IsPrivateFormat(gradOut->GetStorageFormat()) || op::IsPrivateFormat(input->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support NC, NCL, NCHW, NCDHW.");
        return false;
    }
    return true;
}

inline bool CheckShapeCommon(
    const aclTensor* gradOut, const aclTensor* input, const aclTensor* gradInput, const aclBoolArray* outputMask,
    int maxDim)
{
    OP_CHECK_MAX_DIM(input, maxDim, return false);
    OP_CHECK_MIN_DIM(input, MIN_BN_DIMS, return false);
    OP_CHECK_MAX_DIM(gradOut, maxDim, return false);
    OP_CHECK_MIN_DIM(gradOut, MIN_BN_DIMS, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(gradOut, input, return false);

    if ((*outputMask)[0]) {
        OP_CHECK_MAX_DIM(gradInput, maxDim, return false);
        OP_CHECK_MIN_DIM(gradInput, MIN_BN_DIMS, return false);
        OP_CHECK_SHAPE_NOT_EQUAL(gradInput, gradOut, return false);
    }
    return true;
}

inline bool CheckOtherShapeCommon(
    int dimC, const aclTensor* weight, const aclTensor* runningMean, const aclTensor* runningVar)
{
    if (weight != nullptr && (weight->GetViewShape().GetDimNum() != 1 || weight->GetViewShape()[0] != dimC)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Dim of weight should be one and shape is channel num of input[%d], but got [%s].",
            dimC, op::ToString(weight->GetViewShape()).GetString());
        return false;
    }
    if (runningMean != nullptr &&
        (runningMean->GetViewShape().GetDimNum() != 1 || runningMean->GetViewShape()[0] != dimC)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dim of runningMean should be one and shape is channel num of input[%d], but got [%s].", dimC,
            op::ToString(runningMean->GetViewShape()).GetString());
        return false;
    }
    if (runningVar != nullptr &&
        (runningVar->GetViewShape().GetDimNum() != 1 || runningVar->GetViewShape()[0] != dimC)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dim of runningVar should be one and shape is channel num of input[%d], but got [%s].", dimC,
            op::ToString(runningVar->GetViewShape()).GetString());
        return false;
    }
    return true;
}

inline aclnnStatus PrepareDefaultBatchNormInputs(
    const aclTensor*& weight, const aclTensor*& runningMean, const aclTensor*& runningVar,
    const aclTensor*& saveMean, const aclTensor*& saveInvstd, int64_t dimC, aclOpExecutor* executor)
{
    if (runningMean == nullptr) {
        runningMean = op::FillScalar(dimC, FILL_ZERO, executor);
        CHECK_RET(runningMean != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (runningVar == nullptr) {
        runningVar = op::FillScalar(dimC, FILL_ONE, executor);
        CHECK_RET(runningVar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (weight == nullptr) {
        weight = op::FillScalar(dimC, FILL_ONE, executor);
        CHECK_RET(weight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (saveMean == nullptr) {
        saveMean = op::FillScalar(dimC, FILL_ZERO, executor);
        CHECK_RET(saveMean != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (saveInvstd == nullptr) {
        saveInvstd = op::FillScalar(dimC, FILL_ONE, executor);
        CHECK_RET(saveInvstd != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    return ACLNN_SUCCESS;
}
} // namespace AclnnBatchNormGradV3

#endif
