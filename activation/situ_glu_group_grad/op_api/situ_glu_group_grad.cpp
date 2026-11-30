/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "situ_glu_group_grad.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SituGluGroupGrad);

std::array<aclTensor*, SITU_GLU_GROUP_GRAD_OUT_NUM> SituGluGroupGrad(const aclTensor* gradY, const aclTensor* x,
                                                                     const aclTensor* weight,
                                                                     const aclTensor* groupIndex, int64_t dim,
                                                                     float beta, float linearBeta, bool activateLeft,
                                                                     int64_t groupListType, aclOpExecutor* executor)
{
    // 防御性校验：本 L0 接口假设入参已由上层(L2)校验，但仍自行拒绝非法 gradY/x/dim/shape，
    // 避免调用方绕过校验时对 op::Shape 做越界下标访问或按错误 shape 分配输出。
    if (gradY == nullptr || x == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "gradY or x is nullptr.");
        return {nullptr, nullptr};
    }

    L0_DFX(SituGluGroupGrad, gradY, x, weight, groupIndex, dim, beta, linearBeta, activateLeft, groupListType);

    constexpr int64_t SPLIT_NUM = 2;
    const op::Shape xShape = x->GetViewShape();
    const int64_t dimNum = static_cast<int64_t>(xShape.GetDimNum());
    if (dimNum < 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must have rank >= 1, but got %ld.", dimNum);
        return {nullptr, nullptr};
    }
    const int64_t sliceDim = dim < 0 ? dim + dimNum : dim;
    if (sliceDim < 0 || sliceDim >= dimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim out of range: dim=%ld, x rank=%ld.", dim, dimNum);
        return {nullptr, nullptr};
    }
    const size_t sliceDimIdx = static_cast<size_t>(sliceDim);
    const int64_t axisSize = xShape.GetDim(sliceDimIdx);
    if (axisSize < 0 || axisSize % SPLIT_NUM != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "split axis length must be non-negative and divisible by 2, but got %ld.",
                axisSize);
        return {nullptr, nullptr};
    }

    // grad_x: same shape and dtype as x.
    auto gradX = executor->AllocTensor(xShape, x->GetDataType(), Format::FORMAT_ND);
    if (gradX == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc gradX tensor failed.");
        return {nullptr, nullptr};
    }

    // grad_weight is a required kernel output: same shape as weight when weight is present;
    // otherwise Tiling requires it to be empty (numel == 0, see CheckOutputInfo), so allocate an
    // empty tensor; the kernel does not touch it when hasGradW == 0.
    aclTensor* gradWeight = nullptr;
    if (weight != nullptr) {
        gradWeight = executor->AllocTensor(weight->GetViewShape(), DataType::DT_FLOAT, Format::FORMAT_ND);
    } else {
        const Shape emptyShape({0});
        gradWeight = executor->AllocTensor(emptyShape, DataType::DT_FLOAT, Format::FORMAT_ND);
    }
    if (gradWeight == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc gradWeight tensor failed.");
        return {nullptr, nullptr};
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SituGluGroupGrad, OP_INPUT(gradY, x, weight, groupIndex),
                                           OP_OUTPUT(gradX, gradWeight),
                                           OP_ATTR(dim, beta, linearBeta, activateLeft, groupListType));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return {},
                                         "SituGluGroupGrad add to aicore launch list failed.");
    return {gradX, gradWeight};
}

} // namespace l0op
