/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dynamic_dual_level_mx_quant_v2.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(DynamicDualLevelMxQuant);

const std::array<aclTensor*, 3> DynamicDualLevelMxQuantV2(const aclTensor* x, const aclTensor* smoothScaleOptional,
                                                          const char* roundMode, int64_t level0BlockSize,
                                                          int64_t level1BlockSize, int64_t scaleAlg, float dstTypeMax,
                                                          const aclTensor* yOut, const aclTensor* level0ScaleOut,
                                                          const aclTensor* level1ScaleOut, aclOpExecutor* executor)
{
    L0_DFX(DynamicDualLevelMxQuantV2, x, smoothScaleOptional, yOut, level0ScaleOut, level1ScaleOut);

    auto y = executor->AllocTensor(yOut->GetViewShape(), yOut->GetDataType(), yOut->GetViewFormat());
    auto level0Scale = executor->AllocTensor(level0ScaleOut->GetViewShape(), level0ScaleOut->GetDataType(),
                                             level0ScaleOut->GetViewFormat());
    auto level1Scale = executor->AllocTensor(level1ScaleOut->GetViewShape(), level1ScaleOut->GetDataType(),
                                             level1ScaleOut->GetViewFormat());
    if (y == nullptr || level0Scale == nullptr || level1Scale == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc output tensor failed.");
        return {nullptr, nullptr, nullptr};
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(DynamicDualLevelMxQuant, OP_INPUT(x, smoothScaleOptional),
                                           OP_OUTPUT(y, level0Scale, level1Scale),
                                           OP_ATTR(roundMode, level0BlockSize, level1BlockSize, scaleAlg, dstTypeMax));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "DynamicDualLevelMxQuant launch kernel failed.");
        return {nullptr, nullptr, nullptr};
    }
    return {y, level0Scale, level1Scale};
}

} // namespace l0op
