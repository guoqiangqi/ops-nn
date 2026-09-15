/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// in_training_update_v2_package/op_api/in_training_update_v2.h
// =============================================================================
//
// ROLE: L0 (level-0) ACLNN entry for INTrainingUpdateV2.
//   Declares the l0op entry point that allocates the three outputs and records
//   the AICore kernel in the executor launch list, plus the ONE shared
//   output-shape helper used by BOTH the L0 allocation and the L2 parameter
//   validation.
//
// OUTPUT SHAPE RULES (mirrors op_host/in_training_update_v2_infershape.cpp /
// design/InferShapeDtype.md):
//   y.shape              = x.shape
//   batch_mean.shape     = sum.shape   ([N, C, 1, ...])
//   batch_variance.shape = sum.shape
// =============================================================================

#ifndef OP_API_INC_LEVEL0_IN_TRAINING_UPDATE_V2_H_
#define OP_API_INC_LEVEL0_IN_TRAINING_UPDATE_V2_H_

#include <array>

#include "aclnn/aclnn_base.h"
#include "opdev/shape_utils.h"

namespace l0op {

// Single source of truth for the output shapes. Derives y from x and the two
// batch statistics from sum. Returns false when a required tensor is null.
inline bool INTrainingUpdateV2OutShape(const aclTensor* x, const aclTensor* sum, op::Shape& yShape,
                                       op::Shape& statShape)
{
    if (x == nullptr || sum == nullptr) {
        return false;
    }
    yShape = x->GetViewShape();
    statShape = sum->GetViewShape();
    return true;
}

// L0 entry point. Inputs in OpDef declaration order (x / sum / square_sum
// required; gamma / beta / mean / variance optional and may be nullptr),
// followed by the two attributes. Returns one tensor per output; an all-null
// array on failure.
std::array<const aclTensor*, 3> INTrainingUpdateV2(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum,
                                                   const aclTensor* gamma, const aclTensor* beta, const aclTensor* mean,
                                                   const aclTensor* variance, double momentum, double epsilon,
                                                   aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_IN_TRAINING_UPDATE_V2_H_
