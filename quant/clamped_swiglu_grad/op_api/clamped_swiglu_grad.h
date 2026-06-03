/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_CLAMPED_SWIGLU_GRAD_H_
#define OP_API_INC_LEVEL0_CLAMPED_SWIGLU_GRAD_H_

#include "opdev/op_executor.h"

namespace l0op {

constexpr int64_t CLAMPED_SWIGLU_GRAD_OUT_NUM = 2;

/**
 * @brief ClampedSwigluGrad kernel-level interface.
 *
 * Allocates output tensors and registers kernel in the launch list.
 * Optional tensor inputs (weight, yOrigin, groupIndex) can be nullptr
 * when not provided by the caller.
 *
 * @param gradOutput          Required input: upstream gradient (T, H)
 * @param x                   Required input: forward input (T, 2H)
 * @param weightOptional      Optional input: MoE top-k weights (T, 1), can be nullptr
 * @param yOriginOptional     Optional input: forward output y (T, H), can be nullptr
 * @param groupIndexOptional  Optional input: token count per group (G,), can be nullptr
 * @param clampLimit          Extracted from aclScalar; 0 means no clamp (c=+∞)
 * @param hasClamp            Whether clampLimitOptional was provided
 * @param executor            Op executor for tensor allocation and kernel registration
 * @return std::array with [gradXOut, gradWeightOutOptional]; gradWeightOutOptional is nullptr when weightOptional is
 * nullptr
 */
std::array<aclTensor*, CLAMPED_SWIGLU_GRAD_OUT_NUM> ClampedSwigluGrad(
    const aclTensor* gradOutput, const aclTensor* x, const aclTensor* weightOptional, const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional, float clampLimit, bool hasClamp, aclOpExecutor* executor);

} // namespace l0op
#endif // OP_API_INC_LEVEL0_CLAMPED_SWIGLU_GRAD_H_