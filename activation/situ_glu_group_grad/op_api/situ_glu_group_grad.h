/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_SITU_GLU_GROUP_GRAD_H_
#define OP_API_INC_LEVEL0_SITU_GLU_GROUP_GRAD_H_

#include <array>

#include "opdev/op_executor.h"

namespace l0op {

constexpr int64_t SITU_GLU_GROUP_GRAD_OUT_NUM = 2;

/**
 * @brief SituGluGroupGrad kernel-level interface.
 *
 * Allocates the output tensors and registers the kernel in the launch list:
 * grad_x has the same shape/dtype as x; grad_weight is a required kernel output whose shape equals
 * weight when weight is present, and a dummy one-element tensor ignored by the kernel otherwise.
 * Optional tensor inputs (weight, groupIndex) can be nullptr when not provided.
 *
 * Preconditions: gradY/x are non-null with rank >= 1, dim (after negative-axis normalization) is in
 * [0, x.rank), and the split axis length at dim is non-negative and even. The caller is expected to
 * validate these (as aclnnSituGluGroupGradGetWorkspaceSize does); this function also rejects
 * violations defensively and returns {nullptr, nullptr}.
 *
 * @param gradY           Required input: upstream gradient, dim axis size is half of x
 * @param x               Required input: forward input (rank >= 1), split axis at dim must be even
 * @param weight          Optional input: per-row scalar weight (FLOAT), can be nullptr
 * @param groupIndex      Optional input: 1-D int64 group token counts, can be nullptr
 * @param dim             Axis of x to split; normalized value must be in [0, x.rank)
 * @param beta            SiTU gate scale factor (float)
 * @param linearBeta      Linear tanh scale factor for up path (float)
 * @param activateLeft    Whether the gate is the front half of x
 * @param groupListType   Semantics of groupIndex (0=cumsum, 1=count)
 * @param executor        Op executor for tensor allocation and kernel registration
 * @return std::array with [gradX, gradWeight], or {nullptr, nullptr} on failure
 *         (including invalid gradY/x/dim/even-axis)
 */
std::array<aclTensor*, SITU_GLU_GROUP_GRAD_OUT_NUM> SituGluGroupGrad(const aclTensor* gradY, const aclTensor* x,
                                                                     const aclTensor* weight,
                                                                     const aclTensor* groupIndex, int64_t dim,
                                                                     float beta, float linearBeta, bool activateLeft,
                                                                     int64_t groupListType, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_SITU_GLU_GROUP_GRAD_H_
