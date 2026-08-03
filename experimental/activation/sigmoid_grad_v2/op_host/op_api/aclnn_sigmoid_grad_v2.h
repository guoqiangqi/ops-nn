/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file aclnn_sigmoid_grad_v2.h
 */
#ifndef OP_API_INC_SIGMOID_GRAD_V2_H_
#define OP_API_INC_SIGMOID_GRAD_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Calculates workspace size for SigmoidGradV2.
 *
 * Computes dx = dy * y * (1 - y).
 *
 * @param [in] y Device tensor containing the Sigmoid forward output. Supports FLOAT, FLOAT16 and BFLOAT16 in ND.
 * @param [in] dy Device tensor containing the upstream gradient. Must have the same shape and dtype as y.
 * @param [out] dx Device tensor containing the input gradient. Must have the same shape and dtype as y.
 * @param [out] workspaceSize Required device workspace size.
 * @param [out] executor Operator executor created by this interface.
 * @return aclnnStatus Status code.
 */
ACLNN_API aclnnStatus aclnnSigmoidGradV2GetWorkspaceSize(const aclTensor* y, const aclTensor* dy, aclTensor* dx,
                                                         uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief Executes SigmoidGradV2.
 *
 * @param [in] workspace Device workspace address.
 * @param [in] workspaceSize Device workspace size returned by aclnnSigmoidGradV2GetWorkspaceSize.
 * @param [in] executor Operator executor returned by aclnnSigmoidGradV2GetWorkspaceSize.
 * @param [in] stream ACL runtime stream.
 * @return aclnnStatus Status code.
 */
ACLNN_API aclnnStatus aclnnSigmoidGradV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_SIGMOID_GRAD_V2_H_
