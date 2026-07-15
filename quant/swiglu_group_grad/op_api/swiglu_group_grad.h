/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_SWIGLU_GROUP_GRAD_H_
#define OP_API_INC_LEVEL0_SWIGLU_GROUP_GRAD_H_

#include "opdev/op_executor.h"

namespace l0op {

/**
 * @brief SwigluGroupGrad kernel-level interface.
 *
 * Registers the kernel with outputs allocated by the L2 interface.
 *
 * @param gradY                Required input: upstream gradient (..., H)
 * @param x                    Required input: forward input (..., 2H)
 * @param weightOptional       Optional input: MoE top-k weights (..., 1), can be nullptr
 * @param yOriginOptional      Optional input: forward output y (..., H), can be nullptr
 * @param groupIndexOptional  Optional input: token count per group (G,), can be nullptr
 * @param clampLimit           Clipping limit; 0 means no clamp
 * @param gradXOut             Required output supplied by the L2 interface
 * @param gradWeightOutOptional Optional output supplied by the L2 interface
 * @param executor             Op executor for kernel registration
 * @return gradXOut on success, nullptr on failure
 */
const aclTensor* SwigluGroupGrad(const aclTensor* gradY, const aclTensor* x, const aclTensor* weightOptional,
                                 const aclTensor* yOriginOptional, const aclTensor* groupIndexOptional,
                                 float clampLimit, const aclTensor* gradXOut, const aclTensor* gradWeightOutOptional,
                                 aclOpExecutor* executor);

} // namespace l0op
#endif // OP_API_INC_LEVEL0_SWIGLU_GROUP_GRAD_H_
