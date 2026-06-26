/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adagrad_dad.h
 * \brief ACLNN L0 API declarations for ApplyAdagradDAD
 */
#ifndef OP_API_INC_LEVEL0_OP_APPLY_ADAGRAD_DAD_H_
#define OP_API_INC_LEVEL0_OP_APPLY_ADAGRAD_DAD_H_

#include "opdev/op_executor.h"

namespace l0op {

// L0 API declaration (implementation in .cpp)
std::tuple<const aclTensor*, const aclTensor*, const aclTensor*> ApplyAdagradDAD(const aclTensor* varRef,
                                                                                 const aclTensor* gradientAccumulatorRef,
                                                                                 const aclTensor* gradientSquaredAccumulatorRef,
                                                                                 const aclTensor* grad, const aclTensor* lr,
                                                                                 const aclTensor* l1, const aclTensor* l2,
                                                                                 const aclTensor* globalStep, bool useLocking,
                                                                                 aclOpExecutor* executor);

}  // namespace l0op

#endif  // OP_API_INC_LEVEL0_OP_APPLY_ADAGRAD_DAD_H_
