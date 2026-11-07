/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef L0_FUSED_MUL_APPLY_MOMENTUM_H_
#define L0_FUSED_MUL_APPLY_MOMENTUM_H_
#include <tuple>
#include "opdev/op_executor.h"
namespace l0op {
std::tuple<const aclTensor*, const aclTensor*> FusedMulApplyMomentum(const aclTensor* var, const aclTensor* accum,
                                                                     const aclTensor* lr, const aclTensor* x1,
                                                                     const aclTensor* momentum, const aclTensor* x2,
                                                                     bool useNesterov, bool useLocking,
                                                                     aclOpExecutor* executor);
}
#endif
