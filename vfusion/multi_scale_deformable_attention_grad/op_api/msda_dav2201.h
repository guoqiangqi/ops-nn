/**
 * Copyright (c) 2026 ops-nn contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "opdev/op_executor.h"

namespace msda {
bool SupportsTrainingKernels();
aclnnStatus Zero(aclTensor* output, aclOpExecutor* executor);
bool UseSparseForward(const aclTensor* value, const aclTensor* locations, aclOpExecutor* executor);
bool GeneralShape(const aclTensor* value, const aclTensor* location, bool backward);
bool UseTiledGradient(const aclTensor* value, const aclTensor* location, aclOpExecutor* executor);
bool UseFastGradient(const aclTensor* value, const aclTensor* location, const aclTensor* gradient,
                     aclOpExecutor* executor);
aclnnStatus Compute(const aclTensor* value, const aclTensor* spatial, const aclTensor* starts,
                    const aclTensor* locations, const aclTensor* weights, const aclTensor* grad, aclTensor* result,
                    aclTensor* gradLoc, aclTensor* gradWeight, aclOpExecutor* executor);
} // namespace msda
