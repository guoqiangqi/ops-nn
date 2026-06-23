/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#ifndef ACTS_ULQ_H_
#define ACTS_ULQ_H_

#include "aclnn/acl_meta.h"

namespace l0op {

bool ActsUlq(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax,
             bool fixedMin, int64_t numBits,
             const aclTensor* output, const aclTensor* clampMinMask,
             const aclTensor* clampMaxMask, const aclTensor* xClampedLoss,
             aclOpExecutor* executor);

} // namespace l0op

#endif // ACTS_ULQ_H_
