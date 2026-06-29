/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "swiglu_group_quant.h"
#include "opdev/op_kernel.h"
#include "opdev/op_log.h"

namespace l0op {

const aclTensor* SwigluGroupQuant(
    const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, const aclTensor* scale,
    aclTensor* y, aclTensor* yScale, aclTensor* yOrigin, aclOpExecutor* executor)
{
    OpKernel kernel("SwigluGroupQuant", executor);
    kernel.AddInput(x);
    kernel.AddOptionalInput(weight);
    kernel.AddOptionalInput(groupIndex);
    kernel.AddOptionalInput(scale);
    kernel.AddOutput(y);
    kernel.AddOutput(yScale);
    kernel.AddOutput(yOrigin);
    return kernel.Launch();
}

} // namespace l0op
