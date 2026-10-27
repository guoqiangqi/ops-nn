/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef INPLACE_APPLY_POWER_SIGN_HOST_GUARD_H_
#define INPLACE_APPLY_POWER_SIGN_HOST_GUARD_H_

#include "exe_graph/runtime/extended_kernel_context.h"

namespace ops {

// Check node instances before a fixed input index can address kernel extension data.
// This validates the callback context, not connectivity in the source GE graph.
inline bool HasInplaceApplyPowerSignRequiredIo(const gert::ExtendedKernelContext* context)
{
    if (context == nullptr) {
        return false;
    }
    const auto* nodeInfo = context->GetComputeNodeInfo();
    constexpr size_t REQUIRED_INPUTS = 7;
    constexpr size_t REQUIRED_OUTPUTS = 2;
    if (nodeInfo == nullptr || nodeInfo->GetInputsNum() != REQUIRED_INPUTS ||
        nodeInfo->GetOutputsNum() != REQUIRED_OUTPUTS || nodeInfo->GetIrInputsNum() != REQUIRED_INPUTS) {
        return false;
    }
    for (size_t i = 0; i < REQUIRED_INPUTS; ++i) {
        const auto* instance = nodeInfo->GetInputInstanceInfo(i);
        if (instance == nullptr || instance->GetInstanceNum() != 1) {
            return false;
        }
    }
    return true;
}

} // namespace ops

#endif // INPLACE_APPLY_POWER_SIGN_HOST_GUARD_H_
