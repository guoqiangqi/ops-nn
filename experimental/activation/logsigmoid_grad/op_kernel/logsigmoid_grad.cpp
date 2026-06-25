/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <type_traits>

#include "logsigmoid_grad.h"

template <uint32_t schMode>
__global__ __aicore__ void logsigmoid_grad(
    GM_ADDR gradOutput, GM_ADDR self, GM_ADDR buffer, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)schMode;
    (void)workspace;
    REGISTER_TILING_DEFAULT(LogsigmoidGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogsigmoidGradTilingData, tilingData, tiling);
    AscendC::TPipe pipe;

    if constexpr (std::is_same_v<DTYPE_GRAD_OUTPUT, float>) {
        NsLogsigmoidGrad::KernelLogSigmoidGradFp32<float> op;
        op.Init(gradOutput, self, buffer, out, &tilingData, &pipe);
        op.Process();
    } else {
        NsLogsigmoidGrad::KernelLogSigmoidGradCast<DTYPE_GRAD_OUTPUT> op;
        op.Init(gradOutput, self, buffer, out, &tilingData, &pipe);
        op.Process();
    }
}
