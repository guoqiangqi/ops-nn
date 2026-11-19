/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cross_entropy_loss_v2.h"
#include "cross_entropy_loss_v2_tiling_key.h"
template <uint64_t schedule>
__global__ __aicore__ void cross_entropy_loss_v2(GM_ADDR input, GM_ADDR target, GM_ADDR loss, GM_ADDR lse,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(CrossEntropyLossRegBaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(CrossEntropyLossRegBaseTilingData, data, tiling);
    AscendC::TPipe pipe;
    if constexpr (schedule == 0) {
        CrossEntropyLoss::CrossEntropyLossV2BigC<DTYPE_INPUT, DTYPE_TARGET> op;
        op.Init(input, target, loss, lse, &data, &pipe);
        op.Process();
    } else if constexpr (schedule == 2) {
        CrossEntropyLoss::CrossEntropyLossV2Full<DTYPE_INPUT, DTYPE_TARGET> op;
        op.Init(input, target, loss, lse, &data, &pipe);
        op.Process();
    }
}
