/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "mlp_cross_entropy.h"
#include "mlp_cross_entropy_online_softmax.h"

#include "kernel_operator.h"

extern "C" __global__ __aicore__ void mlp_cross_entropy(GM_ADDR logits, GM_ADDR target, GM_ADDR loss, GM_ADDR grad,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    AscendC::TPipe pipe;

    if (TILING_KEY_IS(0)) {
        CrossEntropyCompute<bfloat16_t, bfloat16_t> op;
        op.Init(logits, target, loss, grad, workspace, tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        CrossEntropyCompute<float, float> op;
        op.Init(logits, target, loss, grad, workspace, tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        CrossEntropyOnlineCompute<bfloat16_t> op;
        op.Init(logits, target, loss, grad, workspace, tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        CrossEntropyOnlineCompute<float> op;
        op.Init(logits, target, loss, grad, workspace, tiling_data, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(4)) {
        CrossEntropyCompute<float, bfloat16_t> op;
        op.Init(logits, target, loss, grad, workspace, tiling_data, &pipe);
        op.Process();
    }
}
