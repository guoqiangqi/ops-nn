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
 * \file fused_patch_mlp.cpp
 * \brief fused_patch_mlp kernel entry
 */

#include "fused_patch_mlp.h"

using namespace AscendC;

using namespace FusedPatchMlp;

// REGIST_MATMUL_OBJ 必须在 kernel 入口顶层、用成员 pipe 展开，MIX kernel 的 cube/vector 协作上下文
// 才能正确建立（与 dynamic_rnn/flat_quant/single_layer_lstm_grad 一致，埋进 Init 会导致 IterateAll 挂死）。
#define FUSED_PATCH_MLP_IMPL(T)                                                                  \
    do {                                                                                         \
        KernelFusedPatchMlp<T> op;                                                               \
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.mm0, &tilingData.mm0Tiling, op.mmH, \
                          &tilingData.mmHTiling);                                                \
        op.Init(x, weights, biases, y, workspace, &tilingData);                                  \
        op.Process();                                                                            \
    } while (0)

extern "C" __global__ __aicore__ void fused_patch_mlp(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    if (TILING_KEY_IS(1)) { // FLOAT16
        FUSED_PATCH_MLP_IMPL(half);
    } else if (TILING_KEY_IS(2)) { // BFLOAT16
        FUSED_PATCH_MLP_IMPL(bfloat16_t);
    } else if (TILING_KEY_IS(3)) { // FLOAT(fp32)
        FUSED_PATCH_MLP_IMPL(float);
    }
}
