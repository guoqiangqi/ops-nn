/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_with_decay.cpp
 * \brief AdamApplyOneWithDecay kernel entry point
 */

#include "adam_apply_one_with_decay_float.h"
#include "adam_apply_one_with_decay_half.h"
#include "adam_apply_one_with_decay_bf16.h"
#include "adam_apply_one_with_decay_tiling_data.h"

using namespace AscendC;
using namespace NsAdamApplyOneWithDecay;

// Tiling key constants
#define FLOAT32_MODE 0
#define FLOAT16_MODE 1
#define BF16_MODE 2
#define K_MAX_SHAPE_DIM 0

extern "C" __global__ __aicore__ void adam_apply_one_with_decay(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2, GM_ADDR input3,
    GM_ADDR input4, GM_ADDR mul0_x, GM_ADDR mul1_x, GM_ADDR mul2_x,
    GM_ADDR mul3_x, GM_ADDR mul4_x, GM_ADDR add2_y,
    GM_ADDR output0, GM_ADDR output1, GM_ADDR output2,
    GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AdamApplyOneWithDecayTilingData);
    GET_TILING_DATA_WITH_STRUCT(AdamApplyOneWithDecayTilingData, tilingData, tiling);

    if (TILING_KEY_IS(FLOAT32_MODE)) {
        AdamApplyOneWithDecayKernel op;
        op.Init(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x,
                mul3_x, mul4_x, add2_y, output0, output1, output2, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(FLOAT16_MODE)) {
        AdamApplyOneWithDecayHalfKernel op;
        op.Init(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x,
                mul3_x, mul4_x, add2_y, output0, output1, output2, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(BF16_MODE)) {
        AdamApplyOneWithDecayBf16Kernel op;
        op.Init(input0, input1, input2, input3, input4, mul0_x, mul1_x, mul2_x,
                mul3_x, mul4_x, add2_y, output0, output1, output2, &tilingData, &pipe);
        op.Process();
    }
}
