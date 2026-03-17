/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file chunk_cat.cpp
 * \brief
 */

#include "chunk_cat.h"

extern "C" __global__ __aicore__ void chunk_cat(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    #if (ORIG_DTYPE_X == DT_FLOAT16 && ORIG_DTYPE_Y == DT_FLOAT16)
        ChunkCat<half, half> op(&pipe);
        op.Init(x, y, tiling_data);
        op.Process();
    // #elif (ORIG_DTYPE_X == DT_FLOAT16 && ORIG_DTYPE_Y == DT_BF16)
    //     ChunkCat<half, bfloat16_t, true> op(&pipe);
    //     op.Init(x, y, tiling_data);
    #elif (ORIG_DTYPE_X == DT_FLOAT16 && ORIG_DTYPE_Y == DT_FLOAT)
        ChunkCat<half, float, true> op(&pipe);
        op.Init(x, y, tiling_data);
        op.Process();
    #elif (ORIG_DTYPE_X == DT_BF16 && ORIG_DTYPE_Y == DT_BF16)
        ChunkCat<bfloat16_t, bfloat16_t> op(&pipe);
        op.Init(x, y, tiling_data);
        op.Process();
    // #elif (ORIG_DTYPE_X == DT_BF16 && ORIG_DTYPE_Y == DT_FLOAT16)
    //     ChunkCat<bfloat16_t, half, true> op(&pipe);
    //     op.Init(x, y, tiling_data);
    #elif (ORIG_DTYPE_X == DT_BF16 && ORIG_DTYPE_Y == DT_FLOAT)
        ChunkCat<bfloat16_t, float, true> op(&pipe);
        op.Init(x, y, tiling_data);
        op.Process();
    #elif (ORIG_DTYPE_X == DT_FLOAT && ORIG_DTYPE_Y == DT_FLOAT)
        ChunkCat<float, float> op(&pipe);
        op.Init(x, y, tiling_data);
        op.Process();
    #endif
    // printf("ops end\n");
}