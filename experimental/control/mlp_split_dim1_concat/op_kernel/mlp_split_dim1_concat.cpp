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
 * \file mlp_split_dim1_concat.cpp
 * \brief MlpSplitDim1Concat kernel 入口：tilingKey 0/1 分发 bf16/fp16 模板分支
 */
#include "kernel_operator.h"
#include "mlp_split_dim1_concat.h"

using namespace split_dim1_concat;

extern "C" __global__ __aicore__ void mlp_split_dim1_concat(GM_ADDR input, GM_ADDR out, GM_ADDR workspace,
                                                            GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;

    if (TILING_KEY_IS(1)) {
        SplitDim1Concat<half> splitDim1Concat(tiling_data);
        splitDim1Concat.Process(input, out, pipe);
    } else if (TILING_KEY_IS(0)) {
        SplitDim1Concat<bfloat16_t> splitDim1Concat(tiling_data);
        splitDim1Concat.Process(input, out, pipe);
    }
}
