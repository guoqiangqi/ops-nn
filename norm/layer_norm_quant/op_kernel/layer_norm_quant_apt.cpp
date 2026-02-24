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
 * \file layer_norm_quant_apt.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "./arch35/layer_norm_quant_normal.h"

extern "C" __global__ __aicore__ void layer_norm_quant(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR scale,
                                                       GM_ADDR offset, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    // GET_TILING_DATA(tilingData, tiling);
    GET_TILING_DATA_WITH_STRUCT(LayerNormQuantRegTilingData, tilingData, tiling);
    if (TILING_KEY_IS(2200000000)) { // half & SliceCompute
        KernelLayerNormQuant<half, false> op;
        op.Init(x, gamma, beta, scale, offset, z, tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(2210000000)) { // half & FastCompute
        KernelLayerNormQuant<half, true> op;
        op.Init(x, gamma, beta, scale, offset, z, tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(2100000000)) { // bf16 & SliceCompute
        KernelLayerNormQuant<bfloat16_t, false> op;
        op.Init(x, gamma, beta, scale, offset, z, tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(2110000000)) { // bf16 & FastCompute
        KernelLayerNormQuant<bfloat16_t, true> op;
        op.Init(x, gamma, beta, scale, offset, z, tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(2300000000)) { // float & SliceCompute
        KernelLayerNormQuant<float, false> op;
        op.Init(x, gamma, beta, scale, offset, z, tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(2310000000)) { // float & FastCompute
        KernelLayerNormQuant<float, true> op;
        op.Init(x, gamma, beta, scale, offset, z, tilingData);
        op.Process();
    }
}