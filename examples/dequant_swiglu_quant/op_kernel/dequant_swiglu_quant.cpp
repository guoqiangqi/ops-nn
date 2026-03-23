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
 * \file dequant_swiglu_quant.cpp
 * \brief
 */

#include "kernel_operator.h"
// #include "dequant_swiglu_quant.h"
#include "dequant_swiglu_quant_tilingdata.h"
#include "dequant_swiglu_quant_static_bf16.h"




#include "dequant_swiglu_quant_externel.h"

using namespace DequantSwigluQuant;

// extern "C" __global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(__gm__ uint8_t *xGM, __gm__ uint8_t *weightSscaleGM,
//                 __gm__ uint8_t *activationScaleGM, __gm__ uint8_t *biasGM, __gm__ uint8_t *quantScaleGM,
//                 __gm__ uint8_t *quantOffsetGM, __gm__ uint8_t *yGM, __gm__ uint8_t *scaleGM, SwiGluTilingData tilingData)
// {
//     TPipe pipe;
//     DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
//     op.Init(xGM, weightSscaleGM, activationScaleGM, biasGM, quantScaleGM, quantOffsetGM, yGM, scaleGM, &tilingData,
//             &(pipe));
//     op.Process();
// }

// extern "C" __global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD(__gm__ uint8_t *xGM, __gm__ uint8_t *weightSscaleGM,
//                 __gm__ uint8_t *activationScaleGM, __gm__ uint8_t *biasGM, __gm__ uint8_t *quantScaleGM,
//                 __gm__ uint8_t *quantOffsetGM, __gm__ uint8_t *yGM, __gm__ uint8_t *scaleGM, SwiGluTilingData tilingData)
// {
//     TPipe pipe;
//     DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 0> op;
//     op.Init(xGM, weightSscaleGM, activationScaleGM, biasGM, quantScaleGM, quantOffsetGM, yGM, scaleGM, &tilingData,
//             &(pipe));
//     op.Process();
// }


__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(GM_ADDR xGM, GM_ADDR weightSscaleGM,
                GM_ADDR activationScaleGM, GM_ADDR biasGM, GM_ADDR quantScaleGM,
                GM_ADDR quantOffsetGM, GM_ADDR yGM, GM_ADDR scaleGM, SwiGluTilingData* tilingData)
{
    TPipe pipe;
    DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
    op.Init(xGM, weightSscaleGM, activationScaleGM, biasGM, quantScaleGM, quantOffsetGM, yGM, scaleGM, tilingData,
            &(pipe));
    op.Process();
}


extern "C" void DsqKernel_STATIC_FLOAT16_X(uint64_t blockDim, void *stream, uint8_t *x_ptr, uint8_t *weight_scale_ptr, uint8_t *activation_scale_ptr,
    uint8_t *bias_ptr, uint8_t *quant_scale_ptr, uint8_t *quant_offset_ptr, uint8_t *y_out_ptr, uint8_t *scale_out_ptr, SwiGluTilingData* tilingData)
{
    DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(x_ptr, weight_scale_ptr,
        activation_scale_ptr, bias_ptr, quant_scale_ptr,
        quant_offset_ptr, y_out_ptr, scale_out_ptr, tilingData);
}









// __global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD(GM_ADDR xGM, GM_ADDR weightSscaleGM,
//                 GM_ADDR activationScaleGM, GM_ADDR biasGM, GM_ADDR quantScaleGM,
//                 GM_ADDR quantOffsetGM, GM_ADDR yGM, GM_ADDR scaleGM, SwiGluTilingData tilingData)
// {
//     TPipe pipe;
//     DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 0> op;
//     op.Init(xGM, weightSscaleGM, activationScaleGM, biasGM, quantScaleGM, quantOffsetGM, yGM, scaleGM, &tilingData,
//             &(pipe));
//     op.Process();
// }


// extern "C" void DsqKernel_STATIC_FLOAT16_XD(uint64_t blockDim, void *stream, uint8_t *x_ptr, uint8_t *weight_scale_ptr, uint8_t *activation_scale_ptr,
//     uint8_t *bias_ptr, uint8_t *quant_scale_ptr, uint8_t *quant_offset_ptr, uint8_t *y_out_ptr, uint8_t *scale_out_ptr, SwiGluTilingData tilingData)
// {
//     DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD<<<blockDim, nullptr, stream>>>(x_ptr, weight_scale_ptr,
//         activation_scale_ptr, bias_ptr, quant_scale_ptr,
//         quant_offset_ptr, y_out_ptr, scale_out_ptr, tilingData);
// }


