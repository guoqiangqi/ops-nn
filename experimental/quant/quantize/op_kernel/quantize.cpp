/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quantize.cpp
 * \brief Quantize算子核函数入口
 *
 * 根据schMode模板参数选择不同数据类型处理路径:
 * - FP32模式: schMode=0, 输入为float类型
 * - FP16模式: schMode=1, 输入为half类型
 * - BF16模式: schMode=2, 输入为bfloat16_t类型
 *
 * 根据outMode模板参数选择不同输出类型:
 * - INT8模式: outMode=0, 输出为int8_t类型
 * - UINT8模式: outMode=1, 输出为uint8_t类型
 * - INT32模式: outMode=2, 输出为int32_t类型
 */

#include "quantize.h"

template <uint32_t schMode, uint32_t outMode>
__global__ __aicore__ void quantize(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                     GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantizeTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantizeTilingData, tilingData, tiling);

    if constexpr (schMode == QUANTIZE_TPL_SCH_MODE_FP32) {
        if constexpr (outMode == QUANTIZE_TPL_OUT_INT8) {
            NsQuantize::Quantize<float, int8_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        } else if constexpr (outMode == QUANTIZE_TPL_OUT_UINT8) {
            NsQuantize::Quantize<float, uint8_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        } else {
            NsQuantize::Quantize<float, int32_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        }
    } else if constexpr (schMode == QUANTIZE_TPL_SCH_MODE_FP16) {
        if constexpr (outMode == QUANTIZE_TPL_OUT_INT8) {
            NsQuantize::Quantize<half, int8_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        } else if constexpr (outMode == QUANTIZE_TPL_OUT_UINT8) {
            NsQuantize::Quantize<half, uint8_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        } else {
            NsQuantize::Quantize<half, int32_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        }
    } else if constexpr (schMode == QUANTIZE_TPL_SCH_MODE_BF16) {
        if constexpr (outMode == QUANTIZE_TPL_OUT_INT8) {
            NsQuantize::Quantize<bfloat16_t, int8_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        } else if constexpr (outMode == QUANTIZE_TPL_OUT_UINT8) {
            NsQuantize::Quantize<bfloat16_t, uint8_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        } else {
            NsQuantize::Quantize<bfloat16_t, int32_t> op;
            op.Init(x, scales, zeroPoints, y, &tilingData);
            op.Process();
        }
    }
}

#ifndef __CCE_KT_TEST__

#else

extern "C" __global__ __aicore__ void quantize_fp32_int8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_FP32, QUANTIZE_TPL_OUT_INT8>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_fp32_uint8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_FP32, QUANTIZE_TPL_OUT_UINT8>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_fp32_int32(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_FP32, QUANTIZE_TPL_OUT_INT32>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_fp16_int8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_FP16, QUANTIZE_TPL_OUT_INT8>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_fp16_uint8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_FP16, QUANTIZE_TPL_OUT_UINT8>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_fp16_int32(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_FP16, QUANTIZE_TPL_OUT_INT32>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_bf16_int8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_BF16, QUANTIZE_TPL_OUT_INT8>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_bf16_uint8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_BF16, QUANTIZE_TPL_OUT_UINT8>(x, scales, zeroPoints, y, workspace, tiling);
}

extern "C" __global__ __aicore__ void quantize_bf16_int32(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    quantize<QUANTIZE_TPL_SCH_MODE_BF16, QUANTIZE_TPL_OUT_INT32>(x, scales, zeroPoints, y, workspace, tiling);
}

#endif
