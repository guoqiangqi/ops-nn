/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SINGLE_LAYER_LSTM_OVERFLOW_GUARD_MATH_H
#define SINGLE_LAYER_LSTM_OVERFLOW_GUARD_MATH_H
#include "onchip_budget.h"
namespace SingleLayerLstmOverflow {
constexpr uint32_t GUARD_SENTINEL_BITS=0x7f7fffffU;
constexpr uint32_t GUARD_MAX_K=1U<<20;
constexpr uint32_t GUARD_RECORD_FLOATS=8; // one independent 32-byte DMA record
constexpr uint32_t GUARD_MAX_CLUSTERS=16;
CH_BOTH int32_t UpperExponent(uint32_t absBits)
{
    const uint32_t encoded=(absBits>>23)&255U;
    return encoded ? static_cast<int32_t>(encoded)-126 : -126;
}
CH_BOTH uint32_t CeilLog2(uint32_t n)
{
    uint32_t r=0;
    for (uint32_t v=n-1;v;v>>=1) ++r;
    return r;
}
/* Maxima are nonnegative binary32 bit patterns. Sentinel also denotes any
 * observed NaN/Inf; its finite numerical value must NEVER be certified safe.
 * Proves a conservative bound for the existing bias-free FP32 h0W projection.
 * false means UNKNOWN, not overflow. No floating products/rounding in the guard.
 */
CH_BOTH bool NoOverflow(uint32_t maxABits,uint32_t maxWBits,uint32_t k)
{
    if (maxABits>=GUARD_SENTINEL_BITS || maxWBits>=GUARD_SENTINEL_BITS) return false;
    if (k==0 || maxABits==0 || maxWBits==0) return true;
    if (k>GUARD_MAX_K) return false;
    return UpperExponent(maxABits)+UpperExponent(maxWBits)+static_cast<int32_t>(CeilLog2(k))<=119;
}
}
#endif
