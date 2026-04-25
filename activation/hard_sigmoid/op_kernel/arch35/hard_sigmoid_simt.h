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
 * \file hard_sigmoid_simt.h
 * \brief HardSigmoid SIMT kernel implementation
 */

#ifndef HARD_SIGMOID_SIMT_H
#define HARD_SIGMOID_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hard_sigmoid_tiling_data.h"
#include "hard_sigmoid_tiling_key.h"

namespace NsHardSigmoid {

using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;

/**
 * @brief Compute HardSigmoid for a single float32 value
 * y = min(max(x + 3, 0), 6) * (1/6)
 */
__simt_callee__ inline float ComputeHardSigmoid(float x)
{
    constexpr float three = 3.0f;
    constexpr float zero = 0.0f;
    constexpr float six = 6.0f;
    constexpr float oneSixth = 1.0f / 6.0f;
    float temp = x + three;
    float clamped = (temp > zero) ? temp : zero;
    clamped = (clamped < six) ? clamped : six;
    return clamped * oneSixth;
}

/**
 * @brief SIMT VF function for HardSigmoid (generic InputT -> OutputT)
 */
template <typename InputT, typename OutputT>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM)
inline void OpHardSigmoidSimt(
    int32_t needCoreNum, int64_t perCoreElements, int64_t lastCoreElements,
    __gm__ InputT* input_x, __gm__ OutputT* output_y)
{
    int32_t blockIdx = static_cast<int32_t>(AscendC::Simt::GetBlockIdx());
    int32_t threadIdx = static_cast<int32_t>(AscendC::Simt::GetThreadIdx());
    int32_t threadNum = static_cast<int32_t>(AscendC::Simt::GetThreadNum());

    int64_t currentCoreElements = (blockIdx == needCoreNum - 1) ?
        lastCoreElements : perCoreElements;
    int64_t baseOffset = static_cast<int64_t>(blockIdx) * perCoreElements;

    for (int64_t index = static_cast<int64_t>(threadIdx);
         index < currentCoreElements;
         index += threadNum)
    {
        float x = static_cast<float>(input_x[baseOffset + index]);
        float result = ComputeHardSigmoid(x);
        output_y[baseOffset + index] = static_cast<OutputT>(result);
    }
}

/**
 * @brief Process function: launch SIMT VF kernel
 */
template <typename InputT, typename OutputT>
__aicore__ inline void Process(GM_ADDR input_x, GM_ADDR output_y,
                                const HardSigmoidTilingData* tilingData)
{
    __gm__ InputT* input_gm = (__gm__ InputT*) input_x;
    __gm__ OutputT* output_gm = (__gm__ OutputT*) output_y;
    AscendC::Simt::VF_CALL<OpHardSigmoidSimt<InputT, OutputT>>(
        AscendC::Simt::Dim3(THREAD_NUM),
        tilingData->needCoreNum,
        tilingData->perCoreElements,
        tilingData->lastCoreElements,
        input_gm,
        output_gm
    );
}

} // namespace NsHardSigmoid
#endif // HARD_SIGMOID_SIMT_H
