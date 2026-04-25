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
 * \file soft_shrink_simt.h
 * \brief SIMT kernel implementation for soft_shrink operator
 */

#ifndef SOFT_SHRINK_SIMT_H
#define SOFT_SHRINK_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "soft_shrink_tiling_data.h"
#include "soft_shrink_tiling_key.h"

namespace NsSoftShrink {

using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM)
inline void OpSoftShrinkSimtKernel(
    int32_t needCoreNum,
    int64_t perCoreElements,
    int64_t lastCoreElements,
    float lambd,
    __gm__ T* input,
    __gm__ T* output)
{
    int32_t blockIdx = AscendC::Simt::GetBlockIdx();
    uint32_t threadIdx = AscendC::Simt::GetThreadIdx();
    uint32_t threadNum = AscendC::Simt::GetThreadNum();

    if (blockIdx >= needCoreNum) {
        return;
    }

    int64_t currentCoreElements = (blockIdx == needCoreNum - 1)
        ? lastCoreElements : perCoreElements;
    int64_t coreOffset = static_cast<int64_t>(blockIdx) * perCoreElements;
    T lambda = static_cast<T>(lambd);

    for (uint64_t index = static_cast<uint64_t>(threadIdx);
         index < static_cast<uint64_t>(currentCoreElements);
         index += static_cast<uint64_t>(threadNum)) {
        uint64_t globalIndex = static_cast<uint64_t>(coreOffset) + index;
        T val = input[globalIndex];
        T result;
        // NaN check: IEEE 754 property - NaN is the only value not equal to itself
        if (val != val) {
            result = val;
        } else if (val > lambda) {
            result = val - lambda;
        } else if (val < -lambda) {
            result = val + lambda;
        } else {
            result = static_cast<T>(0);
        }
        output[globalIndex] = result;
    }
}

template <typename T>
__aicore__ inline void Process(GM_ADDR input_x, GM_ADDR output_y,
                                const SoftShrinkTilingData* tilingData)
{
    __gm__ T* input_gm = (__gm__ T*)input_x;
    __gm__ T* output_gm = (__gm__ T*)output_y;

    AscendC::Simt::VF_CALL<OpSoftShrinkSimtKernel<T>>(
        AscendC::Simt::Dim3(THREAD_NUM),
        tilingData->needCoreNum,
        tilingData->perCoreElements,
        tilingData->lastCoreElements,
        tilingData->lambd,
        input_gm,
        output_gm);
}

} // namespace NsSoftShrink

#endif // SOFT_SHRINK_SIMT_H
