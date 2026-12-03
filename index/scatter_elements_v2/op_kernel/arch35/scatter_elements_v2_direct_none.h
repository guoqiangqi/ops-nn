/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_DIRECT_NONE_H_
#define SCATTER_ELEMENTS_V2_DIRECT_NONE_H_

#include "scatter_elements_v2_common.h"

namespace ScatterElements {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void ScatterByteDirect(__gm__ uint8_t* dst,
                                                                                   __gm__ const int32_t* indices,
                                                                                   __gm__ const uint8_t* updates,
                                                                                   uint32_t count)
{
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        dst[static_cast<uint32_t>(indices[i])] = updates[i];
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void ScatterBf16Direct(__gm__ uint16_t* dst,
                                                                                   __gm__ int64_t* indices,
                                                                                   __gm__ uint16_t* updates,
                                                                                   uint32_t count)
{
    constexpr uint32_t lanes = 32;
    constexpr uint32_t tileSize = 2 * lanes;
    const uint32_t lane = threadIdx.x % lanes;
    const uint32_t tiles = count / tileSize;
    const uint32_t perCore = (tiles + gridDim.x - 1) / gridDim.x;
    const uint32_t end = min(tiles, (blockIdx.x + 1) * perCore);
    for (uint32_t t = blockIdx.x * perCore + threadIdx.x / lanes; t < end; t += blockDim.x / lanes) {
        const uint32_t start = t * tileSize;
        const auto j0 = static_cast<uint32_t>(asc_ldcg(indices + start + lane));
        const auto j1 = static_cast<uint32_t>(asc_ldcg(indices + start + lanes + lane));
        // All lanes participate. Lane k reads pair (2k, 2k+1); the two
        // shuffles deliver the updates for indices lane and lane+32.
        const uint32_t pair = asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(updates + start) + lane);
        const uint32_t shift = (lane % 2) * 16;
        const auto u0 = static_cast<uint16_t>(asc_shfl(pair, lane / 2, lanes) >> shift);
        const auto u1 = static_cast<uint16_t>(asc_shfl(pair, lanes / 2 + lane / 2, lanes) >> shift);
        asc_stcg(dst + j0, u0);
        asc_stcg(dst + j1, u1);
    }
    if (blockIdx.x == 0 && threadIdx.x < count % tileSize) {
        const uint32_t i = tiles * tileSize + threadIdx.x;
        dst[static_cast<uint32_t>(indices[i])] = updates[i];
    }
}
#endif
} // namespace ScatterElements
#endif // SCATTER_ELEMENTS_V2_DIRECT_NONE_H_
