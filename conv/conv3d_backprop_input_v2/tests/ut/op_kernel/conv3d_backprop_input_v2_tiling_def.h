/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef __CONV3D_BACKPROP_INPUT_V2_TILING_H__
#define __CONV3D_BACKPROP_INPUT_V2_TILING_H__

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

#ifdef __CCE_KT_TEST__
#include "kernel_log.h"
#else
#define __aicore__ [aicore]
#endif
#pragma pack(1)
struct TConv3DInputV2Tiling {
    uint32_t batch = 0;
    uint32_t cin = 0;
    uint32_t cout = 0;
    uint32_t cout1 = 0;
    uint32_t cin1 = 0;
    uint32_t cout1G = 0;
    uint32_t cin1G = 0;
    uint32_t c0 = 0;
    uint32_t c0Bits = 0;
    uint32_t dout = 0;
    uint32_t ho = 0;
    uint32_t wo = 0;
    uint32_t di = 0;
    uint32_t hi = 0;
    uint32_t wi = 0;
    uint32_t dk = 0;
    uint32_t hk = 0;
    uint32_t wk = 0;
    uint32_t group = 0;
    uint32_t strideD = 0;
    uint32_t strideH = 0;
    uint32_t strideW = 0;
    uint32_t padFront = 0;
    uint32_t padBack = 0;
    uint32_t padUp = 0;
    uint32_t padDown = 0;
    uint32_t padLeft = 0;
    uint32_t padRight = 0;
    uint32_t backpropPadTail = 0;
    uint32_t backpropPadUp = 0;
    uint32_t backpropPadDown = 0;
    uint32_t backpropPadLeft = 0;
    uint32_t backpropPadRight = 0;
    uint32_t dilationD = 0;
    uint32_t dilationH = 0;
    uint32_t dilationW = 0;
    uint32_t al0Pbuffer = 0;
    uint32_t bl0Pbuffer = 0;
    uint32_t cl0Pbuffer = 0;
    uint32_t al1Pbuffer = 0;
    uint32_t bl1Pbuffer = 0;
    uint32_t singleCoreGroup = 0;
    uint32_t singleCoreCout = 0;
    uint32_t singleCoreCout1 = 0;
    uint32_t singleCoreCin1 = 0;
    uint32_t singleCoreDin = 0;
    uint32_t singleCoreHo = 0;
    uint32_t baseM = 0;
    uint32_t baseK = 0;
    uint32_t baseN = 0;
    uint32_t baseD = 0;
    uint32_t baseBatch = 0;
    uint32_t baseGroup = 0;
    uint32_t stepM = 0;
    uint32_t stepN = 0;
    uint32_t stepKa = 0;
    uint32_t stepKb = 0;
    uint32_t stepBatch = 0;
    uint32_t stepGroup = 0;
    uint32_t iterateOrder = 0;
    int32_t hf32Flag = 0;
    int32_t initOutputFlag = 0;
    int32_t reserved = 0;
    uint64_t singleCoreBatch = 0;
    uint64_t singleCoreM = 0;
    uint64_t singleCoreCin = 0;
} __attribute__((__may_alias__));
#pragma pack()

#pragma pack(1)
struct Conv3DBackpropInputV2Params {
    uint32_t batchDim = 0;
    uint32_t groupDim = 0;
    uint32_t mDim = 0;
    uint32_t kDim = 0;
    uint32_t nDim = 0;
    uint32_t dDim = 0;
    uint64_t coreNum = 0;
} __attribute__((__may_alias__));
#pragma pack()

#pragma pack(1)
struct Conv3DBackpropInputV2TilingData {
    Conv3DBackpropInputV2Params params;
    TConv3DInputV2Tiling conv3DDxTiling;
} __attribute__((__may_alias__));
#pragma pack()

#if defined(__CCE_KT_TEST__)
template <class T>
inline __aicore__ void InitTilingData(const __gm__ uint8_t* p_tilingdata, T* tilingdata)
#else
template <class T>
__inline__ __attribute__((always_inline)) __aicore__ void InitTilingData(
    const __gm__ uint8_t* p_tilingdata, T* tilingdata)
#endif
{
#if defined(__CCE_KT_TEST__) || defined(__DAV_C220_CUBE__)
    constexpr uint32_t all_bytes = sizeof(T);
    constexpr uint32_t judge_bytes = all_bytes > 15 ? all_bytes - 15 : 0;
    uint32_t i = 0;
    for (; i < judge_bytes; i += 16) {
        (*(uint64_t*)((uint8_t*)tilingdata + i)) = (*(const __gm__ uint64_t*)((const __gm__ uint8_t*)p_tilingdata + i));
        (*(uint64_t*)((uint8_t*)tilingdata + i + 8)) =
            (*(const __gm__ uint64_t*)((const __gm__ uint8_t*)p_tilingdata + i + 8));
    }
    if (all_bytes & 0x00000008) {
        (*(uint64_t*)((uint8_t*)tilingdata + i)) = (*(const __gm__ uint64_t*)((const __gm__ uint8_t*)p_tilingdata + i));
        i += 8;
    }
    if (all_bytes & 0x00000004) {
        (*(uint32_t*)((uint8_t*)tilingdata + i)) = (*(const __gm__ uint32_t*)((const __gm__ uint8_t*)p_tilingdata + i));
        i += 4;
    }
    if (all_bytes & 0x00000002) {
        (*(uint16_t*)((uint8_t*)tilingdata + i)) = (*(const __gm__ uint16_t*)((const __gm__ uint8_t*)p_tilingdata + i));
        i += 2;
    }
    if (all_bytes & 0x00000001) {
        (*(uint8_t*)((uint8_t*)tilingdata + i)) = (*(const __gm__ uint8_t*)((const __gm__ uint8_t*)p_tilingdata + i));
    }
#else
    __ubuf__ uint8_t* tilingdata_in_ub = (__ubuf__ uint8_t*)get_imm(0);
    uint32_t len_burst = (sizeof(T) + 31) / 32;
    copy_gm_to_ubuf(((__ubuf__ uint8_t*)tilingdata_in_ub), p_tilingdata, 0, 1, len_burst, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    constexpr uint32_t all_bytes = sizeof(T);
    constexpr uint32_t judge_bytes = all_bytes > 15 ? all_bytes - 15 : 0;
    uint32_t i = 0;
    for (; i < judge_bytes; i += 16) {
        (*(uint64_t*)((uint8_t*)tilingdata + i)) = (*(__ubuf__ uint64_t*)((__ubuf__ uint8_t*)tilingdata_in_ub + i));
        (*(uint64_t*)((uint8_t*)tilingdata + i + 8)) =
            (*(__ubuf__ uint64_t*)((__ubuf__ uint8_t*)tilingdata_in_ub + i + 8));
    }
    if (all_bytes & 0x00000008) {
        (*(uint64_t*)((uint8_t*)tilingdata + i)) = (*(__ubuf__ uint64_t*)((__ubuf__ uint8_t*)tilingdata_in_ub + i));
        i += 8;
    }
    if (all_bytes & 0x00000004) {
        (*(uint32_t*)((uint8_t*)tilingdata + i)) = (*(__ubuf__ uint32_t*)((__ubuf__ uint8_t*)tilingdata_in_ub + i));
        i += 4;
    }
    if (all_bytes & 0x00000002) {
        (*(uint16_t*)((uint8_t*)tilingdata + i)) = (*(__ubuf__ uint16_t*)((__ubuf__ uint8_t*)tilingdata_in_ub + i));
        i += 2;
    }
    if (all_bytes & 0x00000001) {
        (*(uint8_t*)((uint8_t*)tilingdata + i)) = (*(__ubuf__ uint8_t*)((__ubuf__ uint8_t*)tilingdata_in_ub + i));
    }
    pipe_barrier(PIPE_ALL);
#endif
}
#define GET_TILING_DATA(tiling_data, tiling_arg) \
    Conv3DBackpropInputV2TilingData tiling_data; \
    InitTilingData<Conv3DBackpropInputV2TilingData>(tiling_arg, &tiling_data);

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data);

#define GET_TILING_DATA_MEMBER(tiling_type, member, var, tiling) \
    auto typeVar##var = ((tiling_type*)0) -> member;             \
    decltype(typeVar##var) var;                                  \
    size_t offset##var = (size_t)(&((tiling_type*)0)->member);   \
    InitTilingData<decltype(typeVar##var)>(tiling + offset##var, &var);

#endif