/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_OUTPUT_LAYER_UTILS_H_
#define _MLP_CHUNK_OUTPUT_LAYER_UTILS_H_
#include "kernel_operator.h"

#define PIPE_SYNC_EVENT(event_type)                                                       \
    do {                                                                                  \
        event_t event_id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event_type)); \
        AscendC::SetFlag<event_type>(event_id);                                           \
        AscendC::WaitFlag<event_type>(event_id);                                          \
    } while (0)
#define FLOAT_MAX 3.40282346638528859811704183484516925e+38F
#define HALF_MAX 65504.0F

namespace mlp_utils {

template <typename T>
__aicore__ inline T ceil_div(T a, T b)
{
    return (a + b - 1) / b;
}

template <typename T>
__aicore__ inline T round_up(T a, T b)
{
    return ceil_div(a, b) * b;
}

template <typename T>
__aicore__ inline T AlignDown(T a, T base)
{
    if (unlikely(base == 0)) {
        return a;
    }
    return a / base * base;
}

template <typename T>
__aicore__ inline T Gcd(T a, T b)
{
    T c = a;
    if (a < b) {
        a = b;
        b = c;
    }
    while (b != 0) {
        c = a;
        a = b;
        b = c % b;
    }
    return a;
}

template <typename T>
__aicore__ inline T LeastCommonMultiple(T a, T b)
{
    return a * b / Gcd(a, b);
}

struct BlockIdx {
    uint32_t m, n;
};

template <typename __T>
__aicore__ inline void DataCopyG2U(const AscendC::LocalTensor<__T>& dst, const AscendC::GlobalTensor<__T>& src,
                                   const uint32_t calCount)
{
    AscendC::DataCopyExtParams param;
    AscendC::DataCopyPadExtParams<__T> ext_param;
    param.blockCount = 1;
    param.blockLen = calCount * sizeof(__T);
    param.srcStride = 0;
    param.dstStride = 0;
    AscendC::DataCopyPad(dst, src, param, ext_param);
}
template <typename __T>
__aicore__ inline void DataCopyU2G(const AscendC::GlobalTensor<__T>& dst, const AscendC::LocalTensor<__T>& src,
                                   const uint32_t calCount)
{
    int total_bytes = calCount * sizeof(__T);
    int copy_bytes = (total_bytes / 32) * 32;
    int copyCount = copy_bytes / sizeof(__T);
    int remainCount = calCount - copyCount;
    if (copyCount > 0) {
        AscendC::DataCopy(dst, src, copyCount);
    }
    if (remainCount > 0) {
        AscendC::DataCopyParams copyParams{1, static_cast<uint16_t>(remainCount * sizeof(__T)), 0, 0};
        AscendC::DataCopyPad(dst[copyCount], src[copyCount], copyParams);
    }
}
} // namespace mlp_utils

#endif // _MLP_CHUNK_OUTPUT_LAYER_UTILS_H_
