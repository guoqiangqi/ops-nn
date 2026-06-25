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
 * \file max_pool_v3_util.h
 * \brief Shared utility functions for max_pool_v3 — single source of truth for
 *        DivRtn and CalculateUpdateDim, used by both InferShape and Tiling.
 */

#ifndef __MAX_POOL_V3_UTIL_H__
#define __MAX_POOL_V3_UTIL_H__

#include <cstdint>

// Integer division rounding to -Infinity (floor division)
static inline int64_t DivRtn(int64_t x, int64_t y)
{
    int64_t q = x / y;
    int64_t r = x % y;
    if ((r != 0) && ((r < 0) != (y < 0))) {
        --q;
    }
    return q;
}

// Calculate output dimension for one spatial axis
// output = floor((dim_size + padL + padR - ksize + (ceil_mode ? stride - 1 : 0)) / stride) + 1
// When ceil_mode=true, the last window may be clamped if it starts beyond dim_size + padL.
static inline int64_t CalculateUpdateDim(
    int64_t ksize, int64_t padL, int64_t padR, int64_t stride, bool ceil_mode, int64_t dim_size)
{
    static constexpr int64_t UNKNOWN_DIM_VALUE = -1LL;
    if (dim_size == UNKNOWN_DIM_VALUE) {
        return UNKNOWN_DIM_VALUE;
    }
    int64_t outputSize = DivRtn(dim_size + padL + padR - ksize + (ceil_mode ? stride - 1 : 0), stride) + 1;
    if (ceil_mode) {
        if ((outputSize - 1) * stride >= dim_size + padL) {
            --outputSize;
        }
    }
    return outputSize;
}

#endif // __MAX_POOL_V3_UTIL_H__
