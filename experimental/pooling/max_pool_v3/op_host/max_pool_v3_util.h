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
 * \file max_pool_v3_util.h
 * \brief Shared utility functions for max_pool_v3 — DivRtn, CalculateUpdateDim,
 *        and validation helpers used by both InferShape and Tiling.
 */

#ifndef __MAX_POOL_V3_UTIL_H__
#define __MAX_POOL_V3_UTIL_H__

#include <cstdint>
#include <string>

// Integer division rounding to -Infinity (floor division).
// y must not be zero; the caller is responsible for validation.
static inline int64_t DivRtn(int64_t x, int64_t y)
{
    if (y == 0) {
        return 0; // defensive: caller must validate stride > 0 before calling
    }
    int64_t q = x / y;
    int64_t r = x % y;
    if ((r != 0) && ((r < 0) != (y < 0))) {
        --q;
    }
    return q;
}

// Calculate output dimension for one spatial axis.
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

// Validate spatial dimensions of ksize and strides are > 0.
static inline bool ValidateSpatialDims(const int64_t* ksizeData, const int64_t* stridesData,
                                        size_t hDim, size_t wDim,
                                        const char* opName,
                                        const std::string& logPrefix)
{
    if (ksizeData[hDim] <= 0 || ksizeData[wDim] <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "ksize[h,w]",
            (std::to_string(ksizeData[hDim]) + ", " + std::to_string(ksizeData[wDim])).c_str(),
            "ksize spatial dims must be greater than 0");
        return false;
    }
    if (stridesData[hDim] <= 0 || stridesData[wDim] <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "strides[h,w]",
            (std::to_string(stridesData[hDim]) + ", " + std::to_string(stridesData[wDim])).c_str(),
            "strides must be greater than 0");
        return false;
    }
    return true;
}

#endif // __MAX_POOL_V3_UTIL_H__
