/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL2D_WITH_MASK_UTIL_H
#define MAX_POOL2D_WITH_MASK_UTIL_H

#include <cstdint>

// Attribute indices (order in max_pool2d_with_mask_def.cpp):
//   [0] kernelSize (REQUIRED, ListInt)
//   [1] stride     (REQUIRED, ListInt)
//   [2] padding    (REQUIRED, ListInt)
//   [3] dilation   (REQUIRED, ListInt)
//   [4] ceilMode   (OPTIONAL, Bool)
static constexpr size_t ATTR_KERNEL_SIZE = 0;
static constexpr size_t ATTR_STRIDE = 1;
static constexpr size_t ATTR_PADDING = 2;
static constexpr size_t ATTR_DILATION = 3;
static constexpr size_t ATTR_CEIL_MODE = 4;

// Expand a length-1 list into a symmetric pair; keep length-2 as (v0, v1).
static inline void MakePair(const int64_t* data, size_t size, int64_t def, int64_t& v0, int64_t& v1)
{
    if (size == 0) {
        v0 = def;
        v1 = def;
    } else if (size == 1) {
        v0 = data[0];
        v1 = data[0];
    } else {
        v0 = data[0];
        v1 = data[1];
    }
}

// Floor division (matches python's // for the output-size rule).
static inline int64_t FloorDiv(int64_t a, int64_t b)
{
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        q -= 1;
    }
    return q;
}

// Compute one spatial output dimension. Equivalent to torch's
// max_pool2d output-size rule (dilation == 1).
static inline int64_t PoolOutDim(int64_t inSize, int64_t k, int64_t s, int64_t p, bool ceilMode)
{
    int64_t numerator = inSize + 2 * p - (k - 1) - 1;
    int64_t out;
    if (ceilMode) {
        out = -FloorDiv(-numerator, s) + 1;
        if ((out - 1) * s >= inSize + p) {
            out -= 1;
        }
    } else {
        out = FloorDiv(numerator, s) + 1;
    }
    return out;
}

#endif
