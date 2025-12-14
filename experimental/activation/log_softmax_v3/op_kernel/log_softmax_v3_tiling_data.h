/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3_tiling_data.h
 * \brief LogSoftmaxV3 tiling data struct definition for kernel side
 */


#ifndef LOG_SOFTMAX_V3_TILING_DATA_H
#define LOG_SOFTMAX_V3_TILING_DATA_H

#include <cstdint>
struct alignas(32) LogSoftmaxV3TilingData {
    int64_t totalSize;     // outer * axis * inner
    int64_t outerSize;     // prod(dims[0..axis-1])
    int64_t axisSize;      // dims[axis]
    int64_t innerSize;     // prod(dims[axis+1..])
    int64_t needCoreNum;   // 使用 int64 避免 32-bit 对齐问题
    int64_t axis;          // 也用 int64，避免 32-bit 对齐问题

    // padding：确保 size 是 32 的倍数（方便框架/设备侧 memcpy）
    int64_t reserved0;
    int64_t reserved1;
};

static_assert(sizeof(LogSoftmaxV3TilingData) % 32 == 0, "TilingData size must be multiple of 32");

#endif // LOG_SOFTMAX_V3_TILING_DATA_H