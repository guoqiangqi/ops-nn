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
 * \file median_custom_tiling_data.h
 * \brief median_custom tiling data struct
 */

#ifndef MEDIAN_CUSTOM_TILING_DATA_H
#define MEDIAN_CUSTOM_TILING_DATA_H

struct MedianCustomTilingData {
    int64_t batch = 0;     // 行数 = numel / redLen
    int64_t redLen = 0;    // 归约长度（末轴）
    int64_t mid = 0;       // 下中位下标 (redLen-1)/2
    int64_t dtype = 0;     // 0=fp16 1=fp32 2=int32 3=bf16 4=int64
    int64_t nSeg = 0;      // fp 单行大N(>24576) 排序路径分段数（0=不走排序路径）
};
#endif // MEDIAN_CUSTOM_TILING_DATA_H
