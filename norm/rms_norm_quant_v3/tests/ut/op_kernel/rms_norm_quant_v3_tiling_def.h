/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RMS_NORM_QUANT_V3_TILING_H_
#define RMS_NORM_QUANT_V3_TILING_H_

#include "kernel_tiling/kernel_tiling.h"
#include <climits>

#define __CCE_UT_TEST__

#pragma pack(1)

struct RmsNormQuantV3RegbaseFullLoadTilingData {
    int64_t a;
    int64_t r;
    int64_t q;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t ubFactor;
    int64_t binaryAdd;
    uint64_t optionMask;
    int64_t divMode;
    int64_t dstDtype;
    float epsilon;
    float avgFactor;
    uint32_t rstdFlag;
};

struct RmsNormQuantV3RegbaseRecomputeTilingData {
    int64_t numM;
    int64_t numN;
    int64_t baseM;
    int64_t baseN;
    int64_t mPerCore;
    int64_t mLastCore;
    int64_t nUbLoops;
    int64_t binAddQuotient;
    int64_t powerSplit;
    int64_t mainFoldCount;
    int64_t foldTail;
    uint64_t optionMask;
    uint64_t divMode;
    uint64_t dstDtype;
    float epsilon;
    float avgFactor;
    uint32_t rstdFlag;
};

#pragma pack()

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data)

#define DTYPE_X float
#define DTYPE_SCALES1 float
#define DTYPE_ZERO_POINTS1 float
#define DTYPE_ZERO_POINTS2 float
#define DTYPE_Y1 int8_t

#endif
