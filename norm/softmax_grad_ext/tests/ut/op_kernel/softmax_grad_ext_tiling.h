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
 * \file softmax_grad_ext_tiling.h
 * \brief
 */

#ifndef _TEST_SOFTMAX_GRAD_EXT_TILING_H_
#define _TEST_SOFTMAX_GRAD_EXT_TILING_H_

#include "kernel_tiling/kernel_tiling.h"

// #define DT_BF16 bfloat16_t
#define DTYPE_X float
#define DTYPE_Y float
// #define ORIG_DTYPE_START DT_BF16
#define __CCE_UT_TEST__

#pragma pack(1)

struct SoftmaxGradExtARTilingData {
    int64_t a = 0;
    int64_t r = 0;
    int64_t rAligned = 0;
    int64_t ubFactor = 0;
    int64_t aBlockFactor = 0;
    int64_t rLoopCount = 0;
    int64_t x2IsScalar = 0;
};

// ar 小尾轴
struct SoftmaxGradExtARSmallRTilingData {
    int64_t totalRLen = 0;
    int64_t totalA0Len = 0;
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t tileA0Len = 0;
    int64_t tileA0Outer = 0;
    int64_t tileA0Tail = 0;
    int64_t x2IsScalar = 0;
};

// ar重计算
struct SoftmaxGradExtARRecomputeTilingData {
    int64_t a = 0;
    int64_t r = 0;
    int64_t ubFactor = 0;
    int64_t ubFactorTail = 0;
    int64_t aBlockFactor = 0;
    int64_t aLoopCountCeil = 0;
    int64_t basicBlockLoop = 0;
    int64_t mainFoldCount = 0;
    int64_t x2IsScalar = 0;
};
#pragma pack()

inline void
InitTilingData(uint8_t* tiling, SoftmaxGradExtBaseTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(SoftmaxGradExtBaseTilingData));  //将tiling指向的二进制数据拷贝到const_data
}

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData(tiling_arg, &tiling_data)

#endif