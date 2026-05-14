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
 * \file quantize_tiling_def.h
 * \brief quantize kernel ut tiling definition
 */

#ifndef QUANTIZE_TILING_DEF_H_
#define QUANTIZE_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

#define DT_FLOAT16 half
#define DT_FLOAT float
#define DT_INT8 int8_t
#define DT_UINT8 uint8_t
#define DT_INT32 int32_t
#define ORIG_DTYPE_START DT_FLOAT
#define __CCE_UT_TEST__

#define DTYPE_X DT_FLOAT
#define DTYPE_SCALES DT_FLOAT
#define DTYPE_ZERO_POINTS DT_INT32
#define DTYPE_Y DT_INT32

#pragma pack(1)

struct QuantizeTilingData {
    int64_t numCore = 0;
    int64_t blockAxis = 0;
    int64_t ubAxis = 0;
    int64_t dim0 = 0;
    int64_t dim1 = 0;
    int64_t dim2 = 0;
    int64_t blockUnion = 0;
    int64_t blockFactor = 0;
    int64_t blockTailFactor = 0;
    int64_t baseN = 0;
    int64_t baseLen = 0;
    int64_t hasZeroPoint = 0;
    int64_t axis = 0;
    int64_t roundMode = 0;
    int64_t sqrtMode = 0;
};

#pragma pack()

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, QuantizeTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(QuantizeTilingData) / 4; i++)
        *(dst + i) = *(src + i);
}
#else
inline void InitTilingData(uint8_t* tiling, QuantizeTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(QuantizeTilingData));
}
#endif

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData(tiling_arg, &tiling_data)

#define TPL_PER_TENSOR 0
#define TPL_PER_CHANNEL 1
#define TPL_PER_HEAD 2
#define TPL_PER_CHANNEL_NDDMA 3

#define TPL_NONE 0
#define TPL_INT8 1
#define TPL_UINT8 2
#define TPL_INT32 3
#define TPL_BF16 4
#define TPL_HIFLOAT8 5
#define TPL_FP8_E4M3FN 6
#define TPL_FP8_E5M2 7
#define TPL_INT4 8
#define TPL_FLOAT 9

#define TPL_DIV_MODE_DIV 1
#define TPL_DIV_MODE_MUL 2

#define TPL_ROUND_MODE_NONE 0
#define TPL_ROUND_MODE_ROUND 1
#define TPL_ROUND_MODE_FLOOR 2
#define TPL_ROUND_MODE_CEIL 3
#define TPL_ROUND_MODE_TRUNC 4
#define TPL_ROUND_MODE_RINT 5
#define TPL_ROUND_MODE_HYBRID 6

#define TPL_NO_SQRT_MODE 0
#define TPL_SQRT_MODE 1

#endif