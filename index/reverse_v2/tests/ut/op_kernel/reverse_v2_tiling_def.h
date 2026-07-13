/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_REVERSE_V2_TILING_DEF_H_
#define _TEST_REVERSE_V2_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct ReverseV2TilingData {
    int64_t param0;
    int64_t param1;
    int64_t param2;
    int64_t param3;
    int64_t param4;
    int64_t param5;
    int64_t param6;
    int64_t dim0;
    int64_t dim1;
    int64_t dim2;
    int64_t dim3;
    int64_t dim4;
    int64_t dim5;
    int64_t dim6;
    int64_t dim7;
    int64_t inputSize;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t dtypeSize;
    int64_t inUbSize;
    int64_t splitDim;
    int64_t splitDimInNum;
    int64_t splitDimTailInNum;
    int64_t splitDimLoop;
    int64_t dimNum;
    int64_t loopStride[8];
    int64_t dim0Reversed;
    int64_t splitDimReversed;
    int64_t usedCoreNum;
};

struct TensorMoveTilingData {
    int64_t totalCoreNum;
    int64_t usedCoreNum;
    int64_t blockFactor;
    int64_t tailBlockFactor;
    int64_t ubFactor;
    int64_t tailBlockTailUbFactor;
    int64_t tilingKey;
};
#pragma pack()

inline void InitReverseV2TilingData(uint8_t* tiling, ReverseV2TilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ReverseV2TilingData));
}

inline void InitTensorMoveTilingData(uint8_t* tiling, TensorMoveTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(TensorMoveTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)          \
    ReverseV2TilingData tiling_data;                      \
    InitReverseV2TilingData(tiling_arg, &tiling_data)

#define GET_TENSOR_MOVE_TILING_DATA(tiling_data, tiling_arg) \
    TensorMoveTilingData tiling_data;                        \
    InitTensorMoveTilingData(tiling_arg, &tiling_data)

#endif