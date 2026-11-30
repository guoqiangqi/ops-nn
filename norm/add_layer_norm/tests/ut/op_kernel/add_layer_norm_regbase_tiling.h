/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_LAYER_NORM_NORM_REGBASE_TILING_H_
#define ADD_LAYER_NORM_NORM_REGBASE_TILING_H_

#include <cstdint>
#include <cstring>
#include "kernel_tiling/kernel_tiling.h"

#define DT_BF16 bfloat16_t
#define ORIG_DTYPE_START DT_BF16
#define __CCE_UT_TEST__

#pragma pack(1)

struct AddLayerNormRegbaseTilingData {
    uint32_t blockSize;
    uint32_t usedCoreNum;
    uint32_t vlFp32;
    uint32_t tailCoreStartIndex;
    int64_t rowsPerCore;
    int64_t rowsPerTailCore;
    int64_t rowsPerLoop;
    int64_t cols;
    int64_t colsPerLoop;
    int64_t colsLoopCount;
    int64_t colsTail;
    int64_t binaryAddNum;
    int64_t binaryAddK;
    int64_t binaryAddLastNum;
    float eps;
    uint32_t outputX;
};

#pragma pack()

inline void InitTilingData(const uint8_t* tiling, AddLayerNormRegbaseTilingData* constData)
{
    std::memcpy(constData, tiling, sizeof(AddLayerNormRegbaseTilingData));
}

#undef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define DTYPE_X1 float
#define DTYPE_X2 float
#define DTYPE_GAMMA float
#define DTYPE_BETA float
#define DTYPE_BIAS float
#define DTYPE_Y float
#define DTYPE_X float

#endif // _ADD_LAYER_NORM_NORM_REGBASE_TILING_H_
