/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_block_quant_tiling.h
 * \brief
 */

#ifndef __DYNAMIC_BLOCK_QUANT_TILING_H__
#define __DYNAMIC_BLOCK_QUANT_TILING_H__

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct DynamicBlockQuantTilingData {
    int64_t tilingKey = 0;
    int64_t totalCoreNum = 0;
    int64_t ubSize = 0;
    int64_t vfLen = 0;
    float minScale = 0.0;
    float empty = 0.0;
    int64_t roundMode = 0;
    int64_t dstType = 0;
    int64_t blockSizeRow = 0;
    int64_t blockSizeCol = 0;
    int64_t rowNum = 0;
    int64_t colNum = 0;
    int64_t rowBlockLoopNum = 0;
    int64_t colBlockLoopNum = 0;
    int64_t rowUbBlockLoopNum = 0;
    int64_t colUbBlockLoopNum = 0;
    int64_t rowUbFactor = 0;
    int64_t colUbFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t rowTileNum = 0;
    int64_t colTileNum = 0;
    int64_t normalCoreRowTileNum = 0;
    int64_t normalCoreColTileNum = 0;
    int64_t tailCoreRowTileNum = 0;
    int64_t tailCoreColTileNum = 0;
    int64_t rowNormalCoreNum = 0;
    int64_t colNormalCoreNum = 0;
    int64_t rowTailCoreNum = 0;
    int64_t colTailCoreNum = 0;
};

#pragma pack()

inline void InitTilingData(uint8_t* tiling, DynamicBlockQuantTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(DynamicBlockQuantTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
tiling_struct tiling_data; \
InitTilingData(tiling_arg, &tiling_data)

#define GET_TILING_DATA(tiling_data, tiling_arg) \
DynamicBlockQuantTilingData tiling_data; \
InitTilingData(tiling_arg, &tiling_data)

#endif