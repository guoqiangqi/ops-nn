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

#ifndef FLAT_QUANT_TILING_DEFH
#define FLAT_QUANT_TILING_DEFH

#include "kernel_tiling/kernel_tiling.h"

#define ORIG_DTYPE_X DT_FLOAT16
#pragma pack(1)


struct DynamicBlockQuantTilingData {
  int64_t tilingKey;
  int64_t totalCoreNum;
  int64_t ubSize;
  int64_t vfLen;
  float minScale;
  int64_t roundMode;
  int64_t dstType;
  int64_t blockSizeRow;
  int64_t blockSizeCol;
  int64_t rowNum;
  int64_t colNum;
  int64_t rowBlockLoopNum;
  int64_t colBlockLoopNum;
  int64_t rowUbBlockLoopNum;
  int64_t colUbBlockLoopNum;
  int64_t rowUbFactor;
  int64_t colUbFactor;
  int64_t usedCoreNum;
  int64_t rowTileNum;
  int64_t colTileNum;
  int64_t normalCoreRowTileNum;
  int64_t normalCoreColTileNum;
  int64_t tailCoreRowTileNum;
  int64_t tailCoreColTileNum;
  int64_t rowNormalCoreNum;
  int64_t colNormalCoreNum;
  int64_t rowTailCoreNum;
  int64_t colTailCoreNum;
  int64_t perCoreRowNum;
  uint32_t tailRowList[50] = {0};
  uint32_t tailColBlockStartList[50] = {0};
  uint32_t tailColBlockEndList[50] = {0};
};

#pragma pack()

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, DynamicBlockQuantTilingData* constData) {
  const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
  uint32_t* dst = (uint32_t*)constData;
  for (auto i = 0; i < sizeof(DynamicBlockQuantTilingData) / 4; i++)
    *(dst + i) = *(src + i);
}
#else
inline void InitTilingData(uint8_t* tiling, DynamicBlockQuantTilingData* constData) {
  memcpy(constData, tiling, sizeof(DynamicBlockQuantTilingData));
}
#endif

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)  \
  __ubuf__ tilingStruct* tilingDataPointer =                                 \
      reinterpret_cast<__ubuf__ tilingStruct*>((__ubuf__ uint8_t*)(tilingPointer))

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)     \
  CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) do { \
  tilingStruct tilingData;                                                    \
  InitTilingData(tilingArg, &tilingData);                                     \
} while(0)

#define GET_TILING_DATA(tilingData, tilingArg) do { \
  DynamicBlockQuantTilingData tilingData;           \
  InitTilingData(tilingArg, &tilingData)            \
} while(0)
#endif