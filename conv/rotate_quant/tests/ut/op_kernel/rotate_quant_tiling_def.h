/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _ROTATE_QUANT_TILING_DEF_H_
#define _ROTATE_QUANT_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"
#define __CCE_UT_TEST__

#pragma pack(1)

struct RotateQuantTilingData {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t loopM;
    int8_t dstType;
    int64_t stepLoop;
    int32_t numBlocks;
    int32_t aicCoreNum;
    int32_t aivCoreNum;
    uint32_t multiRowNumHeadCore;
    uint32_t headCoreNum;
    uint32_t rowPerHeadCore;
    uint32_t rowPerCubeheadCore;
    uint32_t rowPerCubeTailCore;
    uint32_t rowPerVectorTailCore;
    uint32_t rowPerVectorLastCore;
    uint32_t lastUbRows;
    uint32_t ubSize;
    TCubeTiling matmulTiling;
};

#pragma pack()

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    __ubuf__ tilingStruct* tilingDataPointer =                              \
        reinterpret_cast<__ubuf__ tilingStruct*>((__ubuf__ uint8_t*)(tilingPointer));

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);

#define GET_TILING_DATA(tilingData, tilingPointer)                                           \
    RotateQuantTilingData tilingData;                                                        \
    INIT_TILING_DATA(RotateQuantTilingData, tilingDataPointer, tilingPointer);               \
    (tilingData).M = tilingDataPointer->M;                                                   \
    (tilingData).N = tilingDataPointer->N;                                                   \
    (tilingData).K = tilingDataPointer->K;                                                   \
    (tilingData).loopM = tilingDataPointer->loopM;                                           \
    (tilingData).dstType = tilingDataPointer->dstType;                                       \
    (tilingData).stepLoop = tilingDataPointer->stepLoop;                                     \
    (tilingData).numBlocks = tilingDataPointer->numBlocks;                                   \
    (tilingData).aicCoreNum = tilingDataPointer->aicCoreNum;                                 \
    (tilingData).aivCoreNum = tilingDataPointer->aivCoreNum;                                 \
    (tilingData).multiRowNumHeadCore = tilingDataPointer->multiRowNumHeadCore;               \
    (tilingData).headCoreNum = tilingDataPointer->headCoreNum;                               \
    (tilingData).rowPerHeadCore = tilingDataPointer->rowPerHeadCore;                         \
    (tilingData).rowPerCubeheadCore = tilingDataPointer->rowPerCubeheadCore;                 \
    (tilingData).rowPerCubeTailCore = tilingDataPointer->rowPerCubeTailCore;                 \
    (tilingData).rowPerVectorTailCore = tilingDataPointer->rowPerVectorTailCore;             \
    (tilingData).rowPerVectorLastCore = tilingDataPointer->rowPerVectorLastCore;             \
    (tilingData).lastUbRows = tilingDataPointer->lastUbRows;                                 \
    (tilingData).ubSize = tilingDataPointer->ubSize;                                         \
    (tilingData).matmulTiling = tilingDataPointer->matmulTiling;

#endif
