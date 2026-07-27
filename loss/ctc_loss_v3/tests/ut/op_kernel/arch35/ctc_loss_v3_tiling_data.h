/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CTC_LOSS_V3_ARCH35_UT_TILING_DATA_H_
#define CTC_LOSS_V3_ARCH35_UT_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct CTCLossV3TilingData4AscendC {
    int64_t maxInputLength;
    int64_t maxTargetLength;
    int64_t lpInputStride;
    int64_t lpBatchStride;
    int64_t lpCharStride;
    int64_t laBatchStride;
    int64_t laInputStride;
    int64_t laTargetStride;
    int64_t tgTargetStride;
    int64_t batchSize;
    int64_t blank;
    int64_t zeroInfinity;
    int64_t blockDimX;
    int64_t blockDimY;
    int64_t targetsDim;
    int64_t tgBatchStride;
    int64_t workspaceSize;
    int64_t gridY;
    int64_t usedCoreNum;
};
#pragma pack()

#ifdef GET_TILING_DATA
#undef GET_TILING_DATA
#endif

#define GET_TILING_DATA(tilingData, tilingPointer)                                                    \
    CTCLossV3TilingData4AscendC tilingData;                                                           \
    auto tilingDataPointer = reinterpret_cast<CTCLossV3TilingData4AscendC*>(tilingPointer);            \
    (tilingData).maxInputLength = tilingDataPointer->maxInputLength;                                   \
    (tilingData).maxTargetLength = tilingDataPointer->maxTargetLength;                                 \
    (tilingData).lpInputStride = tilingDataPointer->lpInputStride;                                     \
    (tilingData).lpBatchStride = tilingDataPointer->lpBatchStride;                                     \
    (tilingData).lpCharStride = tilingDataPointer->lpCharStride;                                       \
    (tilingData).laBatchStride = tilingDataPointer->laBatchStride;                                     \
    (tilingData).laInputStride = tilingDataPointer->laInputStride;                                     \
    (tilingData).laTargetStride = tilingDataPointer->laTargetStride;                                   \
    (tilingData).tgTargetStride = tilingDataPointer->tgTargetStride;                                   \
    (tilingData).batchSize = tilingDataPointer->batchSize;                                             \
    (tilingData).blank = tilingDataPointer->blank;                                                     \
    (tilingData).zeroInfinity = tilingDataPointer->zeroInfinity;                                       \
    (tilingData).blockDimX = tilingDataPointer->blockDimX;                                             \
    (tilingData).blockDimY = tilingDataPointer->blockDimY;                                             \
    (tilingData).targetsDim = tilingDataPointer->targetsDim;                                           \
    (tilingData).tgBatchStride = tilingDataPointer->tgBatchStride;                                     \
    (tilingData).workspaceSize = tilingDataPointer->workspaceSize;                                     \
    (tilingData).gridY = tilingDataPointer->gridY;                                                     \
    (tilingData).usedCoreNum = tilingDataPointer->usedCoreNum;

#endif // CTC_LOSS_V3_ARCH35_UT_TILING_DATA_H_
