/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef EMBEDDING_BAG_TILING_DEF_H
#define EMBEDDING_BAG_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

#define __aicore__

struct EmbeddingBagTilingData {
    int64_t formerOffsetNum;
    int64_t tailOffsetNum;
    int64_t numEmbeddings;
    int64_t computeRepTime;
    int64_t indicesMaxMoveLength;
    int64_t usedCoreNum;
    int64_t paddingIdx;
    int64_t numIndices;
    int64_t mode;
    int64_t tilingKey;
    int64_t hasPerSampleWeights;
};

inline void InitEmbeddingBagTilingData(uint8_t* tiling, EmbeddingBagTilingData* data)
{
    memcpy(data, tiling, sizeof(EmbeddingBagTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    EmbeddingBagTilingData tiling_data;          \
    InitEmbeddingBagTilingData(tiling_arg, &tiling_data)

#endif // EMBEDDING_BAG_TILING_DEF_H