/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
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