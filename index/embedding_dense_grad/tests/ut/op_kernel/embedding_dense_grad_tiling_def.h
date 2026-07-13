/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef EMBEDDING_DENSE_GRAD_TILING_DEF_H
#define EMBEDDING_DENSE_GRAD_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

struct EmbeddingDenseGradSimdTilingData {
    int64_t numWeights;
    int64_t paddingIdx;
    int64_t scaleGradByFreq;
    uint64_t embeddingDim;
    uint32_t indicesFactor;
    uint32_t gradFactor;
    uint64_t loopPerCoreIndice;
    uint64_t loopPerCoreGrad;
    uint64_t loopPerCoreIndiceFreq;
    uint32_t loopPerCoreGradFreq;
    uint64_t embeddingDimPerCore;
    uint64_t embeddingDimLastCore;
    uint32_t gradFactorPerRow;
    uint32_t gradFactorPerRowTail;
    uint32_t indicesFactorTail;
    uint32_t indicesFactorFreq;
    uint32_t indicesFactorFreqTail;
    uint32_t gradFactorPerRowFreq;
    uint32_t gradFactorPerRowTailFreq;
    uint32_t sortSharedBufSize;
    uint32_t baseACast;
    uint32_t baseWCast;
    uint64_t cntACast;
    uint64_t cntWCast;
    uint32_t tailACast;
    uint32_t tailWCast;
    uint32_t processBlock;
    uint32_t clearBlock;
};

inline void InitEmbeddingDenseGradSimdTilingData(uint8_t* tiling, EmbeddingDenseGradSimdTilingData* data)
{
    memcpy(data, tiling, sizeof(EmbeddingDenseGradSimdTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)                               \
    EmbeddingDenseGradSimdTilingData tiling_data;                              \
    InitEmbeddingDenseGradSimdTilingData(tiling_arg, &tiling_data)
#endif // EMBEDDING_DENSE_GRAD_TILING_DEF_H