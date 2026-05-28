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
 * \file swiglu_group_quant_grad_base.h
 * \brief SwiGLU Group Dynamic Quant Backward kernel base class
 */

#ifndef SWIGLU_GROUP_QUANT_GRAD_BASE_H
#define SWIGLU_GROUP_QUANT_GRAD_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace SwigluGroupQuantGradOpt {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t DB_BUFFER_NUM = 2;
constexpr uint32_t SPLIT_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t ALIGN_EIGHT = 8;
constexpr uint32_t UB_PER_TOKEN_FACTOR = 12;
constexpr uint32_t MAX_H_VALUE = 4096;

class SwigluGroupQuantGradBase {
public:
    __aicore__ inline SwigluGroupQuantGradBase()
    {}

    __aicore__ inline void ParseTilingData(const SwigluGroupQuantGradTilingData *tilingData)
    {
        tilingData_.coreNumAll = tilingData->coreNumAll;
        tilingData_.ubSize = tilingData->ubSize;
        tilingData_.totalTokens = tilingData->totalTokens;
        tilingData_.dim2H = tilingData->dim2H;
        tilingData_.dimH = tilingData->dimH;
        tilingData_.hasTopkWeight = tilingData->hasTopkWeight;
        tilingData_.hasYOrigin = tilingData->hasYOrigin;
        tilingData_.hasGroupIndex = tilingData->hasGroupIndex;
        tilingData_.hasClamp = tilingData->hasClamp;
        tilingData_.clampValue = tilingData->clampValue;
        tilingData_.groupNum = tilingData->groupNum;
        tilingData_.truncValue = tilingData->truncValue;
        tilingData_.tileTokens = tilingData->tileTokens;
        tilingData_.tileH = tilingData->tileH;
        tilingData_.numHTiles = tilingData->numHTiles;
        tilingData_.totalTiles = tilingData->totalTiles;
        tilingData_.usedCoreNum = tilingData->usedCoreNum;
        tilingData_.tokensPerCore = tilingData->tokensPerCore;
        tilingData_.coreTokenStart = tilingData->coreTokenStart;
        tilingData_.tilingKey = tilingData->tilingKey;
    }

    template <typename T>
    __aicore__ inline T CeilDiv(T x, T y)
    {
        return y == 0 ? 0 : (x + y - 1) / y;
    }

    template <typename T>
    __aicore__ inline T AlignUp(T num, T div)
    {
        return (div == 0) ? 0 : (num + div - 1) / div * div;
    }

    template <typename T>
    __aicore__ inline T AlignDown(T num, T div)
    {
        return (div == 0) ? 0 : num / div * div;
    }

    __aicore__ inline float GetMax(float a, float b)
    {
        return a > b ? a : b;
    }

    __aicore__ inline float GetMin(float a, float b)
    {
        return a < b ? a : b;
    }

protected:
    struct SwigluGroupQuantGradTilingDataInner {
        uint32_t coreNumAll;
        uint32_t ubSize;
        uint32_t totalTokens;
        uint32_t dim2H;
        uint32_t dimH;
        uint32_t hasTopkWeight;
        uint32_t hasYOrigin;
        uint32_t hasGroupIndex;
        uint32_t hasClamp;
        float clampValue;
        uint32_t groupNum;
        uint32_t truncValue;
        uint32_t tileTokens;
        uint32_t tileH;
        uint32_t numHTiles;
        uint32_t totalTiles;
        uint32_t usedCoreNum;
        uint32_t tokensPerCore;
        uint32_t coreTokenStart;
        uint32_t tilingKey;
    } tilingData_;

    TPipe *pPipe = nullptr;
    uint32_t coreIdx = 0;
    uint32_t tileLength = 0;
    uint32_t halfTileLength = 0;
    uint32_t outTileLength = 0;
    uint32_t tokensPerCoreLocal = 0;
    uint32_t tokenStartLocal = 0;
    uint32_t tileHLocal = 0;
    uint32_t numHTilesLocal = 0;
    uint32_t hDim = 0;
    uint32_t rightPadding = 0;
    uint32_t isPad = false;
};

}

#endif // SWIGLU_GROUP_QUANT_GRAD_BASE_H