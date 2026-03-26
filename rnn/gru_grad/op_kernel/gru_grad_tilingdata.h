/**
 * Copyright (c) 2026 Huawei Technologies Co. Ltd.
 * This program is free software you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS WITHOUT WARRANTIES OF ANY KIND EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#ifndef GRU_GRAD_TILING_DATA_H
#define GRU_GRAD_TILING_DATA_H

struct GruGradTilingData {
    int64_t ubSize;
    // rnn input tiling
    int64_t timeStep;
    int64_t batch;
    int64_t inputSize;
    int64_t hiddenSize;
    int64_t isBias;
    int64_t isSeqLength;

    // vector block params
    int64_t singleCoreM;
    int64_t singleCoreMTail;
    int64_t singleCoreN;
    int64_t singleCoreNTail;
    int64_t baseN;
    int64_t baseM;
    int64_t mCnt;
    int64_t nCnt;
    
    // reduce block params
    int64_t singleCoreReduceN;
    int64_t singleCoreReduceNTail;
    int64_t baseReduceN;
    int64_t nReduceCnt;
    int64_t maxReduceNumOnce;
    int64_t reduceBlockSize;

    // reduce block params
    int64_t singleCoreReduceN;
    int64_t singleCoreReduceNTail;
    int64_t baseReduceN;
    int64_t nReduceCnt;
    int64_t maxReduceNumOnce;
    int64_t reduceBlockSize;

    // rnn attr
    int64_t gateOrder;
    int64_t direction;
    float cellClip;
    float forgetBias;

    // split and concat params
    int64_t inputSizeAligned;
    int64_t hiddenSizeAligned;
    int64_t oneLineAligned;
};

#endif // GRU_GRAD_TILING_DATA_H
