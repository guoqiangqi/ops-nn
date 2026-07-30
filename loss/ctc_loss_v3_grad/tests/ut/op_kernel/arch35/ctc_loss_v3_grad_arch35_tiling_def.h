/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_LOSS_CTC_LOSS_V3_GRAD_ARCH35_UT_TILING_DEF_H_
#define OPS_LOSS_CTC_LOSS_V3_GRAD_ARCH35_UT_TILING_DEF_H_

#include <cstdint>
#include <cstring>

#ifndef __CTCLOSSV3GRADTILINGDATA4ASCENDC_HEADER__
#define __CTCLOSSV3GRADTILINGDATA4ASCENDC_HEADER__
class CTCLossV3GradTilingData4AscendC {
public:
    int64_t alphaLength;
    int64_t maxInputLength;
    int64_t symbolSet;
    int64_t batchSize;
    int64_t targetsDimNum;
    int64_t sDimRange;
    int64_t targetsNum;
    int64_t BLANK;
    int64_t zeroInfinity;
    int64_t blockDimX;
    int64_t blockDimY;
    int64_t logAlphaT;
    int64_t logBetaThreadNum;
    int64_t updateLcabThreadNum;
    int64_t calGradThreadNum;
    int64_t initGradGmStartBlock;
    int64_t initGradGmEndBlock;
    int64_t initGradGmSizePerBlock;
    int64_t initGradGmSizeLastBlock;
    int64_t initLogBetaGmStartBlock;
    int64_t initLogBetaGmEndBlock;
    int64_t initLogBetaGmSizePerBlock;
    int64_t initLogBetaGmSizeLastBlock;
    int64_t initTempGradGmStartBlock;
    int64_t initTempGradGmEndBlock;
    int64_t initTempGradGmSizePerBlock;
    int64_t initTempGradGmSizeEndBlock;
} __attribute__((__may_alias__));
#endif

inline void InitCTCLossV3GradArch35TilingData(uint8_t* tiling, CTCLossV3GradTilingData4AscendC* tilingData)
{
    std::memcpy(tilingData, tiling, sizeof(CTCLossV3GradTilingData4AscendC));
}

#ifdef GET_TILING_DATA
#undef GET_TILING_DATA
#endif

#define GET_TILING_DATA(tilingData, tilingPointer)     \
    CTCLossV3GradTilingData4AscendC tilingData;        \
    InitCTCLossV3GradArch35TilingData(reinterpret_cast<uint8_t*>(tilingPointer), &tilingData)

#endif // OPS_LOSS_CTC_LOSS_V3_GRAD_ARCH35_UT_TILING_DEF_H_
