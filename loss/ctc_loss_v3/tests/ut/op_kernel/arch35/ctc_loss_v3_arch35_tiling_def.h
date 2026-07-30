/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_LOSS_CTC_LOSS_V3_ARCH35_UT_TILING_DEF_H_
#define OPS_LOSS_CTC_LOSS_V3_ARCH35_UT_TILING_DEF_H_

#include <cstdint>
#include <cstring>

#ifndef __CTCLOSSV3TILINGDATA4ASCENDC_HEADER__
#define __CTCLOSSV3TILINGDATA4ASCENDC_HEADER__
class CTCLossV3TilingData4AscendC {
public:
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
} __attribute__((__may_alias__));
#endif

inline void InitCTCLossV3Arch35TilingData(uint8_t* tiling, CTCLossV3TilingData4AscendC* tilingData)
{
    std::memcpy(tilingData, tiling, sizeof(CTCLossV3TilingData4AscendC));
}

#ifdef GET_TILING_DATA
#undef GET_TILING_DATA
#endif

#define GET_TILING_DATA(tilingData, tilingPointer) \
    CTCLossV3TilingData4AscendC tilingData;        \
    InitCTCLossV3Arch35TilingData(reinterpret_cast<uint8_t*>(tilingPointer), &tilingData)

#endif // OPS_LOSS_CTC_LOSS_V3_ARCH35_UT_TILING_DEF_H_
