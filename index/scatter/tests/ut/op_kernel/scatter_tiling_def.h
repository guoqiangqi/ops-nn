/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_SCATTER_TILING_DEF_H_
#define _TEST_SCATTER_TILING_DEF_H_

#include <cstdint>
#include <cstring>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct ScatterTilingData {
    uint32_t tilingKey;
    uint32_t ubSize;
    uint32_t aivCoreNum;
    uint32_t tailCoreNum;
    int64_t  blockFactor;
    int32_t  axis;
    uint32_t indicesDim;
    int64_t  inputDim0;
    int64_t  inputDim1;
    int64_t  inputDim2;
    int64_t  inputDim3;
    int64_t  updatesDim0;
    int64_t  updatesDim1;
    int64_t  updatesDim2;
    int64_t  updatesDim3;
    int64_t  tailBlockData;
    int64_t  loopLength;
    int64_t  indicesUbSize;
    int64_t  dtypeSize;
    int64_t  simtUsedCore;
    int64_t  simtPerCoreNum;
    int64_t  simtTailCoreNum;
    int64_t  simtThreadNum;
    int64_t  normBlockColNum;
    int64_t  indicesUbFactor;
    int64_t  updatesColUbFactor;
    int64_t  indicesLoop;
    int64_t  indicesTailLoopNum;
    int64_t  updatesNormBlockColLoop;
    int64_t  updatesTailBlockColLoop;
    int64_t  updatesNormBlockTailLoopSize;
    int64_t  updatesTailBlockTailLoopSize;
};
#pragma pack()

inline void InitScatterTilingData(uint8_t* tiling, ScatterTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ScatterTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)          \
    ScatterTilingData tiling_data;                        \
    InitScatterTilingData(tiling_arg, &tiling_data)

#endif