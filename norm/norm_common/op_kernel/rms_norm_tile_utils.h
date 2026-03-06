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
 * \file rms_norm_tile_utils.h
 * \brief RmsNorm tile parameters computation utilities
 */
#ifndef RMS_NORM_TILE_UTILS_H
#define RMS_NORM_TILE_UTILS_H

#include "kernel_operator.h"
#include "../../rms_norm/rms_norm_base.h"

namespace RmsNorm {

struct TileParams {
    uint32_t remainTile;
    uint32_t remainSreg;
    uint16_t remainRepeats;
    uint32_t masterTile;
    uint32_t masterSreg;
    uint16_t masterRepeats;
    uint32_t mergeTile;
    uint32_t mergeSreg;
    uint16_t mergeRepeats;
    uint32_t meanTile;
    uint32_t meanSreg;
};

__aicore__ inline TileParams ComputeTileParams(uint32_t count, uint32_t powerSplit)
{
    TileParams params;
    params.remainTile = count - powerSplit;
    params.remainSreg = params.remainTile;
    params.remainRepeats = params.remainTile / (2 * V_LENGTH);

    params.masterTile = powerSplit - params.remainTile;
    params.masterSreg = params.masterTile;
    params.masterRepeats = params.masterTile / (2 * V_LENGTH);

    params.mergeTile = powerSplit / (2 * V_LENGTH);
    params.mergeSreg = params.mergeTile;
    params.mergeRepeats = params.mergeTile / (2 * V_LENGTH);

    params.meanTile = params.mergeRepeats == 0 ? params.mergeTile : params.mergeRepeats;
    params.meanSreg = params.meanTile;

    return params;
}

} // namespace RmsNorm

#endif // RMS_NORM_TILE_UTILS_H
