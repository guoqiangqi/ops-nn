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
 * \file smooth_l1_loss_v2_tiling_data.h
 * \brief tiling data struct for SmoothL1LossV2
*/
#include <cstdint>
#include <stdint.h>
#ifndef SMOOTH_L1_LOSS_V2_TILING_DATA_H_
#define SMOOTH_L1_LOSS_V2_TILING_DATA_H_

struct SmoothL1LossV2TilingData {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    uint64_t totalDataNum; // 实际元素总数
    float sigma;           // 平滑系数
    int reduction;         // 归约模式（0:none, 1:sum, 2:mean）
};

#endif