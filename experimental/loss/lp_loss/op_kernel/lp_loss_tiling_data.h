/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!\
 * \file lp_loss_tiling_data.h
 * \brief tiling data struct
 */

#ifndef LP_LOSS_TILING_DATA_H
#define LP_LOSS_TILING_DATA_H

#include <cstdint>

struct LpLossTilingData {
    uint64_t totalNum;
    uint64_t coreNum;
    uint64_t blockSize;
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    uint64_t reduction;
    float meanFactor;
    uint64_t bufferNum;
};

#endif // LP_LOSS_TILING_DATA_H