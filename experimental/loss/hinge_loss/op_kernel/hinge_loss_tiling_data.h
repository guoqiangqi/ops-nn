/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file hinge_loss_tiling_data.h
 * \brief tiling data struct for multi-core hinge loss
 */

#ifndef _HINGE_LOSS_TILING_DATA_H_
#define _HINGE_LOSS_TILING_DATA_H_

#include <cstdint>

struct HingeLossTilingData {
    uint32_t smallCoreDataNum = 0;
    uint32_t bigCoreDataNum = 0;
    uint32_t finalBigTileNum = 0;
    uint32_t finalSmallTileNum = 0;
    uint32_t tileDataNum = 0;
    uint32_t smallTailDataNum = 0;
    uint32_t bigTailDataNum = 0;
    uint32_t tailBlockNum = 0;
};
#endif
