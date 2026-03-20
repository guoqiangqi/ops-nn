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
 * \file margin_ranking_loss_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __MARGIN_RANKING_LOSS_CUSTOM_TILLING_DATA_H__
#define __MARGIN_RANKING_LOSS_CUSTOM_TILLING_DATA_H__

#include <cstdint>

struct MarginRankingLossCustomTilingData {
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t tailSize;
    uint32_t totalElems;
    float margin;
    uint32_t reductionMode;
    uint32_t blockDim;
};
#endif
