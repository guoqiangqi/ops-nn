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
 * \file ifmr_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __IFMR_TILLING_DATA_H__
#define __IFMR_TILLING_DATA_H__

#include "register/tilingdata_base.h"
   
namespace optiling {
    constexpr int16_t SEARCH_RANGE_MAX_DIM_SIZE = 2;
    BEGIN_TILING_DATA_DEF(IfmrTilingData)
    TILING_DATA_FIELD_DEF(float, minPercentile);
    TILING_DATA_FIELD_DEF(float, maxPercentile);
    TILING_DATA_FIELD_DEF_ARR(float, SEARCH_RANGE_MAX_DIM_SIZE, searchRange);
    TILING_DATA_FIELD_DEF(float, searchStep);
    TILING_DATA_FIELD_DEF(uint32_t, withOffset);
    TILING_DATA_FIELD_DEF(uint32_t, quantBits);
    TILING_DATA_FIELD_DEF(uint32_t, dataLength);
    TILING_DATA_FIELD_DEF(uint32_t, cumsumLength);
    END_TILING_DATA_DEF;

    REGISTER_TILING_DATA_CLASS(IFMR, IfmrTilingData)
}
#endif
