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
 * \file masked_fill_range_tiling.h
 * \brief
 */
#ifndef MASKED_FILL_RANGE_TILING_H
#define MASKED_FILL_RANGE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MaskedFillRangeTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);
    TILING_DATA_FIELD_DEF(uint64_t, batchSize);
    TILING_DATA_FIELD_DEF(uint64_t, dimSize);
    TILING_DATA_FIELD_DEF(uint64_t, numRanges);
    TILING_DATA_FIELD_DEF(uint64_t, totalElements);
    TILING_DATA_FIELD_DEF(uint64_t, dtypeSize);
    TILING_DATA_FIELD_DEF(uint64_t, frontCoreNum);
    TILING_DATA_FIELD_DEF(uint64_t, frontCoreBatch);
    TILING_DATA_FIELD_DEF(uint64_t, tailCoreBatch);
    TILING_DATA_FIELD_DEF(uint64_t, ubSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaskedFillRange, MaskedFillRangeTilingData)

struct MaskedFillRangeCompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
};
}
#endif
