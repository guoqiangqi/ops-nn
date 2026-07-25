/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file normalize_bbox_tiling.h
 * \brief
 */
#ifndef NORMALIZE_BBOX_TILING_H
#define NORMALIZE_BBOX_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NormalizeBBoxTilingData)
TILING_DATA_FIELD_DEF(uint64_t, batch);
TILING_DATA_FIELD_DEF(uint64_t, num);
TILING_DATA_FIELD_DEF(uint64_t, coordNum);
TILING_DATA_FIELD_DEF(uint64_t, splitMode);
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, batchPerCore);
TILING_DATA_FIELD_DEF(uint64_t, tailBatchNum);
TILING_DATA_FIELD_DEF(uint64_t, bigCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, numPerCore);
TILING_DATA_FIELD_DEF(uint64_t, tailNumCore);
TILING_DATA_FIELD_DEF(uint64_t, numBigCore);
TILING_DATA_FIELD_DEF(uint64_t, tileLen);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NormalizeBBox, NormalizeBBoxTilingData)

struct NormalizeBBoxCompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
};
} // namespace optiling
#endif // NORMALIZE_BBOX_TILING_H
