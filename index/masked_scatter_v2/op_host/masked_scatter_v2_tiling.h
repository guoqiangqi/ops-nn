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
 * \file masked_scatter_v2_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __MASKED_SCATTER_V2_TILLING_H__
#define __MASKED_SCATTER_V2_TILLING_H__

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "tiling_base/tiling_base.h"
#include "util/math_util.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MaskedScatterV2TilingData)
TILING_DATA_FIELD_DEF(uint64_t, loopNum); // 均匀分到每个核上的mask-x数量
TILING_DATA_FIELD_DEF(uint64_t, remainNum); // 剩余mask-x数量
TILING_DATA_FIELD_DEF(bool, isUpdateLengthExceed); // updates-x尾轴的长度是否大于2048bytes
TILING_DATA_FIELD_DEF(uint64_t, updateLineLength); // updates-x尾轴的长度
TILING_DATA_FIELD_DEF(uint64_t, totalMaskLength); // mask的总量，用于计算updatesBlockLength&preMaskBlockLength
TILING_DATA_FIELD_DEF(uint64_t, maskTileLength); // 如果updates-x尾轴的长度：小于2048bytes-64；大于2048bytes-1/8 ubsize
TILING_DATA_FIELD_DEF(uint64_t, ubSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaskedScatterV2, MaskedScatterV2TilingData)
struct MaskedScatterV2CompileInfo {
    uint64_t vectorCoreNum = 0;
    uint64_t ubSize = 0;
    uint64_t sysWorkspace = 0;
};
}  // namespace optiling
#endif
