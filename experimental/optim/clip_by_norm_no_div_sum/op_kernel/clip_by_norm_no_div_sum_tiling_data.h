/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file clip_by_norm_no_div_sum_tiling_data.h
 * \brief ClipByNormNoDivSum TilingData POD (C++ struct, no BEGIN_TILING_DATA_DEF).
 *
 * Layout (kept identical to the standalone project so the migrated kernel
 * binary matches field-for-field):
 *   totalElems   - total flat element count of x (all 4 inputs share this
 *                  after host-side broadcast-to-same-shape).
 *   basePerCore  - floor(totalElems / usedCoreNum).
 *   pivot        - first 'pivot' cores get (basePerCore + 1) elements.
 *   tileSize     - per-core UB tile size in elements (see the UB-budget
 *                  commentary in clip_by_norm_no_div_sum_tiling.cpp).
 */
#ifndef __CLIP_BY_NORM_NO_DIV_SUM_TILING_DATA_H__
#define __CLIP_BY_NORM_NO_DIV_SUM_TILING_DATA_H__

#include <cstdint>

struct ClipByNormNoDivSumTilingData {
    uint32_t totalElems  = 0;
    uint32_t basePerCore = 0;
    uint32_t pivot       = 0;
    uint32_t tileSize    = 0;
};

#endif // __CLIP_BY_NORM_NO_DIV_SUM_TILING_DATA_H__
