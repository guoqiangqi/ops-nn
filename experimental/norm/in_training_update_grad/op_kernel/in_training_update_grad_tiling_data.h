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

#ifndef __IN_TRAINING_UPDATE_GRAD_TILING_DATA_H__
#define __IN_TRAINING_UPDATE_GRAD_TILING_DATA_H__

#include <cstdint>

struct INTrainingUpdateGradTilingData {
    // Total (N * C) rows to reduce -- one row per (n, c).
    uint32_t totalRows;
    // Per-row HW = H * W.
    uint32_t rowSize;
    // Pivot distribution: floor rows-per-core; first 'pivot' cores get +1.
    uint32_t baseRows;
    uint32_t pivot;
    // HW tile size (UB-resident); innerLoops = ceil(rowSize / tileSize).
    uint32_t tileSize;
    uint32_t innerLoops;
    // Number of cores actually launched (= SetBlockDim).
    uint32_t nUsed;
};

#endif // __IN_TRAINING_UPDATE_GRAD_TILING_DATA_H__
