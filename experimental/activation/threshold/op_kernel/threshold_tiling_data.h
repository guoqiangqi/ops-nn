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
 * \file threshold_tiling_data.h
 * \brief Threshold tiling data struct
 */
#ifndef THRESHOLD_TILING_DATA_H_
#define THRESHOLD_TILING_DATA_H_

#include <cstdint>

struct ThresholdTilingData {
    uint64_t totalElems;   // total element count across all cores
    uint64_t baseElems;    // base elements per core
    uint64_t pivot;        // first 'pivot' cores get one extra element
    uint64_t tileSize;     // elements per UB tile
    float threshold;       // threshold attribute
    float value;           // replacement value attribute
    uint32_t reserved0;    // padding to keep struct 8-byte aligned
    uint32_t reserved1;
};

#endif // THRESHOLD_TILING_DATA_H_
