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
 * \file apply_came_part3_tiling_data.h
 * \brief Plain tiling structure shared by host and kernel.
 */
#ifndef OPS_NN_APPLY_CAME_PART3_TILING_DATA_H_
#define OPS_NN_APPLY_CAME_PART3_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t APPLY_CAME_PART3_SPLIT_ROW = 0;
constexpr uint32_t APPLY_CAME_PART3_SPLIT_COL = 1;
constexpr int64_t APPLY_CAME_PART3_WS_SLOT_ELEMENTS = 8;
constexpr int64_t APPLY_CAME_PART3_MAX_CORE_NUM = 64;

struct ApplyCamePart3TilingData {
    int64_t n = 0;
    int64_t m = 0;
    int64_t usedCoreNum = 0;
    int64_t splitFactor = 0;
    int64_t mergeFactor = 0;
    int64_t partialStride = 0;
    int64_t globalPartialOffset = 0;
    int64_t ubFactor = 0;
    int64_t flatSplitFactor = 0;
    uint32_t splitMode = APPLY_CAME_PART3_SPLIT_ROW;
    uint32_t hasGlobalShape = 0;
    uint32_t useFirstMoment = 0;
    uint32_t reserved = 0;
};

#endif // OPS_NN_APPLY_CAME_PART3_TILING_DATA_H_
