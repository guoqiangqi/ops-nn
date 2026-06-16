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
 * \file index_flat_tiling_data.h
 * \brief tiling data struct for index_flat operator
 */

#ifndef INDEX_FLAT_TILING_DATA_H
#define INDEX_FLAT_TILING_DATA_H

namespace IndexFlat {
constexpr uint16_t COMBINE_DIMS = 3;

class IndexFlatTilingData {
public:
    int64_t varCombineShape[COMBINE_DIMS];
    int64_t indicesCombineShape[COMBINE_DIMS];
    int64_t perCoreHandleNums;
    int64_t indicesUbFactor;
    int64_t usedCoreNums;
    int64_t indicesUbLoop;
    int64_t indicesTailUbFactor;
    int64_t indicesTailCoreLoop;
    int64_t indicesTailCoreTailLoopSize;
};

}
#endif  // _INDEX_FLAT_TILING_DATA_H_