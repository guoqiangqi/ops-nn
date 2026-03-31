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
 * \file index_put_v2_tiling_data.h
 * \brief tiling data struct
 */

 #ifndef _INDEX_PUT_V2_TILING_DATA_H_
 #define _INDEX_PUT_V2_TILING_DATA_H_

struct IndexPutV2SimdTilingData {
    uint64_t inputLength = 0;
    uint64_t valueLength = 0;
    uint64_t inputDimNum = 0;
    uint64_t indexedSizesNum = 0;
    uint64_t indexedDimNum = 0;
    uint64_t nonIndexedDimNum = 0;
    uint64_t accumulateMode = 0;
    uint64_t indexedLength = 0;
    uint64_t nonIndexedLength = 0;
    uint64_t normalCoreRowsNum = 0;
    uint64_t normalCoreColsNum = 0;
    uint64_t tailCoreRowsNum = 0;
    uint64_t tailCoreColsNum = 0;
    uint64_t blockNumInRow = 0;
    uint64_t blockNumInCol = 0;
    uint64_t rowsFactor = 0;
    uint64_t colsFactor = 0;
    uint64_t coreNum = 0;    
    uint64_t inputShapes[8] = {0};
    uint64_t indexedStrides[8] = {0};
};
#endif