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
 * \file index_put_tiling_data.h
 * \brief IndexPut tiling data struct (kernel side)
 */
#ifndef INDEX_PUT_TILING_DATA_H
#define INDEX_PUT_TILING_DATA_H

struct IndexPutTilingData {
    uint64_t inputLength;         // self element count
    uint64_t outputLength;        // value element count
    uint64_t indexSize;           // index point count K
    uint32_t inputDimNum;         // self rank
    uint32_t indexedDimNum;       // indexed dim count
    uint32_t indexedSizesNum;     // nonzero dims in indexed_sizes
    uint32_t accumulateMode;      // 0=replace 1=accumulate
    uint64_t inputShape[8];       // self shape

    uint32_t coreNums;            // used core count
    uint32_t frontCoreNums;       // former core count
    uint64_t frontCoreIndicesNums; // indices per former core
    uint64_t tailCoreIndicesNums;  // indices of tail core
    uint64_t sliceSize;           // tail axis element count
    uint64_t sliceSizeAligned;    // aligned slice size
    uint32_t tileLength;          // UB per-tile index count
    uint32_t tilingKey;           // dtype dispatch key
    uint64_t ubSize;              // runtime UB capacity(bytes), host GetCoreMemSize 下传, 0=使用 kernel 默认
};
#endif // INDEX_PUT_TILING_DATA_H
