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
 * \file inplace_index_add_with_sorted_tiling_arch35.h
 * \brief A5 (ascend950) tiling data struct
 */
#ifndef OPS_BUILT_IN_OP_TILING_ARCH35_INPLACE_INDEX_ADD_WITH_SORTED_H
#define OPS_BUILT_IN_OP_TILING_ARCH35_INPLACE_INDEX_ADD_WITH_SORTED_H

#include "register/tilingdata_base.h"

namespace optiling {

struct InplaceIndexAddWithSortedTilingData {
    int32_t usedCoreNum;
    int32_t enableAlpha;
    int64_t eachIndexCount;
    int64_t lastIndexCount;
    int64_t batchCount;
    int64_t eachBatchNum;
    int64_t lastBatchNum;
    int64_t inputCount;
    int64_t indicesCount;
    int64_t updatesCount;
    int64_t updatesOneTime;
    int64_t maxSize;
    int64_t eachNum;
    int64_t eachLoop;
    int64_t eachTail;
    int64_t varDimNum;
    int64_t eachUBIndexRound;
    int64_t eachUBIndexCount;
    int64_t eachUBIndexTail;
    int64_t lastUBIndexRound;
    int64_t lastUBIndexCount;
    int64_t lastUBIndexTail;
};

struct InplaceIndexAddWithSortedCompileInfo {
    int32_t totalCoreNum = 40;
    uint64_t ubSizePlatForm = 0;
    uint64_t workspaceSize = 0;
};

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_ARCH35_INPLACE_INDEX_ADD_WITH_SORTED_H
