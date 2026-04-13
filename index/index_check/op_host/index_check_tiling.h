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
 * \file index_check_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_INDEX_CHECK_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_INDEX_CHECK_H

#include "register/tilingdata_base.h"
constexpr size_t MAX_DIM_NUM = 8;
namespace optiling {
BEGIN_TILING_DATA_DEF(IndexCheckTilingParam)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, tensorId)
TILING_DATA_FIELD_DEF(uint64_t, formerCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, formerCoreDataNum)
TILING_DATA_FIELD_DEF(uint64_t, tailCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, tailCoreDataNum)
TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_DIM_NUM, selfShape)
TILING_DATA_FIELD_DEF(uint64_t, selfDimNum)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(IndexCheckTilingParamOp, IndexCheckTilingParam)

BEGIN_TILING_DATA_DEF(IndexCheckTilingData)
TILING_DATA_FIELD_DEF_STRUCT(IndexCheckTilingParam, params)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(IndexCheck, IndexCheckTilingData)

struct IndexCheckCompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
    uint64_t workspaceSize = 0;
};
} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_INDEX_CHECK_H
