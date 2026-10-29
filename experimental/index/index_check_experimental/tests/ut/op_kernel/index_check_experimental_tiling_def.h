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
 * \file index_check_experimental_tiling_def.h
 * \brief IndexCheck kernel UT 本地 tiling 结构定义(与 op_host/index_check_experimental_tiling.h 字段布局一致)，
 *        并提供 UT 侧 GET_TILING_DATA，避免依赖 tiling .so 生成的 tiling head 文件。
 */
#ifndef INDEX_CHECK_EXPERIMENTAL_TILING_DEF_H
#define INDEX_CHECK_EXPERIMENTAL_TILING_DEF_H

#include <cstdint>
#include <cstring>

#define __CCE_UT_TEST__

constexpr uint32_t INDEX_CHECK_MAX_TENSOR_NUM = 8;

struct IndexCheckTilingParam {
    uint64_t usedCoreNum = 0;
    uint64_t tensorId = 0;
    uint64_t maxBatchSize = 0;
    uint64_t tensorLens[INDEX_CHECK_MAX_TENSOR_NUM] = {0};
};

struct IndexCheckTilingData {
    IndexCheckTilingParam params;
};

inline void IIndexCheckTilingData(uint8_t* tiling, IndexCheckTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(IndexCheckTilingData));
}

#define GET_TILING_DATA(tilingData, tilingPointer) \
    IndexCheckTilingData tilingData;               \
    IIndexCheckTilingData(tilingPointer, &tilingData)

#endif // INDEX_CHECK_EXPERIMENTAL_TILING_DEF_H
