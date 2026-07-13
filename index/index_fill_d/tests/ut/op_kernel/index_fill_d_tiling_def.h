/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_INDEX_FILL_D_TILING_H_
#define _TEST_INDEX_FILL_D_TILING_H_

#include <cstdint>
#include <cstring>

#pragma pack(1)
struct IndexFillDTilingData {
    int64_t normalCoreData = 0;
    int64_t tailCoreData = 0;
    int64_t ubFactor = 0;
    int64_t tailUbFactor = 0;
    int64_t tailCoreTailUbFactor = 0;
    int64_t normalCoreLoop = 0;
    int64_t tailCoreLoop = 0;
};
#pragma pack()

inline void InitIndexFillDTilingData(uint8_t* tiling, IndexFillDTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(IndexFillDTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)                     \
    IndexFillDTilingData tiling_data;                                \
    InitIndexFillDTilingData(tiling_arg, &tiling_data)
#define DTYPE_X float
#define TILING_KEY_BOOL 101
#define TILING_KEY_COMMON 200
#endif