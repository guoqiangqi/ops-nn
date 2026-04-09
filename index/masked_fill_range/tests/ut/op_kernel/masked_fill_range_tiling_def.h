/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _TEST_MASKED_FILL_RANGE_TILING_H_
#define _TEST_MASKED_FILL_RANGE_TILING_H_

#include <cstdint>
#include <cstring>
#include <securec.h>
#include <kernel_tiling/kernel_tiling.h>

#pragma pack(1)
struct MaskedFillRangeTilingData {
    uint32_t coreNum = 0;
    uint64_t batchSize = 0;
    uint64_t dimSize = 0;
    uint64_t numRanges = 0;
    uint64_t totalElements = 0;
    uint64_t dtypeSize = 0;
    uint64_t frontCoreNum = 0;
    uint64_t frontCoreBatch = 0;
    uint64_t tailCoreBatch = 0;
    uint64_t ubSize = 0;
};
#pragma pack()

inline void InitMaskedFillRangeTilingData(uint8_t* tiling, MaskedFillRangeTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(MaskedFillRangeTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)                                       \
    MaskedFillRangeTilingData tiling_data;                                             \
    InitMaskedFillRangeTilingData(tiling_arg, &tiling_data)
#define DTYPE_X float
#endif
