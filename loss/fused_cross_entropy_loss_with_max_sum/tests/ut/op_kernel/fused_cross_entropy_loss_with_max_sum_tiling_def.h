/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATMUL_CELOSS_PART2_TILING_DEF_H
#define MATMUL_CELOSS_PART2_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

#define DTYPE_VOCAB_PARALLEL_LOGITS float

struct FusedCrossEntropyLossWithMaxSumTilingData {
    int64_t formerbtCountLen;
    int64_t latterbtCountLen;
    int64_t formerbtCountTime;
    int64_t latterbtCountTime;
    int64_t formerCoreNum;
    int64_t formerCoreReservedbtNum;
    int64_t latterCoreReservedbtNum;
    int64_t singleCalculationQuantity;
    int64_t singleCalculationReservedQuantity;
    int64_t elementsNumber;
    int64_t vLen;
};

inline void InitFusedCrossEntropyLossWithMaxSumTilingData(uint8_t* tiling,
                                                          FusedCrossEntropyLossWithMaxSumTilingData* data)
{
    memcpy(data, tiling, sizeof(FusedCrossEntropyLossWithMaxSumTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)           \
    FusedCrossEntropyLossWithMaxSumTilingData tiling_data; \
    InitFusedCrossEntropyLossWithMaxSumTilingData(tiling_arg, &tiling_data)

#endif // MATMUL_CELOSS_PART2_TILING_DEF_H