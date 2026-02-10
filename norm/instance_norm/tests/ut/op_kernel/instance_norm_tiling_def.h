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
 * \file instance_norm_tiling_def.h
 * \brief
 */

#ifndef INSTANCE_NORM_TILING_H_
#define INSTANCE_NORM_TILING_H_

#include "kernel_tiling/kernel_tiling.h"

#define DT_BF16 bfloat16_t
#define ORIG_DTYPE_START DT_BF16
#define __CCE_UT_TEST__
#define DTYPE_X float
#define DTYPE_GAMMA float

#pragma pack(1)

struct InstanceNormARFullReduceTilingData {
    int64_t a1 = 0;            // 在AR Pattern下输入tensor的行
    int64_t r = 0;             // 输入tensor的列，即reduce的轴
    int64_t blockNum = 0;      // 实际使用的core数量
    int64_t aBlockFactor = 0;  // 整核处理的row大小
    int64_t aFactor = 0;       // 每个UB内处理的A的行数（对齐值）
    int64_t rAlign = 0;        // r的维度与UB（32B）和元素类型长度的对齐值
    int64_t binaryAddQuotient = 0;
    int64_t binaryAddK = 0;
    int64_t binaryAddLast = 0;
    int64_t powerOfTwoForR = 0;
    float epsilon = 0;
};

#pragma pack()

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, InstanceNormARFullReduceTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(InstanceNormARFullReduceTilingData) / 4; i++)
        *(dst + i) = *(src + i);
}
#else
inline void InitTilingData(uint8_t* tiling, InstanceNormARFullReduceTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(InstanceNormARFullReduceTilingData));
}
#endif

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData(tiling_arg, &tiling_data)

#endif