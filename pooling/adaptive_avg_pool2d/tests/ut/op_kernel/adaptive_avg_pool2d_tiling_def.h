/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ADAPTIVE_AVG_POOL2D_TILING_DEF_H__
#define __ADAPTIVE_AVG_POOL2D_TILING_DEF_H__

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct AdaptiveAvgPool2dTilingData {
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
};
#pragma pack()

inline void InitAdaptiveAvgPool2dTilingData(uint8_t* tiling, AdaptiveAvgPool2dTilingData* const_data)
{
    int64_t* src = (int64_t*)tiling;
    int64_t* dst = (int64_t*)const_data;
    for (auto i = 0; i < sizeof(AdaptiveAvgPool2dTilingData) / 8; i++)
        *(dst + i) = *(src + i);
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    AdaptiveAvgPool2dTilingData tiling_data;     \
    InitAdaptiveAvgPool2dTilingData(tiling_arg, &tiling_data)

#endif // __ADAPTIVE_AVG_POOL2D_TILING_DEF_H__