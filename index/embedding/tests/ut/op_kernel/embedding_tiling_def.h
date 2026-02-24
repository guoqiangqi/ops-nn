/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_tiling_def.h
 * \brief
 */

#ifndef __EMBEDDING_TILING_H__
#define __EMBEDDING_TILING_H__

#include "securec.h"
#include "kernel_tiling/kernel_tiling.h"
#pragma pack(1)
struct EmbeddingTilingDataSimtTwoDim {
  int16_t needCoreNum{0};
  int16_t threadNum{0};
  int32_t gatherDimSize{0};
  int32_t innerSize{1};
  int32_t perCoreElements{0};
  int32_t lastCoreElements{0};
};

#pragma pack()

#pragma pack(1)
struct EmbeddingNoContiguousTilingData {
    int64_t threadNum{0};
    int64_t ySize{0};
    int64_t gatherSize{0};
    int64_t innerSize{1};
    int64_t indicesDim1Size{0};
    int64_t xDim0Stride{0};
    int64_t xDim1Stride{0};
    int64_t indicesDim0Stride{0};
    int64_t indicesDim1Stride{0};
    int64_t needCoreNum{0}; 
    int64_t perCoreElements{0};
    int64_t lastCoreElements{0};
};

#pragma pack()

inline void InitTilingData(uint8_t* tiling, EmbeddingTilingDataSimtTwoDim* const_data)
{
    memcpy_s(const_data, sizeof(EmbeddingTilingDataSimtTwoDim), tiling, sizeof(EmbeddingTilingDataSimtTwoDim));
}

inline void InitTilingData(uint8_t* tiling, EmbeddingNoContiguousTilingData* const_data)
{
    memcpy_s(const_data, sizeof(EmbeddingNoContiguousTilingData), tiling, sizeof(EmbeddingNoContiguousTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
tiling_struct tiling_data; \
InitTilingData(tiling_arg, &tiling_data)

#define GET_TILING_DATA_PTR_WITH_STRUCT(tiling_struct, dst_ptr, tiling_ptr) \
tiling_struct dst_ptr##_obj; \
tiling_struct *dst_ptr = &dst_ptr##_obj; \
memcpy_s(dst_ptr, sizeof(tiling_struct), tiling_ptr, sizeof(tiling_struct))

#define GET_TILING_DATA(tiling_data, tiling_arg) \
EmbeddingTilingDataSimtTwoDim tiling_data; \
InitTilingData(tiling_arg, &tiling_data)

#endif