/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ELU_TILING_DEF_H__
#define __ELU_TILING_DEF_H__

#include <cstdint>
#include <cstring>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)

struct EleBaseTilingDataTest {
    uint32_t totalLength;
    uint32_t tileLength;
    uint32_t blockNum;
};

struct EluTilingDataTest {
    EleBaseTilingDataTest baseTiling;
    float alpha;
    float scale;
    float inputScale;
};

#pragma pack()

inline void InitEluTilingData(uint8_t* tiling, EluTilingDataTest* const_data)
{
    memcpy(const_data, tiling, sizeof(EluTilingDataTest));
}

#undef GET_TILING_DATA
#define GET_TILING_DATA(tiling_data, tiling_arg) \
    EluTilingDataTest tiling_data;               \
    InitEluTilingData(tiling_arg, &tiling_data)

#endif
