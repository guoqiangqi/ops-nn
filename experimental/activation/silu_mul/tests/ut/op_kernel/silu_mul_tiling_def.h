/**
 * Copyright (c) 2025 [国家人工智能应用中试基地（消费领域移动终端）].
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SILU_MUL_TILING_DEF_H
#define SILU_MUL_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

#include <cstdint>
#include <cstring>

#define __CCE_UT_TEST__

#define __aicore__

struct SiluMulTilingData {
  int32_t lastDimSize = 4;
  int32_t batchSize = 2;
  uint32_t needCoreNum = 1;
  int32_t approximateMode = 0;
  int32_t PPMaxCalNum = 6144;
};

inline void ISiluMulTilingData(uint8_t* tiling, SiluMulTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(SiluMulTilingData));
}

#define GET_TILING_DATA(tilingData, tilingPointer)                            \
  SiluMulTilingData tilingData;                           \
  ISiluMulTilingData(tilingPointer, &tilingData)
#endif