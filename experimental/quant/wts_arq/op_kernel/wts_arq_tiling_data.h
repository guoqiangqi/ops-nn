/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#ifndef __WTS_ARQ_TILING_DATA_H__
#define __WTS_ARQ_TILING_DATA_H__

#include <cstdint>

struct WtsARQTilingData {
    uint32_t baseElems = 0;
    uint32_t pivot = 0;
    uint32_t tileLength = 0;
    uint32_t innerLoops = 0;
    uint32_t totalElems = 0;
    uint32_t offsetFlag = 0;
    float qmaxLow = 128.0f;
    float qmaxHigh = 127.0f;
    float qmaxFull = 255.0f;
    float eps = 1.1920929e-07f;
};

#endif // __WTS_ARQ_TILING_DATA_H__
