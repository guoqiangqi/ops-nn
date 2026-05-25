/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _ADAPTIVE_MAX_POOL2D_TILING_DATA_SIMT_H_
#define _ADAPTIVE_MAX_POOL2D_TILING_DATA_SIMT_H_

#include <cstdint>

struct AdaptiveMaxPool2dTilingDataSimt {
    int64_t N = 0;
    int64_t C = 0;
    int64_t Hi = 0;
    int64_t Wi = 0;
    int64_t Ho = 0;
    int64_t Wo = 0;
    int64_t coreNums = 0;
    int64_t useCoreNum = 0;
    int64_t totalIdx = 0;
    int64_t blockFactor = 0;
    int64_t blockTail = 0;
    int64_t ncFactor = 0;
    int64_t hoFactor = 0;
    int64_t woFactor = 0;
    int64_t ncOuter = 0;
    int64_t hoOuter = 0;
    int64_t woOuter = 0;
    int64_t ncTail = 0;
    int64_t hoTail = 0;
    int64_t woTail = 0;
    int64_t threadNums = 0;
    int64_t blockNums = 0;
    int64_t kMaxSizeH = 0;
    int64_t kMaxSizeW = 0;
};

#endif // _ADAPTIVE_MAX_POOL2D_TILING_DATA_SIMT_H_