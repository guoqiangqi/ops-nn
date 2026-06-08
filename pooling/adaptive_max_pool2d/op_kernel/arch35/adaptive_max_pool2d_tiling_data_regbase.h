/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_
#define _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_

struct AdaptiveMaxPool2dTilingDataRegBase {
    uint64_t ncDim = 0;
    uint64_t hInDim = 0;
    uint64_t wInDim = 0;
    uint64_t hOutDim = 0;
    uint64_t wOutDim = 0;
    uint64_t coreNum = 0;
    uint64_t totalOutputIdx = 0;
    uint64_t blockFactor = 0;
    uint64_t blockTail = 0;
    uint64_t maxCount = 0;
    uint64_t outBatchSize = 0;
};

#endif // _ADAPTIVE_MAX_POOL2D_TILING_DATA_H_
