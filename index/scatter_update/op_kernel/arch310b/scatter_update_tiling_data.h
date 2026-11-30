/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_UPDATE_TILING_DATA_310B_H_
#define SCATTER_UPDATE_TILING_DATA_310B_H_

class ScatterUpdateTilingData310B {
public:
    uint64_t dataPreDim = 1;
    uint64_t dataAxisDim = 0;
    uint64_t dataPostDim = 0;
    uint64_t idxLen = 0;
    uint64_t tileSize = 0;
    uint64_t usedCores = 0;
    uint64_t colUbFactor = 0;
    uint64_t colLoop = 0;
    uint64_t colTail = 0;
};

#endif
