/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_STRUCT_H
#define SCATTER_STRUCT_H

#include <cstdint>

struct ScatterTilingData {
    uint32_t tilingKey{0};
    uint32_t ubSize{0};
    uint32_t aivCoreNum{0};
    uint32_t tailCoreNum{0};
    int64_t blockFactor{0};
    int32_t axis{0};
    uint32_t indicesDim{0};
    int64_t inputDim0{0};
    int64_t inputDim1{0};
    int64_t inputDim2{0};
    int64_t inputDim3{0};
    int64_t updatesDim0{0};
    int64_t updatesDim1{0};
    int64_t updatesDim2{0};
    int64_t updatesDim3{0};
    int64_t tailBlockData{0};
    int64_t loopLength{0};
    int64_t indicesUbSize{0};
    int64_t dtypeSize{0};
    int64_t simtUsedCore{0};
    int64_t simtPerCoreNum{0};
    int64_t simtTailCoreNum{0};
    int64_t simtThreadNum{0};
    int64_t normBlockColNum{0};
    int64_t indicesUbFactor{0};
    int64_t updatesColUbFactor{0};
    int64_t indicesLoop{0};
    int64_t indicesTailLoopNum{0};
    int64_t updatesNormBlockColLoop{0};
    int64_t updatesTailBlockColLoop{0};
    int64_t updatesNormBlockTailLoopSize{0};
    int64_t updatesTailBlockTailLoopSize{0};
};

#endif // SCATTER_STRUCT_H
