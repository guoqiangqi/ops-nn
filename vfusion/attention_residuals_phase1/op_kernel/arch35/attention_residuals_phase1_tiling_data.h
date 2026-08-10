/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATTENTION_RESIDUALS_PHASE1_TILING_DATA_H
#define ATTENTION_RESIDUALS_PHASE1_TILING_DATA_H

#include <cstdint>

#pragma pack(push, 8)
struct AttentionResidualsPhase1TilingData {
    uint64_t totalT;
    uint64_t totalN;
    uint64_t totalS;
    uint64_t totalD;
    uint64_t workUnitsPerCore;
    uint64_t lastCoreWorkUnits;
    uint32_t usedCoreNum;
    uint32_t baseD;
    float epsilon;
};
#pragma pack(pop)

#endif // ATTENTION_RESIDUALS_PHASE1_TILING_DATA_H
