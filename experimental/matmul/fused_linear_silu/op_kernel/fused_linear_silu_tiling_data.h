/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef FUSED_LINEAR_SILU_TILING_DATA_H_
#define FUSED_LINEAR_SILU_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

struct FusedLinearSiluParams {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t mBlocks;
    uint32_t nBlocks;
    uint32_t totalBlocks;
    uint32_t activateTileElems;
    uint32_t usedCoreNum;
};

struct FusedLinearSiluTilingData {
    FusedLinearSiluParams params;
};

#endif // FUSED_LINEAR_SILU_TILING_DATA_H_
