/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace FGM {
constexpr uint32_t CUBE_ALIGN = 16;
constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t UB_ATTENTION_CHUNK = 1024;
constexpr uint32_t FP32_VECTOR_ELEMENTS = 256 / sizeof(float);
constexpr uint32_t BF16_BYTES = 2;
constexpr uint32_t AIV_PER_AIC = 2;

struct FusedGateMatmulSigmoidMulParams {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t d = 0;
    uint32_t usedCoreNum = 1;
    uint32_t workspaceTileElements = 0;
};

struct FusedGateMatmulSigmoidMulCubeTiling {
    uint32_t baseM = 0;
    uint32_t baseK = 0;
    uint32_t kL1 = 0;
    uint32_t l1BufferNum = 0;
};

struct FusedGateMatmulSigmoidMulTilingData {
    FusedGateMatmulSigmoidMulParams params;
    FusedGateMatmulSigmoidMulCubeTiling cubeTiling;
};
} // namespace FGM
