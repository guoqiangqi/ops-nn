/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_mx_quant_tiling_data.h
 * \brief Tiling data structure for SwiGLU + MX quantization
 */

#ifndef SWIGLU_MX_QUANT_TILING_DATA_H
#define SWIGLU_MX_QUANT_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

struct SwigluMxQuantTilingData {
    // Basic parameters
    uint64_t usedCoreNum;          // Actual number of cores used

    // Data shape information
    uint64_t inputDimX;            // Input x -1 axis dimension
    uint64_t inputDimY;            // Input x -2 axis dimension
    uint64_t outputDimX;           // Output y -1 axis dimension

    // Memory allocation parameters
    uint64_t basicX;               // Basic block -1 axis element count
    uint64_t basicY;               // Basic block -2 axis element count
    uint64_t maxBasicNumUbDimX;    // Number of basic blocks in -1 axis per UB iteration
    uint64_t maxBasicNumUbDimY;    // Number of basic blocks in -2 axis per UB iteration
    uint64_t ubLoopPerRow;         // UB loops per row for non-full-load scenario
    uint64_t ubTailPerRow;         // Tail elements per row for non-full-load scenario
    uint64_t isFullLoad;           // Whether it's a full-load scenario (1=full-load, 0=non-full-load)

    // Inter-core split parameters
    uint64_t frontCoreNum;               // Front cores: number of cores that process one extra block
    uint64_t frontCoreBasicNumDimY;      // Front cores: basic blocks in -2 axis
    uint64_t frontCoreLoopTimes;         // Front cores: loop times
    uint64_t frontCoreLastLoopBasicNum;  // Front cores: basic blocks in last loop
    uint64_t tailCoreBasicNumDimY;       // Tail core: basic blocks in -2 axis
    uint64_t tailCoreLoopTimes;          // Tail core: loop times
    uint64_t tailCoreLastLoopBasicNum;   // Tail core: basic blocks in last loop

    // SwiGLU related parameters (reserved, using float type as per README)
    uint64_t activateLeft;         // SwiGLU left/right activation (reserved)
    uint64_t swiGluMode;           // SwiGLU or variant mode (reserved)
    float clampLimit;              // Clamp limit for SwiGLU variant (reserved, float)
    float gluAlpha;                // Alpha for SwiGLU variant (reserved, float)
    float gluBias;                 // Bias for SwiGLU variant (reserved, float)

    // Quantization related parameters
    uint64_t dstType;              // Target quantization type
    uint64_t roundMode;            // Rounding mode
    uint64_t blockSize;            // Block size for quantization
    uint64_t scaleAlg;             // Scale algorithm (0=OCP, 1=cuBLAS, 2=RNE)
    float maxDtypeValue;           // Maximum dtype value (reserved, used when scale_alg=2 and dst_type=FP4_E1M2)
    uint64_t groupMode;            // Group index mode (0=count, 1=cumsum)
};

#endif // SWIGLU_MX_QUANT_TILING_DATA_H
