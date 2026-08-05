/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file l2norm_gated_tiling_data.h
 * \brief Tiling data structure for l2norm_gated (filled on host side, read on kernel side).
 *
 * Kernel-side dispatch is done at compile time via TILING_KEY_VAR; the doubleBuffer field is not read.
 */
#ifndef L2NORM_GATED_TILING_DATA_H
#define L2NORM_GATED_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace L2normGated {
    constexpr uint64_t STRUCT_ALIGNAS = 8;
    #pragma pack(push, 8)
    struct alignas(STRUCT_ALIGNAS) L2normGatedTilingData {
        int64_t M;                 // Number of input rows (M after input is flattened to [M, N])
        int64_t N;                 // Number of input columns (hidden_size)
        int64_t groupSize;         // Columns per group (group_size, default = N, i.e., single group)
        int64_t ngroups;           // N / groupSize
        int64_t groupAligned;      // groupSize aligned to ALIGN_SIZE (requires groupSize % 16 == 0, so == groupSize)
        int64_t tileRows;          // Number of rows per tile in UB
        float   eps;               // epsilon
        int16_t hasBias;           // Whether bias is present
        int16_t hasZ;              // Whether gate z is present
        int16_t normBeforeGate;    // Gate position: 1=normalize-then-gate (post-gate), 0=gate-then-normalize (pre-gate, default)
        int16_t isRmsNorm;         // 1=RMSNorm, 0=LayerNorm (includes mean)
        int16_t dtype;             // 0=bfloat16, 1=float16 (fp32 not yet supported, see README D6)
        int16_t doubleBuffer;      // 1=Branch B double buffer (bufferNum=2, tileRows halved); 0=Branch A single buffer
    };
    #pragma pack(pop)
}  // namespace L2normGated

#endif  // L2NORM_GATED_TILING_DATA_H
