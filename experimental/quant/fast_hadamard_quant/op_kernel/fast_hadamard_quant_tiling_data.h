/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file fast_hadamard_quant_tiling_data.h
 * \brief tiling data struct
*/
#ifndef FAST_HADAMARD_QUANT_TILING_DATA_H_
#define FAST_HADAMARD_QUANT_TILING_DATA_H_
struct FastHadamardQuantTilingData {
    uint32_t batch;               // number of length-n rows = numel(x) / n
    uint32_t n;                   // Hadamard transform length (last dim of x), power of two
    uint32_t logN;                // log2(n)
    uint32_t groupSize;           // quant group size along n (n => whole-row)
    uint32_t scaleGroupStride;    // per-row stride into group_scales (0 => shared across rows)
    uint32_t offsetGroupStride;   // per-row stride into group_offsets (0 => shared across rows)
    float scale;                  // uniform quant scale (used when group_scales absent)
    float qOffset;                // uniform quant offset (used when group_offsets absent)
};
#endif
