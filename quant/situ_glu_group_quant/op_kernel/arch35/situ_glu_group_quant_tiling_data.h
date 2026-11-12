/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file situ_glu_group_quant_tiling_data.h
 * \brief Tiling data structure for SituGluGroupQuant, ported verbatim from
 *        cann-recipes-infer (field names and types kept so the ported kernel
 *        body can reference tiling_->xxx verbatim).
 */

#ifndef SITU_GLU_GROUP_QUANT_TILING_DATA_H
#define SITU_GLU_GROUP_QUANT_TILING_DATA_H

#include <cstdint>

struct SituGluGroupQuantTilingData {
    // --- SiTU activation fields (mirror situ_and_mul_sparse) ---
    int64_t totalElements;        // total activation elements = totalRows * EPR
    int64_t outputElementsPerRow; // EPR = x_last / 2
    int64_t groupIndexCount;      // number of experts (group_index length)
    int64_t fullRowsMode;         // 1 = group_index absent: all rows valid; 0 = grouped
    int64_t chunkElements;        // min(EPR, MAX_TILE_COLS) = whole-row chunk
    float beta;
    float linearBeta;
    int32_t highPrecision; // recipes high_precision round-trip switch
    // --- MXFP8 quantization fields ---
    int32_t blockSize;    // group_size, fixed 32
    int64_t scaleColNum;  // e8m0 scales per row = ceil(EPR/32) rounded up to even
    int64_t activateLeft; // 1 = gate first half (recipes); 0 = gate second half (situ normal)
    int64_t hasWeight;    // 1 = optional weight input present (per-token fp32 scale)
};
#endif // SITU_GLU_GROUP_QUANT_TILING_DATA_H
