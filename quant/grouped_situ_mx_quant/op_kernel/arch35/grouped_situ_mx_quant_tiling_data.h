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
 * \file grouped_situ_mx_quant_tiling_data.h
 * \brief Kernel-side TilingData plain struct for GroupedSituMxQuant.
 *
 * Flat struct shared by host tiling and kernel (GET_TILING_DATA_WITH_STRUCT).
 * Field order is regrouped (int64 x5 -> float x2 -> int32 x2, 56 bytes total)
 * to avoid mixed-type implicit padding ambiguity.
 */

#ifndef OPS_NN_GROUPED_SITU_MX_QUANT_TILING_DATA_H
#define OPS_NN_GROUPED_SITU_MX_QUANT_TILING_DATA_H

struct GroupedSituMxQuantTilingData {
    // --- SiTU activation fields ---
    int64_t totalElements;        // total activation elements = totalRows * EPR
    int64_t outputElementsPerRow; // EPR = x_last / 2
    int64_t expertTokenCount;     // number of experts (expert_tokens length)
    int64_t chunkElements;        // min(EPR, MAX_TILE_COLS) = whole-row chunk
    // --- MXFP8 quantization fields ---
    int64_t scaleColNum; // e8m0 scales per row = ceil(EPR/32) rounded up to even
    // --- Attributes ---
    float beta;
    float alpha;
    int32_t highPrecision; // 0: round-to-input (bit-match chain), 1: fp32 passthrough
    int32_t blockSize;     // group_size, fixed 32
};

#endif // OPS_NN_GROUPED_SITU_MX_QUANT_TILINGDATA_H
