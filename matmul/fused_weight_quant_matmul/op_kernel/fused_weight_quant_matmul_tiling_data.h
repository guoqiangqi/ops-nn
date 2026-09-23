/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FUSED_WEIGHT_QUANT_MATMUL_TILING_DATA_H
#define FUSED_WEIGHT_QUANT_MATMUL_TILING_DATA_H
#include <cstdint>
namespace FusedWeightQuantMatmul {
constexpr uint32_t MAX_BATCH_RANK = 23;
enum Flags : uint32_t {
    TRANSPOSE_X = 1U,
    TRANSPOSE_WEIGHT = 2U,
    WEIGHT_NZ = 4U,
    HAS_OFFSET = 8U,
    HAS_BIAS = 16U,
    HAS_QUANT_OFFSET = 32U,
    OUTPUT_INT8 = 64U,
    RELU = 128U
};
struct TilingData {
    uint64_t m, n, k, groupSize, groups, batchCount;
    uint64_t xMatrixStride, weightMatrixStride, weightRows, weightCols;
    uint64_t batchDims[MAX_BATCH_RANK];
    uint64_t xBatchStrides[MAX_BATCH_RANK];
    uint64_t weightBatchStrides[MAX_BATCH_RANK];
    uint32_t batchRank, flags, quantScaleSize, quantOffsetSize;
    uint32_t baseM, baseN, baseK, usedCoreNum;
};
static_assert(sizeof(TilingData) == 664, "Host/device tiling ABI changed");
} // namespace FusedWeightQuantMatmul
#endif
