/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BN_TRAINING_REDUCE_TBE_TILING_DATA_H_
#define BN_TRAINING_REDUCE_TBE_TILING_DATA_H_

#include <cstdint>

// Unknown-shape tuple_reduce templates retain the unit N/HW axes. NCHW and
// NCDHW use [N,C,HW/DHW]; NHWC uses [NHW,C]. Factors are elements, except
// HybridCut's block factors, which count UB tiles.
struct BNTrainingReduceTbeTilingData {
    int64_t shape[3];
    int64_t blockFactor;
    int64_t blockAFactor;
    int64_t blockRFactor;
    int64_t ubFactor;
    int64_t bufferElements;
    int64_t shortBufferElements;
    int32_t rank;
    int32_t schedule; // 0: NormalCut, 1: ReduceCut, 2: HybridCut
    int32_t blockAxis;
    int32_t ubAxis;
    int32_t blockDim;
};

#endif
