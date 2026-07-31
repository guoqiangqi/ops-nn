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
 * \file cosine_embedding_loss_tiling_data.h
 * \brief Plain tiling struct shared between arch35 host tiling and kernel.
 *
 * Logical layout: x1/x2 are broadcast to a common ND shape, dimension 1 is the
 * feature/reduction dimension, and target is broadcast with that reduced shape.
 * Output y is fp32: broadcast(reduced_x_shape, target_shape) for reduction "none",
 * and [1] for "sum"/"mean".
 */
#ifndef OPS_LOSS_COSINE_EMBEDDING_LOSS_TILING_DATA_H_
#define OPS_LOSS_COSINE_EMBEDDING_LOSS_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t COSINE_EMBEDDING_LOSS_MAX_RANK = 8;

struct CosineEmbeddingLossTilingData {
    int64_t n = 0;      // number of output loss elements before reduction
    int64_t d = 0;      // feature length: broadcast(x1, x2).shape[1]
    int64_t dAlign = 0; // kept for diagnostics/UTs; scalar path does not use padded D
    int64_t rowsPerCore = 0;
    int64_t tailRows = 0;
    int64_t usedCoreNum = 0;
    int64_t ubTileRows = 1;     // scalar generic path processes one output element at a time
    int64_t reduceTmpBytes = 0; // scalar generic path has no UB reduce workspace
    uint32_t reduction = 2;     // 0 none, 1 sum, 2 mean
    uint32_t dtypeKey = 0;      // base-3 packed keys: x1 * 9 + x2 * 3 + target; 0 fp32, 1 fp16, 2 int32
    uint32_t outputRank = 0;
    uint32_t xBroadcastRank = 0;
    float margin = 0.0f;
    float meanCoef = 1.0f; // 1/N for reduction "mean", else 1
    float eps = 1e-12f;    // epsilon added inside each sqrt(sum(x^2) + eps)

    int64_t outputShape[COSINE_EMBEDDING_LOSS_MAX_RANK] = {};
    int64_t x1OutStrides[COSINE_EMBEDDING_LOSS_MAX_RANK] = {};
    int64_t x2OutStrides[COSINE_EMBEDDING_LOSS_MAX_RANK] = {};
    int64_t targetOutStrides[COSINE_EMBEDDING_LOSS_MAX_RANK] = {};
    int64_t x1ReduceStride = 0;
    int64_t x2ReduceStride = 0;
};

#endif // OPS_LOSS_COSINE_EMBEDDING_LOSS_TILING_DATA_H_
