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
 * Logical layout: inputs are flattened to [N, D] (N = product of the leading dims,
 * D = last dim / feature length).  target is [N] (one label per row).  Output y is
 * fp32: [N] for reduction "none", scalar for "sum"/"mean".
 */
#ifndef OPS_LOSS_COSINE_EMBEDDING_LOSS_TILING_DATA_H_
#define OPS_LOSS_COSINE_EMBEDDING_LOSS_TILING_DATA_H_

#include <cstdint>

struct CosineEmbeddingLossTilingData {
    int64_t n = 0;              // number of rows (batch)
    int64_t d = 0;              // feature length (last dim)
    int64_t dAlign = 0;         // D padded up to a 32B block (in elements of compute dtype fp32)
    int64_t rowsPerCore = 0;    // rows assigned to each non-tail core
    int64_t tailRows = 0;       // rows assigned to the last active core
    int64_t usedCoreNum = 0;    // cores that actually receive rows
    int64_t ubTileRows = 0;     // rows processed per UB tile
    int64_t reduceTmpBytes = 0; // shared temporary UB for the three AR ReduceSum calls
    uint32_t reduction = 2;     // 0 none, 1 sum, 2 mean
    uint32_t dtypeKey = 0;      // 0 fp32, 1 fp16, 2 int32 (kernel dispatch)
    float margin = 0.0f;        // hinge margin for the target == -1 branch
    float meanCoef = 1.0f;      // 1/N for reduction "mean", else 1
    float eps = 1e-8f;          // epsilon added inside each sqrt(sum(x^2) + eps)
};

#endif // OPS_LOSS_COSINE_EMBEDDING_LOSS_TILING_DATA_H_
