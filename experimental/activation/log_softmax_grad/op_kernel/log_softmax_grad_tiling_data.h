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
 * \file log_softmax_grad_tiling_data.h
 * \brief Tiling data structure for LogSoftmaxGrad operator
 *
 * This structure contains all parameters needed by the kernel to perform
 * data partitioning across AI Cores and within each core.
 */

#ifndef LOG_SOFTMAX_GRAD_TILING_DATA_H_
#define LOG_SOFTMAX_GRAD_TILING_DATA_H_

namespace optiling {

struct LogSoftmaxGradTilingData {
    // Total parameters
    uint64_t totalElements;       // Total number of elements (product of all shape dimensions)

    // Tile parameters
    uint64_t tileDataNum;         // Number of elements per tile

    // Inter-core distribution parameters
    uint64_t bigCoreNum;          // Number of big cores (first bigCoreNum cores are big cores)
    uint64_t smallCoreDataNum;    // Number of elements processed by small cores
    uint64_t bigCoreDataNum;      // Number of elements processed by big cores
    uint64_t smallTileNum;        // Number of tiles for small cores
    uint64_t bigTileNum;          // Number of tiles for big cores

    // Tail block handling parameters
    uint64_t smallTailDataNum;    // Tail data amount for small cores
    uint64_t bigTailDataNum;      // Tail data amount for big cores
    uint64_t tailBlockNum;        // Number of tail blocks (0 or 1)

    // Reduction parameters (Phase 1: axis=-1)
    int64_t axis;                 // Reduction axis (-1 means last dimension)
    uint64_t axisSize;            // Size of reduction axis (length of last dimension)
    uint64_t sumTmpBufferSize;    // Temporary buffer size for Sum API (bytes)
};

}  // namespace optiling

#endif  // LOG_SOFTMAX_GRAD_TILING_DATA_H_
