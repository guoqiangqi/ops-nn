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
 * \file single_layer_lstm_tiling_data.h
 * \brief TilingData for the SingleLayerLstm operator -- fp32, ascend950 (dav_3510).
 *
 * EVERY FIELD HERE IS DECIDED ON THE HOST. The kernel does no shape arithmetic beyond indexing and
 * no capacity test at all. A kernel that tests capacity on device and returns when a shape does not
 * fit leaves the caller's output buffers at whatever they already held -- a result indistinguishable
 * from a precision bug. SingleLayerLstmTilingFunc refuses instead, with a message naming which check failed.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_TILING_DATA_H
#define OPS_RNN_SINGLE_LAYER_LSTM_TILING_DATA_H

#include <cstdint>

struct __attribute__((aligned(8))) SingleLayerLstmTilingData {
    uint32_t batch = 0;      // B
    uint32_t inputSize = 0;  // I
    uint32_t hiddenSize = 0; // H
    uint32_t timeStep = 0;   // T
    uint32_t seqLenMax = 0;  // <= T; steps beyond it are zero-filled in every output

    uint32_t rowsPerBlock = 0; // batch rows owned by one cluster (mBlk). THE ONLY partitioning axis.
    uint32_t blockDim = 0;     // B / rowsPerBlock

    /* Input projection, phase A. `tChunk` timesteps are projected per cube pass, so the A tile is
     * [tChunk * rowsPerBlock, I]. Chunking is over TIME, never over batch rows: a cluster must end
     * up holding the projection for exactly the rows it will then recur over, or phase B would need
     * to read another cluster's bytes and the whole design would need a grid barrier. */
    uint32_t tChunk = 0;
    /* K IS BLOCKED TOO, and that is not optional: the projection's B operand is [I, H], which at
     * I=256 H=128 is 128 KB against L0B's 64 KB. I is an INPUT dimension, not something the shapes
     * that happen to get tested keep small. kChunk divides I exactly -- a ragged K tail would need a
     * second fractal count in the innermost loop. */
    uint32_t kChunk = 0;

    /* Workspace offsets in ELEMENTS (fp32), from the start of the operator's own area. */
    uint32_t offIgates = 0; // [T, B, 4H]     phase A's output, phase B's input
    uint32_t offHAll = 0;   // [T+1, B, H]    slot 0 = init_h
    uint32_t offCAll = 0;   // [T+1, B, H]    slot 0 = init_c
    uint32_t offStore = 0;  // [T, B, 4H]     i, f, j, o post-activation
};

#endif // OPS_RNN_SINGLE_LAYER_LSTM_TILING_DATA_H
