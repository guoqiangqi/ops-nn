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
 * \file lstm_grad_tiling_data.h
 * \brief TilingData for LstmGrad -- fp32, ascend950 (dav_3510).
 *
 * THE BACKWARD IS NOT THE FORWARD RUN IN REVERSE, AT THE LEVEL THAT MATTERS HERE.
 * The forward has NO cross-block dependency: every cluster projects, recurs over and writes only its
 * own batch rows. The backward has one, and it is unavoidable --
 *
 *     dw[k,n] = sum over BOTH t AND b of  xh[t,b,k] * dG[t,b,n]
 *     db[n]   = sum over BOTH t AND b of  dG[t,b,n]
 *
 * `b` is exactly the axis the clusters are partitioned on, so every cluster holds a PARTIAL dw and a
 * PARTIAL db. dx and the recurrence itself are per-row and therefore free. So this is the ONLY place
 * the backward needs anything the forward did not.
 *
 * EVERY FIELD HERE IS DECIDED ON THE HOST, over the same lgrad::Layout the kernel builds. The kernel
 * does no shape arithmetic beyond indexing and no capacity test at all: a kernel that tests in-kernel
 * and returns when a shape does not fit leaves the caller's output buffers untouched -- a failure
 * indistinguishable from a precision bug.
 */
#ifndef OPS_RNN_LSTM_GRAD_TILING_DATA_H
#define OPS_RNN_LSTM_GRAD_TILING_DATA_H

#include <cstdint>

struct __attribute__((aligned(8))) LstmGradTilingData {
    uint32_t batch = 0;      // B
    uint32_t inputSize = 0;  // I
    uint32_t hiddenSize = 0; // H
    uint32_t timeStep = 0;   // T
    uint32_t seqLenMax = 0;  // <= T; every phase's loop bound, and dx's tail is zeroed past it

    uint32_t rowsPerBlock = 0; // mBlk -- batch rows per cluster, as in the forward
    uint32_t blockDim = 0;     // B / rowsPerBlock

    /* Phase B, dx = dG @ w[0:I]^T. `tChunkX` timesteps per cube pass (the A tile is
     * [tChunkX*mBlk, 4H]); `iChunk` columns of the output per pass. K is blocked BY GATE, which needs
     * no field -- it is always H.
     * Unlike the forward's projection, tChunkX need NOT divide T: the A tile is ordered t-major, so a
     * short last chunk leaves no holes between batch rows. */
    uint32_t tChunkX = 0;
    uint32_t iChunk = 0;

    /* Phase C, dw += xh^T @ dG. K is the FLATTENED (t, b) axis -- `tChunkW * mBlk` of it per Mmad,
     * accumulated across chunks in L0C. `jChunk` rows of w per pass; N is one gate. */
    uint32_t tChunkW = 0;
    uint32_t jChunk = 0;

    /* Workspace offsets in ELEMENTS (fp32) from the start of the operator's own area.
     * `w` is never copied -- ch::SplitBFromNK reads the fused [I+H, 4H] where it lies for both the
     * recurrence and dx. xh^T IS copied, because the mirror-image loader it would need on the A side
     * does not exist on this part (see cube_helper.h). */
    uint32_t offDg = 0;  // [T, B, 4H]
    uint32_t offXhT = 0; // [blockDim, I+H, T*rowsPerBlock] -- per cluster, k axis contiguous
};

#endif // OPS_RNN_LSTM_GRAD_TILING_DATA_H
