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
    /* Batch rows one cluster holds ON CHIP AT ONCE (mStripe), at most rowsPerBlock. EVERY on-chip
     * extent is built from THIS, not from rowsPerBlock: the two are the same number until a batch
     * with no small divisor (163, 799, 1009, any prime) forces one cluster to own the whole batch,
     * and the footprint must not follow the ownership there. The cluster then runs
     * ceil(rowsPerBlock / rowsPerStripe) passes, and the last one may be short. */
    uint32_t rowsPerStripe = 0;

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

    /* 1 selects the T == 1 FAST PATH, where phases A and B collapse into one
     * [rowsPerStripe, I+H] x [I+H, H] GEMM per gate and the persistent recurrence is not run at all
     * -- see op_kernel/arch35/single_layer_lstm_fused_impl.h. IT CHANGES WHAT `kChunk` MEANS: on
     * this path the K axis is I+H rather than I, and the block is a multiple of C0 that need not
     * divide anything, with a short last block. `tChunk` is 1 and `offIgates` goes unused, because
     * the input and hidden halves are summed inside the cube and never reach GM. */
    uint32_t fused = 0;

    /* ------------------------------------------------------------------------------------------
     * COLUMNS OF ONE GATE A SINGLE PASS COMPUTES. `hiddenSize` itself on every shape that predates
     * the N block, which is what makes the field inert: SingleLayerLstmFwd::NumNChunks is then 1 and
     * every loop over it runs once at full width.
     *
     * IT IS THE N EXTENT OF FIVE THINGS AT ONCE, and that is why one field replaces four separate
     * hidden_size ceilings: the 4 KB bias table (<= 1024 fp32, measured -- see
     * SingleLayerLstmCube::BtFits), the [kChunk, N] L0B tile, the [m, N] L0C tile, the 2-byte L0C
     * fill bound, and the epilogue's fifteen fp32 UB planes. The host picks it in
     * SingleLayerLstmBudget::PickFusedNWide and only there.
     *
     * EVERY CONSUMER MUST BE CHUNKED, INCLUDING PHASE C. The planes sized by this are
     * SingleLayerLstmFwd::Layout's, and phase C (ScatterPlanes / ClearTanhcTail in
     * single_layer_lstm.cpp) reads four of them. A phase that keeps computing `stripe.count * H` over
     * a plane allocated for `rowsMax * nWide` writes past the bump allocator's high-water mark: no
     * fault, no diagnostic, just another buffer's bytes. That is the one failure this field can
     * cause, so it is named here rather than left to be found.
     *
     * THE LAST CHUNK MAY BE SHORT -- SingleLayerLstmFwd::ChunkWidth. Nothing is allocated for it;
     * every extent stays sized for the full width, exactly as the row stripe does. */
    uint32_t nWide = 0;
    /* 1 when the fused path's [rowsPerStripe, I+H] A tile does NOT stay resident in L1: it holds one
     * k block and is re-read per block, the same arrangement `stream` gives W_hh^T in the recurrence.
     *
     * IT IS A SECOND, INDEPENDENT DECISION FROM `nWide`, because the A tile has no N in it at all --
     * it is [m, I+H], so no N block can rescue it. At the floor stripe (CeilAlign(m, 16) == 16) an
     * fp32 tile at I+H = 32768 is 2 MB against L1's 512 KB, so the widest shapes have no resident arm
     * at ANY stripe. What it costs is small and is not a guess: the B tile is re-read per block
     * already, so the extra traffic stands in the ratio m : nWide, at most 16 : 1024 of what the
     * weight itself costs. Zero on the persistent path, which does not build this tile. */
    uint32_t aStream = 0;

    /* ------------------------------------------------------------------------------------------
     * COLUMNS OF ONE GATE A SINGLE CUBE PASS COMPUTES ON THE PERSISTENT PATH. A SECOND AXIS FROM
     * `nWide`, and the two are not interchangeable.
     *
     * `nWide` cuts the EPILOGUE, and the persistent path can never use it: c and h live in UB for the
     * whole sweep, so their planes must be the full hidden width. `nCube` cuts the CUBE alone -- the
     * bias table and the L0B tile in phase A, the L0B slice and the four L0C tiles in phase B -- all
     * four of which bind at hidden_size 1032 however narrow the row stripe gets, because none of them
     * has an m in it that matters. The host picks it in SingleLayerLstmBudget::PickCubeNWide and only
     * there.
     *
     * IT IS `hiddenSize` ON EVERY SHAPE THAT PREDATES IT, which is what makes the field inert:
     * SingleLayerLstmFwd::NumNChunks is then 1 and both phases run their single full-width pass.
     *
     * THE RECURRENCE'S HANDSHAKE DOES NOT MOVE WITH IT. All of a timestep's N chunks are computed and
     * drained inside ONE CubeWaitVec / CubeSignalVec pair, so h_t still reaches L1 exactly once per
     * step and strictly after that round -- which is what keeps the L1 A tile constant for the whole
     * step. Phase A has no feedback at all and takes one round per (chunk, gate), as it already took
     * one per gate. */
    uint32_t nCube = 0;

    /* Workspace offsets in ELEMENTS (fp32), from the start of the operator's own area. */
    uint32_t offIgates = 0; // [T, B, 4H]     phase A's output, phase B's input
    uint32_t offHAll = 0;   // [T+1, B, H]    slot 0 = init_h
    uint32_t offCAll = 0;   // [T+1, B, H]    slot 0 = init_c
    uint32_t offStore = 0;  // [T, B, 4H]     i, f, j, o post-activation
    /* [H, 4H] fp32 image of W_hh^T, and it is RESERVED ONLY when the recurrence streams the weight
     * (SingleLayerLstmFwd::Layout::stream) AND the caller's dtype is narrow. On that one combination
     * the cube re-reads the weight every timestep and cannot convert, so AIV0 widens it once into
     * this buffer instead of into L1. Zero on every other path, where nothing reads it -- including
     * fp32 streaming, which reads the caller's own weight straight. */
    uint32_t offWhf = 0;
};

#endif // OPS_RNN_SINGLE_LAYER_LSTM_TILING_DATA_H
