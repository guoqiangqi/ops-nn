/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "afc_v47_5102_tensorutils.h"

// Correctness-first path for dav-510r2's single coupled core.  It intentionally
// avoids the split-core UB/L1/Fixpipe handoffs until their device layout has
// been validated.  qwp and xd8 are consumed in the exact packed layouts created
// by generate_case.py; all accumulation is scalar int32/fp32.  The template
// keeps the bit-exact scalar decoder as a rollback path while allowing the first
// optimization stage to restore only the already isolated Vector decoder.
template <bool useVectorDecode>
__aicore__ inline void AfcV47_5102BaselineImpl(
    GM_ADDR qwp_, GM_ADDR xd8_, GM_ADDR sT_, GM_ADDR loT_, GM_ADDR xs_,
    GM_ADDR out_, int nch, int ntile, int ngrp)
{
    constexpr int kChunksPerGroup = 4;
    constexpr int kBlocksPerChunk = 32;
    constexpr int kBlockWidth = 32;
    constexpr int kOutputsPerTile = 64;
    constexpr int kRowsPerGroup = kChunksPerGroup * kBlocksPerChunk;
    constexpr int kChunkElements = 1024;
    constexpr int kPackedChunkBytes = kOutputsPerTile * kChunkElements / 4;
    constexpr int kPackedHalfBytes = kPackedChunkBytes / 2;
    constexpr int kPackedSegmentBytes = 256;
    constexpr int kExpandedSegmentElements = 1024;

    // MC62 exposes two vector sub-blocks for one logical block.  This baseline
    // deliberately runs once; otherwise both sub-blocks alias the same UB/GM
    // regions and race while producing identical output tiles.
    if (GetSubBlockIdx() != 0) {
        return;
    }

    TPipe pipe;
    GlobalTensor<uint8_t> qwp;
    GlobalTensor<int8_t> xd8;
    GlobalTensor<half> scale;
    GlobalTensor<half> low;
    GlobalTensor<float> xsum;
    GlobalTensor<float> out;
    qwp.SetGlobalBuffer((__gm__ uint8_t*)qwp_);
    xd8.SetGlobalBuffer((__gm__ int8_t*)xd8_);
    scale.SetGlobalBuffer((__gm__ half*)sT_);
    low.SetGlobalBuffer((__gm__ half*)loT_);
    xsum.SetGlobalBuffer((__gm__ float*)xs_);
    out.SetGlobalBuffer((__gm__ float*)out_);

    LocalTensor<uint8_t> packedUb = AllocateLocalTensor<TPosition::VECCALC, uint8_t>(kPackedHalfBytes);
    LocalTensor<int8_t> decodedUb = AllocateLocalTensor<TPosition::VECCALC, int8_t>(kPackedHalfBytes * 4);
    LocalTensor<half> decodeSrcHalf = AllocateLocalTensor<TPosition::VECCALC, half>(kPackedSegmentBytes);
    LocalTensor<half> decodeQuotientHalf = AllocateLocalTensor<TPosition::VECCALC, half>(kPackedSegmentBytes);
    LocalTensor<half> decodeNextHalf = AllocateLocalTensor<TPosition::VECCALC, half>(kPackedSegmentBytes);
    LocalTensor<int8_t> decodeNextInt8 = AllocateLocalTensor<TPosition::VECCALC, int8_t>(kPackedSegmentBytes);
    LocalTensor<int8_t> activationUb = AllocateLocalTensor<TPosition::VECCALC, int8_t>(kBlockWidth);
    LocalTensor<half> scaleUb = AllocateLocalTensor<TPosition::VECCALC, half>(kRowsPerGroup * kOutputsPerTile);
    LocalTensor<half> lowUb = AllocateLocalTensor<TPosition::VECCALC, half>(kRowsPerGroup * kOutputsPerTile);
    LocalTensor<float> xsumUb = AllocateLocalTensor<TPosition::VECCALC, float>(kRowsPerGroup * 8);
    LocalTensor<float> accUb = AllocateLocalTensor<TPosition::VECCALC, float>(kOutputsPerTile);

    const int tilesPerCore = CeilDiv(ntile, GetBlockNum());
    const int tileBegin = tilesPerCore * get_block_idx();
    const int tileEnd = Min(tileBegin + tilesPerCore, ntile);
    for (int mtile = tileBegin; mtile < tileEnd; ++mtile) {
        for (int col = 0; col < kOutputsPerTile; ++col) {
            accUb.SetValue(col, 0.0f);
        }

        for (int kgroup = 0; kgroup < ngrp; ++kgroup) {
            GM2UBPAD(scaleUb, scale[kgroup * kRowsPerGroup * ntile * kOutputsPerTile +
                                      mtile * kOutputsPerTile],
                       kRowsPerGroup, kOutputsPerTile * (int)sizeof(half),
                       (ntile - 1) * kOutputsPerTile * (int)sizeof(half), 0);
            GM2UBPAD(lowUb, low[kgroup * kRowsPerGroup * ntile * kOutputsPerTile +
                                  mtile * kOutputsPerTile],
                       kRowsPerGroup, kOutputsPerTile * (int)sizeof(half),
                       (ntile - 1) * kOutputsPerTile * (int)sizeof(half), 0);
            GM2UBPAD(xsumUb, xsum[kgroup * kRowsPerGroup * 8],
                       kRowsPerGroup, 8 * (int)sizeof(float), 0, 0);
            PipeBarrier<PIPE_ALL>();

            for (int chunk = 0; chunk < kChunksPerGroup; ++chunk) {
                const int packedBlock = mtile * nch + kgroup * kChunksPerGroup + chunk;
                for (int halfIndex = 0; halfIndex < 2; ++halfIndex) {
                    DataCopyParams packedCopy;
                    packedCopy.blockCount = 1;
                    packedCopy.blockLen = kPackedHalfBytes / 32;
                    packedCopy.srcStride = 0;
                    packedCopy.dstStride = 0;
                    DataCopy(packedUb,
                             qwp[packedBlock * kPackedChunkBytes + halfIndex * kPackedHalfBytes],
                             packedCopy);
                    PipeBarrier<PIPE_ALL>();
                    if constexpr (useVectorDecode) {
                        AFC5102Decode2Bit(packedUb, decodedUb, decodeSrcHalf, decodeQuotientHalf,
                                         decodeNextHalf, decodeNextInt8, 32);
                        PipeBarrier<PIPE_ALL>();
                    }

                    for (int halfBlock = 0; halfBlock < kBlocksPerChunk / 2; ++halfBlock) {
                        const int block = halfIndex * (kBlocksPerChunk / 2) + halfBlock;
                        const int row = chunk * kBlocksPerChunk + block;
                        const int activationOffset =
                            kgroup * kRowsPerGroup * kChunkElements +
                            (block * kRowsPerGroup + row) * kBlockWidth;
                        DataCopyParams activationCopy;
                        activationCopy.blockCount = 1;
                        activationCopy.blockLen = 1;
                        activationCopy.srcStride = 0;
                        activationCopy.dstStride = 0;
                        DataCopy(activationUb, xd8[activationOffset], activationCopy);
                        PipeBarrier<PIPE_ALL>();

                        const float rowXsum = xsumUb.GetValue(row * 8);
                        for (int col = 0; col < kOutputsPerTile; ++col) {
                            int32_t dot = 0;
                            for (int inner = 0; inner < kBlockWidth; ++inner) {
                                const int expandedIndex =
                                    (halfBlock * kOutputsPerTile + col) * kBlockWidth + inner;
                                const int segment = expandedIndex / kExpandedSegmentElements;
                                const int withinSegment = expandedIndex % kExpandedSegmentElements;
                                const int field = withinSegment / kPackedSegmentBytes;
                                const int packedIndex =
                                    segment * kPackedSegmentBytes + withinSegment % kPackedSegmentBytes;
                                int32_t level;
                                if constexpr (useVectorDecode) {
                                    level = static_cast<int32_t>(decodedUb.GetValue(expandedIndex));
                                } else {
                                    const uint8_t packed = packedUb.GetValue(packedIndex);
                                    level = (packed >> (field * 2)) & 0x03;
                                }
                                dot += static_cast<int32_t>(activationUb.GetValue(inner)) * level;
                            }
                            const int sideOffset = row * kOutputsPerTile + col;
                            float value = accUb.GetValue(col);
                            value += static_cast<float>(dot) * static_cast<float>(scaleUb.GetValue(sideOffset));
                            value += static_cast<float>(lowUb.GetValue(sideOffset)) * rowXsum;
                            accUb.SetValue(col, value);
                        }
                    }
                }
            }
        }

        DataCopyParams outputCopy;
        outputCopy.blockCount = 1;
        outputCopy.blockLen = kOutputsPerTile * (int)sizeof(float) / 32;
        outputCopy.srcStride = 0;
        outputCopy.dstStride = 0;
        DataCopy(out[mtile * kOutputsPerTile], accUb, outputCopy);
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void afc_v47_5102_scalar(
    GM_ADDR qwp, GM_ADDR xd8, GM_ADDR sT, GM_ADDR loT, GM_ADDR xs,
    GM_ADDR out, int nch, int ntile, int ngrp)
{
    AfcV47_5102BaselineImpl<false>(qwp, xd8, sT, loT, xs, out, nch, ntile, ngrp);
}

__aicore__ inline void afc_v47_5102_vector_decode(
    GM_ADDR qwp, GM_ADDR xd8, GM_ADDR sT, GM_ADDR loT, GM_ADDR xs,
    GM_ADDR out, int nch, int ntile, int ngrp)
{
    AfcV47_5102BaselineImpl<true>(qwp, xd8, sT, loT, xs, out, nch, ntile, ngrp);
}
