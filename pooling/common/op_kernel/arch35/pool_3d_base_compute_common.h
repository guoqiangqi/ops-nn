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
 * \file pool_3d_base_compute_common.h
 * \brief Common loop decomposition helpers for Pool3D BaseCompute.
 *        Shared between non-pad (Pool3DNcdhwSmallKernel) and pad
 *        (Pool3DNcdhwSmallKernelPad) kernel variants.
 */

#ifndef POOL_3D_BASE_COMPUTE_COMMON_H_
#define POOL_3D_BASE_COMPUTE_COMMON_H_

#include <cstdint>

namespace Pool3D {

/*
 * Block-wise work distribution.
 * Both kernels split total iterations across cores using a blockFactor / blockTail scheme.
 * Blocks 0..blockTail-1 take (blockFactor+1) iterations, the rest take blockFactor.
 */
struct BlockRange {
    int64_t startIdx;
    int64_t endIdx;
};

template <typename TilingData>
__aicore__ inline BlockRange Pool3DComputeBlockRange(const TilingData* tilingData)
{
    BlockRange range;
    if (GetBlockIdx() < tilingData->blockTail) {
        range.startIdx = GetBlockIdx() * (tilingData->blockFactor + 1);
        range.endIdx = range.startIdx + tilingData->blockFactor + 1;
    } else {
        range.startIdx = GetBlockIdx() * tilingData->blockFactor + tilingData->blockTail;
        range.endIdx = range.startIdx + tilingData->blockFactor;
    }
    return range;
}

/*
 * Per-iteration flat index decomposition into (nIdx, dIdx, hIdx, wIdx).
 * The 5D output space is traversed in row-major order across loop dimensions.
 */
struct LoopIndices {
    int64_t nIdx;
    int64_t dIdx;
    int64_t hIdx;
    int64_t wIdx;
};

template <typename TilingData>
__aicore__ inline LoopIndices Pool3DDecomposeIdx(int64_t idx, const TilingData* tilingData)
{
    LoopIndices loop;
    int64_t dHwTotal = tilingData->dLoop * tilingData->hLoop * tilingData->wLoop;
    int64_t hwTotal = tilingData->hLoop * tilingData->wLoop;
    loop.nIdx = idx / dHwTotal;
    int64_t tmpIdx = idx - loop.nIdx * dHwTotal;
    loop.dIdx = tmpIdx / hwTotal;
    loop.hIdx = (tmpIdx - loop.dIdx * hwTotal) / tilingData->wLoop;
    loop.wIdx = tmpIdx % tilingData->wLoop;
    return loop;
}

/*
 * Per-tile output shape (n, depths, rows, cols), clamped at loop dimension boundaries.
 * When the loop index is at the last tile of a dimension, that dimension
 * may have fewer elements than the ubFactor permits.
 */
struct TileShape {
    uint32_t n;
    int64_t depths;
    int64_t rows;
    int64_t cols;
};

template <typename TilingData>
__aicore__ inline TileShape Pool3DComputeTileShape(const LoopIndices& li, const TilingData* tilingData,
                                                   uint32_t outUbFactorD, uint32_t outUbFactorH, uint32_t outUbFactorW)
{
    TileShape tile;
    tile.n = li.nIdx == tilingData->nLoop - 1 ? tilingData->nOutDim - li.nIdx * tilingData->ubFactorN :
                                                tilingData->ubFactorN;
    tile.depths = li.dIdx == tilingData->dLoop - 1 ? tilingData->dOutDim - li.dIdx * outUbFactorD : outUbFactorD;
    tile.rows = li.hIdx == tilingData->hLoop - 1 ? tilingData->hOutDim - li.hIdx * outUbFactorH : outUbFactorH;
    tile.cols = li.wIdx == tilingData->wLoop - 1 ? tilingData->wOutDim - li.wIdx * outUbFactorW : outUbFactorW;
    return tile;
}

/*
 * Destination offset in the output tensor (global memory).
 * Computed identically in both non-pad and pad variants.
 */
template <typename TilingData>
__aicore__ inline int64_t Pool3DComputeDstOffset(const LoopIndices& li, const TilingData* tilingData,
                                                 uint32_t outUbFactorD, uint32_t outUbFactorH, uint32_t outUbFactorW)
{
    return li.nIdx * tilingData->ubFactorN * tilingData->dOutDim * tilingData->hOutDim * tilingData->wOutDim +
           li.dIdx * outUbFactorD * tilingData->hOutDim * tilingData->wOutDim +
           li.hIdx * outUbFactorH * tilingData->wOutDim + li.wIdx * outUbFactorW;
}

/*
 * Expected start positions (without pad clamping) in the input tensor.
 * Both variants compute the same base positions; non-pad uses them directly,
 * pad uses them as the "expect" baseline before applying pad bounds.
 */
struct ExpectPositions {
    int64_t depthStart;
    int64_t rowStart;
    int64_t colStart;
};

template <typename TilingData>
__aicore__ inline ExpectPositions Pool3DComputeExpectPositions(const LoopIndices& li, const TilingData*, uint32_t sD,
                                                               uint32_t sH, uint32_t sW, uint32_t outUbFactorD,
                                                               uint32_t outUbFactorH, uint32_t outUbFactorW)
{
    ExpectPositions pos;
    pos.depthStart = li.dIdx * sD * outUbFactorD;
    pos.rowStart = li.hIdx * sH * outUbFactorH;
    pos.colStart = li.wIdx * sW * outUbFactorW;
    return pos;
}

} // namespace Pool3D

#endif // POOL_3D_BASE_COMPUTE_COMMON_H_
