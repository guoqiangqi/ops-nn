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
 * \file macaq_w4a4_entry.hpp
 * \brief Host-side entry points, parameterised on grouped-ness.
 *
 * A template rather than a pair of extern "C" blocks: the dense and grouped
 * ops share one extension, so each entry may exist only once per (kGrouped)
 * and must have vague linkage. Instantiating with a different kGrouped gives
 * distinct mangled names, which is what lets the two ops coexist.
 */
#ifndef MACAQ_COMMON_MACAQ_W4A4_ENTRY_HPP
#define MACAQ_COMMON_MACAQ_W4A4_ENTRY_HPP

#include <utility>

#include "experimental/matmul/common/macaq/macaq_w4a4_kernel_impl.hpp"
#include "experimental/matmul/common/macaq/macaq_shapes.hpp"

namespace ascend_ops {
namespace MacaqCommon {

// kGrouped selects one weight matrix per expert (read through an expert map)
// over a single weight matrix for every row; kGroupTile is the M tile the
// grouped build pads each expert run up to.
template <bool kGrouped, unsigned kGroupTile = kGroupedTileDefault>
struct MacaqW4a4Entry {
    // K and N are compile-time, so one binary serves only the shapes it was built
    // for. Fold over MACAQ_SHAPES and launch the instantiation whose (K, N) match;
    // an unlisted shape falls through and the host reports it rather than writing
    // a stale buffer back.
    template <std::size_t... Is>
    static bool Dispatch(std::index_sequence<Is...>, uint32_t blockDim, void* stream, uint8_t* a_gm,
                         uint8_t* a_scale_gm, uint8_t* b_gm, uint8_t* b_scale_gm, uint8_t* out_gm, uint32_t m,
                         uint32_t k, uint32_t n, uint32_t slab_rows, uint8_t* x_gm, uint8_t* d_gm, uint8_t* expert_gm,
                         uint8_t* row_src_gm)
    {
        bool hit = false;
        ((k == MACAQ_SHAPES[Is].k && n == MACAQ_SHAPES[Is].n ?
              (hit = true, launchFused<MACAQ_SHAPES[Is].k, MACAQ_SHAPES[Is].n, kGrouped, kGroupTile>(
                               blockDim, stream, a_gm, a_scale_gm, b_gm, b_scale_gm, out_gm, m, k, n, slab_rows, x_gm,
                               d_gm, expert_gm, row_src_gm)) :
              (void)0),
         ...);
        return hit;
    }

    static bool Call(uint32_t blockDim, void* stream, uint8_t* a_gm, uint8_t* a_scale_gm, uint8_t* b_gm,
                     uint8_t* b_scale_gm, uint8_t* out_gm, uint32_t m, uint32_t k, uint32_t n, uint32_t slab_rows,
                     uint8_t* x_gm, uint8_t* d_gm, uint8_t* expert_gm, uint8_t* row_src_gm)
    {
        return Dispatch(std::make_index_sequence<MACAQ_SHAPE_COUNT>{}, blockDim, stream, a_gm, a_scale_gm, b_gm,
                        b_scale_gm, out_gm, m, k, n, slab_rows, x_gm, d_gm, expert_gm, row_src_gm);
    }

    static uint32_t MTile() { return TILE_M_MIN; }
    static uint32_t MRound(uint32_t m) { return pickMRound(m); }
    static uint32_t NTile() { return TILE_N; }
    static uint32_t MMax() { return TEST_M_MAX; }
    // Cube cores to launch on, fixed at build time. A barrier needs every block
    // resident, so this is a cap and not a hint.
    static uint32_t Blocks() { return TARGET_BLOCKS; }

    /* Everything below answers FOR A SHAPE, by folding over the same table the
     * launcher folds over.
     *
     * They used to answer for TEST_K/TEST_N, which are the build defaults
     * (512/512) and not any shape this binary actually serves. MTileFor is the
     * one that bites: the host plans the row slab against its answer, and
     * launchFused rejects a slab that is not a whole number of the tile the
     * KERNEL picked -- by returning quietly, which hands the caller an
     * untouched output buffer rather than an error.
     */
    template <std::size_t... Is>
    static uint32_t MTileForImpl(std::index_sequence<Is...>, uint32_t m, uint32_t k, uint32_t n)
    {
        uint32_t tile = 0u;
        ((k == MACAQ_SHAPES[Is].k && n == MACAQ_SHAPES[Is].n ?
              (tile = pickMTile<MACAQ_SHAPES[Is].n, kGrouped, kGroupTile>(m)) :
              0u),
         ...);
        return tile;
    }
    // 0 means "no instantiation for this (k, n)"; the caller must reject it.
    static uint32_t MTileFor(uint32_t m, uint32_t k, uint32_t n)
    {
        return MTileForImpl(std::make_index_sequence<MACAQ_SHAPE_COUNT>{}, m, k, n);
    }

    template <std::size_t... Is>
    static uint32_t RowsForImpl(std::index_sequence<Is...>, uint32_t k)
    {
        uint32_t rows = 0u;
        ((k == MACAQ_SHAPES[Is].k ? (rows = RowsFor<MACAQ_SHAPES[Is].k>::value) : 0u), ...);
        return rows;
    }
    // Rows of repeated D the kernel reads as one tile. Several shapes share a K
    // and agree on this, so folding over the whole table is safe.
    static uint32_t RowsForK(uint32_t k) { return RowsForImpl(std::make_index_sequence<MACAQ_SHAPE_COUNT>{}, k); }

    /* Rows per expert a grouped caller must round each run up to.
     *
     * Two tilings walk the same rows -- the cube takes the M tile, the quantizer
     * takes RowsFor<K> -- and NEITHER may straddle two experts: the cube would
     * read the wrong B, the quantizer the wrong D. So a run must be a whole
     * number of both, i.e. their LCM. Padding to the cube tile alone looks right
     * and is wrong: the rows in the quantizer tile's overhang silently get their
     * neighbour's diagonal, and the answer comes out merely plausible -- measured
     * at 0.29 relative error where correct alignment gives 0.032.
     */
    static uint32_t GroupAlign(uint32_t k)
    {
        uint32_t a = kGrouped ? kGroupTile : TILE_M_MIN;
        uint32_t b = RowsForK(k);
        if (b == 0u)
            return 0u;
        const uint32_t product = a * b;
        while (b) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a ? product / a : TILE_M_MIN;
    }

    /* The combine. Shares this .so because it shares the shape: N is the down
     * projection's N, which is the model's hidden size. out must be (tokens, N);
     * it is written, not accumulated, so it needs no pre-zeroing. */
    static void Combine(uint32_t blockDim, void* stream, uint8_t* y_gm, uint8_t* out_gm, uint8_t* slot_gm,
                        uint8_t* w_gm, uint32_t tokens, uint32_t top_k)
    {
        if (blockDim == 0u || tokens == 0u || top_k == 0u)
            return;
        if (y_gm == nullptr || out_gm == nullptr || slot_gm == nullptr || w_gm == nullptr)
            return;
        macaq_moe_combine<TEST_N><<<blockDim, nullptr, stream>>>(y_gm, out_gm, slot_gm, w_gm, tokens, top_k);
    }
};

} // namespace MacaqCommon
} // namespace ascend_ops

#endif // MACAQ_COMMON_MACAQ_W4A4_ENTRY_HPP
