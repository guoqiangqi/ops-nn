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
 * \file l2_normalize_tiling_data.h
 * \brief L2Normalize arch35 (Ascend950) plain tiling-data structs (DESIGN.md §3.3).
 *
 * The two paradigm partitions (spec op.paradigm_groups, switch = axis) carry
 * different tiling-data structs, so no single struct is registered
 * (kernel entry uses REGISTER_NONE_TILING + GET_TILING_DATA_WITH_STRUCT):
 *   - L2NormalizeElewiseTilingData : partition A, axis == [] (flattened 1D elementwise)
 *   - L2NormalizeReductionTilingData : partition B, axis non-empty (AR/ARA/MULTI_SEG/EMPTY)
 * Both are plain C++ structs: the host writes raw bytes (context->GetTilingData<T>() /
 * memcpy into GetRawTilingData) and the kernel reads them back via
 * GET_TILING_DATA_WITH_STRUCT (memcpy-paired semantics).
 *
 * No hardcoded core-count / UB-size literals: every tile/alignment field is derived
 * at runtime by the host tiling from PlatformAscendC (GetCoreNumAiv / GetCoreMemSize).
 */

#ifndef _L2_NORMALIZE_TILING_DATA_H_
#define _L2_NORMALIZE_TILING_DATA_H_

#include <cstdint>

// ---------------------------------------------------------------------------
// Partition A: axis == [] -> ELEWISE (flattened 1D, y = x / sqrt(max(x*x, eps)))
// ---------------------------------------------------------------------------
struct L2NormalizeElewiseTilingData {
    float eps = 0.0f;                // spec attribute passed through verbatim (no range check)
    int32_t usedCoreNum = 0;         // cores actually used (kernel core-crop bound)
    int64_t totalNum = 0;            // flattened element count dim0 = prod(shape)
    int64_t blockFormer = 0;         // base elements per core block (512-element aligned)
    int64_t blockNum = 0;            // virtual block count
    int64_t blockTail = 0;           // tail-block element count (< blockFormer possible)
    int64_t ubFormer = 0;            // UB tile size in elements (256B down-aligned)
    int64_t ubLoopOfFormerBlock = 0; // full-tile loop count of a former block
    int64_t ubTailOfFormerBlock = 0; // tail size of a former block
    int64_t ubLoopOfTailBlock = 0;   // full-tile loop count of the tail block
    int64_t ubTailOfTailBlock = 0;   // tail size of the tail block
};

// ---------------------------------------------------------------------------
// Partition B: axis non-empty -> AR_FULLLOAD / AR_SPLIT_D / ARA_STRIDED /
//              MULTI_SEG (+ EMPTY fallback, which only fills eps/usedCoreNum)
// ---------------------------------------------------------------------------
struct L2NormalizeReductionTilingData {
    // -- common --
    float eps = 0.0f;          // spec attribute passed through verbatim (no range check)
    int32_t usedCoreNum = 0;   // cores actually used (kernel core-crop bound)
    uint64_t shape[9] = {0};   // collapsed A/R alternating dim sequence (<= 9 slots)
    uint64_t strides[9] = {0}; // element strides of the collapsed sequence
    uint32_t segCount = 0;     // R-segment count (1 = single segment; >= 2 -> MULTI_SEG)
    // -- single-segment decomposition [A1, R, A0] --
    uint64_t a1Size = 0; // outermost A product (rows for the AR path)
    uint64_t rSize = 0;  // single R-segment length
    uint64_t a0Size = 0; // A product right of R (AR path == 1; ARA path > 1)
    // -- multi-core work split --
    uint64_t tilesTotal = 0;    // total work units (AR: rows; ARA: a1Size * a0Outer)
    uint64_t blockFactor = 0;   // work units per (non-tail) core
    uint64_t tailCoreTiles = 0; // work units of the tail core
    // -- AR family (AR_FULLLOAD / AR_SPLIT_D) --
    uint64_t colsAlign2VL = 0;  // AR row stride: rSize aligned up to 2VL (fp32 128 elems)
    uint64_t ubFactorN = 0;     // rows per resident batch (FULLLOAD: UB-derived; SPLIT_D: 1)
    uint64_t numChunks = 0;     // column chunks per row (FULLLOAD fixed 1)
    uint64_t chunkCols = 0;     // chunk size in elements (FULLLOAD == rSize)
    uint64_t lastChunkSize = 0; // valid elements of the tail chunk
    // -- ARA family (ARA_STRIDED / MULTI_SEG innermost segment) --
    int64_t tileA0Len = 0;    // A0-direction tile columns (min of three constraints)
    uint64_t alignedCols = 0; // tileA0Len aligned up to the dtype 32B block (fp32 8 / fp16 16 elems);
                              // slot-layout alignment granularity as well (issue multi-seg-acc-alignment)
    uint64_t a0Outer = 0;     // A0 tile count = ceil(a0Size / tileA0Len)
    uint64_t rChunkMax = 0;   // host-derived per-batch R row bound (two-step formula)
    uint64_t rChunk = 0;      // actual rows per batch = min(rSize, rChunkMax)
    // -- MULTI_SEG family (segCount >= 2; populated by the MULTI_SEG branch only) --
    // Adopted from probe_multi_seg (issue_20260903_multi-seg-acc-alignment_01.md): the
    // segment partial accumulator uses a 32B-granularity padded physical layout, so every
    // merge / denominator load starts at a slot that is a multiple of 8 fp32 (= 32B),
    // satisfying the DAV_3510 RV_VLD/RV_VST 32B address-alignment hard constraint.
    uint32_t dimCount = 0;        // collapsed dim count after the R-leading A[1] prepend (dim0 = group A)
    uint32_t endsWithA = 0;       // 1: last dim is A (innermost segment = ARA tile [R, A0]);
                                  // 0: ends with R (innermost segment = AR block [A0, R])
    uint64_t accTotal = 0;        // accumulator logical elements (A product right of the first R segment)
    uint64_t alignedAcc = 0;      // accumulator physical slots (32B-padded layout; accBuf/denBuf width)
    uint64_t accStrides[9] = {0}; // even dims (>= 2) strides in the padded accumulator layout
};

#endif // _L2_NORMALIZE_TILING_DATA_H_
