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
 * \file qbmm_x2_pergroup_config.h
 * \brief Host/device shared switches; deliberately independent of AscendC device headers.
 */
#pragma once

// Kernel-only experiments; retain the host's complete-K L1 allocation.
// Segment B (not the resident A) when one L1 window covers all quant groups.
// B-full-load mode keeps its existing resident-B path.
#ifndef QBMM_X2_PERGROUP_MTE2_SEGMENTED
#define QBMM_X2_PERGROUP_MTE2_SEGMENTED 1
#endif
#ifndef QBMM_X2_PERGROUP_MTE2_BASEK_COUNT
#define QBMM_X2_PERGROUP_MTE2_BASEK_COUNT 4
#endif

// Continue the input/Scale window phase across tiles instead of restarting
// every tile at buffer 0. Does not prefetch an entire subsequent tile.
#ifndef QBMM_X2_PERGROUP_TILE_PINGPONG
#define QBMM_X2_PERGROUP_TILE_PINGPONG 1
#endif

#if (QBMM_X2_PERGROUP_MTE2_SEGMENTED != 0) && (QBMM_X2_PERGROUP_MTE2_SEGMENTED != 1)
#error "QBMM_X2_PERGROUP_MTE2_SEGMENTED must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_MTE2_BASEK_COUNT != 1) && (QBMM_X2_PERGROUP_MTE2_BASEK_COUNT != 2) && \
    (QBMM_X2_PERGROUP_MTE2_BASEK_COUNT != 4)
#error "QBMM_X2_PERGROUP_MTE2_BASEK_COUNT must be 1, 2 or 4"
#endif
#if (QBMM_X2_PERGROUP_TILE_PINGPONG != 0) && (QBMM_X2_PERGROUP_TILE_PINGPONG != 1)
#error "QBMM_X2_PERGROUP_TILE_PINGPONG must be 0 or 1"
#endif

// Kernel-only A/B switch. 5102 supports direct FIX<->V events; other targets
// keep the existing MTE2 relay. Does not change data movement or host tiling.
#ifndef QBMM_X2_PERGROUP_DIRECT_FIX_V
#define QBMM_X2_PERGROUP_DIRECT_FIX_V 1
#endif
#if (QBMM_X2_PERGROUP_DIRECT_FIX_V != 0) && (QBMM_X2_PERGROUP_DIRECT_FIX_V != 1)
#error "QBMM_X2_PERGROUP_DIRECT_FIX_V must be 0 or 1"
#endif

// Use one 128-row L0 MMAD tile when the scheduled M tile exceeds 64 rows,
// then split the L0C result into at most two 64-row FixPipe messages. This
// keeps Vector's per-message footprint bounded while reducing repeated B
// L1->L0 loads and MMAD issue overhead.
#ifndef QBMM_X2_PERGROUP_L0_M128
#define QBMM_X2_PERGROUP_L0_M128 1
#endif
#if (QBMM_X2_PERGROUP_L0_M128 != 0) && (QBMM_X2_PERGROUP_L0_M128 != 1)
#error "QBMM_X2_PERGROUP_L0_M128 must be 0 or 1"
#endif

// Hang-localization only: keep the 128-row MMAD/L0 path, but FixPipe and
// consume only its first 64 rows. The output is intentionally incomplete.
// 1: isolate M128 MMAD/L0 from the second FixPipe/slot-1 chain.
// 0: execute both 64-row slices and produce the complete result.
#ifndef QBMM_X2_PERGROUP_DEBUG_M128_FIRST_SLICE_ONLY
#define QBMM_X2_PERGROUP_DEBUG_M128_FIRST_SLICE_ONLY 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_M128_FIRST_SLICE_ONLY != 0) && \
    (QBMM_X2_PERGROUP_DEBUG_M128_FIRST_SLICE_ONLY != 1)
#error "QBMM_X2_PERGROUP_DEBUG_M128_FIRST_SLICE_ONLY must be 0 or 1"
#endif

// Strong path-hit check used together with FIRST_SLICE_ONLY. Drain the
// produced UB message and return its credit without touching accumulation.
// A run that reaches this path must fail precision but must not deadlock.
#ifndef QBMM_X2_PERGROUP_DEBUG_M128_DRAIN_ONLY
#define QBMM_X2_PERGROUP_DEBUG_M128_DRAIN_ONLY 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_M128_DRAIN_ONLY != 0) && \
    (QBMM_X2_PERGROUP_DEBUG_M128_DRAIN_ONLY != 1)
#error "QBMM_X2_PERGROUP_DEBUG_M128_DRAIN_ONLY must be 0 or 1"
#endif

// Second localization stage: preserve M128 MMAD, M/FIX fences, Scale
// ownership and FIX/V credits, but suppress the actual M128 FixPipe command.
// M<=64 keeps executing FixPipe so the established path remains untouched.
#ifndef QBMM_X2_PERGROUP_DEBUG_M128_SKIP_FIXPIPE
#define QBMM_X2_PERGROUP_DEBUG_M128_SKIP_FIXPIPE 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_M128_SKIP_FIXPIPE != 0) && \
    (QBMM_X2_PERGROUP_DEBUG_M128_SKIP_FIXPIPE != 1)
#error "QBMM_X2_PERGROUP_DEBUG_M128_SKIP_FIXPIPE must be 0 or 1"
#endif

// Third localization stage: preserve the MTE2/MTE1 input pipeline, L0A/L0B
// loads and all M/FIX/V event traffic, but suppress the actual M128 MMAD.
// M<=64 keeps executing MMAD so the established path remains untouched.
#ifndef QBMM_X2_PERGROUP_DEBUG_M128_SKIP_MMAD
#define QBMM_X2_PERGROUP_DEBUG_M128_SKIP_MMAD 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_M128_SKIP_MMAD != 0) && \
    (QBMM_X2_PERGROUP_DEBUG_M128_SKIP_MMAD != 1)
#error "QBMM_X2_PERGROUP_DEBUG_M128_SKIP_MMAD must be 0 or 1"
#endif

// Execute only the first M128 MMAD in every group. The diagnostic forces its
// UnitFlag to zero and skips FixPipe, so M->MTE1 is the only completion proof;
// this isolates the raw MMAD/L0 path from all M->FIX protocol traffic.
#ifndef QBMM_X2_PERGROUP_DEBUG_M128_FIRST_MMAD_ONLY
#define QBMM_X2_PERGROUP_DEBUG_M128_FIRST_MMAD_ONLY 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_M128_FIRST_MMAD_ONLY != 0) && \
    (QBMM_X2_PERGROUP_DEBUG_M128_FIRST_MMAD_ONLY != 1)
#error "QBMM_X2_PERGROUP_DEBUG_M128_FIRST_MMAD_ONLY must be 0 or 1"
#endif

// Legacy baseM-path experiment: fuse non-first-group FP16 Cast + FP32 Add in
// vector registers while keeping the established L0/FixPipe schedule intact.
// Set this switch to 0 to restore the separate Cast + Add implementation.
#ifndef QBMM_X2_PERGROUP_FUSED_CAST_ADD
#define QBMM_X2_PERGROUP_FUSED_CAST_ADD 1
#endif
#if (QBMM_X2_PERGROUP_FUSED_CAST_ADD != 0) && (QBMM_X2_PERGROUP_FUSED_CAST_ADD != 1)
#error "QBMM_X2_PERGROUP_FUSED_CAST_ADD must be 0 or 1"
#endif
// PR12350 scheduling: defer independent FP32 Add completion until the next
// Cast reuses castTmp or output consumes accumulation. Applies to the
// non-fused EARLY_RING_RELEASE path; fusion remains an independent A/B option.
#ifndef QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
#define QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT 1
#endif
#if (QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT != 0) && (QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT != 1)
#error "QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT must be 0 or 1"
#endif

// 0: return a direct-UB ring slot only after the complete Vector Cast/Add.
// 1: return it as soon as Cast has finished reading the FP16 group result;
//    the following FP32 Add can then overlap Cube/FixPipe work for later groups.
#ifndef QBMM_X2_PERGROUP_EARLY_RING_RELEASE
#define QBMM_X2_PERGROUP_EARLY_RING_RELEASE 1
#endif

// 0: reuse ring slot 0 for output and wait for every MTE3 store in StoreTile.
// 1: reserve one independent FP16 output tile and defer the MTE3 completion
//    wait until that output tile is reused, overlapping store(i) with tile(i+1).
// Host tiling includes the additional two UB bytes per output element.
#ifndef QBMM_X2_PERGROUP_ASYNC_STORE
#define QBMM_X2_PERGROUP_ASYNC_STORE 1
#endif

// 0: produce and consume one quant group at a time.
// 1: when two L0C/UB slots are available, keep a rolling two-group window.
//    MMAD(group) can then overlap FixPipe(group - 1) and AIV(group - 2).
#ifndef QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
#define QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE 1
#endif

#if (QBMM_X2_PERGROUP_EARLY_RING_RELEASE != 0) && (QBMM_X2_PERGROUP_EARLY_RING_RELEASE != 1)
#error "QBMM_X2_PERGROUP_EARLY_RING_RELEASE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_ASYNC_STORE != 0) && (QBMM_X2_PERGROUP_ASYNC_STORE != 1)
#error "QBMM_X2_PERGROUP_ASYNC_STORE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE != 0) && (QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE != 1)
#error "QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE must be 0 or 1"
#endif
