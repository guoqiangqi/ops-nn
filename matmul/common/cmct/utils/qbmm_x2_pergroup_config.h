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

// No-bias M128 experiment: use one complete-M FP16 UB input slot instead of
// two at-most-64-row slots. Vector then casts/adds the whole M tile in one
// call. M<=64 and every bias case retain the established two-slot backend.
#ifndef QBMM_X2_PERGROUP_SINGLE_UB_M128
#define QBMM_X2_PERGROUP_SINGLE_UB_M128 1
#endif
#if (QBMM_X2_PERGROUP_SINGLE_UB_M128 != 0) && (QBMM_X2_PERGROUP_SINGLE_UB_M128 != 1)
#error "QBMM_X2_PERGROUP_SINGLE_UB_M128 must be 0 or 1"
#endif

// Profiling only: preserve the host tiling/scheduler and Vector workload,
// but omit AIC construction/work, DMA and Cube/Vector handshakes. UB inputs
// are initialized once per active core. No valid GM output is produced.
#ifndef QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
#define QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY 0
#endif
#if (QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY != 0) && (QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY != 1)
#error "QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY must be 0 or 1"
#endif

// Profiling only: 0 removes Vector arithmetic but preserves AIC/FixPipe,
// Cube/Vector handshakes, UB layout and bias DMA. Final output traffic is
// controlled independently by PROFILE_AIV_MTE3. Output values are undefined
// at 0; disable accuracy checks. Set 1 to restore.
#ifndef QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
#define QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE 0
#endif
#if (QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE != 0) && (QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE != 1)
#error "QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE must be 0 or 1"
#endif
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY && !QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
#error "Vector-only profiling requires QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE=1"
#endif

// Profiling only: controls the final UB -> GM output transfer issued by MTE3.
// Keep this independent from PROFILE_VECTOR_COMPUTE so Vector arithmetic and
// output-store traffic can be measured separately. Output is undefined at 0;
// disable accuracy checks. Set 1 to restore the complete output path.
#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_MTE3
#define QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 0
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 must be 0 or 1"
#endif

// Profiling only: remove the direct FIX<->V (or its MTE2 relay) UB-ring
// handshakes while preserving every AIC-internal L1/L0/L0C event. This exposes
// the AIC/FixPipe upper bound without CV backpressure. The shared UB slot is no
// longer protected, so output is undefined and Vector arithmetic must remain
// disabled. Set to 0 before accuracy or end-to-end performance validation.
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC
#define QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC 1
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC must be 0 or 1"
#endif
#if QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC && QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE
#error "AIC no-CV-sync profiling requires QBMM_X2_PERGROUP_PROFILE_VECTOR_COMPUTE=0"
#endif

// Profiling only: remove individual AIC payloads while preserving the
// established event/credit protocol. This permits stage-only and pairwise
// measurements without changing the scheduler. Numerical output is invalid
// whenever any payload switch is 0; disable accuracy checks.
//
// MTE2_A/B/Scale inherit MTE2, and MTE2/MTE1/MMAD inherit AIC_WORK unless
// explicitly overridden by -D. FixPipe remains disabled by default for the
// current no-FixPipe experiment; set it to 1 to restore the complete path.
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#define QBMM_X2_PERGROUP_PROFILE_AIC_WORK 1
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MMAD
#define QBMM_X2_PERGROUP_PROFILE_AIC_MMAD QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE
#define QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE 0
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_WORK != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_WORK != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_WORK must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_MMAD != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MMAD != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MMAD must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE != 0) && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE must be 0 or 1"
#endif

// Pipeline L1->L0 MTE1 for the next K slice with MMAD of the current slice.
// The two physical L0A/L0B halves remain unchanged; only issue/wait order is
// changed. SPLIT_SINGLE_BLOCK creates two K slices when G/baseK would otherwise
// leave only one slice and therefore no opportunity for overlap.
#ifndef QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE
#define QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE 0
#endif
#ifndef QBMM_X2_PERGROUP_MTE1_SPLIT_SINGLE_BLOCK
#define QBMM_X2_PERGROUP_MTE1_SPLIT_SINGLE_BLOCK 0
#endif
#if (QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE != 0) && \
    (QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE != 1)
#error "QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_MTE1_SPLIT_SINGLE_BLOCK != 0) && \
    (QBMM_X2_PERGROUP_MTE1_SPLIT_SINGLE_BLOCK != 1)
#error "QBMM_X2_PERGROUP_MTE1_SPLIT_SINGLE_BLOCK must be 0 or 1"
#endif

// Kernel-only experiments; retain the host's complete-K L1 allocation.
// Segment B (not the resident A) when one L1 window covers all quant groups.
// B-full-load mode keeps its existing resident-B path.
#ifndef QBMM_X2_PERGROUP_MTE2_SEGMENTED
#define QBMM_X2_PERGROUP_MTE2_SEGMENTED 0
#endif
#ifndef QBMM_X2_PERGROUP_MTE2_BASEK_COUNT
#define QBMM_X2_PERGROUP_MTE2_BASEK_COUNT 4
#endif

// Continue the input/Scale window phase across tiles instead of restarting
// every tile at buffer 0. Does not prefetch an entire subsequent tile.
#ifndef QBMM_X2_PERGROUP_TILE_PINGPONG
#define QBMM_X2_PERGROUP_TILE_PINGPONG 0
#endif

// Keep the default A/B MTE2 schedule aligned with the per-channel kernel:
// copy one current L1 span, wait for it, then run MTE1/MMAD. The multi-group
// L1 window path issues a subsequent A/B window early and is retained only as
// an opt-in experiment.
#ifndef QBMM_X2_PERGROUP_MULTI_GROUP_L1
#define QBMM_X2_PERGROUP_MULTI_GROUP_L1 0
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
#if (QBMM_X2_PERGROUP_MULTI_GROUP_L1 != 0) && (QBMM_X2_PERGROUP_MULTI_GROUP_L1 != 1)
#error "QBMM_X2_PERGROUP_MULTI_GROUP_L1 must be 0 or 1"
#endif

// Kernel-only A/B switch. 5102 supports direct FIX<->V events; other targets
// keep the existing MTE2 relay. Does not change data movement or host tiling.
#ifndef QBMM_X2_PERGROUP_DIRECT_FIX_V
#define QBMM_X2_PERGROUP_DIRECT_FIX_V 1
#endif
#if (QBMM_X2_PERGROUP_DIRECT_FIX_V != 0) && (QBMM_X2_PERGROUP_DIRECT_FIX_V != 1)
#error "QBMM_X2_PERGROUP_DIRECT_FIX_V must be 0 or 1"
#endif

// Use one 128-row L0 MMAD tile when the scheduled M tile exceeds 64 rows.
// The no-bias single-UB path emits one complete-M FixPipe message; the legacy
// path splits it as ceil(M/2) + floor(M/2) across two at-most-64-row messages.
#ifndef QBMM_X2_PERGROUP_L0_M128
#define QBMM_X2_PERGROUP_L0_M128 1
#endif
#if (QBMM_X2_PERGROUP_L0_M128 != 0) && (QBMM_X2_PERGROUP_L0_M128 != 1)
#error "QBMM_X2_PERGROUP_L0_M128 must be 0 or 1"
#endif

// The explicit FIX_M/M_FIX ownership protocol allows the two 128 KiB C1
// halves to alternate even when one logical M tile is emitted as two 64-row
// FixPipe messages. Disable only for A/B performance comparison.
#ifndef QBMM_X2_PERGROUP_L0C_M128_PINGPONG
#define QBMM_X2_PERGROUP_L0C_M128_PINGPONG 1
#endif
#if (QBMM_X2_PERGROUP_L0C_M128_PINGPONG != 0) && \
    (QBMM_X2_PERGROUP_L0C_M128_PINGPONG != 1)
#error "QBMM_X2_PERGROUP_L0C_M128_PINGPONG must be 0 or 1"
#endif

// Single-UB M128 experiment: keep up to two completed MMAD groups resident in
// the two L0C halves. FixPipe consumes them in order while MMAD refills the
// just-released half. Set to 0 to restore the one-group look-ahead scheduler.
#ifndef QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING
#define QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING 1
#endif
#if (QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING != 0) && \
    (QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING != 1)
#error "QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING must be 0 or 1"
#endif

// Single-UB rolling scheduler A/B switch. 1 issues V(g - 1) before entering
// Compute(g + 1), whose first MMAD may wait for the same C1 half to be released.
// 0 restores the two-MMAD-prefill order for isolated performance comparison.
#ifndef QBMM_X2_PERGROUP_SINGLE_UB_EARLY_CONSUME
#define QBMM_X2_PERGROUP_SINGLE_UB_EARLY_CONSUME 1
#endif
#if (QBMM_X2_PERGROUP_SINGLE_UB_EARLY_CONSUME != 0) && \
    (QBMM_X2_PERGROUP_SINGLE_UB_EARLY_CONSUME != 1)
#error "QBMM_X2_PERGROUP_SINGLE_UB_EARLY_CONSUME must be 0 or 1"
#endif

// Coalesce every quant-group Scale row only when the MN tile covers the full
// physical N row, the merged transfer is large enough to amortize MTE2 setup,
// and doing so preserves the baseline A/B input-buffer count. Disable to
// force the window-coupled baseline.
#ifndef QBMM_X2_PERGROUP_SCALE_ALL_GROUPS
#define QBMM_X2_PERGROUP_SCALE_ALL_GROUPS 1
#endif
#if (QBMM_X2_PERGROUP_SCALE_ALL_GROUPS != 0) && \
    (QBMM_X2_PERGROUP_SCALE_ALL_GROUPS != 1)
#error "QBMM_X2_PERGROUP_SCALE_ALL_GROUPS must be 0 or 1"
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
