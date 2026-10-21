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

// 0: original per-output-tile A loading and N-fast linear scheduling.
// 1: automatically select A8W4 A-full-load reuse when batch/layout/L1 permit;
//    otherwise retain the original full-K or group-streaming path.
// Rebuild BOTH host tiling and kernel after changing this switch.
// A is loaded once per core's fixed M tile; B and scales retain two full-K
// windows. MTE2_SEGMENTED/BASEK_COUNT still control B's transfer granularity.
#ifndef QBMM_X2_PERGROUP_A_FULL_LOAD
#define QBMM_X2_PERGROUP_A_FULL_LOAD 1
#endif

#if (QBMM_X2_PERGROUP_A_FULL_LOAD != 0) && (QBMM_X2_PERGROUP_A_FULL_LOAD != 1)
#error "QBMM_X2_PERGROUP_A_FULL_LOAD must be 0 or 1"
#endif

// 0: return a direct-UB ring slot only after the complete Vector Cast/Add.
// 1: return it as soon as Cast has finished reading the FP16 group result;
//    the following FP32 Add can then overlap Cube/FixPipe work for later groups.
#ifndef QBMM_X2_PERGROUP_EARLY_RING_RELEASE
#define QBMM_X2_PERGROUP_EARLY_RING_RELEASE 1
#endif

// 0: wait for every FP32 group Add before returning to the producer.
// 1: after Cast returns the FP16 ring slot, leave Add in flight while the
//    next group's MTE2/MMAD/FixPipe work is issued. Drain Add after that
//    group becomes ready and before the next MTE2 -> Vector ready relay.
// This switch is independent from the AIC MTE2 segmentation experiments.
#ifndef QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT
#define QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT 1
#endif

// 0: reuse ring slot 0 for output and wait for every MTE3 store in StoreTile.
// 1: reserve one independent FP16 output tile and defer the MTE3 completion
//    wait until that output tile is reused, overlapping store(i) with tile(i+1).
// Host tiling includes the additional two UB bytes per A8W4 output element.
#ifndef QBMM_X2_PERGROUP_ASYNC_STORE
#define QBMM_X2_PERGROUP_ASYNC_STORE 1
#endif

// 0: produce and consume one quant group at a time.
// 1: whenever at least two groups and two L0C buffers are available, keep a
//    rolling two-group producer window over the existing L0C/UB ring slots.
//    Consume the oldest slot, immediately reuse it for group+2, and preserve
//    the original Vector accumulation order without changing the UB layout.
#ifndef QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
#define QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE 1
#endif

// Compile-time profiling switches. They remove stage payloads while retaining
// the original event/credit protocol, so the resulting kernel can be used to
// estimate the exposed cost of each pipeline stage. Numerical output is not
// valid when any PROFILE switch is disabled.
//
// Child switches inherit their parent unless explicitly overridden with -D.
// For example:
//   -DQBMM_X2_PERGROUP_PROFILE_AIC_MTE2=0
// disables A/B/Scale GM->L1 payloads together, while:
//   -DQBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B=0
// removes only B GM->L1 payloads.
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
#define QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#define QBMM_X2_PERGROUP_PROFILE_AIV_WORK 1
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_CAST
#define QBMM_X2_PERGROUP_PROFILE_AIV_CAST QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_ADD
#define QBMM_X2_PERGROUP_PROFILE_AIV_ADD QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_BIAS
#define QBMM_X2_PERGROUP_PROFILE_AIV_BIAS QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST
#define QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#endif

#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_MTE3
#define QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#endif

// Diagnostic only: remove both ends of the Cube/Vector ring handshake.
// Keep the existing group schedule and all local L0C/Scale/input events.
// 0: baseline with handshake; 1: no handshake, output is invalid.
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC
#define QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC 0
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC must be 0 or 1"
#endif

#if QBMM_X2_PERGROUP_PROFILE_AIC_NO_CV_SYNC && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE || QBMM_X2_PERGROUP_PROFILE_AIV_WORK || \
     QBMM_X2_PERGROUP_PROFILE_AIV_CAST || QBMM_X2_PERGROUP_PROFILE_AIV_ADD || \
     QBMM_X2_PERGROUP_PROFILE_AIV_BIAS || QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST || \
     QBMM_X2_PERGROUP_PROFILE_AIV_MTE3)
#error "NO_CV_SYNC requires FixPipe and all AIV payload switches to be 0"
#endif

#if (QBMM_X2_PERGROUP_EARLY_RING_RELEASE != 0) && (QBMM_X2_PERGROUP_EARLY_RING_RELEASE != 1)
#error "QBMM_X2_PERGROUP_EARLY_RING_RELEASE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT != 0) && (QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT != 1)
#error "QBMM_X2_PERGROUP_DEFER_AIV_ADD_WAIT must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_ASYNC_STORE != 0) && (QBMM_X2_PERGROUP_ASYNC_STORE != 1)
#error "QBMM_X2_PERGROUP_ASYNC_STORE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE != 0) && (QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE != 1)
#error "QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_WORK != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_WORK != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_WORK must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_MMAD != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_MMAD != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_MMAD must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE != 0) && (QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_WORK != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_WORK != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_WORK must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_CAST != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_CAST != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_CAST must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_ADD != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_ADD != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_ADD must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_BIAS != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_BIAS != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_BIAS must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_OUTPUT_CAST must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 != 0) && (QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 != 1)
#error "QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 must be 0 or 1"
#endif
