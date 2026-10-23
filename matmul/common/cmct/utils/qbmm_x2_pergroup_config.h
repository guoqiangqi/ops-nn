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

// Hang diagnosis, kernel-only. Active experiment A: stage 4 + B-prefetch wait.
// Restore stage 7 AND disable the B-prefetch probe for the complete operator.
// Cumulative stages: 0 = synchronization only, 1 = + A/B GM->L1,
// 2 = + Scale GM->L1, 3 = + L1->L0, 4 = + MMAD, 5 = + FixPipe,
// 6 = + Vector computation/bias load, 7 = + output GM store.
// Stages 0..6 do NOT produce a valid output. Check completion, not precision.
// Recompile/reinstall the kernel after changing a value; tiling is unchanged.
#ifndef QBMM_X2_PERGROUP_DEBUG_STAGE
#define QBMM_X2_PERGROUP_DEBUG_STAGE 4
#endif
#if (QBMM_X2_PERGROUP_DEBUG_STAGE < 0) || (QBMM_X2_PERGROUP_DEBUG_STAGE > 7)
#error "QBMM_X2_PERGROUP_DEBUG_STAGE must be between 0 and 7"
#endif

// Individual overrides are useful after the first failing stage is found.
// Do not enable consumers of disabled producers to judge correctness: their
// L1/L0/UB inputs may be uninitialized. Prefer the cumulative stages above.
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_WORK
#define QBMM_X2_PERGROUP_PROFILE_AIC_WORK 1
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_WORK
#define QBMM_X2_PERGROUP_PROFILE_AIV_WORK 1
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 \
    (QBMM_X2_PERGROUP_PROFILE_AIC_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 1)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B QBMM_X2_PERGROUP_PROFILE_AIC_MTE2
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2 && QBMM_X2_PERGROUP_DEBUG_STAGE >= 2)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
#define QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 \
    (QBMM_X2_PERGROUP_PROFILE_AIC_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 3)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_MMAD
#define QBMM_X2_PERGROUP_PROFILE_AIC_MMAD \
    (QBMM_X2_PERGROUP_PROFILE_AIC_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 4)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE
#define QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE \
    (QBMM_X2_PERGROUP_PROFILE_AIC_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 5)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_COMPUTE
#define QBMM_X2_PERGROUP_PROFILE_AIV_COMPUTE \
    (QBMM_X2_PERGROUP_PROFILE_AIV_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 6)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_MTE2
#define QBMM_X2_PERGROUP_PROFILE_AIV_MTE2 \
    (QBMM_X2_PERGROUP_PROFILE_AIV_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 6)
#endif
#ifndef QBMM_X2_PERGROUP_PROFILE_AIV_MTE3
#define QBMM_X2_PERGROUP_PROFILE_AIV_MTE3 \
    (QBMM_X2_PERGROUP_PROFILE_AIV_WORK && QBMM_X2_PERGROUP_DEBUG_STAGE >= 7)
#endif

// Keep explicit events when a payload is disabled. UnitFlag is an additional
// hardware handshake, so BOTH instructions must exist before enabling it.
#define QBMM_X2_PERGROUP_ENABLE_UNIT_FLAG \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MMAD && QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE)

// Stage-4 refinement: execute only the first N MMAD instructions on EACH
// core, counted across groups and output tiles. 0 keeps every MMAD enabled.
// All loads, event pairs, buffer phases and final drains remain unchanged.
// No downstream reader is allowed: skipped MMADs leave L0C uninitialized.
#ifndef QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT
#define QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT 0
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT < 0
#error "QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT must be non-negative"
#endif
// Stage-4 ordering probe: Scalar waits for each executed MMAD to finish.
// This adds a reserved M_S event; it does not replace any original event.
// 0 has no event allocation/instruction overhead. Never use 1 for timing.
#ifndef QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC
#define QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC != 0) && (QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC != 1)
#error "QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC must be 0 or 1"
#endif
// Narrower stage-4 probes. Test one bit at a time before combinations.
// 0x01: M_S only at kernel exit, before releasing events/resetting MM layout.
// 0x02: per-L0A/B-slot completion, waited just before that slot's next LoadData.
// 0x04: per-L0C-slot group completion, waited after LoadData submission and
//       before the first MMAD of that slot's next group.
// Slot probes drain their final pending markers on exit as well.
#ifndef QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK
#define QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK 0
#endif
#if (QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK < 0) || (QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK > 7)
#error "QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK must be between 0 and 7"
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK && QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC
#error "Disable DEBUG_MMAD_SCALAR_SYNC before testing DEBUG_MMAD_WAIT_MASK"
#endif
// Submission-site probes: fresh M_S Set/Wait drains all M work submitted so
// far, unlike WAIT_MASK's old per-slot markers. Test separately, then together.
#ifndef QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH
#define QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH 1
#endif
#ifndef QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD
#define QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD 0
#endif
#if ((QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH != 0) && \
     (QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH != 1)) || \
    ((QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD != 0) && \
     (QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD != 1))
#error "Submission-site debug switches must be 0 or 1"
#endif
#define QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC \
    (QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH || QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD)
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC && \
    (QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC || QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK)
#error "Disable SCALAR_SYNC and WAIT_MASK before testing submission-site probes"
#endif
#if (QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT > 0 || QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC || \
     QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK || QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC) && \
    (QBMM_X2_PERGROUP_DEBUG_STAGE != 4 || !QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A || \
     !QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B || !QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 || \
     !QBMM_X2_PERGROUP_PROFILE_AIC_MMAD || QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE || \
     QBMM_X2_PERGROUP_PROFILE_AIV_COMPUTE || QBMM_X2_PERGROUP_PROFILE_AIV_MTE2 || \
     QBMM_X2_PERGROUP_PROFILE_AIV_MTE3)
#error "MMAD diagnostics require stage 4, A/B loads and MMAD on, FixPipe/AIV off"
#endif

// Sync-only diagnosis: enable bit groups independently, including their
// initial credits, every Set/Wait and final drain. Alloc/Release still run.
// 0x01 L1/segments, 0x02 L0A/B, 0x04 L0C, 0x08 Scale,
// 0x10 FIX<->Vector ring, 0x20 AIV internal/bias/output events.
// 0x3f = all events (normal); 0 = no explicit events (sync-only control).
#ifndef QBMM_X2_PERGROUP_DEBUG_SYNC_MASK
#define QBMM_X2_PERGROUP_DEBUG_SYNC_MASK 0x3f
#endif
#if (QBMM_X2_PERGROUP_DEBUG_SYNC_MASK < 0) || (QBMM_X2_PERGROUP_DEBUG_SYNC_MASK > 0x3f)
#error "QBMM_X2_PERGROUP_DEBUG_SYNC_MASK must be between 0 and 0x3f"
#endif
#if QBMM_X2_PERGROUP_DEBUG_SYNC_MASK != 0x3f && \
    (QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A || QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B || \
     QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE || QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 || \
     QBMM_X2_PERGROUP_PROFILE_AIC_MMAD || QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE || \
     QBMM_X2_PERGROUP_PROFILE_AIV_COMPUTE || QBMM_X2_PERGROUP_PROFILE_AIV_MTE2 || \
     QBMM_X2_PERGROUP_PROFILE_AIV_MTE3)
#error "Partial sync masking requires ALL computation and data movement to be disabled"
#endif

// Kernel-only experiments; retain the host's complete-K L1 allocation.
// Segment B (not the resident A) when one L1 window covers all quant groups.
// B-full-load mode keeps its existing resident-B path.
#ifndef QBMM_X2_PERGROUP_MTE2_SEGMENTED
#define QBMM_X2_PERGROUP_MTE2_SEGMENTED 1
#endif
#ifndef QBMM_X2_PERGROUP_MTE2_BASEK_COUNT
#define QBMM_X2_PERGROUP_MTE2_BASEK_COUNT 4
#endif
#if QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH && !QBMM_X2_PERGROUP_MTE2_SEGMENTED
#error "B-prefetch probe requires MTE2_SEGMENTED=1 and a runtime segmented-B path"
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

// Kernel-only experiment: fuse non-first-group FP16 Cast + FP32 Add in
// vector registers. Keep the original UB budget for a controlled comparison.
#ifndef QBMM_X2_PERGROUP_FUSED_CAST_ADD
#define QBMM_X2_PERGROUP_FUSED_CAST_ADD 0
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
