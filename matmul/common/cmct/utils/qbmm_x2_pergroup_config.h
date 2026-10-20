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

// Kernel-only L2 experiments on 5102: 0 keeps CACHE_MODE_DISABLE, 1 uses
// CACHE_MODE_NORMAL (a cache hint, not a residency guarantee).
// Start with weight caching alone; keep X1/scale unchanged for attribution.
// Recompile the kernel after changing these switches; tiling is unaffected.
#ifndef QBMM_X2_PERGROUP_X1_L2_CACHE
#define QBMM_X2_PERGROUP_X1_L2_CACHE 0
#endif
#ifndef QBMM_X2_PERGROUP_X2_L2_CACHE
#define QBMM_X2_PERGROUP_X2_L2_CACHE 1
#endif
#ifndef QBMM_X2_PERGROUP_SCALE_L2_CACHE
#define QBMM_X2_PERGROUP_SCALE_L2_CACHE 0
#endif

#if (QBMM_X2_PERGROUP_X1_L2_CACHE != 0) && (QBMM_X2_PERGROUP_X1_L2_CACHE != 1)
#error "QBMM_X2_PERGROUP_X1_L2_CACHE must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_X2_L2_CACHE != 0) && (QBMM_X2_PERGROUP_X2_L2_CACHE != 1)
#error "QBMM_X2_PERGROUP_X2_L2_CACHE must be 0 or 1"
#endif
#if (QBMM_X2_PERGROUP_SCALE_L2_CACHE != 0) && (QBMM_X2_PERGROUP_SCALE_L2_CACHE != 1)
#error "QBMM_X2_PERGROUP_SCALE_L2_CACHE must be 0 or 1"
#endif

// 0: original per-output-tile A loading and N-fast linear scheduling.
// 1: select A8W4/A8W8 A-full-load reuse when batch/layout/L1 permit;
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

// 0: reuse ring slot 0 for output and wait for every MTE3 store in StoreTile.
// 1: reserve one independent FP16 output tile and defer the MTE3 completion
//    wait until that output tile is reused, overlapping store(i) with tile(i+1).
// Host tiling includes the additional two UB bytes per output element.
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

#if (QBMM_X2_PERGROUP_EARLY_RING_RELEASE != 0) && (QBMM_X2_PERGROUP_EARLY_RING_RELEASE != 1)
#error "QBMM_X2_PERGROUP_EARLY_RING_RELEASE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_ASYNC_STORE != 0) && (QBMM_X2_PERGROUP_ASYNC_STORE != 1)
#error "QBMM_X2_PERGROUP_ASYNC_STORE must be 0 or 1"
#endif

#if (QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE != 0) && (QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE != 1)
#error "QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE must be 0 or 1"
#endif
