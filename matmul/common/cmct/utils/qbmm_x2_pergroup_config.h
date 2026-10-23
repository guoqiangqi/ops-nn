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
