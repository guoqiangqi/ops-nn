/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// inplace_apply_adam_with_amsgrad_package/op_kernel/arch35/inplace_apply_adam_with_amsgrad_tiling_data.h
// =============================================================================
//
// ROLE: Tiling data structures shared between host-side tiling and device-side
//   kernel for the InplaceApplyAdamWithAmsgrad operator on arch35 (Ascend 950).
//   Implemented per docs/InplaceApplyAdamWithAmsgrad/DESIGN.md §7「TilingData
//   汇总结构体」(Broadcast paradigm tiling_data.h.templ with OP / MAX_INPUTS /
//   MAX_OUTPUTS / PHYS_NODES replaced by InplaceApplyAdamWithAmsgrad / 11 / 4 / 5):
//
//   - Constants: MAX_INPUT_SLOTS = 11, MAX_OUTPUT_SLOTS = 4, PHYS_NODES = 5
//   - SplitResult {axis, aI, aO, aITail}        (UB split result, §9 FindSplitAxis)
//   - MultiCoreResult {numCores, totalTiles, tilesMain, coresTail} (§9 MultiCoreSplit)
//   - InplaceApplyAdamWithAmsgradTilingData<RANK>: the global tiling data template
//   - TilingData4 / TilingData8: the two RANK aliases used by apt.cpp
//
//   Both branches (tilingKey=0 RANK_4 / tilingKey=1 RANK_8, DESIGN §6/§8/§12)
//   share this single template — there are NO branch-private fields (DESIGN §7,
//   DESIGN-BRANCH-0/1 §1). The two instances differ only in array dimensions.
//
//   Populated by the host-side tiling function
//   (op_host/arch35/inplace_apply_adam_with_amsgrad_tiling_arch35.cpp) and read
//   by the device-side kernel (inplace_apply_adam_with_amsgrad_kernel.h /
//   inplace_apply_adam_with_amsgrad_apt.cpp). Both sides see the same layout.
//
// DESIGN §7 constraints honored here:
//   - def-driven dtype → NO dtype field in TilingData (dtype never lands here;
//     Tiling only uses dtypeSize for UB budget, framework injects DTYPE_VAR)
//   - Stateful adds NO fields (in-place is a GM address relation, §7 约束表)
//   - empty tensor adds NO fields (aI=0 / aO=1 / totalTiles=1 / numCores=1)
//
// CONTENTS:
//   - MAX_INPUT_SLOTS  = 11 (var/m/v/vhat + beta1_power/beta2_power/lr/beta1/beta2/epsilon + grad, §2.1)
//   - MAX_OUTPUT_SLOTS = 4  (var/m/v/vhat in-place aliases, §2.1)
//   - PHYS_NODES       = 5  (physical live nodes P = TBuf slot count, §9 P 结论表)
//   - SplitResult / MultiCoreResult structs
//   - InplaceApplyAdamWithAmsgradTilingData<RANK> template struct
//   - TilingData4 / TilingData8 aliases
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — struct name prefix
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — (not used directly here)
//
// =============================================================================

#pragma once

#include <cstdint>

// === Operator-specific constants (DESIGN §7) ===

// ---------------------------------------------------------------------------
// MAX_INPUT_SLOTS — number of input tensors (DESIGN §2.1):
//   slot 0..3  = var / m / v / vhat        (state tensors, same shape)
//   slot 4..9  = beta1_power / beta2_power / lr / beta1 / beta2 / epsilon
//                (scalar hyper-params, rank-0/[1]; shape all-1 / stride all-0,
//                 kernel takes first element, §7 约束表)
//   slot 10    = grad                      (same shape as var)
// ---------------------------------------------------------------------------
constexpr int64_t MAX_INPUT_SLOTS = 11;

// ---------------------------------------------------------------------------
// MAX_OUTPUT_SLOTS — number of output tensors (DESIGN §2.1):
//   slot 0..3 = var / m / v / vhat (in-place aliases of the same-name inputs)
// ---------------------------------------------------------------------------
constexpr int64_t MAX_OUTPUT_SLOTS = 4;

// ---------------------------------------------------------------------------
// PHYS_NODES — physical live nodes P (= TBuf slot count), DESIGN §9 P 结论表:
//   the peak occurs at the var update step — 3 persistent outputs
//   (m_new / v_new / vhat_new) + var source + var_new destination = 5,
//   hitting the logical lower bound (full L/P trace see DESIGN §9).
// ---------------------------------------------------------------------------
constexpr int64_t PHYS_NODES = 5;

// ---------------------------------------------------------------------------
// SplitResult — UB split result computed by FindSplitAxis (DESIGN §9)
//
// Fields:
//   axis   — UB split axis (index in the maxBroShape coordinate system;
//            already includes the right-shift by the RANK-tier front padding)
//   aI     — inner-axis tile size (elements); empty tensor → 0
//   aO     — outer-axis tile count
//   aITail — tail-block size (elements); equals aI when evenly divisible
// ---------------------------------------------------------------------------
struct SplitResult {
    int64_t axis;
    int64_t aI;
    int64_t aO;
    int64_t aITail;
};

// ---------------------------------------------------------------------------
// MultiCoreResult — multi-core split result computed by MultiCoreSplit (§9)
//
// Fields:
//   numCores   — cores in use = min(totalTiles, maxCores) (dynamic, never hardcoded)
//   totalTiles — total tile count (outer product × aO)
//   tilesMain  — main tiles per core
//   coresTail  — number of cores that process one extra tile
// ---------------------------------------------------------------------------
struct MultiCoreResult {
    int64_t numCores;
    int64_t totalTiles;
    int64_t tilesMain;
    int64_t coresTail;
};

// ---------------------------------------------------------------------------
// InplaceApplyAdamWithAmsgradTilingData<RANK> — global tiling data (DESIGN §7)
//
// Template parameter RANK: compile-time rank tier (4 or 8) selected by the
// tiling key (DESIGN §6/§8). Filled by host tiling (DoTilingAndSet<R>, §9)
// and consumed by the kernel (§10). Field table sources / kernel consumption
// points: DESIGN §7 table 2.
//
// Fields (units = elements unless noted; no dtype field — def-driven dtype):
//   split         — UB split result (FindSplitAxis, §9)
//   multicore     — multi-core split result (MultiCoreSplit, §9)
//   rank          — effective rank after PadAndSqueeze (1–8)
//   perBufBytes   — bytes per UB buffer = (ubSize / PHYS_NODES) & ~31 (§9 P 结论表)
//   maxBroShape   — normalized dims (front-padded, right-shifted; five tensors
//                   share one shape, no broadcast expansion, §7 约束表)
//   numInputs     — input tensor count (= 11)
//   numOutputs    — output tensor count (= 4)
//   inputShapes   — per-input padded shapes; scalar hyper-param slots 4..9 all 1
//   inputStrides  — per-input GM strides; scalar hyper-param slots 4..9 all 0
//   outputShapes  — per-output padded shapes (= var shape, five tensors share one shape)
//   outputStrides — per-output GM strides (contiguous, no broadcast axis)
// ---------------------------------------------------------------------------
template <int64_t RANK>
struct InplaceApplyAdamWithAmsgradTilingData {
    SplitResult split;                             // UB split result (source: FindSplitAxis, §9)
    MultiCoreResult multicore;                     // multi-core split result (source: MultiCoreSplit, §9)
    int64_t rank;                                  // effective rank (after PadAndSqueeze, 1–8)
    int64_t perBufBytes;                           // bytes per buffer = (ubSize/PHYS_NODES) & ~31 (§9 P 结论表)
    int64_t maxBroShape[RANK];                     // normalized dim sizes (UB/multi-core split coordinate system)
    int64_t numInputs;                             // input tensor count (= 11)
    int64_t numOutputs;                            // output tensor count (= 4)
    int64_t inputShapes[MAX_INPUT_SLOTS][RANK];    // per-input padded shape (scalar slots 4..9 all 1)
    int64_t inputStrides[MAX_INPUT_SLOTS][RANK];   // per-input GM stride (scalar slots 4..9 all 0)
    int64_t outputShapes[MAX_OUTPUT_SLOTS][RANK];  // per-output padded shape (= var shape)
    int64_t outputStrides[MAX_OUTPUT_SLOTS][RANK]; // per-output GM stride (contiguous)
};

// Two RANK-tier aliases used by apt.cpp (DESIGN §10 kernel entry dispatches
// per RANK: tilingKey=0 → TilingData4, tilingKey=1 → TilingData8)
using TilingData4 = InplaceApplyAdamWithAmsgradTilingData<4>;
using TilingData8 = InplaceApplyAdamWithAmsgradTilingData<8>;
