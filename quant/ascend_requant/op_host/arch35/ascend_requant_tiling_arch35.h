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
// ascend_requant_package/op_host/arch35/ascend_requant_tiling_arch35.h
// =============================================================================
//
// ROLE: Unified tiling header for AscendRequant on arch35 (Ascend 950).
//   Consolidates the former tiling_arch35.h + tiling_public.h + tiling_branch0.h
//   + tiling_branch1.h into a single header.
//
// CONTENTS:
//   - AscendRequantCompileInfo         — platform info carrier (compile phase)
//   - public_api error codes           — kOk / kErrShapeMismatch / ...
//   - public_api algorithm decls       — PadAndSqueeze / FindSplitAxis /
//                                        MultiCoreSplit / MapRankToTemplate /
//                                        Validate*  (DESIGN §9, int64_t return)
//   - branch_api::BranchInputs<RANK>   — normalized inputs for branch tiling
//   - branch_api::ComputeBranchTiling  — template<int64_t RANK> branch tiling
//                                        (RANK=4 rank-le-4, RANK=8 rank-gt-4)
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : AscendRequant   — struct/class name prefix
//   snake_case   : ascend_requant  — filename
//   UPPER_SNAKE  : ASCEND_REQUANT  — header guard
// =============================================================================

#ifndef QUANT_ASCEND_REQUANT_OP_HOST_ARCH35_ASCEND_REQUANT_TILING_ARCH35_H
#define QUANT_ASCEND_REQUANT_OP_HOST_ARCH35_ASCEND_REQUANT_TILING_ARCH35_H

#include <cstdint>
#include <string>
#include <vector>

#include "graph/types.h" // ge::DataType, ge::Format

// SplitResult / MultiCoreResult / PHYS_NODES / MAX_INPUT_SLOTS / MAX_OUTPUT_SLOTS
// AscendRequantTilingData<RANK> (DESIGN §7)
#include "../../op_kernel/arch35/ascend_requant_tiling_data.h"

namespace optiling {

// ---------------------------------------------------------------------------
// AscendRequantCompileInfo — platform information for tiling compile phase
//
// Populated by TilingPrepareForAscendRequant() with platform hardware info
// (AIV core count, UB size). Passed to the tiling function for data
// partitioning and parallelism decisions.
//
// Fields:
//   coreNum — number of available AIV (AI Vector) cores on the NPU
//   ubSize  — size of Unified Buffer (UB) in bytes per core
// ---------------------------------------------------------------------------
struct AscendRequantCompileInfo {
    std::string _pattern;
    uint64_t coreNum;
    uint64_t ubSize;
};

namespace ascend_requant {
namespace public_api {

// ---------------------------------------------------------------------------
// Error codes (negative return values)
//   Mirror spec.yaml error_codes + DESIGN §9 validation table.
// ---------------------------------------------------------------------------
constexpr int64_t kErrShapeMismatch = -1;      // shape_mismatch (#15/#16)
constexpr int64_t kErrDtypeNotSupported = -2;  // dtype_not_supported
constexpr int64_t kErrFormatNotSupported = -3; // format not ND
constexpr int64_t kErrDimOutOfRange = -4;      // rank out of [1,8] / [0,8]
constexpr int64_t kErrRankExceedsX = -5;       // rank(req_scale) > rank(x)
constexpr int64_t kOk = 0;                     // success

// ---------------------------------------------------------------------------
// PadAndSqueeze — shape normalization (DESIGN §9 "输入预处理")
//
//   1. Pad: prepend 1s to align all shapes to maxRank
//   2. Squeeze: drop dimensions where ALL tensors are size 1
//   3. Normalize: if result is empty (all-scalar), push (1,)
//
// Returns: kOk on success, kErrShapeMismatch on broadcast incompatibility.
// ---------------------------------------------------------------------------
int64_t PadAndSqueeze(const std::vector<std::vector<int64_t>>& inputShapes,
                      const std::vector<std::vector<int64_t>>& outputShapes, std::vector<int64_t>& maximumBroShape,
                      std::vector<std::vector<int64_t>>& normalInputShapes,
                      std::vector<std::vector<int64_t>>& normalOutputShapes);

// ---------------------------------------------------------------------------
// CheckBroadcastShape — broadcast compatibility check (DESIGN §9 "校验")
//
//   After PadAndSqueeze has padded shapes to equal rank, verify each
//   dimension: non-1 sizes must be equal across all tensors.
//
// Returns: kOk if compatible, kErrShapeMismatch if incompatible.
// ---------------------------------------------------------------------------
int64_t CheckBroadcastShape(const std::vector<std::vector<int64_t>>& paddedIn,
                            const std::vector<std::vector<int64_t>>& paddedOut, int64_t maxRank);

// ---------------------------------------------------------------------------
// FindSplitAxis — UB tile splitting (DESIGN §9 "UB 切分")
//
//   Walks from innermost axis outward, accumulating element count.
//   Splits at the first axis where maxBroShape[k] * inner > perBufElems.
//
//   perBufBytes = (ubPerCore / physNodes) & ~31   (32B aligned)
//   perBufElems = perBufBytes / maxDtypeSize       (maxDtypeSize=8 for uint64)
//
// Returns: kOk on success.
// ---------------------------------------------------------------------------
int64_t FindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t maxDtypeSize, int64_t ubPerCore,
                      int64_t physNodes, SplitResult& out);

// ---------------------------------------------------------------------------
// MultiCoreSplit — multi-core tile distribution (DESIGN §9 "多核切分")
//
//   totalTiles = outerProd * aO  (outerProd = product of dims before split axis)
//   numCores   = min(totalTiles, maxCores)  (≥ 1 for non-empty)
//   tilesMain  = totalTiles / numCores
//   coresTail  = totalTiles % numCores
//
//   Empty tensor short circuit: if totalTiles == 0 → numCores=0, tilesMain=0,
//   coresTail=0. The host orchestrator must clamp numCores to ≥ 1 before
//   SetBlockDim (block_dim requires ≥ 1); the kernel Process loop is skipped
//   because tilesMain=0.
//
// Returns: kOk on success.
// ---------------------------------------------------------------------------
int64_t MultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit, int64_t maxCores,
                       MultiCoreResult& out);

// ---------------------------------------------------------------------------
// MapRankToTemplate — RANK fork mapping (DESIGN §9 "Tiling 整体结构")
//   mapped = (rank <= 4) ? 4 : 8
// Returns: 4 if rank ∈ [1,4], 8 if rank ∈ [5,8].
// ---------------------------------------------------------------------------
int64_t MapRankToTemplate(int64_t rank);

// ---------------------------------------------------------------------------
// ValidateDtype — dtype validation (DESIGN §9 校验表, path 1/5)
//   x.dtype == DT_INT32 && req_scale.dtype == DT_UINT64
// Returns: kOk if valid, kErrDtypeNotSupported if invalid.
// ---------------------------------------------------------------------------
int64_t ValidateDtype(ge::DataType xDtype, ge::DataType scaleDtype);

// ---------------------------------------------------------------------------
// ValidateFormat — format validation (DESIGN §9 校验表, path 2/5)
//   x.format == ND && req_scale.format == ND && y.format == ND
// Returns: kOk if all ND, kErrFormatNotSupported otherwise.
// ---------------------------------------------------------------------------
int64_t ValidateFormat(ge::Format xFmt, ge::Format scaleFmt, ge::Format yFmt);

// ---------------------------------------------------------------------------
// ValidateDimensions — dimension range validation (DESIGN §9 校验表, path 3/5)
//   rank(x) ∈ [1, 8] && rank(req_scale) ∈ [0, 8] && rank(req_scale) <= rank(x)
// Returns: kOk if valid, kErrDimOutOfRange or kErrRankExceedsX if invalid.
// ---------------------------------------------------------------------------
int64_t ValidateDimensions(int64_t xRank, int64_t scaleRank);

// ---------------------------------------------------------------------------
// ValidateAttr — attr value range validation (DESIGN §9 校验表, path 4/5)
//   relu_flag ∈ {true, false} — bool has no out-of-range, always valid.
// Returns: kOk always (bool is inherently bounded).
// ---------------------------------------------------------------------------
int64_t ValidateAttr(bool reluFlag);

} // namespace public_api

namespace branch_api {

// ---------------------------------------------------------------------------
// BranchInputs<RANK> — normalized inputs consumed by ComputeBranchTiling.
//
//   All shapes are the SQUEEZED output of public_api::PadAndSqueeze.
//   Broadcast axes carry size 1 in the per-tensor shapes. ComputeBranchTiling
//   pads them to RANK with leading 1s/0s (delta = RANK - rank).
//
// Template parameter:
//   RANK = 4 — rank-le-4 branch (tilingKey 0/256, DESIGN-BRANCH-0.md §2)
//   RANK = 8 — rank-gt-4 branch (tilingKey 1/257, DESIGN-BRANCH-1.md §2)
//
// Fields:
//   maxBroShape        — broadcast-max shape (squeezed, rank ∈ [1,RANK])
//   normalInputShapes  — per-input normalized shapes, [numIn][rank]
//                        (numIn = 2: x=[0], req_scale=[1])
//   normalOutputShapes — per-output normalized shapes, [numOut][rank]
//                        (numOut = 1: y=[0])
//   maxCores           — available AIV cores (dynamic, from platform)
//   ubPerCore          — UB bytes per core (from platform, typical 262144)
//   reluFlag           — relu_flag attr (0=false, 1=true)
// ---------------------------------------------------------------------------
template <int64_t RANK>
struct BranchInputs {
    std::vector<int64_t> maxBroShape;
    std::vector<std::vector<int64_t>> normalInputShapes;
    std::vector<std::vector<int64_t>> normalOutputShapes;
    int64_t maxCores = 0;
    int64_t ubPerCore = 0;
    int64_t reluFlag = 0;
};

// ---------------------------------------------------------------------------
// ComputeBranchTiling<RANK> — branch tiling (DESIGN-BRANCH-0/1.md §2)
//
//   The formulas are identical for RANK=4 and RANK=8 — same PHYS_NODES=3,
//   same maxDtypeSize=8, same FindSplitAxis / MultiCoreSplit /
//   PrecomputeStrides algorithms. The only difference is the RANK template
//   parameter, which affects:
//     - delta = RANK - rank (padding gap: leading 1s in shape arrays,
//       leading 0s in stride arrays, split.axis shifted by delta to [RANK]-coords)
//     - Array dimensions [RANK] (maxBroShape / inputShapes / inputStrides
//       / outputShapes / outputStrides)
//
//   NDDMA outer flat loop path (RANK > 4 only):
//     - ND = min(RANK, 5) = 5 (RANK=8 > 5 → outer flat loop)
//     - split.axis ≥ RANK - ND = 3 (in NDDMA 5 dims): split axis expressed
//       by NDDMA loopSize directly
//     - split.axis < 3 (in outer flat loop 3 dims): aO segments driven by
//       nddmaOuterIters (kernel-side, derived from maxBroShape/inputStrides)
//     - Both paths handled by kernel's CopyInBrc else branch
//       (RANK > MAX_NDDMA_DIMS); no host-side branch needed.
//     - `if constexpr (RANK > 4)` documents this path; host code is identical
//       because nddmaOuterIters is derived KERNEL-side (InitNddmaParams),
//       not a TilingData field.
//
// Returns: kOk (0) on success.
// ---------------------------------------------------------------------------
template <int64_t RANK>
int64_t ComputeBranchTiling(const BranchInputs<RANK>& in, AscendRequantTilingData<RANK>& out);

} // namespace branch_api
} // namespace ascend_requant
} // namespace optiling

#endif // QUANT_ASCEND_REQUANT_OP_HOST_ARCH35_ASCEND_REQUANT_TILING_ARCH35_H
