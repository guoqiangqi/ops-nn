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
// inplace_apply_adam_with_amsgrad_package/op_host/arch35/inplace_apply_adam_with_amsgrad_tiling_arch35.h
// =============================================================================
//
// ROLE: Host-side tiling declarations for InplaceApplyAdamWithAmsgrad on
//   arch35 (Ascend 950), per docs/InplaceApplyAdamWithAmsgrad/DESIGN.md
//   §9「Host 侧 Tiling 方案」and §5 开发视图 (1:1 mapping of the Broadcast
//   paradigm reference adam_apply_one_assign_tiling_arch35.h, constants
//   replaced for this operator: 11 inputs / 4 in-place outputs / P = 5).
//
// CONTENTS:
//   namespace inplace_apply_adam_with_amsgrad (framework-decoupled pure
//   tiling functions, DESIGN §9):
//     - CheckDtypeSupportAndCombination / CheckFormatSupport /
//       CheckMaxDimensions / CheckShapeConsistency / CheckHyperParamShapes /
//       CheckBroadcastShape  — entry validation, order dtype→format→dim→
//       attr→shape (DESIGN §9 校验)
//     - PadAndSqueeze        — input preprocessing (pad-1 / squeeze-1 /
//       normalize, DESIGN §9 输入预处理)
//     - FindSplitAxis        — UB split (DESIGN §9 UB 切分)
//     - MultiCoreSplit       — multi-core split (DESIGN §9 多核切分)
//     - PrecomputeInputStrides / PrecomputeOutputStrides — GM strides
//
//   namespace optiling:
//     - InplaceApplyAdamWithAmsgradCompileInfo {coreNum, ubSize} — platform
//       info carrier filled by TilingPrepareForInplaceApplyAdamWithAmsgrad
//       (DESIGN §9 Host 侧注册; populated via platform API, never hardcoded)
//     - class InplaceApplyAdamWithAmsgradTiling — tiling orchestrator
//       (GetShapeInfo → DoTilingAndSet<R> → SetTilingKey, DESIGN §9
//       Tiling 整体结构)
//
//   The arch35 directory indicates this is for the daVinci arch 3.5 which
//   corresponds to the Ascend 950 series NPU.
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — class/struct name prefix
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename, sub-namespace
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — header guard
//
// =============================================================================

#ifndef OPS_MATH_SCALE_OP_HOST_ARCH35_INPLACE_APPLY_ADAM_WITH_AMSGRAD_TILING_ARCH35_H
#define OPS_MATH_SCALE_OP_HOST_ARCH35_INPLACE_APPLY_ADAM_WITH_AMSGRAD_TILING_ARCH35_H

#include <cstdint>
#include <set>
#include <vector>

#include "graph/types.h"                      // ge::DataType, ge::Format
#include "exe_graph/runtime/tiling_context.h" // gert::TilingContext

// Include the tiling data struct definition — this is shared between
// host-side tiling and device-side kernel (same struct, different compilation).
#include "optim/inplace_apply_adam_with_amsgrad/op_kernel/arch35/inplace_apply_adam_with_amsgrad_tiling_data.h"

// ============================================================
// Tiling function module (stateless, framework-decoupled)
// Scope: namespace inplace_apply_adam_with_amsgrad
// ============================================================

namespace inplace_apply_adam_with_amsgrad {

// --- Entry validation (DESIGN §9 校验; fixed order dtype → format →
//     dimension → attr → shape; any failure maps to GRAPH_FAILED) ---

// 1. dtype (def-driven, customer requirement 2): input(0) var dtype must be
//    in supportedDtypes ({DT_FLOAT16, DT_FLOAT, DT_BF16}, §2.2; DT_BF16
//    added by the 2026-08-08 customer requirement change) AND all numInputs
//    inputs must share one dtype (all supported combinations are all-same-
//    dtype). No dtype branch / conversion beyond reading dtypeSize.
bool CheckDtypeSupportAndCombination(gert::TilingContext* ctx, int64_t numInputs,
                                     const std::set<ge::DataType>& supportedDtypes);

// 2. format: all numInputs inputs + numOutputs outputs must be ND (§2.3).
bool CheckFormatSupport(gert::TilingContext* ctx, int64_t numInputs, int64_t numOutputs,
                        const std::set<ge::Format>& supportedFormats);

// 3. dimension cap: state slots 0..3/10 (var/m/v/vhat/grad) rank ≤ maxRank
//    (= 8, spec rank_range [0, 8]); scalar hyper-param slots 4..9 rank ≤ 1;
//    outputs follow the inputs (in-place aliases), capped at maxRank too.
bool CheckMaxDimensions(const std::vector<std::vector<int64_t>>& inputShapes,
                        const std::vector<std::vector<int64_t>>& outputShapes, int64_t maxRank);

// 4. attr: use_locking is a bool placeholder attr (§2.1) — the bool value
//    range {true, false} is closed by construction and does not affect
//    dispatch, so there is NO validation-failure branch (DESIGN §9 校验).

// 5a. shape consistency (non-broadcast, §2.4): the five tensors
//     var/m/v/vhat/grad (input slots 0/1/2/3/10) must share one shape.
bool CheckShapeConsistency(const std::vector<std::vector<int64_t>>& inputShapes);

// 5b. scalar hyper-param form: input slots 4..9 must be rank-0 or [1].
bool CheckHyperParamShapes(const std::vector<std::vector<int64_t>>& inputShapes);

// 5c. broadcast compatibility final check (dimension-wise: sizes equal or 1;
//     guaranteed to pass after 5a/5b, kept as the paradigm fallback check).
bool CheckBroadcastShape(const std::vector<std::vector<int64_t>>& paddedIn,
                         const std::vector<std::vector<int64_t>>& paddedOut, int64_t maxRank);

// --- Input preprocessing (DESIGN §9 输入预处理: pad-1 → squeeze-1 →
//     normalize, order fixed) ---
bool PadAndSqueeze(const std::vector<std::vector<int64_t>>& inputShapes,
                   const std::vector<std::vector<int64_t>>& outputShapes, std::vector<int64_t>& maximumBroShape,
                   std::vector<std::vector<int64_t>>& normalInputShapes,
                   std::vector<std::vector<int64_t>>& normalOutputShapes);

// --- UB split (DESIGN §9 UB 切分): single root split axis scan from the
//     innermost dim; perBufElems = ((ubPerCore/physNodes) & ~31) / dtypeSize
//     (def-driven dtype, no Cast). Empty tensor → aI=0 / aO=1 / aITail=0. ---
bool FindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t dtypeSize, int64_t ubPerCore, int64_t physNodes,
                   SplitResult& out);

// --- Multi-core split (DESIGN §9 多核切分): numCores = min(totalTiles,
//     maxCores) — dynamic, never hardcoded, never 0 for legal shapes. ---
bool MultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit, int64_t maxCores,
                    MultiCoreResult& out);

// --- GM stride precomputation (row-major; size-1 dims get stride 0 —
//     scalar hyper-param slots 4..9 end up all-0, kernel takes first element,
//     §7 约束表) ---
bool PrecomputeInputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides);
bool PrecomputeOutputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides);

} // namespace inplace_apply_adam_with_amsgrad

// ============================================================
// InplaceApplyAdamWithAmsgradTiling — CANN main line:
// single normalization → rank mapping → template fill (DESIGN §9)
// ============================================================
namespace optiling {

// ---------------------------------------------------------------------------
// InplaceApplyAdamWithAmsgradCompileInfo — platform information carrier
//
// Populated by TilingPrepareForInplaceApplyAdamWithAmsgrad() with platform
// hardware information (number of AIV cores, UB memory size) via the
// platform API (never hardcoded). Read by the tiling function at runtime
// through ctx->GetCompileInfo() for tile sizing and multi-core distribution.
//
// Fields:
//   coreNum — number of available AIV (AI Vector) cores on the NPU
//   ubSize  — size of Unified Buffer (UB) in bytes per core
// ---------------------------------------------------------------------------
struct InplaceApplyAdamWithAmsgradCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

// ---------------------------------------------------------------------------
// class InplaceApplyAdamWithAmsgradTiling — tiling orchestrator (DESIGN §9
// Tiling 整体结构):
//   GetShapeInfo (read 11 input / 4 output shapes → validation
//   dtype→format→dim→attr→shape → PadAndSqueeze → CheckBroadcastShape)
//   → rank mapping (mapped = rank ≤ 4 ? 4 : 8)
//   → DoTilingAndSet<R> (public-tier: FindSplitAxis → MultiCoreSplit →
//     fill split/multicore/rank/perBufBytes/maxBroShape/numInputs/
//     numOutputs → SetBlockDim → OP_LOGI; branch-tier per-slot inputShapes/
//     inputStrides/outputShapes/outputStrides fill: RANK-agnostic path
//     shared by both tiers — RANK=4 Branch-0 STATE Task 27 / DESIGN-BRANCH-0
//     §2 clause 3, RANK=8 Branch-1 STATE Task 34 / DESIGN-BRANCH-1 §2
//     clause 3)
//   → SetTilingKey (RANK_4 / RANK_8; dtype does NOT route, def-driven)
// ---------------------------------------------------------------------------
class InplaceApplyAdamWithAmsgradTiling {
public:
    explicit InplaceApplyAdamWithAmsgradTiling(gert::TilingContext* ctx);
    ge::graphStatus RunTiling();

private:
    ge::graphStatus GetShapeInfo();
    template <int64_t R>
    ge::graphStatus DoTilingAndSet();

    gert::TilingContext* ctx_;                               // tiling context
    std::vector<std::vector<int64_t>> raw_input_shapes_;     // 11 raw input shapes
    std::vector<std::vector<int64_t>> raw_output_shapes_;    // 4 raw output shapes
    std::vector<int64_t> max_bro_shape_;                     // normalized (PadAndSqueeze)
    std::vector<std::vector<int64_t>> normal_input_shapes_;  // normalized per-input shapes
    std::vector<std::vector<int64_t>> normal_output_shapes_; // normalized per-output shapes
    int64_t dtype_size_ = 0;                                 // bytes per element (fp16/bf16=2 / fp32=4), UB budget only
    int64_t rank_ = 0;                                       // effective rank after PadAndSqueeze (1–8)
    uint64_t coreNum_ = 0; // AIV core count (CompileInfo primary / platform API fallback)
    uint64_t ubSize_ = 0;  // UB bytes per core (CompileInfo primary / platform API fallback)
};

} // namespace optiling

#endif
