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
// inplace_apply_adam_with_amsgrad_package/op_host/arch35/inplace_apply_adam_with_amsgrad_tiling_arch35.cpp
// =============================================================================
//
// ROLE: Host-side tiling implementation for InplaceApplyAdamWithAmsgrad on
//   arch35 (Ascend 950), per docs/InplaceApplyAdamWithAmsgrad/DESIGN.md
//   §9「Host 侧 Tiling 方案」. 1:1 mapping of the Broadcast paradigm
//   reference adam_apply_one_assign_tiling_arch35.cpp (DESIGN §5), constants
//   replaced for this operator (11 inputs / 4 in-place outputs / P = 5) and
//   the DESIGN §9 entry-validation layer added.
//
//   This file implements:
//
//   1. Entry validation (DESIGN §9 校验, fixed order dtype → format →
//      dimension → attr → shape; any failure returns GRAPH_FAILED,
//      §2.4 dtype_not_supported / shape_mismatch):
//      - CheckDtypeSupportAndCombination(): dtype ∈ {DT_FLOAT16, DT_FLOAT,
//        DT_BF16} AND all 11 inputs share one dtype (def-driven dtype,
//        customer requirement 2 — Tiling only reads dtypeSize for the UB
//        split budget, no dtype branch / conversion)
//      - CheckFormatSupport(): 11 inputs + 4 outputs all ND
//      - CheckMaxDimensions(): state slots rank ≤ 8, hyper-param slots ≤ 1
//      - attr: use_locking bool placeholder — value range closed, no check
//      - CheckShapeConsistency(): five tensors var/m/v/vhat/grad same shape
//      - CheckHyperParamShapes(): scalar hyper-params rank-0 or [1]
//
//   2. Broadcast-aware shape processing (DESIGN §9 输入预处理):
//      - PadAndSqueeze(): pad-1 → squeeze-1 → normalize the 11 inputs /
//        4 outputs into the maximumBroShape coordinate system
//      - CheckBroadcastShape(): dimension-wise compatibility final check
//
//   3. Tile partitioning (DESIGN §9 UB 切分 / 多核切分):
//      - FindSplitAxis(): single root split axis from UB capacity
//        (perBufBytes = (ubSize/PHYS_NODES) & ~31, perBufElems =
//        perBufBytes/dtypeSize; empty tensor → aI=0 / aO=1 / aITail=0)
//      - MultiCoreSplit(): numCores = min(totalTiles, maxCores) — dynamic,
//        never hardcoded; empty tensor → totalTiles=1 / numCores=1
//      - PrecomputeInputStrides / PrecomputeOutputStrides: row-major
//        strides (scalar hyper-param slots 4..9 → all-0, kernel takes the
//        first element, §7 约束表)
//
//   4. Tiling orchestration (DESIGN §9 Tiling 整体结构):
//      - InplaceApplyAdamWithAmsgradTiling class: GetShapeInfo →
//        rank mapping (mapped = rank ≤ 4 ? 4 : 8) → DoTilingAndSet<R> →
//        SetTilingKey(RANK_4 / RANK_8) — dtype does NOT route (§6/§8)
//      - TilingFuncInplaceApplyAdamWithAmsgrad(): entry point called by the
//        CANN runtime; sets the 16MB system-reserved workspace (§9)
//      - TilingPrepareForInplaceApplyAdamWithAmsgrad(): compile-time
//        preparation, platform API for coreNum/ubSize (never hardcoded)
//      - IMPL_OP_OPTILING(InplaceApplyAdamWithAmsgrad).Tiling(...).TilingParse(...)
//
//   Single path, NO empty-tensor special branch: an empty tensor walks the
//   normal path producing aI=0 / totalTiles=1 / numCores=1 / SetBlockDim(1)
//   and the kernel short-circuits with count=0 (DESIGN §8/§9).
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : InplaceApplyAdamWithAmsgrad   — class name, IMPL_OP_OPTILING, function suffixes
//   snake_case   : inplace_apply_adam_with_amsgrad  — filename, sub-namespace
//   UPPER_SNAKE  : INPLACE_APPLY_ADAM_WITH_AMSGRAD  — GET_TPL_TILING_KEY macro
//
// =============================================================================

#include "inplace_apply_adam_with_amsgrad_tiling_arch35.h"
#include "optim/inplace_apply_adam_with_amsgrad/op_kernel/arch35/inplace_apply_adam_with_amsgrad_tiling_data.h"
#include "optim/inplace_apply_adam_with_amsgrad/op_kernel/arch35/inplace_apply_adam_with_amsgrad_struct.h"
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include <sstream>
#include <string>

namespace inplace_apply_adam_with_amsgrad {

// ---------------------------------------------------------------------------
// Supported-set constants — from spec.yaml dtype_policy / layout, DESIGN
// §2.2/§2.3 (def-driven dtype: all three combinations are all-same-dtype;
// DT_BF16 added by the 2026-08-08 customer requirement change).
// ---------------------------------------------------------------------------
static const std::set<ge::DataType> SUPPORTED_DTYPES = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
static const std::set<ge::Format> SUPPORTED_FORMATS = {ge::FORMAT_ND};
constexpr int64_t MAX_RANK = 8;       // state tensor rank cap (spec rank_range [0, 8])
constexpr int64_t HYPER_MAX_RANK = 1; // scalar hyper-param rank cap (rank-0 or [1])

// Slot layout (DESIGN §2.1): 0..3 = var/m/v/vhat, 4..9 = scalar
// hyper-params (beta1_power/beta2_power/lr/beta1/beta2/epsilon), 10 = grad.
constexpr int64_t SLOT_HYPER_FIRST = 4;
constexpr int64_t SLOT_HYPER_LAST = 9;

// The five tensors that must share one identical shape (§2.4: no broadcast
// among var/m/v/vhat/grad; TF shape-fn Merge semantics, §3.1).
static const std::vector<int64_t> SAME_SHAPE_SLOTS = {0, 1, 2, 3, 10};

// ===========================================================================
// Entry validation (DESIGN §9 校验) — fixed order dtype → format →
// dimension → attr → shape. Each check returns false → caller maps to
// GRAPH_FAILED (tiling_input_validation.md).
// ===========================================================================

// ---------------------------------------------------------------------------
// CheckDtypeSupportAndCombination — dtype step ① (def-driven, §2.2)
//
// a) support: input(0) var dtype ∈ supportedDtypes, else reject
//    (dtype_not_supported);
// b) combination consistency: all numInputs inputs share one dtype (both
//    supported combinations of §2.2 are all-same-dtype);
// c) GEIR cast note: the dtype seen at tiling entry is already the
//    post-cast result and must land in the supported list — no extra
//    tolerance for un-cast intermediate dtypes.
// After this check the caller only reads dtypeSize (fp16/bf16=2 / fp32=4)
// for the UB split budget — NO dtype branch, NO dtype conversion (DESIGN §9).
// ---------------------------------------------------------------------------
bool CheckDtypeSupportAndCombination(gert::TilingContext* ctx, int64_t numInputs,
                                     const std::set<ge::DataType>& supportedDtypes)
{
    auto varDesc = ctx->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, varDesc);
    ge::DataType varDtype = varDesc->GetDataType();
    if (supportedDtypes.find(varDtype) == supportedDtypes.end()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(ctx->GetNodeName(), "input[0] var",
                                              ge::TypeUtils::DataTypeToSerialString(varDtype).c_str(),
                                              "dtype not in the supported list {float16, float, bfloat16}");
        return false;
    }
    for (int64_t i = 1; i < numInputs; i++) {
        auto desc = ctx->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, desc);
        ge::DataType dt = desc->GetDataType();
        if (dt != varDtype) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                ctx->GetNodeName(), ("input[" + std::to_string(i) + "]").c_str(),
                ge::TypeUtils::DataTypeToSerialString(dt).c_str(),
                ("dtype inconsistent with input[0] " + ge::TypeUtils::DataTypeToSerialString(varDtype)).c_str());
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckFormatSupport — format step ② (§2.3: 11 inputs + 4 outputs all ND)
// ---------------------------------------------------------------------------
bool CheckFormatSupport(gert::TilingContext* ctx, int64_t numInputs, int64_t numOutputs,
                        const std::set<ge::Format>& supportedFormats)
{
    for (int64_t i = 0; i < numInputs; i++) {
        auto desc = ctx->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, desc);
        ge::Format fmt = desc->GetStorageFormat();
        if (supportedFormats.find(fmt) == supportedFormats.end()) {
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                ctx->GetNodeName(), "input",
                ("[" + std::to_string(i) + "] " + ge::TypeUtils::FormatToSerialString(fmt)).c_str(),
                "format not in the supported list {ND}");
            return false;
        }
    }
    for (int64_t i = 0; i < numOutputs; i++) {
        auto desc = ctx->GetOutputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, desc);
        ge::Format fmt = desc->GetStorageFormat();
        if (supportedFormats.find(fmt) == supportedFormats.end()) {
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                ctx->GetNodeName(), "output",
                ("[" + std::to_string(i) + "] " + ge::TypeUtils::FormatToSerialString(fmt)).c_str(),
                "format not in the supported list {ND}");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckMaxDimensions — dimension step ③ (DESIGN §9 校验)
//
// State slots 0..3/10 (var/m/v/vhat/grad) rank ≤ maxRank (= 8); scalar
// hyper-param slots 4..9 rank ≤ 1; the 4 outputs follow the inputs
// (in-place aliases) and are capped at maxRank as well.
// ---------------------------------------------------------------------------
bool CheckMaxDimensions(const std::vector<std::vector<int64_t>>& inputShapes,
                        const std::vector<std::vector<int64_t>>& outputShapes, int64_t maxRank)
{
    for (size_t i = 0; i < inputShapes.size(); i++) {
        int64_t cap = (i >= (size_t)SLOT_HYPER_FIRST && i <= (size_t)SLOT_HYPER_LAST) ? HYPER_MAX_RANK : maxRank;
        if ((int64_t)inputShapes[i].size() > cap) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                "CheckMaxDimensions", "input",
                ("[" + std::to_string(i) + "] rank " + std::to_string(inputShapes[i].size())).c_str(),
                ("rank must not exceed " + std::to_string(cap)).c_str());
            return false;
        }
    }
    for (size_t i = 0; i < outputShapes.size(); i++) {
        if ((int64_t)outputShapes[i].size() > maxRank) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                "CheckMaxDimensions", "output",
                ("[" + std::to_string(i) + "] rank " + std::to_string(outputShapes[i].size())).c_str(),
                ("rank must not exceed " + std::to_string(maxRank)).c_str());
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckShapeConsistency — shape step ⑤a (non-broadcast, §2.4 / §3.1)
//
// The five tensors var/m/v/vhat/grad (slots 0/1/2/3/10) must share one
// identical shape: equal rank AND equal per-dim values (TF shape-fn Merge
// semantics). Any mismatch → shape_mismatch.
// ---------------------------------------------------------------------------
bool CheckShapeConsistency(const std::vector<std::vector<int64_t>>& inputShapes)
{
    const auto& ref = inputShapes[SAME_SHAPE_SLOTS[0]];
    for (size_t s = 1; s < SAME_SHAPE_SLOTS.size(); s++) {
        int64_t i = SAME_SHAPE_SLOTS[s];
        if (inputShapes[i].size() != ref.size()) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                "CheckShapeConsistency", "input",
                ("[" + std::to_string(i) + "] rank " + std::to_string(inputShapes[i].size())).c_str(),
                ("rank must equal input[0] var rank " + std::to_string(ref.size())).c_str());
            return false;
        }
        for (size_t d = 0; d < ref.size(); d++) {
            if (inputShapes[i][d] != ref[d]) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    "CheckShapeConsistency", "input",
                    ("[" + std::to_string(i) + "] dim[" + std::to_string(d) + "] " +
                     std::to_string((long)inputShapes[i][d]))
                        .c_str(),
                    ("dim must equal input[0] var dim " + std::to_string((long)ref[d])).c_str());
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckHyperParamShapes — shape step ⑤b (§2.1 / §2.4)
//
// Scalar hyper-param slots 4..9 (beta1_power/beta2_power/lr/beta1/beta2/
// epsilon) must be rank-0 scalars or [1]; anything else → shape_mismatch.
// ---------------------------------------------------------------------------
bool CheckHyperParamShapes(const std::vector<std::vector<int64_t>>& inputShapes)
{
    for (int64_t i = SLOT_HYPER_FIRST; i <= SLOT_HYPER_LAST; i++) {
        const auto& s = inputShapes[i];
        bool ok = s.empty() || (s.size() == 1 && s[0] == 1);
        if (!ok) {
            std::string dims = "[";
            for (size_t d = 0; d < s.size(); d++) {
                dims += std::to_string((long)s[d]);
                if (d + 1 < s.size())
                    dims += ",";
            }
            dims += "]";
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("CheckHyperParamShapes", "input",
                                                   ("[" + std::to_string(i) + "] " + dims).c_str(),
                                                   "scalar hyper-param must be rank-0 or [1]");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckBroadcastShape — shape step ⑤c, broadcast compatibility final check
//
// Broadcast paradigm reference template (DESIGN §9 校验), inputs/outputs
// counts replaced for this operator (11 / 4): dimension-wise, every size
// must equal the reference or be 1. Under the five-tensor-same-shape +
// all-1-hyper-param precondition this always passes; kept as the fallback.
// ---------------------------------------------------------------------------
bool CheckBroadcastShape(const std::vector<std::vector<int64_t>>& paddedIn,
                         const std::vector<std::vector<int64_t>>& paddedOut, int64_t maxRank)
{
    for (int64_t d = 0; d < maxRank; d++) {
        int64_t ref = -1;
        for (size_t i = 0; i < paddedIn.size(); i++) {
            if (paddedIn[i][d] != 1) {
                if (ref == -1) {
                    ref = paddedIn[i][d];
                } else if (paddedIn[i][d] != ref) {
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        "CheckBroadcastShape", "input size and ref size",
                        (std::string("dim ") + std::to_string(d) + " input[" + std::to_string(i) + "] size " +
                         std::to_string(paddedIn[i][d]) + " and " + std::to_string(ref))
                            .c_str(),
                        "broadcast incompatible: input sizes must be equal or 1");
                    return false;
                }
            }
        }
        for (size_t i = 0; i < paddedOut.size(); i++) {
            if (paddedOut[i][d] != 1) {
                if (ref == -1) {
                    ref = paddedOut[i][d];
                } else if (paddedOut[i][d] != ref) {
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        "CheckBroadcastShape", "output size and ref size",
                        (std::string("dim ") + std::to_string(d) + " output[" + std::to_string(i) + "] size " +
                         std::to_string(paddedOut[i][d]) + " and " + std::to_string(ref))
                            .c_str(),
                        "broadcast incompatible: output sizes must be equal or 1");
                    return false;
                }
            }
        }
    }
    return true;
}

// ===========================================================================
// Input preprocessing + split pure functions (DESIGN §9)
// ===========================================================================

// ---------------------------------------------------------------------------
// PadAndSqueeze — pad-1 → squeeze-1 → normalize (order fixed, DESIGN §9
// 输入预处理). Broadcast paradigm reference template, input/output counts
// replaced for this operator (11 / 4), all other logic kept as-is:
//   1. maxRank = maximum rank across all tensors
//   2. pad: prepend 1s to shorter shapes (front only)
//   3. squeeze: drop a dim iff ALL inputs+outputs are 1 there (0 dims are
//      PRESERVED — empty tensor [0,3] keeps (0,3), §9 degenerate-form row 3)
//   4. normalize: all-squeezed (scalar case) → single (1,)
// Scalar hyper-params pad to all-1 and never join the split coordinate
// system (degenerate-form row 4, §7 约束表).
// ---------------------------------------------------------------------------
bool PadAndSqueeze(const std::vector<std::vector<int64_t>>& inputShapes,
                   const std::vector<std::vector<int64_t>>& outputShapes, std::vector<int64_t>& maximumBroShape,
                   std::vector<std::vector<int64_t>>& normalInputShapes,
                   std::vector<std::vector<int64_t>>& normalOutputShapes)
{
    int64_t numInputs = (int64_t)inputShapes.size();   // = 11
    int64_t numOutputs = (int64_t)outputShapes.size(); // = 4
    int64_t maxRank = 0;
    for (auto& s : inputShapes)
        maxRank = std::max(maxRank, (int64_t)s.size());
    for (auto& s : outputShapes)
        maxRank = std::max(maxRank, (int64_t)s.size());

    // pad-1 — lower-rank shapes get 1s prepended (front only)
    auto pad = [&](const std::vector<int64_t>& s) {
        std::vector<int64_t> p;
        p.assign(maxRank - (int64_t)s.size(), 1);
        p.insert(p.end(), s.begin(), s.end());
        return p;
    };
    std::vector<std::vector<int64_t>> paddedIn(numInputs), paddedOut(numOutputs);
    for (int64_t i = 0; i < numInputs; i++)
        paddedIn[i] = pad(inputShapes[i]);
    for (int64_t i = 0; i < numOutputs; i++)
        paddedOut[i] = pad(outputShapes[i]);

    // squeeze-1 — drop a dim when every input+output is 1 there.
    // maxDim accumulates over the non-1 sizes only: this operator's five
    // tensors share one shape and maxBroShape is exactly the normalized var
    // shape (§7 约束表: 五张量同形、无广播膨胀), so the padded 1s of the
    // scalar hyper-params must NOT inflate an empty (0) dim — empty tensor
    // [0,3] keeps maximumBroShape = (0,3) (§9 退化形态 row 3), which is what
    // drives FindSplitAxis to aI=0 and the kernel count=0 short-circuit.
    maximumBroShape.clear();
    normalInputShapes.assign(numInputs, std::vector<int64_t>());
    normalOutputShapes.assign(numOutputs, std::vector<int64_t>());
    for (int64_t d = 0; d < maxRank; d++) {
        bool allOne = true;
        int64_t maxDim = 0;
        for (int64_t i = 0; i < numInputs; i++) {
            if (paddedIn[i][d] != 1) {
                allOne = false;
                maxDim = std::max(maxDim, paddedIn[i][d]);
            }
        }
        for (int64_t i = 0; i < numOutputs; i++) {
            if (paddedOut[i][d] != 1) {
                allOne = false;
                maxDim = std::max(maxDim, paddedOut[i][d]);
            }
        }
        if (!allOne) {
            maximumBroShape.push_back(maxDim);
            for (int64_t i = 0; i < numInputs; i++)
                normalInputShapes[i].push_back(paddedIn[i][d]);
            for (int64_t i = 0; i < numOutputs; i++)
                normalOutputShapes[i].push_back(paddedOut[i][d]);
        }
    }
    // normalize — all-scalar (maximumBroShape empty) → (1,)
    if (maximumBroShape.empty()) {
        maximumBroShape.push_back(1);
        for (int64_t i = 0; i < numInputs; i++)
            normalInputShapes[i].push_back(1);
        for (int64_t i = 0; i < numOutputs; i++)
            normalOutputShapes[i].push_back(1);
    }
    return true;
}

// ---------------------------------------------------------------------------
// FindSplitAxis — UB split (DESIGN §9 UB 切分)
//
// Broadcast paradigm reference template, perBufElems source replaced for
// this operator: perBufBytes = (ubPerCore / physNodes) & ~31 (TBuf 32B
// alignment), perBufElems = perBufBytes / dtypeSize — def-driven same
// dtype, NO Cast, actual dtype size (fp32=4 / fp16=2). Scans from the
// innermost axis outward; the axis where the accumulated inner size exceeds
// perBufElems becomes the single root split axis. If everything fits, one
// tile covers the whole extent on axis 0.
//
// Empty tensor (maxBroShape holds a 0 dim): the k==0 branch yields
// aI = maxBroShape[0] = 0 / aO = 1 / aITail = 0 (§9 empty-tensor clause);
// MultiCoreSplit then gives totalTiles=1 / numCores=1 → SetBlockDim(1).
//
// out fields:
//   out.axis   — split axis (maxBroShape coordinate system)
//   out.aI     — inner-axis tile size (elements); empty tensor → 0
//   out.aO     — tile count along the split axis (ceil)
//   out.aITail — tail-block size (aI when evenly divisible)
// ---------------------------------------------------------------------------
bool FindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t dtypeSize, int64_t ubPerCore, int64_t physNodes,
                   SplitResult& out)
{
    int64_t perBufBytes = (ubPerCore / physNodes) & ~31LL; // 32B align, TBuf hardware requirement
    int64_t perBufElems = perBufBytes / dtypeSize;
    // Safety net: if ubPerCore is 0 (platform API returned 0 UB size in an
    // edge-case compilation context), perBufElems=0 would cause division-
    // by-zero in the aO ceil-div below. Clamp to 1 element so FindSplitAxis
    // produces a degenerate but safe split (aI=1, aO=maxBroShape[k]); the
    // kernel will still execute correctly on a single element per tile.
    if (perBufElems < 1) {
        perBufElems = 1;
    }
    int64_t rank = (int64_t)maxBroShape.size();
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (maxBroShape[k] * inner > perBufElems) {
            out.aI = perBufElems / inner;                    // inner-axis tile size (elements)
            out.aO = (maxBroShape[k] + out.aI - 1) / out.aI; // tile count (ceil)
            int64_t rem = maxBroShape[k] % out.aI;
            out.aITail = (rem == 0) ? out.aI : rem; // tail block (aI when divisible)
            out.axis = k;
            return true;
        }
        if (k == 0) { // whole extent fits in one tile
            out.axis = 0;
            out.aI = maxBroShape[0];
            out.aO = 1;
            out.aITail = maxBroShape[0];
            return true;
        }
        inner *= maxBroShape[k];
    }
    return true;
}

// ---------------------------------------------------------------------------
// MultiCoreSplit — multi-core split (DESIGN §9 多核切分)
//
// Reference template, totalTiles/numCores sources replaced for this
// operator. Tiles balanced over numCores = min(totalTiles, maxCores) —
// dynamic core count, never hardcoded, never exceeding the physical cores;
// the first coresTail cores take tilesMain+1 tiles, the rest tilesMain
// (kernel-side GetCoreRange decode, §10). Empty tensor: totalTiles=1 →
// numCores=1 → SetBlockDim(1) (never 0).
// ---------------------------------------------------------------------------
bool MultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit, int64_t maxCores,
                    MultiCoreResult& out)
{
    int64_t k = ubSplit.axis, outerProd = 1;
    for (int64_t j = 0; j < k; j++)
        outerProd *= maxBroShape[j];
    out.totalTiles = outerProd * ubSplit.aO;
    out.numCores = (out.totalTiles < maxCores) ? out.totalTiles : maxCores; // dynamic core count
    // Safety net: if maxCores is 0 (platform API returned 0 on a device not
    // covered by the GetCoreNumAiv→GetCoreNumAic fallback above), clamp to 1
    // to prevent division-by-zero. SetBlockDim(0) is strictly forbidden
    // (DESIGN §9 / §2 clause 4); empty tensor already yields totalTiles=1.
    if (out.numCores < 1) {
        out.numCores = 1;
    }
    out.tilesMain = out.totalTiles / out.numCores;
    out.coresTail = out.totalTiles % out.numCores;
    return true;
}

// ---------------------------------------------------------------------------
// PrecomputeInputStrides / PrecomputeOutputStrides — row-major (C-order)
// strides: stride[d] = product of all later dims; size-1 dims get stride 0
// (broadcast / scalar: always the same element). Scalar hyper-param slots
// 4..9 have all-1 shapes → all-0 strides: the kernel takes their first
// element and never moves them tile-by-tile (§7 约束表).
// ---------------------------------------------------------------------------
bool PrecomputeInputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides)
{
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            strides[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++)
            prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

bool PrecomputeOutputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides)
{
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            strides[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++)
            prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

} // namespace inplace_apply_adam_with_amsgrad

// ============================================================
// InplaceApplyAdamWithAmsgradTiling — CANN main line:
// single normalization → rank mapping → template fill
// ============================================================

namespace optiling {

using namespace inplace_apply_adam_with_amsgrad;

// Workspace: this operator's kernel does NOT use workspace for computation
// (no GM intermediate data); keep the 16MB system reservation aligned with
// the reference source adam_apply_one_assign (DESIGN §9: must be set
// explicitly even when unused).
constexpr size_t WORKSPACE_SIZE_BYTES = 16 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Arr2String — format an int64 array as "[a,b,c,...]" for tiling logs
// ---------------------------------------------------------------------------
static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i) {
            oss << arr[i] << ",";
        }
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

InplaceApplyAdamWithAmsgradTiling::InplaceApplyAdamWithAmsgradTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

// ---------------------------------------------------------------------------
// GetShapeInfo — read shapes + validation + normalization (DESIGN §9)
//
// Fixed order (tiling_input_validation.md; §8 decision ①):
//   read 11 input / 4 output raw shapes (GetStorageShape)
//   ① dtype: ∈ {DT_FLOAT16, DT_FLOAT, DT_BF16} AND 11 inputs same dtype
//   ② format: 11 inputs + 4 outputs all ND
//   ③ dimension: state slots rank ≤ 8, hyper-param slots rank ≤ 1
//   ④ attr: use_locking bool placeholder — value range closed by
//      construction, no validation-failure branch
//   ⑤ shape: five tensors same shape + scalar hyper-param form +
//      PadAndSqueeze + CheckBroadcastShape final check
// Any failure returns GRAPH_FAILED (§2.4 dtype_not_supported /
// shape_mismatch), no branch entered (§8).
// ---------------------------------------------------------------------------
ge::graphStatus InplaceApplyAdamWithAmsgradTiling::GetShapeInfo()
{
    // Platform info (coreNum / ubSize): primary source is the CompileInfo
    // filled by TilingPrepareForInplaceApplyAdamWithAmsgrad (DESIGN §9 Host
    // 侧注册, GEIR path); when the runtime path does not carry compile info
    // (e.g. the aclnn engineering skeleton), fall back to the platform API —
    // both sources are queried at runtime, never hardcoded.
    auto compileInfo = ctx_->GetCompileInfo<InplaceApplyAdamWithAmsgradCompileInfo>();
    if (compileInfo != nullptr && compileInfo->coreNum > 0 && compileInfo->ubSize > 0) {
        // CompileInfo path: TilingPrepare successfully filled platform info
        coreNum_ = compileInfo->coreNum;
        ubSize_ = compileInfo->ubSize;
    } else {
        // Fallback: TilingPrepare returned GRAPH_FAILED (platform info not
        // available in TilingParse context, common in TTK BinOpTiling), OR
        // CompileInfo has degenerate 0 values. Query platform API directly
        // from the TilingContext, which may have the correct platform info
        // even when TilingParseContext did not.
        fe::PlatFormInfos* platformInfo = ctx_->GetPlatformInfo();
        if (platformInfo != nullptr) {
            auto ap = platform_ascendc::PlatformAscendC(platformInfo);
            // Core count: on Ascend950DT (split AIC/AIV), this operator is
            // registered as AICore, so GetCoreNumAiv() returns 0. Use
            // GetCoreNum() (total AiCore count) as primary; fall back through
            // Aiv→Aic for devices where GetCoreNum() may not apply (DESIGN §9:
            // dynamic core count, never hardcoded).
            coreNum_ = ap.GetCoreNum();
            if (coreNum_ == 0) {
                coreNum_ = ap.GetCoreNumAiv();
            }
            if (coreNum_ == 0) {
                coreNum_ = ap.GetCoreNumAic();
            }
            ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        } else if (compileInfo != nullptr) {
            // No platform info in TilingContext either; use whatever
            // CompileInfo has (the safety nets below handle degenerate 0)
            coreNum_ = compileInfo->coreNum;
            ubSize_ = compileInfo->ubSize;
        }
    }

    // read 11 input / 4 output raw shapes (GetStorageShape)
    for (int64_t i = 0; i < MAX_INPUT_SLOTS; ++i) {
        auto shape = ctx_->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_input_shapes_.push_back(dims);
    }
    for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; ++i) {
        auto shape = ctx_->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_output_shapes_.push_back(dims);
    }

    // ① dtype (def-driven, customer requirement 2): support + combination
    OP_CHECK_IF(!CheckDtypeSupportAndCombination(ctx_, MAX_INPUT_SLOTS, SUPPORTED_DTYPES),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    ctx_->GetNodeName(), "inputs", "unsupported",
                    "dtype check failed: need {float16, float, bfloat16}, all 11 inputs same dtype"),
                return ge::GRAPH_FAILED);

    // def-driven dtype: only dtypeSize is read for the UB split budget —
    // no dtype branch, no dtype conversion (DESIGN §9)
    ge::DataType dtype = ctx_->GetInputDesc(0)->GetDataType();
    dtype_size_ = (dtype == ge::DT_FLOAT) ? 4 : 2; // fp32 → 4, fp16/bf16 → 2

    // ② format: all ND (§2.3)
    OP_CHECK_IF(!CheckFormatSupport(ctx_, MAX_INPUT_SLOTS, MAX_OUTPUT_SLOTS, SUPPORTED_FORMATS),
                OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(ctx_->GetNodeName(), "inputs/outputs", "unsupported",
                                                       "format check failed: need ND"),
                return ge::GRAPH_FAILED);

    // ③ dimension: state rank ≤ 8 / hyper-param rank ≤ 1
    OP_CHECK_IF(!CheckMaxDimensions(raw_input_shapes_, raw_output_shapes_, MAX_RANK),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx_->GetNodeName(), "inputs/outputs", "exceeded",
                                                         "dimension check failed"),
                return ge::GRAPH_FAILED);

    // ④ attr: use_locking is a bool placeholder attr (§2.1) — the bool value
    // range {true, false} is closed and does not affect dispatch (the same
    // binary handles every attr combination); no validation-failure branch.

    // ⑤ shape: five tensors same shape (input 0/1/2/3/10)
    OP_CHECK_IF(
        !CheckShapeConsistency(raw_input_shapes_),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), "input var/m/v/vhat/grad shapes", "inconsistent",
                                               "shape_mismatch: five tensors must share one shape"),
        return ge::GRAPH_FAILED);
    // ⑤ shape: scalar hyper-param form (input 4..9 rank-0 or [1])
    OP_CHECK_IF(!CheckHyperParamShapes(raw_input_shapes_),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), "input hyper-param shapes", "invalid",
                                                       "shape_mismatch: scalar hyper-params must be rank-0 or [1]"),
                return ge::GRAPH_FAILED);

    // normalize: pad-1 → squeeze-1 → (1,) for all-scalar
    PadAndSqueeze(raw_input_shapes_, raw_output_shapes_, max_bro_shape_, normal_input_shapes_, normal_output_shapes_);
    rank_ = (int64_t)max_bro_shape_.size();

    // ⑤ broadcast compatibility final check (paradigm fallback, §9)
    OP_CHECK_IF(
        !CheckBroadcastShape(normal_input_shapes_, normal_output_shapes_, rank_),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), "input/output shapes", "incompatible",
                                               "check broadcast shape failed, shapes must be broadcast-compatible"),
        return ge::GRAPH_FAILED);

    // trace: preprocessing result
    OP_LOGI(ctx_->GetNodeName(), "GetShapeInfo done rank %ld dtype_size %ld ub %lu core %lu", rank_, dtype_size_,
            ubSize_, coreNum_);

    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// DoTilingAndSet<R> — compute and write tiling data for template rank R
// (DESIGN §9 填 TilingData 与设 TilingKey).
//
// PUBLIC-TIER fill (STATE Task 25 scope — observable contract of the public
// Tiling, validated by the public TilingUT test_tiling.cpp; must NOT
// regress):
//   1. FindSplitAxis  — UB split (empty tensor → aI=0 / aO=1 / aITail=0)
//   2. MultiCoreSplit — multi-core split (empty → totalTiles=1 / numCores=1)
//   3. perBufBytes / rank / front-padded maxBroShape / split.axis += delta
//      / numInputs / numOutputs
//   4. SetBlockDim(numCores) — dynamic core count, never 0
//
// BRANCH-TIER per-slot fill (landed test-first per branch, DESIGN §13
// milestone 3/4): the per-slot arrays inputShapes / inputStrides /
// outputShapes / outputStrides — stride precompute → front-pad delta
// shape=1 / stride=0 right-shift → unused slots 1/0 → OP_LOGI full-field
// trace (DESIGN-BRANCH-0 §2 clause 3 / DESIGN-BRANCH-1 §2 clause 3):
//   - RANK=4 tier (Branch-0, tilingKey=0): STATE Task 27 — validated by
//     test_tiling_branch0.cpp;
//   - RANK=8 tier (Branch-1, tilingKey=1): STATE Task 34 — validated by
//     test_tiling_branch1.cpp.
// The per-slot fill is RANK-agnostic (parameterized by R / delta), so both
// tiers share one code path — matching DESIGN §9 DoTilingAndSet<R> pseudocode
// (single template, no R-specific branching).
// ---------------------------------------------------------------------------
template <int64_t R>
ge::graphStatus InplaceApplyAdamWithAmsgradTiling::DoTilingAndSet()
{
    auto* tiling = ctx_->GetTilingData<InplaceApplyAdamWithAmsgradTilingData<R>>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    // coreNum_ / ubSize_ resolved in GetShapeInfo (CompileInfo primary,
    // platform API fallback) — dynamic, never hardcoded
    int64_t ubPerCore = (int64_t)ubSize_;
    // Buffer size formula (DESIGN §9 P-conclusion table): UB evenly divided
    // by PHYS_NODES (= 5) buffers, 32B down-aligned (TBuf requirement).
    int64_t perBufBytes = (ubPerCore / PHYS_NODES) & ~31LL;

    FindSplitAxis(max_bro_shape_, dtype_size_, ubPerCore, PHYS_NODES, tiling->split);    // UB split
    MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)coreNum_, tiling->multicore); // multi-core split
    tiling->perBufBytes = perBufBytes;

    tiling->rank = rank_;
    int64_t delta = R - rank_; // front-pad dim count

    // maxBroShape: front-pad 1s, right-shift the real values
    for (int64_t d = 0; d < delta; d++)
        tiling->maxBroShape[d] = 1;
    for (int64_t d = 0; d < rank_; d++)
        tiling->maxBroShape[d + delta] = max_bro_shape_[d];

    // split axis right-shifts with the front padding
    tiling->split.axis += delta;

    tiling->numInputs = (int64_t)normal_input_shapes_.size();   // = 11
    tiling->numOutputs = (int64_t)normal_output_shapes_.size(); // = 4

    // -----------------------------------------------------------------------
    // BRANCH-TIER per-slot field fill — DESIGN-BRANCH-0 §2 clause 3 /
    // DESIGN-BRANCH-1 §2 clause 3 (front-pad delta right-shift), shared by
    // both RANK tiers (RANK-agnostic: parameterized by R / delta):
    //   stride precompute (row-major; size-1 dims → stride 0, so scalar
    //   hyper-param slots 4..9 end up all-1 shape / all-0 stride — kernel
    //   takes their first element, §7 约束表) → front-pad delta dims with
    //   shape=1 / stride=0, real values right-shifted → unused slots
    //   shape=1 / stride=0 → OP_LOGI full-field trace.
    // def-driven dtype: no dtype branch — the same fill serves fp32 / fp16 /
    // bf16 (customer requirement 2; bf16 added by 2026-08-08 requirement
    // change, dtypeSize=2 same as fp16).
    // -----------------------------------------------------------------------
    // input slots 0..10: normalized shape → strides → front-pad fill
    for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++) {
        if (i < (int64_t)normal_input_shapes_.size()) {
            std::vector<int64_t> strides;
            PrecomputeInputStrides(normal_input_shapes_[i], strides);
            for (int64_t d = 0; d < delta; d++) { // front-pad dims
                tiling->inputShapes[i][d] = 1;
                tiling->inputStrides[i][d] = 0;
            }
            for (int64_t d = 0; d < rank_; d++) { // real values right-shifted
                tiling->inputShapes[i][d + delta] = normal_input_shapes_[i][d];
                tiling->inputStrides[i][d + delta] = strides[d];
            }
        } else { // unused slot
            for (int64_t d = 0; d < R; d++) {
                tiling->inputShapes[i][d] = 1;
                tiling->inputStrides[i][d] = 0;
            }
        }
    }
    // output slots 0..3: in-place aliases of var/m/v/vhat (five tensors
    // share one shape — same contract as the tensor input slots)
    for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; i++) {
        if (i < (int64_t)normal_output_shapes_.size()) {
            std::vector<int64_t> strides;
            PrecomputeOutputStrides(normal_output_shapes_[i], strides);
            for (int64_t d = 0; d < delta; d++) { // front-pad dims
                tiling->outputShapes[i][d] = 1;
                tiling->outputStrides[i][d] = 0;
            }
            for (int64_t d = 0; d < rank_; d++) { // real values right-shifted
                tiling->outputShapes[i][d + delta] = normal_output_shapes_[i][d];
                tiling->outputStrides[i][d + delta] = strides[d];
            }
        } else { // unused slot
            for (int64_t d = 0; d < R; d++) {
                tiling->outputShapes[i][d] = 1;
                tiling->outputStrides[i][d] = 0;
            }
        }
    }
    // OP_LOGI full-field trace: per-slot shape / stride arrays
    for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++) {
        OP_LOGI(ctx_->GetNodeName(), "TilingData input[%ld]: shape=%s stride=%s", i,
                Arr2String(tiling->inputShapes[i], R).c_str(), Arr2String(tiling->inputStrides[i], R).c_str());
    }
    for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; i++) {
        OP_LOGI(ctx_->GetNodeName(), "TilingData output[%ld]: shape=%s stride=%s", i,
                Arr2String(tiling->outputShapes[i], R).c_str(), Arr2String(tiling->outputStrides[i], R).c_str());
    }

    // dynamic core count; SetBlockDim(0) strictly forbidden (empty tensor → 1)
    ctx_->SetBlockDim(tiling->multicore.numCores);

    // trace: public TilingData fields (per-slot arrays traced above)
    OP_LOGI(ctx_->GetNodeName(),
            "TilingData: perBufBytes=%ld rank=%ld->R=%d "
            "maxBroShape=%s "
            "split(axis=%ld aI=%ld aO=%ld aITail=%ld) "
            "multi(numCores=%ld totalTiles=%ld tilesMain=%ld coresTail=%ld) numInputs=%ld numOutputs=%ld",
            tiling->perBufBytes, rank_, (int)R, Arr2String(tiling->maxBroShape, R).c_str(), tiling->split.axis,
            tiling->split.aI, tiling->split.aO, tiling->split.aITail, tiling->multicore.numCores,
            tiling->multicore.totalTiles, tiling->multicore.tilesMain, tiling->multicore.coresTail, tiling->numInputs,
            tiling->numOutputs);

    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// RunTiling — single path (DESIGN §9 Tiling 整体结构):
//   GetShapeInfo → rank mapping (mapped = rank ≤ 4 ? 4 : 8) →
//   DoTilingAndSet<R> → SetTilingKey. The branch decision is the RANK tier
//   only — dtype does NOT route (def-driven, framework injects DTYPE_VAR at
//   compile time, §6/§8; customer requirement 2). No empty-tensor special
//   branch: the normal path yields aI=0 / numCores=1 and the kernel
//   short-circuits with count=0 (§8).
// ---------------------------------------------------------------------------
ge::graphStatus InplaceApplyAdamWithAmsgradTiling::RunTiling()
{
    ge::graphStatus ret = GetShapeInfo();
    if (ret != ge::GRAPH_SUCCESS)
        return ret;

    int64_t mapped = (rank_ <= 4) ? 4 : 8;
    if (mapped == 4) {
        ret = DoTilingAndSet<4>();
        // tilingKey = 0 (§8): RANK_4 template (standard-rank4)
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(INPLACE_APPLY_ADAM_WITH_AMSGRAD_RANK_4));
    } else {
        ret = DoTilingAndSet<8>();
        // tilingKey = 1 (§8): RANK_8 template (standard-rank8)
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(INPLACE_APPLY_ADAM_WITH_AMSGRAD_RANK_8));
    }
    return ret;
}

// ---------------------------------------------------------------------------
// TilingFuncInplaceApplyAdamWithAmsgrad — tiling entry point called by the
// CANN runtime. After RunTiling it sets the workspace: 16MB system
// reservation kept aligned with the reference source adam_apply_one_assign
// (DESIGN §9: set explicitly even though the kernel does not use workspace
// for computation).
//
// Note: non-static on purpose — this function is also bound into the OpDef
// via this->AICore().SetTiling(...) in inplace_apply_adam_with_amsgrad_def.cpp
// (proto.md §1 `SetTiling(optiling::TilingFunc)` binding).
// ---------------------------------------------------------------------------
ge::graphStatus TilingFuncInplaceApplyAdamWithAmsgrad(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter TilingFuncInplaceApplyAdamWithAmsgrad");
    InplaceApplyAdamWithAmsgradTiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != ge::GRAPH_SUCCESS)
        return ret;
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WORKSPACE_SIZE_BYTES; // 16MB system reservation (§9)
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingPrepareForInplaceApplyAdamWithAmsgrad — compile-time preparation
// (DESIGN §9 Host 侧注册). Platform info (AIV core count, UB size) is
// obtained via the platform API — hardcoding platform parameters is
// strictly forbidden.
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForInplaceApplyAdamWithAmsgrad(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<InplaceApplyAdamWithAmsgradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    // Core count: on Ascend950DT (split AIC/AIV), this operator is
    // registered as AICore, so GetCoreNumAiv() returns 0. Use
    // GetCoreNum() (total AiCore count) as primary; fall back through
    // Aiv→Aic for devices where GetCoreNum() may not apply (DESIGN §9:
    // dynamic core count, never hardcoded).
    uint32_t coreNum = ap.GetCoreNum();
    if (coreNum == 0) {
        coreNum = ap.GetCoreNumAiv();
    }
    if (coreNum == 0) {
        coreNum = ap.GetCoreNumAic();
    }
    compileInfo->coreNum = coreNum;                                            // AiCore count
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize); // UB size
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// IMPL_OP_OPTILING — register the tiling functions with CANN
//   .Tiling(TilingFuncInplaceApplyAdamWithAmsgrad): runtime tiling entry
//   .TilingParse<InplaceApplyAdamWithAmsgradCompileInfo>(...): compile-time
//     preparation carrying platform info in the CompileInfo struct
// No .TilingInputsDataDependency(...) — this operator has no value-dependent
// inputs (all 11 inputs are runtime tensors, scalar hyper-params included).
// ---------------------------------------------------------------------------
IMPL_OP_OPTILING(InplaceApplyAdamWithAmsgrad)
    .Tiling(TilingFuncInplaceApplyAdamWithAmsgrad)
    .TilingParse<InplaceApplyAdamWithAmsgradCompileInfo>(TilingPrepareForInplaceApplyAdamWithAmsgrad);

} // namespace optiling
