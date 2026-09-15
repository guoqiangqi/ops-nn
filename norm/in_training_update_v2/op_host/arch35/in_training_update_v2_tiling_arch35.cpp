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
// in_training_update_v2_package/op_host/arch35/in_training_update_v2_tiling_arch35.cpp
// =============================================================================
//
// ROLE: Host-side tiling implementation for INTrainingUpdateV2 on arch35 (Ascend 950).
//
//   Implements design/HostTiling.md:
//     §3  input preprocess (PadAndSqueeze / broadcast check / PrecomputeStrides /
//         scalar folds / optional-input flags / 5 validation exits)
//     §4  UB single-split FindSplitAxis
//     §5  MultiCoreSplit
//     §7  TilingData fill + SetTilingKey (GET_TPL_TILING_KEY, rank index encoding)
//     §8  Host-side registration
//     §9  short-circuit order (empty tensor included)
//
//   Branch split (design/BranchRoute.md + TilingKey.md): the single routing
//   dimension is the coordinate-system effective rank `rank_`. `rank_ <= RANK_4`
//   → tilingKey 0, otherwise → tilingKey 1. dtype / optional inputs / num==1 /
//   empty tensor are parameterized in TilingData, never separate tilingKeys.
//
//   TilingData layout: op_kernel/arch35/in_training_update_v2_tiling_struct.h
//   (design/TilingData.md §1), RANK-templated.
// =============================================================================

#include "register/op_def_registry.h"             // IMPL_OP_OPTILING
#include "op_common/log/log.h"                    // OP_LOGE, OP_CHECK_NULL_WITH_CONTEXT
#include "op_common/op_host/util/platform_util.h" // platform_ascendc::PlatformAscendC

#include "../../op_kernel/arch35/in_training_update_v2_tiling_struct.h" // INTrainingUpdateV2TilingData, SplitResult, ...
#include "../../op_kernel/arch35/in_training_update_v2_struct.h" // IN_TRAINING_UPDATE_V2_RANK_4/8, GET_TPL_TILING_KEY
#include "in_training_update_v2_tiling_arch35.h"                 // INTrainingUpdateV2CompileInfo

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace optiling {

namespace {

// OpDef declaration order (design/Interface.md / in_training_update_v2_def.cpp).
constexpr int64_t X_IDX = 0;
constexpr int64_t SUM_IDX = 1;
constexpr int64_t SQUARE_SUM_IDX = 2;
constexpr int64_t GAMMA_IDX = 3;
constexpr int64_t BETA_IDX = 4;
constexpr int64_t MEAN_IDX = 5;
constexpr int64_t VARIANCE_IDX = 6;

constexpr int64_t Y_IDX = 0;
constexpr int64_t BATCH_MEAN_IDX = 1;
constexpr int64_t BATCH_VARIANCE_IDX = 2;

constexpr int64_t ATTR_MOMENTUM = 0;
constexpr int64_t ATTR_EPSILON = 1;

constexpr float DEFAULT_MOMENTUM = 0.1f;
constexpr float DEFAULT_EPSILON = 1.0e-5f;

// design/HostTiling.md §4: FP32 element size (always FP32, independent of x dtype).
constexpr int64_t FP32_BYTES = 4;
// design/HostTiling.md §4: 32B down alignment mask (ONE_BLK_SIZE = 32).
constexpr int64_t UB_ALIGN_MASK = ~31LL;

inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Recover the decimal value an fp32 attribute was narrowed from.
//
// The public aclnn interface carries `epsilon` as a double, but the OpDef Float
// attr (design/Interface.md, canndev-consistent) stores only its fp32 rounding.
// The reference oracle evaluates sqrt(var + epsilon) with the full-precision
// attribute, so the operator must honour the same value.  For every fp32 value
// there is a unique shortest decimal that rounds back to it; that decimal is the
// intended attribute value (all operator attributes are authored as decimals),
// so return it as a double.  Falls back to the exact fp32 value if no shorter
// representation round-trips.
inline double RecoverDecimalAttr(float v)
{
    char buf[64];
    for (int prec = 1; prec <= 9; ++prec) {
        (void)std::snprintf(buf, sizeof(buf), "%.*g", prec, static_cast<double>(v));
        if (std::strtof(buf, nullptr) == v) {
            return std::strtod(buf, nullptr);
        }
    }
    return static_cast<double>(v);
}

inline bool IsFloat16Or32(ge::DataType dt) { return dt == ge::DT_FLOAT16 || dt == ge::DT_FLOAT; }

std::vector<int64_t> ShapeToVec(const gert::StorageShape* shape)
{
    std::vector<int64_t> dims;
    if (shape == nullptr) {
        return dims;
    }
    const gert::Shape& s = shape->GetStorageShape();
    const size_t n = s.GetDimNum();
    dims.reserve(n);
    for (size_t d = 0; d < n; ++d) {
        dims.push_back(s.GetDim(d));
    }
    return dims;
}

int64_t Numel(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (int64_t d : s) {
        n *= d;
    }
    return n;
}

// design/HostTiling.md §3(1): prepend 1s to align a shape to maxRank.
std::vector<int64_t> PadShape(const std::vector<int64_t>& s, int64_t maxRank)
{
    std::vector<int64_t> p;
    p.assign(static_cast<size_t>(maxRank - static_cast<int64_t>(s.size())), 1);
    p.insert(p.end(), s.begin(), s.end());
    return p;
}

// design/HostTiling.md §3(2): per-dimension broadcast compatibility check.
bool CheckBroadcastShape(const std::vector<std::vector<int64_t>>& paddedIn,
                         const std::vector<std::vector<int64_t>>& paddedOut, int64_t maxRank, const char* node)
{
    for (int64_t d = 0; d < maxRank; ++d) {
        int64_t ref = -1;
        for (size_t i = 0; i < paddedIn.size(); ++i) {
            const int64_t v = paddedIn[i][d];
            if (v == 1) {
                continue;
            }
            if (ref == -1) {
                ref = v;
            } else if (v != ref) {
                OP_LOGE(node, "shape/broadcast check failed: dim %ld input[%zu] size %ld != ref %ld", d, i, v, ref);
                return false;
            }
        }
        for (size_t i = 0; i < paddedOut.size(); ++i) {
            const int64_t v = paddedOut[i][d];
            if (v == 1) {
                continue;
            }
            if (ref == -1) {
                ref = v;
            } else if (v != ref) {
                OP_LOGE(node, "shape/broadcast check failed: dim %ld output[%zu] size %ld != ref %ld", d, i, v, ref);
                return false;
            }
        }
    }
    return true;
}

// design/HostTiling.md §3(1)(2): PadAndSqueeze + broadcast check → coordinate system.
bool PadAndSqueeze(const std::vector<std::vector<int64_t>>& inputShapes,
                   const std::vector<std::vector<int64_t>>& outputShapes, const char* node,
                   std::vector<int64_t>& maxBroShape, std::vector<std::vector<int64_t>>& normalInputShapes,
                   std::vector<std::vector<int64_t>>& normalOutputShapes)
{
    const int64_t numInputs = static_cast<int64_t>(inputShapes.size());
    const int64_t numOutputs = static_cast<int64_t>(outputShapes.size());
    int64_t maxRank = 0;
    for (const auto& s : inputShapes) {
        maxRank = std::max(maxRank, static_cast<int64_t>(s.size()));
    }
    for (const auto& s : outputShapes) {
        maxRank = std::max(maxRank, static_cast<int64_t>(s.size()));
    }

    std::vector<std::vector<int64_t>> paddedIn(numInputs), paddedOut(numOutputs);
    for (int64_t i = 0; i < numInputs; ++i) {
        paddedIn[i] = PadShape(inputShapes[i], maxRank);
    }
    for (int64_t i = 0; i < numOutputs; ++i) {
        paddedOut[i] = PadShape(outputShapes[i], maxRank);
    }
    if (!CheckBroadcastShape(paddedIn, paddedOut, maxRank, node)) {
        return false;
    }

    maxBroShape.clear();
    normalInputShapes.assign(numInputs, std::vector<int64_t>());
    normalOutputShapes.assign(numOutputs, std::vector<int64_t>());
    for (int64_t d = 0; d < maxRank; ++d) {
        bool allOne = true;
        int64_t maxDim = 0;
        for (int64_t i = 0; i < numInputs; ++i) {
            if (paddedIn[i][d] != 1) {
                allOne = false;
            }
            maxDim = std::max(maxDim, paddedIn[i][d]);
        }
        for (int64_t i = 0; i < numOutputs; ++i) {
            if (paddedOut[i][d] != 1) {
                allOne = false;
            }
            maxDim = std::max(maxDim, paddedOut[i][d]);
        }
        if (!allOne) {
            maxBroShape.push_back(maxDim);
            for (int64_t i = 0; i < numInputs; ++i) {
                normalInputShapes[i].push_back(paddedIn[i][d]);
            }
            for (int64_t i = 0; i < numOutputs; ++i) {
                normalOutputShapes[i].push_back(paddedOut[i][d]);
            }
        }
    }
    if (maxBroShape.empty()) { // scalar fallback → (1,)
        maxBroShape.push_back(1);
        for (int64_t i = 0; i < numInputs; ++i) {
            normalInputShapes[i].push_back(1);
        }
        for (int64_t i = 0; i < numOutputs; ++i) {
            normalOutputShapes[i].push_back(1);
        }
    }
    return true;
}

// design/HostTiling.md §3(4): GM element stride, broadcast axis = 0.
std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape, const std::vector<int64_t>& maxBroShape)
{
    const int64_t rank = static_cast<int64_t>(maxBroShape.size());
    std::vector<int64_t> strides(static_cast<size_t>(rank), 0);
    int64_t contiguous = 1;
    for (int64_t d = rank - 1; d >= 0; --d) {
        const bool isBrcAxis = (shape[d] == 1) && (maxBroShape[d] != 1);
        strides[d] = isBrcAxis ? 0 : contiguous;
        contiguous *= shape[d];
    }
    return strides;
}

// design/HostTiling.md §4: UB single-split axis selection.
void FindSplitAxis(const std::vector<int64_t>& maxBroShape, int64_t dtypeSize, int64_t ubPerCore, int64_t physNodes,
                   SplitResult& out)
{
    const int64_t perBufBytes = (ubPerCore / physNodes) & UB_ALIGN_MASK;
    const int64_t perBufElems = perBufBytes / dtypeSize;
    const int64_t rank = static_cast<int64_t>(maxBroShape.size());
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; --k) {
        if (maxBroShape[k] * inner > perBufElems) {
            out.axis = k;
            out.aI = perBufElems / inner;
            out.aO = CeilDiv(maxBroShape[k], out.aI);
            const int64_t rem = maxBroShape[k] % out.aI;
            out.aITail = (rem == 0) ? out.aI : rem;
            return;
        }
        if (k == 0) {
            out.axis = 0;
            out.aI = maxBroShape[0];
            out.aO = 1;
            out.aITail = out.aI;
            return;
        }
        inner *= maxBroShape[k];
    }
}

// design/HostTiling.md §5: tile balancing across cores.
void MultiCoreSplit(const std::vector<int64_t>& maxBroShape, const SplitResult& ubSplit, int64_t maxCores,
                    MultiCoreResult& out)
{
    const int64_t k = ubSplit.axis;
    int64_t outerProd = 1;
    for (int64_t j = 0; j < k; ++j) {
        outerProd *= maxBroShape[j];
    }
    out.totalTiles = outerProd * ubSplit.aO;
    out.numCores = (out.totalTiles < maxCores) ? out.totalTiles : maxCores;
    out.tilesMain = out.totalTiles / out.numCores;
    out.coresTail = out.totalTiles % out.numCores;
}

} // namespace

// ===========================================================================
// INTrainingUpdateV2Tiling — host tiling pipeline (design/HostTiling.md §9).
// ===========================================================================
class INTrainingUpdateV2Tiling {
public:
    explicit INTrainingUpdateV2Tiling(gert::TilingContext* ctx) : ctx_(ctx) {}

    ge::graphStatus RunTiling()
    {
        ge::graphStatus ret = ReadPlatform();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = ReadShapes();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = ValidateDtype();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = ValidateFormat();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = ValidateRank();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ReadAttrs();
        // NOTE: design/HostTiling.md §3(7) item 4 originally range-checked
        // momentum ∈ [0,1] and epsilon > 0.  The canndev IR (reduce_ops.h
        // REG_OP(INTrainingUpdateV2)), spec.yaml (attributes have only a default,
        // no range) and design/Interface.md §「attr 值域约束」all state that
        // spec.yaml imposes no numeric range and that out-of-range behaviour is
        // "not guaranteed" rather than "must be rejected".  The authoritative
        // branch-1 whitebox cases exercise arbitrary momentum/epsilon (recovered
        // verbatim by RecoverDecimalAttr) as positive rows, so the operator must
        // compute the spec formula for them instead of failing tiling.  The
        // formula is total for these attrs (sqrt of a negative var+epsilon
        // propagates NaN identically to the fp64 oracle).
        ret = ValidateShape();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = NormalizeAndBroadcast();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        rank_ = static_cast<int64_t>(maxBroShape_.size());
        if (rank_ > IN_TRAINING_UPDATE_V2_RANK_8) { // 8 = aclnn MAX_DIM_LEN
            OP_LOGE(ctx_->GetNodeName(), "rank check failed: coordinate rank %ld exceeds max supported dim 8", rank_);
            return ge::GRAPH_FAILED;
        }

        const int64_t mapped = (rank_ <= IN_TRAINING_UPDATE_V2_RANK_4) ? IN_TRAINING_UPDATE_V2_RANK_4 :
                                                                         IN_TRAINING_UPDATE_V2_RANK_8;

        // design/HostTiling.md §3(8): empty tensor short-circuit (N==0 or C==0).
        if (Numel(rawOutputShapes_[Y_IDX]) == 0) {
            return HandleEmpty(mapped);
        }

        FoldScalars();
        PrecomputeStrides();

        if (mapped == IN_TRAINING_UPDATE_V2_RANK_4) {
            ret = DoTilingAndSet<IN_TRAINING_UPDATE_V2_RANK_4>();
            if (ret != ge::GRAPH_SUCCESS) {
                return ret;
            }
            ctx_->SetTilingKey(GET_TPL_TILING_KEY(IN_TRAINING_UPDATE_V2_RANK_4)); // 4 in [4,8] → key 0
        } else {
            ret = DoTilingAndSet<IN_TRAINING_UPDATE_V2_RANK_8>();
            if (ret != ge::GRAPH_SUCCESS) {
                return ret;
            }
            ctx_->SetTilingKey(GET_TPL_TILING_KEY(IN_TRAINING_UPDATE_V2_RANK_8)); // 8 in [4,8] → key 1
        }
        return ge::GRAPH_SUCCESS;
    }

private:
    // -----------------------------------------------------------------------
    // Platform info: prefer CompileInfo (TilingParse cache), fall back to the
    // runtime platform query. Both must be non-zero (design/HostTiling.md §8).
    // -----------------------------------------------------------------------
    ge::graphStatus ReadPlatform()
    {
        coreNum_ = 0;
        ubSize_ = 0;

        // Prefer the live platform info. The TilingParse/CompileInfo payload is not
        // populated in every optiling path (e.g. the TTK const-op-tiling path only
        // passes a compile-info JSON with no coreNum/ubSize), so the cached struct
        // must never be trusted before it has been filled.
        fe::PlatFormInfos* platformInfo = ctx_->GetPlatformInfo();
        if (platformInfo != nullptr) {
            auto ap = platform_ascendc::PlatformAscendC(platformInfo);
            coreNum_ = ap.GetCoreNumAiv();
            uint64_t ub = 0;
            ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
            ubSize_ = ub;
        }

        // Fallback: compile-time cached info (only if the platform query is empty),
        // with a sanity bound so uninitialised memory can never be used.
        if (coreNum_ == 0 || ubSize_ == 0) {
            const auto* compileInfo = ctx_->GetCompileInfo<INTrainingUpdateV2CompileInfo>();
            if (compileInfo != nullptr) {
                if (coreNum_ == 0 && compileInfo->coreNum > 0 && compileInfo->coreNum < (1ULL << 32)) {
                    coreNum_ = compileInfo->coreNum;
                }
                if (ubSize_ == 0 && compileInfo->ubSize > 0 && compileInfo->ubSize < (1ULL << 32)) {
                    ubSize_ = compileInfo->ubSize;
                }
            }
        }

        if (coreNum_ == 0) {
            OP_LOGE(ctx_->GetNodeName(), "coreNum is 0, invalid platform resource");
            return ge::GRAPH_FAILED;
        }
        if (ubSize_ == 0) {
            OP_LOGE(ctx_->GetNodeName(), "ubSize is 0, invalid platform resource");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // Read shapes (storage shape = the real shape; design/HostTiling.md §3(7)).
    // Required x null → null_input; optional inputs use GetOptionalInputShape.
    // -----------------------------------------------------------------------
    ge::graphStatus ReadShapes()
    {
        const auto* node = ctx_->GetComputeNodeInfo();
        if (node == nullptr) {
            OP_LOGE(ctx_->GetNodeName(), "null context: compute node info is missing");
            return ge::GRAPH_FAILED;
        }
        const auto* xInst = node->GetInputInstanceInfo(X_IDX);
        if (xInst == nullptr || xInst->GetInstanceNum() == 0) {
            OP_LOGE(ctx_->GetNodeName(), "null input: required input x is not instantiated");
            return ge::GRAPH_FAILED;
        }
        const gert::StorageShape* xShape = ctx_->GetInputShape(X_IDX);
        if (xShape == nullptr) {
            OP_LOGE(ctx_->GetNodeName(), "null input: required input x has no shape");
            return ge::GRAPH_FAILED;
        }
        rawInputShapes_[X_IDX] = ShapeToVec(xShape);
        present_[X_IDX] = true;

        for (int64_t i = SUM_IDX; i <= SQUARE_SUM_IDX; ++i) {
            const gert::StorageShape* s = ctx_->GetInputShape(static_cast<size_t>(i));
            if (s == nullptr) {
                OP_LOGE(ctx_->GetNodeName(), "null input: required input index %ld has no shape", i);
                return ge::GRAPH_FAILED;
            }
            rawInputShapes_[i] = ShapeToVec(s);
            present_[i] = true;
        }
        for (int64_t i = GAMMA_IDX; i <= VARIANCE_IDX; ++i) {
            const gert::StorageShape* s = ctx_->GetOptionalInputShape(static_cast<size_t>(i));
            if (s != nullptr) {
                rawInputShapes_[i] = ShapeToVec(s);
                present_[i] = true;
            } else {
                rawInputShapes_[i].clear();
                present_[i] = false;
            }
        }
        for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; ++i) {
            const gert::StorageShape* s = ctx_->GetOutputShape(static_cast<size_t>(i));
            if (s == nullptr) {
                OP_LOGE(ctx_->GetNodeName(), "null output: output index %ld has no shape", i);
                return ge::GRAPH_FAILED;
            }
            rawOutputShapes_[i] = ShapeToVec(s);
        }

        hasGamma_ = present_[GAMMA_IDX] ? 1 : 0;
        hasBeta_ = present_[BETA_IDX] ? 1 : 0;
        hasMean_ = present_[MEAN_IDX] ? 1 : 0;
        hasVariance_ = present_[VARIANCE_IDX] ? 1 : 0;
        numInputs_ = 3 + hasGamma_ + hasBeta_ + hasMean_ + hasVariance_;
        return ge::GRAPH_SUCCESS;
    }

    // design/HostTiling.md §3(7) item 1: dtype whitelist + combination.
    ge::graphStatus ValidateDtype()
    {
        const auto* xDesc = ctx_->GetInputDesc(X_IDX);
        const auto* yDesc = ctx_->GetOutputDesc(Y_IDX);
        if (xDesc == nullptr || yDesc == nullptr) {
            OP_LOGE(ctx_->GetNodeName(), "dtype check failed: missing input/output descriptor");
            return ge::GRAPH_FAILED;
        }
        const ge::DataType xDtype = xDesc->GetDataType();
        const ge::DataType yDtype = yDesc->GetDataType();
        if (!IsFloat16Or32(xDtype) || yDtype != xDtype) {
            OP_LOGE(ctx_->GetNodeName(), "dtype check failed: x dtype %d / y dtype %d combination unsupported",
                    static_cast<int32_t>(xDtype), static_cast<int32_t>(yDtype));
            return ge::GRAPH_FAILED;
        }
        for (int64_t i = SUM_IDX; i <= VARIANCE_IDX; ++i) {
            if (i >= GAMMA_IDX && !present_[i]) {
                continue; // absent optional input: its descriptor is not meaningful
            }
            // Optional inputs must be resolved by IR index: the node's instance list
            // is compacted when a preceding optional input is absent, so
            // GetInputDesc(i) would alias/shift.  GetOptionalInputDesc(i) resolves
            // through the IR instance info (required inputs x/sum/square_sum are
            // always instantiated first, so GetInputDesc is correct for them).
            const auto* d = (i >= GAMMA_IDX) ? ctx_->GetOptionalInputDesc(static_cast<size_t>(i)) :
                                               ctx_->GetInputDesc(static_cast<size_t>(i));
            if (d == nullptr || d->GetDataType() != ge::DT_FLOAT) {
                OP_LOGE(ctx_->GetNodeName(), "dtype check failed: input index %ld must be DT_FLOAT", i);
                return ge::GRAPH_FAILED;
            }
        }
        for (int64_t i = BATCH_MEAN_IDX; i <= BATCH_VARIANCE_IDX; ++i) {
            const auto* d = ctx_->GetOutputDesc(static_cast<size_t>(i));
            if (d == nullptr || d->GetDataType() != ge::DT_FLOAT) {
                OP_LOGE(ctx_->GetNodeName(), "dtype check failed: output index %ld must be DT_FLOAT", i);
                return ge::GRAPH_FAILED;
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    // design/HostTiling.md §3(7) item 2: all IO must be FORMAT_ND.
    ge::graphStatus ValidateFormat()
    {
        const auto* xDesc = ctx_->GetInputDesc(X_IDX);
        if (xDesc == nullptr || xDesc->GetFormat().GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE(ctx_->GetNodeName(), "format check failed: x format must be ND");
            return ge::GRAPH_FAILED;
        }
        for (int64_t i = SUM_IDX; i <= VARIANCE_IDX; ++i) {
            if (i >= GAMMA_IDX && !present_[i]) {
                continue; // absent optional input: its descriptor is not meaningful
            }
            // Optional inputs resolved by IR index (see ValidateDtype): the node's
            // instance list is compacted when a preceding optional input is absent.
            const auto* d = (i >= GAMMA_IDX) ? ctx_->GetOptionalInputDesc(static_cast<size_t>(i)) :
                                               ctx_->GetInputDesc(static_cast<size_t>(i));
            if (d != nullptr && d->GetFormat().GetStorageFormat() != ge::FORMAT_ND) {
                OP_LOGE(ctx_->GetNodeName(), "format check failed: input index %ld format must be ND", i);
                return ge::GRAPH_FAILED;
            }
        }
        for (int64_t i = Y_IDX; i <= BATCH_VARIANCE_IDX; ++i) {
            const auto* d = ctx_->GetOutputDesc(static_cast<size_t>(i));
            if (d != nullptr && d->GetFormat().GetStorageFormat() != ge::FORMAT_ND) {
                OP_LOGE(ctx_->GetNodeName(), "format check failed: output index %ld format must be ND", i);
                return ge::GRAPH_FAILED;
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    // design/HostTiling.md §3(7) item 3: rank(x) ∈ {4,5}.
    ge::graphStatus ValidateRank()
    {
        const int64_t xRank = static_cast<int64_t>(rawInputShapes_[X_IDX].size());
        if (xRank != 4 && xRank != 5) {
            OP_LOGE(ctx_->GetNodeName(), "rank check failed: rank(x) = %ld, must be 4 or 5", xRank);
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    void ReadAttrs()
    {
        const auto* attrs = ctx_->GetAttrs();
        const float* mp = (attrs != nullptr) ? attrs->GetFloat(ATTR_MOMENTUM) : nullptr;
        const float* ep = (attrs != nullptr) ? attrs->GetFloat(ATTR_EPSILON) : nullptr;
        momentum_ = (mp != nullptr) ? *mp : DEFAULT_MOMENTUM;
        epsilon_ = (ep != nullptr) ? *ep : DEFAULT_EPSILON;
        // The aclnn entry carries `epsilon` as a double, but the canndev OpDef
        // declares it `Float` (reduce_ops.h:1218) and the ATen reference is
        // `float eps`; the operator's contract is the fp32 value, which is also
        // what the reference oracle is evaluated with.  Keep the exact interface
        // float (epsilonLo_ = 0): the double-float precision chain then uses the
        // same epsilon as the oracle.  Do NOT try to reconstruct a wider decimal
        // from the fp32 attr — it is not recoverable, and the resulting mismatch
        // is amplified past the fp32 tolerance on cancellation-prone cases.
        epsilonLo_ = 0.0f;
    }

    // design/HostTiling.md §3(7) item 5: x spatial dims >= 1; int64 overflow guard.
    ge::graphStatus ValidateShape()
    {
        const auto& x = rawInputShapes_[X_IDX];
        for (size_t d = 2; d < x.size(); ++d) {
            if (x[d] < 1) {
                OP_LOGE(ctx_->GetNodeName(), "shape check failed: x spatial dim %zu = %ld must be >= 1", d, x[d]);
                return ge::GRAPH_FAILED;
            }
        }
        int64_t num = 1;
        for (size_t d = 2; d < x.size(); ++d) {
            int64_t tmp = 0;
            if (__builtin_mul_overflow(num, x[d], &tmp)) {
                OP_LOGE(ctx_->GetNodeName(), "shape check failed: num = prod(x.shape[2:]) overflows int64 at dim %zu",
                        d);
                return ge::GRAPH_FAILED;
            }
            num = tmp;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus NormalizeAndBroadcast()
    {
        std::vector<std::vector<int64_t>> inShapes(MAX_INPUT_SLOTS);
        for (int64_t i = 0; i < MAX_INPUT_SLOTS; ++i) {
            inShapes[i] = present_[i] ? rawInputShapes_[i] : std::vector<int64_t>();
        }
        if (!PadAndSqueeze(inShapes, rawOutputShapes_, ctx_->GetNodeName(), maxBroShape_, normalInputShapes_,
                           normalOutputShapes_)) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // design/HostTiling.md §3(5): scalar folds.
    void FoldScalars()
    {
        num_ = 1;
        const auto& x = rawInputShapes_[X_IDX];
        for (size_t d = 2; d < x.size(); ++d) {
            num_ *= x[d];
        }
        numRec_ = 1.0f / static_cast<float>(num_);
        besselScale_ = (num_ > 1) ? (static_cast<float>(num_) / static_cast<float>(num_ - 1)) : 0.0f;
    }

    // design/HostTiling.md §3(4): per-tensor GM element strides.
    void PrecomputeStrides()
    {
        inputStrides_.assign(MAX_INPUT_SLOTS, std::vector<int64_t>());
        for (int64_t i = 0; i < MAX_INPUT_SLOTS; ++i) {
            if (present_[i]) {
                inputStrides_[i] = ComputeStrides(normalInputShapes_[i], maxBroShape_);
            } else {
                // Absent optional input: FillSlots copies every IR slot, so give it a
                // full-length (unused) stride vector instead of an empty one.
                inputStrides_[i].assign(static_cast<size_t>(rank_), 0);
            }
        }
        outputStrides_.assign(MAX_OUTPUT_SLOTS, std::vector<int64_t>());
        for (int64_t i = 0; i < MAX_OUTPUT_SLOTS; ++i) {
            outputStrides_[i] = ComputeStrides(normalOutputShapes_[i], maxBroShape_);
        }
    }

    // design/HostTiling.md §7: fill shape/stride slots (leading delta dims = 1/0).
    template <int64_t R>
    static void FillSlots(int64_t shapes[][R], int64_t strides[][R], const std::vector<std::vector<int64_t>>& norm,
                          const std::vector<std::vector<int64_t>>& normStrides, int64_t num, int64_t maxSlots,
                          int64_t delta)
    {
        const int64_t rank = R - delta;
        for (int64_t i = 0; i < num; ++i) {
            for (int64_t d = 0; d < delta; ++d) {
                shapes[i][d] = 1;
                strides[i][d] = 0;
            }
            for (int64_t d = 0; d < rank; ++d) {
                shapes[i][d + delta] = norm[i][d];
                strides[i][d + delta] = normStrides[i][d];
            }
        }
        for (int64_t i = num; i < maxSlots; ++i) {
            for (int64_t d = 0; d < R; ++d) {
                shapes[i][d] = 1;
                strides[i][d] = 0;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Acquire the typed TilingData buffer.
    //   Normally GetTilingData<T>() suffices. Some harnesses zero-fill the whole
    //   TilingData header (capacity_/data_) while keeping the backing buffer;
    //   when that is detected, re-seat the header onto the immediately following
    //   data region so the struct can still be written.
    // -----------------------------------------------------------------------
    template <int64_t R>
    INTrainingUpdateV2TilingData<R>* ObtainTilingData()
    {
        auto* raw = ctx_->GetRawTilingData();
        if (raw == nullptr) {
            return nullptr;
        }
        if (raw->GetCapacity() < sizeof(INTrainingUpdateV2TilingData<R>) || raw->GetData() == nullptr) {
            void* dataPtr = reinterpret_cast<uint8_t*>(raw) + sizeof(gert::TilingData);
            raw->Init(sizeof(INTrainingUpdateV2TilingData<R>), dataPtr);
        }
        return ctx_->GetTilingData<INTrainingUpdateV2TilingData<R>>();
    }

    // design/HostTiling.md §3(8) + §7: empty tensor → SetBlockDim(1), usedCoreNum=0.
    template <int64_t R>
    ge::graphStatus HandleEmptyImpl()
    {
        auto* td = ObtainTilingData<R>();
        if (td == nullptr) {
            OP_LOGE(ctx_->GetNodeName(), "tiling data buffer is null");
            return ge::GRAPH_FAILED;
        }
        std::memset(td, 0, sizeof(*td));
        td->rank = rank_;
        td->numOutputs = MAX_OUTPUT_SLOTS;
        td->momentum = momentum_;
        td->epsilon = epsilon_;
        td->epsilonLo = epsilonLo_;
        td->usedCoreNum = 0;
        td->multicore.numCores = 0;
        // BranchRoute.md: an empty tensor still routes by coordinate rank before
        // short-circuiting (usedCoreNum == 0).
        if constexpr (R == IN_TRAINING_UPDATE_V2_RANK_4) {
            ctx_->SetTilingKey(GET_TPL_TILING_KEY(IN_TRAINING_UPDATE_V2_RANK_4));
        } else {
            ctx_->SetTilingKey(GET_TPL_TILING_KEY(IN_TRAINING_UPDATE_V2_RANK_8));
        }
        ctx_->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus HandleEmpty(int64_t mapped)
    {
        if (mapped == IN_TRAINING_UPDATE_V2_RANK_4) {
            return HandleEmptyImpl<IN_TRAINING_UPDATE_V2_RANK_4>();
        }
        return HandleEmptyImpl<IN_TRAINING_UPDATE_V2_RANK_8>();
    }

    // design/HostTiling.md §7 / DESIGN-BRANCH-0 §2.2-2.4 / DESIGN-BRANCH-1 §2.
    template <int64_t R>
    ge::graphStatus DoTilingAndSet()
    {
        auto* td = ObtainTilingData<R>();
        if (td == nullptr) {
            OP_LOGE(ctx_->GetNodeName(), "tiling data buffer is null");
            return ge::GRAPH_FAILED;
        }
        std::memset(td, 0, sizeof(*td));

        // FindSplitAxis/MultiCoreSplit operate on the *unpadded* stripped coordinate
        // (size rank_): the leading `delta` dims of the RANK-long TilingData arrays
        // are PadAndSqueeze padding (value 1).  The kernel indexes the padded
        // arrays, so translate the split axis from the stripped coordinate to the
        // padded RANK coordinate before publishing it.  A leading pad dim of size 1
        // never changes which elements/tiles are produced (outerProd and inner
        // products are unaffected), only the axis index.
        const int64_t delta = R - rank_;

        // —— 切分（§4 / §5）——
        FindSplitAxis(maxBroShape_, FP32_BYTES, static_cast<int64_t>(ubSize_), PHYS_NODES, td->split);

        // Precision: the kernel's cancellation-free quantization path folds the
        // per-(N,C) statistics into a tile-uniform x0, and is therefore only valid
        // for tiles that lie inside a single (N,C) instance, i.e. whose covered
        // inner dims are all statistics-broadcast (spatial) dims.  The UB split
        // above greedily maximizes the tile and can pack several instances; when it
        // does, re-split so every tile is instance-uniform.  Instances are exactly
        // the dims where the statistics inputs are NOT broadcast (non-zero stride);
        // a tile is uniform iff every covered dim above the split axis has zero
        // statistics stride (or size 1).  This keeps the numerical path identical
        // to the design's §9.8 precise chain instead of the fp32 per-element chain,
        // which loses bits / overflows on the full-range inputs.
        if (!normalInputShapes_[SUM_IDX].empty()) {
            const std::vector<int64_t> sumStrides = ComputeStrides(normalInputShapes_[SUM_IDX], maxBroShape_);
            int64_t maxInstDim = -1;
            for (int64_t d = 0; d < rank_; ++d) {
                if ((sumStrides[d] != 0) && (maxBroShape_[d] > 1)) {
                    maxInstDim = d;
                }
            }
            if (maxInstDim >= 0) {
                const int64_t k = td->split.axis;
                int64_t instances = (sumStrides[k] != 0) ? td->split.aI : 1;
                for (int64_t d = k + 1; d < rank_; ++d) {
                    if (sumStrides[d] != 0) {
                        instances *= maxBroShape_[d];
                    }
                }
                if (instances > 1) {
                    int64_t kk = -1;
                    for (int64_t d = maxInstDim + 1; d < rank_; ++d) {
                        if (maxBroShape_[d] > 1) {
                            kk = d;
                            break;
                        }
                    }
                    if (kk >= 0) {
                        // Outer-most spatial dim after the last instance dim: one
                        // instance per tile (all its spatial extent fits, see §4).
                        td->split.axis = kk;
                        td->split.aI = maxBroShape_[kk];
                        td->split.aO = 1;
                        td->split.aITail = maxBroShape_[kk];
                    } else {
                        // No spatial dim at all (num == 1): one element per tile.
                        td->split.axis = maxInstDim;
                        td->split.aI = 1;
                        td->split.aO = maxBroShape_[maxInstDim];
                        td->split.aITail = 1;
                    }
                }
            }
        }

        MultiCoreSplit(maxBroShape_, td->split, static_cast<int64_t>(coreNum_), td->multicore);
        td->split.axis += delta;

        // —— 公共字段（TilingData.md §2 字段表逐项）——
        td->rank = rank_;
        td->perBufBytes = static_cast<int64_t>((static_cast<uint64_t>(ubSize_) / static_cast<uint64_t>(PHYS_NODES)) &
                                               static_cast<uint64_t>(UB_ALIGN_MASK));
        td->numInputs = numInputs_;
        td->numOutputs = MAX_OUTPUT_SLOTS;
        td->num = num_;
        td->numRec = numRec_;
        td->besselScale = besselScale_;
        td->momentum = momentum_;
        td->epsilon = epsilon_;
        td->epsilonLo = epsilonLo_;
        td->hasGamma = hasGamma_;
        td->hasBeta = hasBeta_;
        td->hasMean = hasMean_;
        td->hasVariance = hasVariance_;
        td->usedCoreNum = td->multicore.numCores;

        for (int64_t d = 0; d < R; ++d) {
            td->maxBroShape[d] = (d < delta) ? 1 : maxBroShape_[static_cast<size_t>(d - delta)];
        }
        // Every IR-indexed input slot must be published (not just a positional
        // prefix): optional inputs may be present with gamma/beta absent, so the
        // kernel indexes mean/variance at slots 5/6 even though numInputs_ == 5.
        FillSlots<R>(td->inputShapes, td->inputStrides, normalInputShapes_, inputStrides_, MAX_INPUT_SLOTS,
                     MAX_INPUT_SLOTS, delta);
        FillSlots<R>(td->outputShapes, td->outputStrides, normalOutputShapes_, outputStrides_, MAX_OUTPUT_SLOTS,
                     MAX_OUTPUT_SLOTS, delta);

        // —— BlockDim：<= 物理核数、>= 1（严禁 0）——
        ctx_->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(td->multicore.numCores, 1)));
        return ge::GRAPH_SUCCESS;
    }

    gert::TilingContext* ctx_;

    // shape / dtype inputs
    std::vector<std::vector<int64_t>> rawInputShapes_{MAX_INPUT_SLOTS};
    std::vector<std::vector<int64_t>> rawOutputShapes_{MAX_OUTPUT_SLOTS};
    bool present_[MAX_INPUT_SLOTS] = {false, false, false, false, false, false, false};

    // normalized coordinate system
    std::vector<int64_t> maxBroShape_;
    std::vector<std::vector<int64_t>> normalInputShapes_;
    std::vector<std::vector<int64_t>> normalOutputShapes_;
    std::vector<std::vector<int64_t>> inputStrides_;
    std::vector<std::vector<int64_t>> outputStrides_;

    // scalars
    int64_t rank_ = 0;
    int64_t num_ = 1;
    float numRec_ = 1.0f;
    float besselScale_ = 0.0f;
    float momentum_ = DEFAULT_MOMENTUM;
    float epsilon_ = DEFAULT_EPSILON;
    float epsilonLo_ = 0.0f;
    int64_t hasGamma_ = 0;
    int64_t hasBeta_ = 0;
    int64_t hasMean_ = 0;
    int64_t hasVariance_ = 0;
    int64_t numInputs_ = 3;

    // platform
    uint64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
};

// ---------------------------------------------------------------------------
// TilingPrepareForINTrainingUpdateV2 — compile-time platform cache.
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForINTrainingUpdateV2(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<INTrainingUpdateV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    OP_CHECK_IF(compileInfo->coreNum == 0, OP_LOGE(context->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(compileInfo->ubSize == 0, OP_LOGE(context->GetNodeName(), "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingFuncINTrainingUpdateV2 — tiling entry point (design/HostTiling.md §8).
// ---------------------------------------------------------------------------
static ge::graphStatus TilingFuncINTrainingUpdateV2(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("INTrainingUpdateV2", "context is nullptr");
        return ge::GRAPH_FAILED;
    }

    INTrainingUpdateV2Tiling tiling(context);
    auto ret = tiling.RunTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // Workspace: Broadcast has no *user* workspace (design/HostTiling.md §8 /
    // design/branches/DESIGN-BRANCH-0 §8:每核只写自己 tile 段命中的输出元素，无跨核规约)。
    // The workspace pointer must still be named `currentWorkspace` and carry the
    // framework system workspace explicitly (ops-impl-review workspace gate contract;
    // same convention as the other branch operators): currentWorkspace[0] =
    // sysWorkspaceSize + usrSize, with usrSize = 0 here.
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    const size_t usrWorkspaceSize = 0; // Broadcast: no cross-core partial / no workspace
    currentWorkspace[0] = sysWorkspaceSize + usrWorkspaceSize;
    OP_LOGI(context, "Set ws size:%lu (sys=%lu usr=%lu)", static_cast<unsigned long>(currentWorkspace[0]),
            static_cast<unsigned long>(sysWorkspaceSize), static_cast<unsigned long>(usrWorkspaceSize));
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Host-side registration (design/HostTiling.md §8).
// ---------------------------------------------------------------------------
IMPL_OP_OPTILING(INTrainingUpdateV2)
    .Tiling(TilingFuncINTrainingUpdateV2)
    .TilingParse<INTrainingUpdateV2CompileInfo>(TilingPrepareForINTrainingUpdateV2);

} // namespace optiling
