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
 * \file l2_normalize_tiling.cpp
 * \brief L2Normalize arch35 (Ascend950) tiling (DESIGN.md §3.4).
 *
 * Flow: input/attr validation (public error contract) -> platform info
 * (PlatformAscendC, no hardcoded core count / UB size) -> axis normalization
 * (negative axes folded by rank, out-of-range rejected, equivalent dedup) ->
 * dimension collapse (A/R marking, size-1 A-dim elimination, adjacent merge) ->
 * partition/mode decision (priority table) -> per-template tile parameters ->
 * TilingData write + ASCENDC_TPL_SEL_PARAM + SetBlockDim.
 *
 * eps is passed through verbatim: NO value/range validation is allowed
 * (spec attributes.eps.semantics red line).
 */

#include <algorithm>
#include <string>
#include <vector>
#include <graph/utils/type_utils.h>
#include "l2_normalize_tiling.h"
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "error_util.h"
#include "../../op_kernel/arch35/l2_normalize_tiling_data.h"
#include "../../op_kernel/arch35/l2_normalize_tiling_key.h"

using namespace ge;

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;
using Ops::Base::ToString;

constexpr int32_t INPUT_X_IDX = 0;
constexpr int32_t OUTPUT_Y_IDX = 0;
constexpr int64_t ATTR_AXIS_IDX = 0;
constexpr int64_t ATTR_EPS_IDX = 1;
constexpr int64_t RANK_MIN = 1; // spec: 1 <= rank(x) <= 8
constexpr int64_t RANK_MAX = 8;
constexpr int64_t MIN_TILING_BITS = 4 * 1024 * 8; // 4KB per-core minimum work, in bits
constexpr int64_t ELEM_ALIGN_FACTOR = 512;        // elewise per-core 512-element alignment
constexpr int64_t BUFFER_NUM_ELEWISE = 4;         // in x2 + out x2 double buffers
constexpr int64_t ELEWISE_ALIGN_BYTES = 256;      // ubFormer 256B down-alignment granularity
constexpr int64_t FLOAT_BYTE = 4;
constexpr int64_t FP32_BLOCK = 8;         // fp32 elements per 32B block
constexpr int64_t UB_RESERVED = 8 * 1024; // TQue/TBuf alignment + scheduling margin
// 2 * VL row alignment for Pattern::Reduce::AR (fp32 lanes; VECTOR_REG_WIDTH 256B / 4B).
// Architectural alignment constant, not a core/UB capacity literal.
constexpr int64_t AR_ROW_ALIGN_2VL = 128;
constexpr int64_t VL_FP32 = 64;             // fp32 lanes per vector register
constexpr int64_t REDUCE_TMPBUF_MIN = 4096; // ReduceSum sharedTmpBuffer lower bound
constexpr int64_t ARA_REPEAT_MAX = 255;     // repeatTimes (uint8) upper bound
constexpr uint32_t WS_SYS_SIZE = 0U;        // no workspace: all reductions stay on-core

// TilingKey partition/mode semantic values (must exist in the ASCENDC_TPL DECL lists).
constexpr uint32_t TPL_PARTITION_ELEMENTWISE = L2_NORMALIZE_TPL_PARTITION_ELEMENTWISE;
constexpr uint32_t TPL_PARTITION_REDUCTION = L2_NORMALIZE_TPL_PARTITION_REDUCTION;
constexpr uint32_t TPL_MODE_EMPTY = L2_NORMALIZE_TPL_MODE_EMPTY;
constexpr uint32_t TPL_MODE_ELEWISE = L2_NORMALIZE_TPL_MODE_ELEWISE;
constexpr uint32_t TPL_MODE_AR_FULLLOAD = L2_NORMALIZE_TPL_MODE_AR_FULLLOAD;
constexpr uint32_t TPL_MODE_AR_SPLIT_D = L2_NORMALIZE_TPL_MODE_AR_SPLIT_D;
constexpr uint32_t TPL_MODE_ARA_STRIDED = L2_NORMALIZE_TPL_MODE_ARA_STRIDED;
constexpr uint32_t TPL_MODE_MULTI_SEG = L2_NORMALIZE_TPL_MODE_MULTI_SEG;

// Collapsed A/R alternating sequence (capacity 9 slots, DESIGN.md §3.3/§3.5(5)).
constexpr int32_t COLLAPSE_CAP = 9;

struct CollapsedInfo {
    uint64_t shape[COLLAPSE_CAP] = {0};
    uint64_t strides[COLLAPSE_CAP] = {0};
    bool isReduce[COLLAPSE_CAP] = {false};
    int32_t dimNum = 0;       // collapsed dim count (0 when the axis list is empty)
    uint32_t segCount = 0;    // R-segment count
    uint64_t a1Size = 1;      // A product before the first R segment
    uint64_t rSize = 0;       // first R-segment length
    uint64_t a0Size = 1;      // A product right of the first R segment
    uint64_t innerA0Size = 1; // A product right of the LAST R segment (innermost A0)
    uint64_t totalASize = 1;  // product of all collapsed A dims
    uint64_t totalNum = 0;
};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckDtype(gert::TilingContext* context, int64_t& dtypeBits)
{
    auto xDesc = context->GetInputDesc(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    OP_CHECK_IF((xDtype != ge::DataType::DT_FLOAT16 && xDtype != ge::DataType::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", ToString(xDtype).c_str(), "FLOAT or FLOAT16"),
                return ge::GRAPH_FAILED);
    auto yDesc = context->GetOutputDesc(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_IF(yDesc->GetDataType() != xDtype,
                OP_LOGE(context->GetNodeName(), "The dtypes of x and y must be the same."), return ge::GRAPH_FAILED);
    dtypeBits = (xDtype == ge::DataType::DT_FLOAT16) ? 16 : 32;
    return ge::GRAPH_SUCCESS;
}

// Reads the axis/eps attributes; normalizes negative axes by rank, rejects out-of-range
// values (attribute_value_out_of_range), and applies equivalent dedup (sorted unique).
// eps is read verbatim - no value/range validation (spec red line).
static ge::graphStatus ResolveAttrs(gert::TilingContext* context, int64_t rank, std::vector<int64_t>& axisList,
                                    float& eps)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::ContinuousVector* axisAttr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_AXIS_IDX);
    if (axisAttr != nullptr && axisAttr->GetSize() > 0) {
        const int64_t* axisData = reinterpret_cast<const int64_t*>(axisAttr->GetData());
        const size_t axisNum = axisAttr->GetSize();
        axisList.reserve(axisNum);
        for (size_t i = 0; i < axisNum; i++) {
            int64_t axisVal = axisData[i];
            if (axisVal < 0) {
                axisVal += rank; // negative axis folded by rank
            }
            if (axisVal < 0 || axisVal >= rank) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "axis",
                                                      std::to_string(axisData[i]).c_str(),
                                                      ("the resolved axis must be within [-rank, rank) = [" +
                                                       std::to_string(-rank) + ", " + std::to_string(rank) + ")")
                                                          .c_str());
                return ge::GRAPH_FAILED;
            }
            axisList.push_back(axisVal);
        }
        // Equivalent dedup (matches the canndev classifier list(set(axis)) behaviour);
        // not a publicly promised capability.
        std::sort(axisList.begin(), axisList.end());
        axisList.erase(std::unique(axisList.begin(), axisList.end()), axisList.end());
    }

    const float* epsAttr = attrs->GetFloat(ATTR_EPS_IDX);
    eps = (epsAttr != nullptr) ? *epsAttr : 1e-4f; // default only; no range check by contract
    return ge::GRAPH_SUCCESS;
}

// Dimension collapse (DESIGN.md §3.4 Step 3): mark every dim A (kept) / R (reduced),
// eliminate size-1 redundant A dims (size-1 R dims are KEPT - a length-1 reduce axis
// stays routable), merge adjacent same-type dims, then derive the alternating
// shape/strides sequence, segment accounting, and the A-side decompositions.
static void CollapseDims(const gert::Shape& xShape, const std::vector<int64_t>& axisList, CollapsedInfo& info)
{
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    std::vector<bool> isReduce(static_cast<size_t>(rank), false);
    for (int64_t a : axisList) {
        isReduce[static_cast<size_t>(a)] = true;
    }

    info.totalNum = 1;
    for (int64_t i = 0; i < rank; i++) {
        info.totalNum *= static_cast<uint64_t>(xShape.GetDim(i));
    }

    // Pass 1: drop size-1 A dims (keep every R dim), tag the survivors.
    std::vector<std::pair<int64_t, bool>> kept; // (size, isReduce)
    kept.reserve(static_cast<size_t>(rank));
    for (int64_t i = 0; i < rank; i++) {
        const int64_t dim = xShape.GetDim(i);
        if (!isReduce[static_cast<size_t>(i)] && dim == 1) {
            continue; // redundant A dim eliminated
        }
        kept.emplace_back(dim, isReduce[static_cast<size_t>(i)]);
    }

    // Pass 2: merge adjacent same-type dims (products).
    std::vector<std::pair<int64_t, bool>> merged;
    merged.reserve(kept.size());
    for (const auto& kv : kept) {
        if (!merged.empty() && merged.back().second == kv.second) {
            merged.back().first *= kv.first;
        } else {
            merged.push_back(kv);
        }
    }

    // Pass 3: shape/strides (row-major contiguous) + segment/A-side accounting.
    const int32_t dimNum = static_cast<int32_t>(merged.size());
    info.dimNum = dimNum;
    for (int32_t i = 0; i < dimNum && i < COLLAPSE_CAP; i++) {
        info.shape[i] = static_cast<uint64_t>(merged[static_cast<size_t>(i)].first);
        info.isReduce[i] = merged[static_cast<size_t>(i)].second;
    }
    uint64_t stride = 1;
    for (int32_t i = dimNum - 1; i >= 0; i--) {
        info.strides[i] = stride;
        stride *= info.shape[i];
    }

    info.segCount = 0;
    info.a1Size = 1;
    info.rSize = 0;
    info.a0Size = 1;
    info.innerA0Size = 1;
    info.totalASize = 1;
    int32_t rSegSeen = 0;
    for (int32_t i = 0; i < dimNum; i++) {
        if (info.isReduce[i]) {
            if (rSegSeen == 0) {
                info.rSize = info.shape[i];
            }
            rSegSeen++;
            if (i == 0 || !info.isReduce[i - 1]) {
                info.segCount++; // new R segment
                if (info.segCount >= 2) {
                    // A block between two R segments belongs to the inner A0 of the
                    // previous segment; the running innerA0Size restarts below.
                    info.innerA0Size = 1;
                }
            }
        } else {
            info.totalASize *= info.shape[i];
            if (rSegSeen == 0) {
                info.a1Size *= info.shape[i]; // A product before the first R segment
            } else {
                info.a0Size *= info.shape[i];      // A product right of the first R segment
                info.innerA0Size *= info.shape[i]; // A product right of the last R segment
            }
        }
    }
}

// ReduceSum sharedTmpBuffer size (DESIGN.md §3.9):
// repeats = ceil(len / 64); bytes = ceil(repeats / 8) * 8 * 4; floor 4096.
static int64_t ComputeReduceBufSize(int64_t rLengthAlign)
{
    int64_t repeats = CeilDiv(rLengthAlign, VL_FP32);
    int64_t tmpBufSize = CeilAlign(repeats, static_cast<int64_t>(8)) * 8 * FLOAT_BYTE;
    return std::max(tmpBufSize, REDUCE_TMPBUF_MIN);
}

// Max resident rows for the AR full-load layout (DESIGN.md §3.10):
// (2*es + 2*es + 4)*U*B + AlignUp(U, VL)*4 + max(ComputeReduceBufSize(U*B), 4096)
//     <= ubSize - UB_RESERVED.
// Solves downward from a coarse upper bound (all terms are monotone in U).
static int64_t SolveArFullLoadRows(int64_t colsAlign2VL, int64_t es, int64_t ubBudget)
{
    const int64_t perElemBytes = 4 * es + 4; // in x2 + out x2 + sq (fp32)
    if (colsAlign2VL <= 0 || perElemBytes <= 0 || ubBudget <= REDUCE_TMPBUF_MIN) {
        return 0;
    }
    int64_t coarse = FloorDiv(ubBudget - REDUCE_TMPBUF_MIN - VL_FP32 * FLOAT_BYTE, perElemBytes * colsAlign2VL);
    int64_t u = std::max<int64_t>(coarse, 1);
    while (u >= 1) {
        int64_t bytes = perElemBytes * u * colsAlign2VL + CeilAlign(u, VL_FP32) * FLOAT_BYTE +
                        ComputeReduceBufSize(u * colsAlign2VL);
        if (bytes <= ubBudget) {
            return u;
        }
        u--;
    }
    return 0; // even a single row does not fit -> beyond the full-load threshold
}

// ARA rChunkMax two-step formula (DESIGN.md §3.4 Step 4):
// 1) R_ub from the row-batch UB inequality with tmpBuf at its 4096 floor;
// 2) re-verify with the exact ComputeReduceBufSize(R_ub * alignedCols), decrement on
//    violation (monotone -> converges);
// 3) clamp by the repeat upper bound: rChunkMax = max(1, min(rSize, 255, R_ub)).
static int64_t SolveAraChunkMax(int64_t rSize, int64_t alignedCols, int64_t es, int64_t ubBudget)
{
    const int64_t perElemBytes = 4 * es + 4;
    if (alignedCols <= 0) {
        return 0;
    }
    int64_t rUb = FloorDiv(ubBudget - static_cast<int64_t>(alignedCols) * FLOAT_BYTE - REDUCE_TMPBUF_MIN,
                           perElemBytes * alignedCols);
    rUb = std::max<int64_t>(rUb, 1);
    while (rUb >= 1) {
        int64_t bytes = perElemBytes * rUb * alignedCols + alignedCols * FLOAT_BYTE +
                        ComputeReduceBufSize(rUb * alignedCols);
        if (bytes <= ubBudget) {
            break;
        }
        rUb--;
    }
    int64_t rChunkMax = std::min(std::min(rSize, ARA_REPEAT_MAX), rUb);
    return std::max<int64_t>(rChunkMax, 1);
}

// A0-tile column bound: the largest 32B-aligned column count that keeps at least one
// rChunk row of every named buffer inside the budget (v1 conservative stand-in for the
// three-constraint minimum; the ARA/MULTI_SEG kernels are integrated in iteration 2).
static int64_t SolveAraTileCols(int64_t a0Size, int64_t es, int64_t ubBudget)
{
    int64_t maxCols = FloorDiv(ubBudget - REDUCE_TMPBUF_MIN, 4 * es + 8);
    maxCols = FloorAlign(maxCols, FP32_BLOCK);
    maxCols = std::max<int64_t>(maxCols, FP32_BLOCK);
    return std::min(a0Size, maxCols);
}

static ge::graphStatus FillElewiseTiling(gert::TilingContext* context, const gert::Shape& xShape, int64_t dtypeBits,
                                         int64_t coreNum, int64_t ubSize, float eps)
{
    const int64_t totalNum = xShape.GetShapeSize();
    // Cores: at least 4KB (bits) of data per core, capped by the available AIV count.
    int64_t coreNumUsed = CeilDiv(totalNum * dtypeBits, MIN_TILING_BITS);
    coreNumUsed = std::min(coreNumUsed, coreNum);
    coreNumUsed = std::max<int64_t>(coreNumUsed, 1);

    const int64_t blockFormer = CeilAlign(CeilDiv(totalNum, coreNumUsed), ELEM_ALIGN_FACTOR);
    const int64_t blockNum = CeilDiv(totalNum, blockFormer);
    const int64_t blockTail = totalNum - (blockNum - 1) * blockFormer;

    // ubFormer: max element count of one tile instance under in x2 + out x2 double
    // buffering, 256B down-aligned (alignment granularity fp32=64 / fp16=128 elements).
    const int64_t alignGranularity = ELEWISE_ALIGN_BYTES / (dtypeBits / 8);
    int64_t maxElemNum = FloorDiv((ubSize - UB_RESERVED) * 8, BUFFER_NUM_ELEWISE * dtypeBits);
    int64_t ubFormer = std::max(FloorAlign(maxElemNum, alignGranularity), alignGranularity);

    L2NormalizeElewiseTilingData* tiling = context->GetTilingData<L2NormalizeElewiseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->eps = eps;
    tiling->usedCoreNum = static_cast<int32_t>(blockNum);
    tiling->totalNum = totalNum;
    tiling->blockFormer = blockFormer;
    tiling->blockNum = blockNum;
    tiling->blockTail = blockTail;
    tiling->ubFormer = ubFormer;
    tiling->ubLoopOfFormerBlock = blockFormer / ubFormer;
    tiling->ubTailOfFormerBlock = blockFormer % ubFormer;
    tiling->ubLoopOfTailBlock = blockTail / ubFormer;
    tiling->ubTailOfTailBlock = blockTail % ubFormer;

    context->SetBlockDim(static_cast<uint32_t>(blockNum > 0 ? blockNum : 1));
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(TPL_PARTITION_ELEMENTWISE),
                          static_cast<uint64_t>(TPL_MODE_ELEWISE));
    OP_LOGI(context->GetNodeName(),
            "L2Normalize tiling ELEWISE: totalNum=%ld blockFormer=%ld blockNum=%ld blockTail=%ld ubFormer=%ld",
            totalNum, blockFormer, blockNum, blockTail, ubFormer);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillEmptyTiling(gert::TilingContext* context, float eps)
{
    L2NormalizeReductionTilingData* tiling = context->GetTilingData<L2NormalizeReductionTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    // EMPTY: only eps and usedCoreNum = 1; no data access, no semantics promised.
    tiling->eps = eps;
    tiling->usedCoreNum = 1;
    context->SetBlockDim(1);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(TPL_PARTITION_REDUCTION),
                          static_cast<uint64_t>(TPL_MODE_EMPTY));
    OP_LOGI(context->GetNodeName(), "L2Normalize tiling EMPTY: totalNum == 0, no data access.");
    return ge::GRAPH_SUCCESS;
}

// Copies the collapsed sequence + the common reduction fields into the tiling struct.
static void FillCommonReductionFields(L2NormalizeReductionTilingData* tiling, const CollapsedInfo& info, float eps,
                                      int64_t blockFactor, int64_t usedCoreNum, int64_t tailCoreTiles)
{
    tiling->eps = eps;
    tiling->usedCoreNum = static_cast<int32_t>(usedCoreNum);
    for (int32_t i = 0; i < COLLAPSE_CAP; i++) {
        tiling->shape[i] = info.shape[i];
        tiling->strides[i] = info.strides[i];
    }
    tiling->segCount = info.segCount;
    tiling->a1Size = info.a1Size;
    tiling->rSize = info.rSize;
    tiling->a0Size = info.a0Size;
    tiling->blockFactor = static_cast<uint64_t>(blockFactor);
    tiling->tailCoreTiles = static_cast<uint64_t>(tailCoreTiles);
}

// Row-split (AR family): rows spread across cores, one row fully accumulated on-core.
static void SplitRowsByCore(int64_t rows, int64_t coreNum, int64_t& blockFactor, int64_t& usedCoreNum,
                            int64_t& tailCoreTiles)
{
    blockFactor = std::max(CeilDiv(rows, coreNum), static_cast<int64_t>(1));
    usedCoreNum = CeilDiv(rows, blockFactor);
    tailCoreTiles = rows - (usedCoreNum - 1) * blockFactor;
}

static ge::graphStatus FillArFullLoadTiling(gert::TilingContext* context, const CollapsedInfo& info, int64_t ubFactorN,
                                            int64_t coreNum, float eps)
{
    const int64_t rows = static_cast<int64_t>(info.a1Size);
    int64_t blockFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t tailCoreTiles = 0;
    SplitRowsByCore(rows, coreNum, blockFactor, usedCoreNum, tailCoreTiles);

    L2NormalizeReductionTilingData* tiling = context->GetTilingData<L2NormalizeReductionTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    FillCommonReductionFields(tiling, info, eps, blockFactor, usedCoreNum, tailCoreTiles);
    tiling->tilesTotal = info.a1Size; // AR: one work unit per row
    tiling->colsAlign2VL = static_cast<uint64_t>(CeilAlign(static_cast<int64_t>(info.rSize), AR_ROW_ALIGN_2VL));
    tiling->ubFactorN = static_cast<uint64_t>(ubFactorN);
    tiling->numChunks = 1; // full-load: a single chunk covers the whole row
    tiling->chunkCols = info.rSize;
    tiling->lastChunkSize = info.rSize;
    tiling->tileA0Len = 0; // ARA family unused
    tiling->alignedCols = 0;
    tiling->a0Outer = 0;
    tiling->rChunkMax = 0;
    tiling->rChunk = 0;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum > 0 ? usedCoreNum : 1));
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(TPL_PARTITION_REDUCTION),
                          static_cast<uint64_t>(TPL_MODE_AR_FULLLOAD));
    OP_LOGI(context->GetNodeName(),
            "L2Normalize tiling AR_FULLLOAD: rows=%ld rSize=%lu colsAlign2VL=%lu ubFactorN=%ld blockFactor=%ld "
            "usedCore=%ld",
            rows, info.rSize, tiling->colsAlign2VL, ubFactorN, blockFactor, usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillArSplitDTiling(gert::TilingContext* context, const CollapsedInfo& info, int64_t es,
                                          int64_t coreNum, int64_t ubBudget, float eps)
{
    const int64_t rSize = static_cast<int64_t>(info.rSize);
    const int64_t rows = static_cast<int64_t>(info.a1Size);

    // chunkCols from the UB inequality (DESIGN.md §3.10):
    // (4*es + 4)*C + 4096(tmpBuf) + 32(chunkResult) + 4(tmpSum) <= ubSize - UB_RESERVED.
    int64_t chunkCols = FloorDiv(ubBudget - REDUCE_TMPBUF_MIN - 32 - 4, 4 * es + 4);
    chunkCols = std::max(FloorAlign(chunkCols, FP32_BLOCK), FP32_BLOCK);
    chunkCols = std::min(chunkCols, rSize);
    const int64_t numChunks = CeilDiv(rSize, chunkCols);
    const int64_t lastChunkSize = rSize - (numChunks - 1) * chunkCols;

    int64_t blockFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t tailCoreTiles = 0;
    SplitRowsByCore(rows, coreNum, blockFactor, usedCoreNum, tailCoreTiles);

    L2NormalizeReductionTilingData* tiling = context->GetTilingData<L2NormalizeReductionTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    FillCommonReductionFields(tiling, info, eps, blockFactor, usedCoreNum, tailCoreTiles);
    tiling->tilesTotal = info.a1Size;
    tiling->colsAlign2VL = static_cast<uint64_t>(CeilAlign(rSize, AR_ROW_ALIGN_2VL));
    tiling->ubFactorN = 1; // split-D: row-wise two-pass scan
    tiling->numChunks = static_cast<uint64_t>(numChunks);
    tiling->chunkCols = static_cast<uint64_t>(chunkCols);
    tiling->lastChunkSize = static_cast<uint64_t>(lastChunkSize);
    tiling->tileA0Len = 0; // ARA family unused
    tiling->alignedCols = 0;
    tiling->a0Outer = 0;
    tiling->rChunkMax = 0;
    tiling->rChunk = 0;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum > 0 ? usedCoreNum : 1));
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(TPL_PARTITION_REDUCTION),
                          static_cast<uint64_t>(TPL_MODE_AR_SPLIT_D));
    OP_LOGI(context->GetNodeName(),
            "L2Normalize tiling AR_SPLIT_D: rows=%ld rSize=%ld chunkCols=%ld numChunks=%ld usedCore=%ld", rows, rSize,
            chunkCols, numChunks, usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

// Shared ARA/MULTI_SEG column-and-row-batch parameter block (the iteration-2 kernels
// read these; the v1 host derives them per the DESIGN two-step formulas).
struct AraTileParams {
    int64_t tileA0Len = 0;
    int64_t alignedCols = 0;
    int64_t a0Outer = 1;
    int64_t rChunkMax = 0;
    int64_t rChunk = 0;
};

static void SolveAraTileParams(AraTileParams& params, int64_t a0Size, int64_t rSize, int64_t es, int64_t ubBudget)
{
    params.tileA0Len = SolveAraTileCols(a0Size, es, ubBudget);
    params.alignedCols = CeilAlign(params.tileA0Len, FP32_BLOCK);
    params.a0Outer = CeilDiv(a0Size, params.tileA0Len);
    params.rChunkMax = SolveAraChunkMax(rSize, params.alignedCols, es, ubBudget);
    params.rChunk = std::min(rSize, params.rChunkMax); // == rSize <-> full-load form
}

static ge::graphStatus FillAraStridedTiling(gert::TilingContext* context, const CollapsedInfo& info, int64_t es,
                                            int64_t coreNum, int64_t ubBudget, float eps)
{
    const int64_t rSize = static_cast<int64_t>(info.rSize);
    const int64_t a0Size = static_cast<int64_t>(info.a0Size);

    AraTileParams params;
    SolveAraTileParams(params, a0Size, rSize, es, ubBudget);

    const int64_t tilesTotal = static_cast<int64_t>(info.a1Size) * params.a0Outer;
    int64_t blockFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t tailCoreTiles = 0;
    SplitRowsByCore(tilesTotal, coreNum, blockFactor, usedCoreNum, tailCoreTiles);

    L2NormalizeReductionTilingData* tiling = context->GetTilingData<L2NormalizeReductionTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    FillCommonReductionFields(tiling, info, eps, blockFactor, usedCoreNum, tailCoreTiles);
    tiling->tilesTotal = static_cast<uint64_t>(tilesTotal); // ARA: a1Size * a0Outer work units
    tiling->colsAlign2VL = static_cast<uint64_t>(CeilAlign(rSize, AR_ROW_ALIGN_2VL));
    tiling->ubFactorN = 0; // AR family unused
    tiling->numChunks = 0;
    tiling->chunkCols = 0;
    tiling->lastChunkSize = 0;
    tiling->tileA0Len = params.tileA0Len;
    tiling->alignedCols = static_cast<uint64_t>(params.alignedCols);
    tiling->a0Outer = static_cast<uint64_t>(params.a0Outer);
    tiling->rChunkMax = static_cast<uint64_t>(params.rChunkMax);
    tiling->rChunk = static_cast<uint64_t>(params.rChunk);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum > 0 ? usedCoreNum : 1));
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(TPL_PARTITION_REDUCTION),
                          static_cast<uint64_t>(TPL_MODE_ARA_STRIDED));
    OP_LOGI(context->GetNodeName(),
            "L2Normalize tiling ARA_STRIDED: a1Size=%lu rSize=%ld a0Size=%ld tileA0Len=%ld alignedCols=%ld a0Outer=%ld "
            "rChunk=%ld tilesTotal=%ld usedCore=%ld",
            info.a1Size, rSize, a0Size, params.tileA0Len, params.alignedCols, params.a0Outer, params.rChunk, tilesTotal,
            usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillMultiSegTiling(gert::TilingContext* context, const CollapsedInfo& info, int64_t es,
                                          int64_t coreNum, int64_t ubBudget, float eps)
{
    const int64_t rSize = static_cast<int64_t>(info.rSize);

    // Innermost A0 = A product right of the LAST R segment (1 when R is the last dim):
    // the innermost-segment column budget for tileA0Len/alignedCols/rChunkMax.
    AraTileParams params;
    SolveAraTileParams(params, static_cast<int64_t>(info.innerA0Size), rSize, es, ubBudget);

    // Multi-core split by the outer retained (group) dims: total collapsed A factor.
    const int64_t totalA = static_cast<int64_t>(info.totalASize);
    int64_t blockFactor = 0;
    int64_t usedCoreNum = 0;
    int64_t tailCoreTiles = 0;
    SplitRowsByCore(totalA, coreNum, blockFactor, usedCoreNum, tailCoreTiles);

    L2NormalizeReductionTilingData* tiling = context->GetTilingData<L2NormalizeReductionTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    FillCommonReductionFields(tiling, info, eps, blockFactor, usedCoreNum, tailCoreTiles);
    tiling->tilesTotal = info.totalASize;
    tiling->colsAlign2VL = static_cast<uint64_t>(CeilAlign(rSize, AR_ROW_ALIGN_2VL));
    tiling->ubFactorN = 0; // AR family unused
    tiling->numChunks = 0;
    tiling->chunkCols = 0;
    tiling->lastChunkSize = 0;
    tiling->tileA0Len = params.tileA0Len;
    tiling->alignedCols = static_cast<uint64_t>(params.alignedCols);
    tiling->a0Outer = static_cast<uint64_t>(params.a0Outer);
    tiling->rChunkMax = static_cast<uint64_t>(params.rChunkMax);
    tiling->rChunk = static_cast<uint64_t>(params.rChunk);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum > 0 ? usedCoreNum : 1));
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(TPL_PARTITION_REDUCTION),
                          static_cast<uint64_t>(TPL_MODE_MULTI_SEG));
    OP_LOGI(context->GetNodeName(),
            "L2Normalize tiling MULTI_SEG: segCount=%u a1Size=%lu rSize=%ld innerA0Size=%lu tileA0Len=%ld "
            "rChunkMax=%ld totalA=%ld usedCore=%ld (conservative v1 params)",
            info.segCount, info.a1Size, rSize, info.innerA0Size, params.tileA0Len, params.rChunkMax, totalA,
            usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus L2NormalizeTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    int64_t dtypeBits = 0;
    OP_CHECK_IF(CheckDtype(context, dtypeBits) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "Inputs dtype invalid."), return ge::GRAPH_FAILED);
    const int64_t es = dtypeBits / 8;

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    const int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVED;

    auto xShapePtr = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    OP_CHECK_IF(rank < RANK_MIN || rank > RANK_MAX,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x", std::to_string(rank).c_str(),
                                                          "the rank of x must be within [1, 8]"),
                return ge::GRAPH_FAILED);

    std::vector<int64_t> axisList;
    float eps = 1e-4f;
    OP_CHECK_IF(ResolveAttrs(context, rank, axisList, eps) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "Failed to resolve axis/eps attrs."), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE; // all reductions stay on-core: no workspace

    CollapsedInfo info;
    CollapseDims(xShape, axisList, info);

    // ---- partition/mode decision (priority table, DESIGN.md §3.4 Step 3) ----
    if (static_cast<int64_t>(info.totalNum) == 0) {
        // 1. any zero dim -> EMPTY fallback (no data access; pending_device_probe)
        return FillEmptyTiling(context, eps);
    }
    if (axisList.empty()) {
        // 2. empty axis after normalize+dedup -> elementwise (no reduction, s = x*x)
        return FillElewiseTiling(context, xShape, dtypeBits, coreNum, static_cast<int64_t>(ubSize), eps);
    }
    if (info.segCount == 1 && info.a0Size == 1) {
        // 3/4. single R segment on the tail axis: full-load vs split-D by the UB threshold
        const int64_t colsAlign2VL = CeilAlign(static_cast<int64_t>(info.rSize), AR_ROW_ALIGN_2VL);
        const int64_t ubFactorN = SolveArFullLoadRows(colsAlign2VL, es, ubBudget);
        if (ubFactorN >= 1) {
            return FillArFullLoadTiling(context, info, ubFactorN, coreNum, eps);
        }
        return FillArSplitDTiling(context, info, es, coreNum, ubBudget, eps);
    }
    if (info.segCount == 1 && info.a0Size > 1) {
        // 5/6. single R segment, non-tail axis -> ARA (rChunk parameterizes full/split)
        return FillAraStridedTiling(context, info, es, coreNum, ubBudget, eps);
    }
    // 7. R-segment count >= 2 -> MULTI_SEG (conservative params; iteration-2 kernel)
    return FillMultiSegTiling(context, info, es, coreNum, ubBudget, eps);
}

static ge::graphStatus TilingParseForL2Normalize(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<L2NormalizeCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(L2Normalize)
    .Tiling(L2NormalizeTilingFunc)
    .TilingParse<L2NormalizeCompileInfo>(TilingParseForL2Normalize);

} // namespace optiling
