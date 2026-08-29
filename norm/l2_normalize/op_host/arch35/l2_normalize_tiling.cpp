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
 * \brief L2Normalize arch35 (Ascend950) tiling.
 *
 * Normalizes the `axis` attribute into a segment description of the x shape, then selects a compile-time template.
 * Reduction groups are split across AI cores; there is no cross-core reduction and no workspace.
 */

#include <string>
#include <algorithm>
#include <limits>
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

using Ops::Base::CeilDiv;
using Ops::Base::ToString;

constexpr int32_t INPUT_X_IDX = 0;
constexpr int32_t OUTPUT_Y_IDX = 0;
constexpr int64_t ATTR_AXIS_IDX = 0;
constexpr int64_t ATTR_EPS_IDX = 1;
constexpr float DEFAULT_EPS = 1e-4f;

constexpr int64_t UB_FACTOR_FULL_LOAD = 6144;           // full-load threshold (fp32 elements), matches kernel
constexpr int64_t ELEMENTWISE_MIN_ELEMS_PER_CORE = 128; // avoid launch overhead dominating tiny tensors
constexpr int64_t BUFFER_NUM = 2;                       // double buffer
constexpr int64_t IO_BUF_NUM = 2;                       // x in + y out
constexpr int64_t SCRATCH_BUF_NUM = 2;                  // strided accBuf + normBuf (column-indexed, UB resident)
constexpr int64_t FLOAT_BYTE = 4;
constexpr int64_t UB_RESERVED = 8 * 1024;
constexpr int64_t STRIDED_VL_SLACK = 64;  // kernel strided tileElems += V_LENGTH (=VRegSize/4=64 fp32 lanes)
constexpr int64_t V_LENGTH_FP32 = 64;     // fp32 lanes per vector register, matches kernel V_LENGTH
constexpr int64_t MAX_BLOCK_COUNT = 4095; // DataCopyPad public-interface limit on Ascend 950
constexpr int64_t MAX_BLOCK_LEN_BYTES = 2097151;
constexpr int64_t MAX_STRIDE_BYTES = (1LL << 40) - 1;
constexpr int64_t FP32_BLOCK = 8;  // FLOAT_NUM_BLOCK (fp32 elements per 32B block)
constexpr int64_t FP16_BLOCK = 16; // HALF_NUM_BLOCK (fp16 elements per 32B block)
constexpr uint32_t WS_SYS_SIZE = 0U;

// One merged run of adjacent dims that are all reduced or all kept.
struct AxisSegment {
    int64_t len = 1;
    int64_t stride = 1; // product of all (kept) dims to the right of this segment
    bool reduce = false;
};

// [outer, D, inner] + run/outer segment description derived from the x shape and the axis attribute.
struct ReduceLayout {
    int64_t totalNum = 1;
    int64_t outer = 1;
    int64_t dimLen = 1;
    int64_t inner = 1;
    int64_t runNum = 1;
    std::vector<AxisSegment> outerSegs;
    std::vector<AxisSegment> runSegs;
    bool hasReduce = false;
};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGE_IF(coreNum == 0, ge::GRAPH_FAILED, context->GetNodeName(), "Platform reports coreNum == 0.");
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_LOGE_IF(ubSize == 0, ge::GRAPH_FAILED, context->GetNodeName(), "Platform reports ubSize == 0.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckDtype(gert::TilingContext* context)
{
    auto xDesc = context->GetInputDesc(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    OP_CHECK_IF((xDtype != ge::DataType::DT_FLOAT16 && xDtype != ge::DataType::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", ToString(xDtype).c_str(), "FLOAT16 or FLOAT"),
                return ge::GRAPH_FAILED);

    auto yDesc = context->GetOutputDesc(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_IF(yDesc->GetDataType() != xDtype,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "y", ToString(yDesc->GetDataType()).c_str(),
                                          "the same dtype as x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (xDesc->GetStorageFormat() != ge::FORMAT_ND || yDesc->GetStorageFormat() != ge::FORMAT_ND),
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(context->GetNodeName(), "x, y",
                                                (ge::TypeUtils::FormatToSerialString(xDesc->GetStorageFormat()) + ", " +
                                                 ge::TypeUtils::FormatToSerialString(yDesc->GetStorageFormat()))
                                                    .c_str(),
                                                "the public storage format of x and y must be ND"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckShape(gert::TilingContext* context)
{
    auto xShapePtr = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const size_t rank = xShape.GetDimNum();
    OP_CHECK_IF((rank == 0 || rank > static_cast<size_t>(L2N_MAX_SEG)),
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x", std::to_string(rank).c_str(),
                                                          "the rank of x must be in [1, 8]"),
                return ge::GRAPH_FAILED);

    auto yShapePtr = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);
    const gert::Shape& yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(yShape.GetDimNum() != rank,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context->GetNodeName(), "y", std::to_string(yShape.GetDimNum()).c_str(),
                    ("the rank of y must equal the rank of x (" + std::to_string(rank) + ")").c_str()),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < rank; i++) {
        OP_CHECK_IF(
            xShape.GetDim(i) < 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context->GetNodeName(), "x", std::to_string(xShape.GetDim(i)).c_str(),
                ("every runtime dimension must be non-negative; invalid dim index " + std::to_string(i)).c_str()),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(xShape.GetDim(i) != yShape.GetDim(i),
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        context->GetNodeName(), "y", std::to_string(yShape.GetDim(i)).c_str(),
                        ("y must have the same shape as x at dim " + std::to_string(i)).c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// Resolves negative axes, validates the range and marks the reduced dims. An empty axis list means
// "no reduction": the built-in TBE reduction returns its input unchanged for an empty axis set.
// Selecting only length-1 axes is likewise a reduction identity.
static ge::graphStatus ResolveAxis(gert::TilingContext* context, const gert::Shape& xShape, bool* isReduce)
{
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::ContinuousVector* axisAttr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_AXIS_IDX);
    if (axisAttr == nullptr || axisAttr->GetSize() == 0) {
        return ge::GRAPH_SUCCESS; // empty axis -> no reduced dim
    }

    const int64_t* axisData = reinterpret_cast<const int64_t*>(axisAttr->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, axisData);
    for (size_t i = 0; i < axisAttr->GetSize(); i++) {
        int64_t a = axisData[i];
        const int64_t origin = a;
        if (a < 0) {
            a += rank;
        }
        OP_CHECK_IF(
            (a < 0 || a >= rank),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context->GetNodeName(), "axis", std::to_string(origin).c_str(),
                ("each axis must fall in [" + std::to_string(-rank) + ", " + std::to_string(rank) + ")").c_str()),
            return ge::GRAPH_FAILED);
        isReduce[a] = true; // duplicated axes collapse here (axis is a set)
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SafeMul(gert::TilingContext* context, int64_t left, int64_t right, const char* field,
                               int64_t& result)
{
    OP_CHECK_IF((left < 0 || right < 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), field, "negative factor",
                                                      "shape-derived products require non-negative factors"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((left != 0 && right > std::numeric_limits<int64_t>::max() / left),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), field, "int64 overflow",
                                                      "shape-derived product exceeds INT64_MAX"),
                return ge::GRAPH_FAILED);
    result = left * right;
    return ge::GRAPH_SUCCESS;
}

// Drops length-1 dims (they are offset- and count-neutral, and reducing over them is the identity),
// merges adjacent same-kind dims and fills the [outer, D, inner] + run/outer segment description.
static ge::graphStatus BuildLayout(gert::TilingContext* context, const gert::Shape& xShape, const bool* isReduce,
                                   ReduceLayout& layout)
{
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    // Find an empty dimension before multiplying. This makes shapes such as [INT64_MAX, INT64_MAX, 0]
    // a well-defined empty tensor instead of reporting a product overflow before reaching the zero.
    for (int64_t i = 0; i < rank; i++) {
        if (xShape.GetDim(i) == 0) {
            layout.totalNum = 0;
            return ge::GRAPH_SUCCESS;
        }
    }

    layout.totalNum = 1;
    for (int64_t i = 0; i < rank; i++) {
        OP_LOGE_IF(SafeMul(context, layout.totalNum, xShape.GetDim(i), "x shape", layout.totalNum) != ge::GRAPH_SUCCESS,
                   ge::GRAPH_FAILED, context->GetNodeName(), "The element count of x overflows int64.");
    }

    // Keep only dims longer than 1, remembering their GM stride in the original shape.
    std::vector<AxisSegment> dims;
    int64_t suffix = 1;
    for (int64_t i = rank - 1; i >= 0; i--) {
        const int64_t len = xShape.GetDim(i);
        if (len > 1) {
            AxisSegment seg;
            seg.len = len;
            seg.stride = suffix;
            seg.reduce = isReduce[i];
            dims.push_back(seg);
        }
        OP_LOGE_IF(SafeMul(context, suffix, len, "shape suffix", suffix) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED,
                   context->GetNodeName(), "A shape stride overflows int64.");
    }
    std::reverse(dims.begin(), dims.end()); // outermost first

    // Merge adjacent dims of the same kind; the merged stride is the innermost member's stride.
    std::vector<AxisSegment> segs;
    for (const AxisSegment& d : dims) {
        if (!segs.empty() && segs.back().reduce == d.reduce) {
            OP_LOGE_IF(SafeMul(context, segs.back().len, d.len, "merged segment", segs.back().len) != ge::GRAPH_SUCCESS,
                       ge::GRAPH_FAILED, context->GetNodeName(), "A merged segment length overflows int64.");
            segs.back().stride = d.stride;
        } else {
            segs.push_back(d);
        }
    }

    int64_t lastReduceIdx = -1;
    for (int64_t i = static_cast<int64_t>(segs.size()) - 1; i >= 0; i--) {
        if (segs[i].reduce) {
            lastReduceIdx = i;
            break;
        }
    }
    if (lastReduceIdx < 0) {
        layout.hasReduce = false; // no reduction at all -> elementwise
        return ge::GRAPH_SUCCESS;
    }

    layout.hasReduce = true;
    layout.dimLen = segs[lastReduceIdx].len;
    layout.inner = segs[lastReduceIdx].stride; // == product of the trailing kept segment, 1 if none
    layout.outer = 1;
    layout.runNum = 1;
    for (int64_t i = 0; i < lastReduceIdx; i++) {
        if (segs[i].reduce) {
            layout.runSegs.push_back(segs[i]);
            OP_LOGE_IF(SafeMul(context, layout.runNum, segs[i].len, "runNum", layout.runNum) != ge::GRAPH_SUCCESS,
                       ge::GRAPH_FAILED, context->GetNodeName(), "runNum overflows int64.");
        } else {
            layout.outerSegs.push_back(segs[i]);
            OP_LOGE_IF(SafeMul(context, layout.outer, segs[i].len, "outer", layout.outer) != ge::GRAPH_SUCCESS,
                       ge::GRAPH_FAILED, context->GetNodeName(), "outer overflows int64.");
        }
    }
    return ge::GRAPH_SUCCESS;
}

// UB budget for the strided template. The kernel holds
//   - IO_BUF_NUM * BUFFER_NUM tile buffers of (dFactor * AlignUp(colFactor, block) + V_LENGTH) fp32
//     elements each (the V_LENGTH slack keeps the last d row's full-VL load inside the buffer), and
//   - two column-indexed scratch buffers (the sum-of-squares accumulator and the norm), each
//     AlignUp(colFactor, V_LENGTH) fp32 elements.
// Both scale with colFactor, so the column tile is capped first (assuming the worst case dFactor == 1)
// and the d rows then take whatever is left. Forgetting the two scratch buffers overflows UB whenever
// `inner` is large (e.g. [1, 3, 224, 224] with axis={1}, inner = 50176) and the kernel produces no
// output at all.
static ge::graphStatus SplitStridedTile(gert::TilingContext* context, int64_t outer, int64_t dimLen, int64_t inner,
                                        int64_t coreNum, uint64_t ubSize, int64_t block, int64_t dtypeBytes,
                                        int64_t& colFactor, int64_t& dFactor)
{
    const int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVED;
    const int64_t tileBufNum = IO_BUF_NUM * BUFFER_NUM;
    const int64_t vl = STRIDED_VL_SLACK;
    OP_CHECK_IF(
        (outer <= 0 || dimLen <= 0 || inner <= 0 || coreNum <= 0 || block <= 0 || dtypeBytes <= 0 || ubBudget <= 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "strided tiling", "invalid input",
                                              "outer, D, inner, core count, block, dtype size and UB budget "
                                              "must be positive"),
        return ge::GRAPH_FAILED);

    // With dFactor == 1 and AlignUp(colFactor, V_LENGTH) <= colAlign + V_LENGTH, the requirement
    //   tileBufNum * (colAlign + vl) * 4 + SCRATCH_BUF_NUM * (colAlign + vl) * 4 <= ubBudget
    // bounds the column tile.
    const int64_t bytesPerCol = (tileBufNum + SCRATCH_BUF_NUM) * FLOAT_BYTE;
    OP_CHECK_IF(ubBudget <= bytesPerCol * (vl + block),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB_SIZE", std::to_string(ubSize).c_str(),
                                                      "UB cannot hold the minimum strided tile"),
                return ge::GRAPH_FAILED);
    int64_t maxCol = (ubBudget - bytesPerCol * vl) / bytesPerCol;
    maxCol = (maxCol / block) * block;
    OP_CHECK_IF(maxCol < block,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB_SIZE", std::to_string(ubSize).c_str(),
                                                      "UB cannot hold one aligned column block"),
                return ge::GRAPH_FAILED);
    // A maximum-size column tile minimizes per-core setup but can leave most cores idle.  Cap it so
    // outer * colTileNum exposes approximately one independent work item per available core.  Round
    // down to a copy block: this may create one extra tail tile, while keeping every regular row
    // naturally aligned.  Smaller columns also leave room for a larger dFactor and can turn the
    // streamed two-pass path into the fused one-pass path.
    const int64_t targetTilesPerOuter = CeilDiv(coreNum, outer);
    int64_t parallelCol = CeilDiv(inner, targetTilesPerOuter);
    parallelCol = (parallelCol / block) * block;
    if (parallelCol < block) {
        parallelCol = std::min(inner, block);
    }
    colFactor = std::min({inner, maxCol, parallelCol});

    const int64_t colAlign = CeilDiv(colFactor, block) * block;
    const int64_t scratchBytes = SCRATCH_BUF_NUM * CeilDiv(colFactor, static_cast<int64_t>(V_LENGTH_FP32)) *
                                 V_LENGTH_FP32 * FLOAT_BYTE;
    int64_t perBufElems = (ubBudget - scratchBytes) / (tileBufNum * FLOAT_BYTE) - vl;
    dFactor = (perBufElems > 0) ? (perBufElems / colAlign) : 0;
    OP_CHECK_IF(dFactor < 1,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB_SIZE", std::to_string(ubSize).c_str(),
                                                      "UB cannot hold one strided D row"),
                return ge::GRAPH_FAILED);
    dFactor = std::min(dFactor, dimLen);
    // dFactor doubles as DataCopyPad blockCount and as the kernel's uint16_t d-loop bound.
    dFactor = std::min(dFactor, MAX_BLOCK_COUNT);

    int64_t blockLenBytes = 0;
    OP_LOGE_IF(SafeMul(context, colFactor, dtypeBytes, "DataCopy blockLen", blockLenBytes) != ge::GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(), "The strided DataCopy block length overflows int64.");
    OP_CHECK_IF(blockLenBytes > MAX_BLOCK_LEN_BYTES,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "DataCopy blockLen",
                                                      std::to_string(blockLenBytes).c_str(),
                                                      "blockLen must not exceed 2097151 bytes"),
                return ge::GRAPH_FAILED);
    // DataCopyPad's GM-side stride field is limited to 40 bits.  A larger gap is still representable by
    // the public tensor contract: make every D tile one row, so the kernel issues blockCount == 1 with
    // an ignored zero stride instead of rejecting the shape.  Use division for the comparison because
    // (inner - 1) * dtypeBytes itself may exceed INT64_MAX for an otherwise valid element count.
    if (inner - 1 > MAX_STRIDE_BYTES / dtypeBytes) {
        dFactor = 1;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SplitWork(gert::TilingContext* context, int64_t workNum, int64_t coreNum, int64_t& blockFactor,
                                 int64_t& blockRemainder, int64_t& usedCoreNum)
{
    OP_CHECK_IF((workNum <= 0 || coreNum <= 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "work split", "non-positive value",
                                                      "workNum and coreNum must be positive"),
                return ge::GRAPH_FAILED);
    usedCoreNum = std::min(workNum, coreNum);
    blockFactor = workNum / usedCoreNum;
    blockRemainder = workNum % usedCoreNum;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SelectTemplate(gert::TilingContext* context, const ReduceLayout& layout, int64_t coreNum,
                                      uint64_t ubSize, int64_t block, int64_t dtypeBytes, uint32_t& schMode,
                                      int64_t& blockFactor, int64_t& blockRemainder, int64_t& usedCoreNum,
                                      int64_t& colFactor, int64_t& colTileNum, int64_t& dFactor)
{
    colFactor = 0;
    colTileNum = 0;
    dFactor = 0;
    blockRemainder = 0;
    if (layout.totalNum == 0) {
        schMode = L2N_MODE_EMPTY;
        blockFactor = 0;
        usedCoreNum = 1;
        return ge::GRAPH_SUCCESS;
    }
    if (!layout.hasReduce) {
        schMode = L2N_MODE_ELEMENTWISE;
        const int64_t elementwiseCoreNum = std::min(coreNum, CeilDiv(layout.totalNum, ELEMENTWISE_MIN_ELEMS_PER_CORE));
        return SplitWork(context, layout.totalNum, elementwiseCoreNum, blockFactor, blockRemainder, usedCoreNum);
    }

    const bool simpleLayout = (layout.runNum == 1 && layout.outerSegs.size() <= 1U);
    if (simpleLayout && layout.inner == 1) {
        if (layout.dimLen <= UB_FACTOR_FULL_LOAD) {
            schMode = L2N_MODE_FULL_LOAD;
            return SplitWork(context, layout.outer, coreNum, blockFactor, blockRemainder, usedCoreNum);
        }
        if (layout.dimLen <= L2N_SPLIT_D_MAX_ELEMENTS) {
            schMode = L2N_MODE_SPLIT_D;
            return SplitWork(context, layout.outer, coreNum, blockFactor, blockRemainder, usedCoreNum);
        }
    }
    schMode = L2N_MODE_STRIDED;
    OP_LOGE_IF(SplitStridedTile(context, layout.outer, layout.dimLen, layout.inner, coreNum, ubSize, block, dtypeBytes,
                                colFactor, dFactor) != ge::GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(), "Failed to split the strided UB tile.");
    colTileNum = CeilDiv(layout.inner, colFactor);
    int64_t workNum = 0;
    OP_LOGE_IF(SafeMul(context, layout.outer, colTileNum, "strided workNum", workNum) != ge::GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(), "The strided work count overflows int64.");
    return SplitWork(context, workNum, coreNum, blockFactor, blockRemainder, usedCoreNum);
}

static void FillTilingData(const ReduceLayout& layout, int64_t blockFactor, int64_t blockRemainder, int64_t usedCoreNum,
                           int64_t colFactor, int64_t colTileNum, int64_t dFactor, float eps,
                           L2NormalizeTilingData* tiling)
{
    tiling->outer = layout.outer;
    tiling->dimLen = layout.dimLen;
    tiling->inner = layout.inner;
    tiling->runNum = layout.runNum;
    tiling->totalNum = layout.totalNum;
    tiling->blockFactor = blockFactor;
    tiling->blockRemainder = blockRemainder;
    tiling->usedCoreNum = usedCoreNum;
    tiling->colFactor = colFactor;
    tiling->colTileNum = colTileNum;
    tiling->dFactor = dFactor;
    tiling->eps = eps;
    tiling->rsv = 0.0f;

    tiling->outerSegNum = static_cast<int64_t>(layout.outerSegs.size());
    tiling->runSegNum = static_cast<int64_t>(layout.runSegs.size());
    for (int64_t i = 0; i < L2N_MAX_SEG; i++) {
        tiling->outerLen[i] = 0;
        tiling->outerStride[i] = 0;
        tiling->runLen[i] = 0;
        tiling->runStride[i] = 0;
    }
    for (size_t i = 0; i < layout.outerSegs.size(); i++) {
        tiling->outerLen[i] = layout.outerSegs[i].len;
        tiling->outerStride[i] = layout.outerSegs[i].stride;
    }
    for (size_t i = 0; i < layout.runSegs.size(); i++) {
        tiling->runLen[i] = layout.runSegs[i].len;
        tiling->runStride[i] = layout.runSegs[i].stride;
    }
}

static ge::graphStatus PrepareTilingInputs(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum,
                                           ReduceLayout& layout, int64_t& block, int64_t& dtypeBytes, float& eps)
{
    OP_LOGE_IF(CheckDtype(context) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, context->GetNodeName(),
               "Input dtype invalid.");
    OP_LOGE_IF(CheckShape(context) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, context->GetNodeName(),
               "Input shape invalid.");
    OP_LOGE_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, context->GetNodeName(),
               "GetPlatformInfo failed.");

    auto xShapePtr = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    bool isReduce[L2N_MAX_SEG] = {false};
    OP_LOGE_IF(ResolveAxis(context, xShape, isReduce) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, context->GetNodeName(),
               "Attribute axis invalid.");

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsAttr = attrs->GetFloat(ATTR_EPS_IDX);
    eps = (epsAttr != nullptr) ? *epsAttr : DEFAULT_EPS;
    OP_LOGE_IF(BuildLayout(context, xShape, isReduce, layout) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED,
               context->GetNodeName(), "Failed to build a safe reduction layout.");

    auto xDesc = context->GetInputDesc(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    block = (xDesc->GetDataType() == ge::DataType::DT_FLOAT) ? FP32_BLOCK : FP16_BLOCK;
    dtypeBytes = (xDesc->GetDataType() == ge::DataType::DT_FLOAT) ? 4 : 2;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus L2NormalizeTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    ReduceLayout layout;
    int64_t block = 0;
    int64_t dtypeBytes = 0;
    float eps = DEFAULT_EPS;
    OP_LOGE_IF(PrepareTilingInputs(context, ubSize, coreNum, layout, block, dtypeBytes, eps) != ge::GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(), "Failed to prepare L2Normalize tiling inputs.");

    uint32_t schMode = L2N_MODE_EMPTY;
    int64_t blockFactor = 0;
    int64_t blockRemainder = 0;
    int64_t usedCoreNum = 0;
    int64_t colFactor = 0;
    int64_t colTileNum = 0;
    int64_t dFactor = 0;
    OP_LOGE_IF(SelectTemplate(context, layout, coreNum, ubSize, block, dtypeBytes, schMode, blockFactor, blockRemainder,
                              usedCoreNum, colFactor, colTileNum, dFactor) != ge::GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(), "Failed to select an L2Normalize template.");

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    L2NormalizeTilingData* tiling = context->GetTilingData<L2NormalizeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    FillTilingData(layout, blockFactor, blockRemainder, usedCoreNum, colFactor, colTileNum, dFactor, eps, tiling);

    OP_LOGE_IF(context->SetSimdNumBlocks(static_cast<uint32_t>(usedCoreNum > 0 ? usedCoreNum : 1)) != ge::GRAPH_SUCCESS,
               ge::GRAPH_FAILED, context->GetNodeName(), "Failed to set SIMD block count.");
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(schMode));
    OP_LOGE_IF(context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS, ge::GRAPH_FAILED, context->GetNodeName(),
               "Failed to set the template tiling key.");

    OP_LOGI(context->GetNodeName(),
            "L2Normalize tiling: mode=%u key=%llu total=%lld outer=%lld D=%lld inner=%lld runNum=%lld "
            "blockFactor=%lld remainder=%lld usedCore=%lld colFactor=%lld colTiles=%lld dFactor=%lld "
            "outerSeg=%lld runSeg=%lld eps=%f",
            schMode, static_cast<unsigned long long>(tilingKey), static_cast<long long>(layout.totalNum),
            static_cast<long long>(layout.outer), static_cast<long long>(layout.dimLen),
            static_cast<long long>(layout.inner), static_cast<long long>(layout.runNum),
            static_cast<long long>(blockFactor), static_cast<long long>(blockRemainder),
            static_cast<long long>(usedCoreNum), static_cast<long long>(colFactor), static_cast<long long>(colTileNum),
            static_cast<long long>(dFactor), static_cast<long long>(tiling->outerSegNum),
            static_cast<long long>(tiling->runSegNum), eps);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForL2Normalize(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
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
