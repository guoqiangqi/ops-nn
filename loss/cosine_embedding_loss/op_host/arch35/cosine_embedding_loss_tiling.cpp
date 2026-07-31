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
 * \file cosine_embedding_loss_tiling.cpp
 * \brief CosineEmbeddingLoss RegBase (arch35 / ascend950) tiling.
 *
 * Broadcasts x1/x2 to a common ND shape, reduces fixed axis 1, then broadcasts target
 * with the reduced x shape. The kernel uses the generated row-major strides to support
 * non-contiguous axis-1 reduction and broadcasted inputs.
 */
#include "cosine_embedding_loss_tiling.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <securec.h>
#include <string>
#include <vector>

#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/cosine_embedding_loss_tiling_data.h"

using namespace ge;

namespace optiling {
namespace {
constexpr size_t INPUT_X1 = 0;
constexpr size_t INPUT_X2 = 1;
constexpr size_t INPUT_TARGET = 2;
constexpr size_t ATTR_MARGIN = 0;
constexpr size_t ATTR_REDUCTION = 1;
constexpr int64_t D_ALIGN = 16;
constexpr int64_t WORKSPACE_BYTES = 1 * 1024 * 1024;

// dtype set aligned to the A2/A3 legacy CosineEmbeddingLoss: int32 / fp16 / fp32
uint32_t DtypeKey(ge::DataType dt)
{
    if (dt == ge::DT_FLOAT) {
        return 0;
    }
    if (dt == ge::DT_FLOAT16) {
        return 1;
    }
    return 2; // int32
}

uint32_t PackDtypeKey(ge::DataType x1, ge::DataType x2, ge::DataType target)
{
    return DtypeKey(x1) * 9 + DtypeKey(x2) * 3 + DtypeKey(target);
}

bool IsSupportedDtype(ge::DataType dt) { return dt == ge::DT_FLOAT || dt == ge::DT_FLOAT16 || dt == ge::DT_INT32; }

bool CheckedMul(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

bool Product(const std::vector<int64_t>& dims, int64_t& elements)
{
    elements = 1;
    for (auto dim : dims) {
        if (!CheckedMul(elements, dim, elements)) {
            return false;
        }
    }
    return true;
}

bool ShapeToVector(const gert::Shape& shape, std::vector<int64_t>& dims)
{
    if (shape.GetDimNum() > COSINE_EMBEDDING_LOSS_MAX_RANK) {
        return false;
    }
    dims.clear();
    dims.reserve(shape.GetDimNum());
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0) {
            return false;
        }
        dims.push_back(dim);
    }
    return true;
}

bool BroadcastShapes(const std::vector<int64_t>& lhs, const std::vector<int64_t>& rhs, std::vector<int64_t>& out)
{
    const size_t rank = std::max(lhs.size(), rhs.size());
    if (rank > COSINE_EMBEDDING_LOSS_MAX_RANK) {
        return false;
    }
    out.assign(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t lhsDim = i < lhs.size() ? lhs[lhs.size() - 1 - i] : 1;
        const int64_t rhsDim = i < rhs.size() ? rhs[rhs.size() - 1 - i] : 1;
        if (lhsDim != rhsDim && lhsDim != 1 && rhsDim != 1) {
            return false;
        }
        out[rank - 1 - i] = std::max(lhsDim, rhsDim);
    }
    return true;
}

std::vector<int64_t> ReduceAxis1Shape(const std::vector<int64_t>& xShape)
{
    std::vector<int64_t> reduced;
    reduced.reserve(xShape.size() - 1);
    for (size_t i = 0; i < xShape.size(); ++i) {
        if (i != 1) {
            reduced.push_back(xShape[i]);
        }
    }
    return reduced;
}

std::string DimsToString(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
    return Ops::Base::ToString(shape);
}

bool MakeRowMajorStrides(const std::vector<int64_t>& dims, std::vector<int64_t>& strides)
{
    strides.assign(dims.size(), 0);
    int64_t running = 1;
    for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = running;
        if (!CheckedMul(running, dims[static_cast<size_t>(i)], running)) {
            return false;
        }
    }
    return true;
}

bool MakeBroadcastFullStrides(const std::vector<int64_t>& inputShape, const std::vector<int64_t>& broadcastShape,
                              std::vector<int64_t>& fullStrides)
{
    std::vector<int64_t> inputStrides;
    if (!MakeRowMajorStrides(inputShape, inputStrides)) {
        return false;
    }
    const size_t rankOffset = broadcastShape.size() - inputShape.size();
    fullStrides.assign(broadcastShape.size(), 0);
    for (size_t axis = 0; axis < broadcastShape.size(); ++axis) {
        if (axis < rankOffset) {
            continue;
        }
        const size_t inAxis = axis - rankOffset;
        if (inputShape[inAxis] != 1 || broadcastShape[axis] == 1) {
            fullStrides[axis] = inputStrides[inAxis];
        }
    }
    return true;
}

void FillOutputStridesFromFull(const std::vector<int64_t>& reducedShape, const std::vector<int64_t>& outputShape,
                               const std::vector<int64_t>& fullStrides, int64_t outStrides[])
{
    const int64_t offset = static_cast<int64_t>(outputShape.size()) - static_cast<int64_t>(reducedShape.size());
    for (size_t reducedAxis = 0; reducedAxis < reducedShape.size(); ++reducedAxis) {
        const int64_t outAxis = offset + static_cast<int64_t>(reducedAxis);
        const size_t fullAxis = reducedAxis == 0 ? 0 : reducedAxis + 1;
        if (outAxis >= 0 && (reducedShape[reducedAxis] != 1 || outputShape[static_cast<size_t>(outAxis)] == 1)) {
            outStrides[static_cast<size_t>(outAxis)] = fullStrides[fullAxis];
        }
    }
}

bool FillTargetOutputStrides(const std::vector<int64_t>& targetShape, const std::vector<int64_t>& outputShape,
                             int64_t outStrides[])
{
    std::vector<int64_t> targetStrides;
    if (!MakeRowMajorStrides(targetShape, targetStrides)) {
        return false;
    }
    const int64_t offset = static_cast<int64_t>(outputShape.size()) - static_cast<int64_t>(targetShape.size());
    for (size_t targetAxis = 0; targetAxis < targetShape.size(); ++targetAxis) {
        const int64_t outAxis = offset + static_cast<int64_t>(targetAxis);
        if (outAxis >= 0 && (targetShape[targetAxis] != 1 || outputShape[static_cast<size_t>(outAxis)] == 1)) {
            outStrides[static_cast<size_t>(outAxis)] = targetStrides[targetAxis];
        }
    }
    return true;
}

ge::graphStatus GetPlatform(gert::TilingContext* context, int64_t& coreNum)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    OP_CHECK_IF(
        coreNum <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "platform", std::to_string(coreNum).c_str(),
                                              "AIV core num should be positive"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckSupportedDtype(gert::TilingContext* context, const char* name, ge::DataType dtype)
{
    OP_CHECK_IF(!IsSupportedDtype(dtype),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), name,
                                                      ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
                                                      "dtype should be int32, float16 or float32"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus TilingForCosineEmbeddingLoss(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatform(context, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "get platform failed"),
        return ge::GRAPH_FAILED);

    auto x1Desc = context->GetInputDesc(INPUT_X1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    auto x2Desc = context->GetInputDesc(INPUT_X2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Desc);
    auto targetDesc = context->GetInputDesc(INPUT_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDesc);
    auto x1Shape = context->GetInputShape(INPUT_X1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    auto x2Shape = context->GetInputShape(INPUT_X2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    auto targetShape = context->GetInputShape(INPUT_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    const gert::Shape& shp = x1Shape->GetStorageShape();
    const gert::Shape& x2StorageShape = x2Shape->GetStorageShape();
    const gert::Shape& targetStorageShape = targetShape->GetStorageShape();
    const ge::DataType x1Dt = x1Desc->GetDataType();
    const ge::DataType x2Dt = x2Desc->GetDataType();
    const ge::DataType targetDt = targetDesc->GetDataType();
    if (CheckSupportedDtype(context, "x1", x1Dt) != ge::GRAPH_SUCCESS ||
        CheckSupportedDtype(context, "x2", x2Dt) != ge::GRAPH_SUCCESS ||
        CheckSupportedDtype(context, "target", targetDt) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> x1Dims;
    std::vector<int64_t> x2Dims;
    std::vector<int64_t> targetDims;
    OP_CHECK_IF(!ShapeToVector(shp, x1Dims) || !ShapeToVector(x2StorageShape, x2Dims) ||
                    !ShapeToVector(targetStorageShape, targetDims),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "input", "invalid shape",
                                                      "rank should be <= 8 and all runtime dimensions should be > 0"),
                return ge::GRAPH_FAILED);

    std::vector<int64_t> xBroadcastDims;
    OP_CHECK_IF(!BroadcastShapes(x1Dims, x2Dims, xBroadcastDims),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "x1 and x2",
                    (Ops::Base::ToString(shp) + " and " + Ops::Base::ToString(x2StorageShape)).c_str(),
                    "x1 and x2 should be broadcastable"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xBroadcastDims.size() < 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x1 and x2",
                                                         std::to_string(xBroadcastDims.size()).c_str(),
                                                         "broadcast rank should be at least 2 for axis=1 reduction"),
                return ge::GRAPH_FAILED);

    std::vector<int64_t> xReducedDims = ReduceAxis1Shape(xBroadcastDims);
    std::vector<int64_t> outputDims;
    OP_CHECK_IF(!BroadcastShapes(xReducedDims, targetDims, outputDims),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "target",
                    (Ops::Base::ToString(targetStorageShape) + " to " + DimsToString(xReducedDims)).c_str(),
                    "target should be broadcastable with x1/x2 shape after reducing axis 1"),
                return ge::GRAPH_FAILED);

    int64_t n = 0;
    OP_CHECK_IF(!Product(outputDims, n) || n <= 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "y", "invalid shape size",
                                                          "output element count should be positive and fit int64"),
                return ge::GRAPH_FAILED);
    const int64_t d = xBroadcastDims[1];

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* marginPtr = attrs->GetAttrPointer<float>(ATTR_MARGIN);
    const char* reductionStr = attrs->GetAttrPointer<char>(ATTR_REDUCTION);
    OP_CHECK_NULL_WITH_CONTEXT(context, reductionStr);
    const float margin = marginPtr != nullptr ? *marginPtr : 0.0f;
    uint32_t reduction = 2; // mean
    if (strcmp(reductionStr, "none") == 0)
        reduction = 0;
    else if (strcmp(reductionStr, "sum") == 0)
        reduction = 1;
    else if (strcmp(reductionStr, "mean") != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "reduction", reductionStr,
                                              "reduction should be none, sum or mean");
        return ge::GRAPH_FAILED;
    }

    const int64_t dAlign = Ops::Base::CeilAlign(d, D_ALIGN);

    // "none": split rows across cores (each core writes its own y rows).
    // "sum"/"mean": reduce on a single core (all rows on core 0) -> the scalar y[0] is
    // produced with no cross-core barrier/atomic, which keeps the reduction path simple
    // and robust (perf TODO: tree cross-core reduce).
    int64_t rowsPerCore = Ops::Base::CeilDiv(n, coreNum);
    int64_t usedCoreNum = Ops::Base::CeilDiv(n, rowsPerCore);
    if (reduction != 0) {
        rowsPerCore = n;
        usedCoreNum = 1;
    }
    const int64_t tailRows = n - rowsPerCore * (usedCoreNum - 1);

    auto tiling = context->GetTilingData<CosineEmbeddingLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "memset tiling failed"),
        return ge::GRAPH_FAILED);
    tiling->n = n;
    tiling->d = d;
    tiling->dAlign = dAlign;
    tiling->rowsPerCore = rowsPerCore;
    tiling->tailRows = tailRows;
    tiling->usedCoreNum = usedCoreNum;
    tiling->ubTileRows = 1;
    tiling->reduceTmpBytes = 0;
    tiling->reduction = reduction;
    tiling->dtypeKey = PackDtypeKey(x1Dt, x2Dt, targetDt);
    tiling->outputRank = static_cast<uint32_t>(outputDims.size());
    tiling->xBroadcastRank = static_cast<uint32_t>(xBroadcastDims.size());
    tiling->margin = margin;
    tiling->meanCoef = (reduction == 2 && n > 0) ? (1.0f / static_cast<float>(n)) : 1.0f;
    tiling->eps = 1e-12f; // A2/A3 legacy: added inside sqrt(sum(x^2)+eps)
    for (size_t i = 0; i < outputDims.size(); ++i) {
        tiling->outputShape[i] = outputDims[i];
    }

    std::vector<int64_t> x1FullStrides;
    std::vector<int64_t> x2FullStrides;
    OP_CHECK_IF(!MakeBroadcastFullStrides(x1Dims, xBroadcastDims, x1FullStrides) ||
                    !MakeBroadcastFullStrides(x2Dims, xBroadcastDims, x2FullStrides) ||
                    !FillTargetOutputStrides(targetDims, outputDims, tiling->targetOutStrides),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "stride", "invalid",
                                                      "failed to build row-major broadcast strides"),
                return ge::GRAPH_FAILED);
    FillOutputStridesFromFull(xReducedDims, outputDims, x1FullStrides, tiling->x1OutStrides);
    FillOutputStridesFromFull(xReducedDims, outputDims, x2FullStrides, tiling->x2OutStrides);
    tiling->x1ReduceStride = x1FullStrides[1];
    tiling->x2ReduceStride = x2FullStrides[1];

    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WORKSPACE_BYTES;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);
    OP_LOGD(context->GetNodeName(),
            "CEL tiling: outputNum=%ld reduceDim=%ld xRank=%u outRank=%u cores=%ld rows/core=%ld tail=%ld red=%u", n, d,
            tiling->xBroadcastRank, tiling->outputRank, usedCoreNum, rowsPerCore, tailRows, reduction);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForCosineEmbeddingLoss(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CosineEmbeddingLoss)
    .Tiling(TilingForCosineEmbeddingLoss)
    .TilingParse<CosineEmbeddingLossCompileInfo>(TilingPrepareForCosineEmbeddingLoss);

} // namespace optiling
