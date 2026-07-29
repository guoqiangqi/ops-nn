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
 * Flattens x1/x2 to [N, D] (N = product of leading dims, D = last dim), splits the N
 * rows across AIV cores, and sizes a UB tile of ubTileRows rows.  The per-row reduce +
 * vectorized branch/combine live in op_kernel/arch35/cosine_embedding_loss.h.
 */
#include "cosine_embedding_loss_tiling.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <securec.h>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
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
constexpr int64_t BYTES_PER_BLOCK = 32;
constexpr int64_t D_ALIGN = 16; // covers both fp16/bf16 (16/blk) and fp32 (8/blk) load strides
constexpr int64_t UB_RESERVED_BYTES = 16 * 1024;
constexpr int64_t WORKSPACE_BYTES = 1 * 1024 * 1024;
constexpr int64_t REDUCE_DST_PAD_ELEMS = 64;
constexpr int64_t REDUCE_WORK_ELEMS = 2 * 64;

// dtype set aligned to the A2/A3 legacy CosineEmbeddingLoss: int32 / fp16 / fp32
int64_t DtypeKey(ge::DataType dt)
{
    if (dt == ge::DT_FLOAT)
        return 0;
    if (dt == ge::DT_FLOAT16)
        return 1;
    return 2; // int32
}

int64_t DtypeSize(ge::DataType dt)
{
    return dt == ge::DT_FLOAT16 ? 2 : 4; // fp32 / int32 = 4B, fp16 = 2B
}

bool IsSupportedDtype(ge::DataType dt) { return dt == ge::DT_FLOAT || dt == ge::DT_FLOAT16 || dt == ge::DT_INT32; }

int64_t AlignBytes(int64_t bytes) { return Ops::Base::CeilAlign(bytes, BYTES_PER_BLOCK); }

bool IsSameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool ShapeElements(const gert::Shape& shape, int64_t& elements)
{
    elements = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0) {
            return false;
        }
        if (elements > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        elements *= dim;
    }
    return true;
}

// Exact sum of every InitBuffer allocation except the shared advanced-ReduceSum workspace.
int64_t ExplicitUbBytes(int64_t rows, int64_t dAlign, int64_t dtypeSize)
{
    const int64_t matrixElems = rows * dAlign;
    const int64_t inputQueues = 4 * matrixElems * dtypeSize; // x1/x2, both double-buffered
    const int64_t inputTargetQueue = 2 * AlignBytes(rows * dtypeSize);
    const int64_t outputQueue = 2 * AlignBytes(rows * static_cast<int64_t>(sizeof(float)));
    const int64_t matrixScratch = 4 * matrixElems * static_cast<int64_t>(sizeof(float));
    const int64_t reduceDst = 3 * AlignBytes((rows + REDUCE_DST_PAD_ELEMS) * static_cast<int64_t>(sizeof(float)));
    const int64_t vectorScratch = 2 * AlignBytes(rows * static_cast<int64_t>(sizeof(float)));
    const int64_t scalarBuffers = 2 * BYTES_PER_BLOCK;
    const int64_t reduceWork = REDUCE_WORK_ELEMS * static_cast<int64_t>(sizeof(float));
    return inputQueues + inputTargetQueue + outputQueue + matrixScratch + reduceDst + vectorScratch + scalarBuffers +
           reduceWork;
}

int64_t ReduceTmpBytes(int64_t rows, int64_t dAlign)
{
    auto shape = ge::Shape({rows, dAlign});
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetReduceSumMaxMinTmpSize(shape, ge::DT_FLOAT, AscendC::ReducePattern::AR, true, false, maxValue,
                                       minValue);
    return AlignBytes(static_cast<int64_t>(maxValue));
}

bool SelectUbTile(int64_t n, int64_t dAlign, int64_t dtypeSize, int64_t ubSize, int64_t& tileRows,
                  int64_t& reduceTmpBytes, int64_t& explicitBytes)
{
    // Matrix buffers dominate the per-row cost. This bounds the starting point; the exact check
    // also includes row vectors, fixed buffers, and the advanced-API workspace.
    const int64_t matrixBytesPerRow = dAlign * (4 * dtypeSize + 4 * static_cast<int64_t>(sizeof(float)));
    int64_t candidate = std::min<int64_t>(n, (ubSize - UB_RESERVED_BYTES) / matrixBytesPerRow);
    for (; candidate > 0; --candidate) {
        const int64_t candidateExplicitBytes = ExplicitUbBytes(candidate, dAlign, dtypeSize);
        const int64_t candidateReduceTmpBytes = ReduceTmpBytes(candidate, dAlign);
        if (candidateExplicitBytes + candidateReduceTmpBytes + UB_RESERVED_BYTES <= ubSize) {
            tileRows = candidate;
            reduceTmpBytes = candidateReduceTmpBytes;
            explicitBytes = candidateExplicitBytes;
            return true;
        }
    }
    return false;
}

ge::graphStatus GetPlatform(gert::TilingContext* context, int64_t& coreNum, int64_t& ubSize)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    ubSize = static_cast<int64_t>(ub);
    OP_CHECK_IF(
        coreNum <= 0 || ubSize <= UB_RESERVED_BYTES,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "platform", std::to_string(coreNum).c_str(),
                                              "core num should be positive and UB size should exceed reserved bytes"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus TilingForCosineEmbeddingLoss(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    OP_CHECK_IF(
        GetPlatform(context, coreNum, ubSize) != ge::GRAPH_SUCCESS,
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
    const size_t rank = shp.GetDimNum();
    const ge::DataType dt = x1Desc->GetDataType();
    OP_CHECK_IF(!IsSupportedDtype(dt) || x2Desc->GetDataType() != dt || targetDesc->GetDataType() != dt,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "input dtype", "invalid",
                                                      "x1, x2 and target should use the same supported dtype"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsSameShape(shp, x2StorageShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x2", "shape mismatch",
                                                      "x2 shape should match x1"),
                return ge::GRAPH_FAILED);

    int64_t n = 1;
    int64_t d = 1;
    if (rank <= 1) {
        d = rank == 0 ? 1 : shp.GetDim(0);
        n = 1;
    } else {
        for (size_t i = 0; i + 1 < rank; ++i) {
            n *= shp.GetDim(i);
        }
        d = shp.GetDim(rank - 1);
    }
    OP_CHECK_IF(d <= 0 || n <= 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x1", std::to_string(d).c_str(),
                                                         "N and D should be positive"),
                return ge::GRAPH_FAILED);
    int64_t targetElements = 0;
    OP_CHECK_IF(!ShapeElements(targetStorageShape, targetElements) || targetElements != n,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "target", "invalid shape",
                                                      "target should contain one label for each flattened input row"),
                return ge::GRAPH_FAILED);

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

    const int64_t dtSize = DtypeSize(dt);
    const int64_t dAlign = Ops::Base::CeilAlign(d, D_ALIGN);

    int64_t ubTileRows = 0;
    int64_t reduceTmpBytes = 0;
    int64_t explicitBytes = 0;
    OP_CHECK_IF(!SelectUbTile(n, dAlign, dtSize, ubSize, ubTileRows, reduceTmpBytes, explicitBytes),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "D", std::to_string(d).c_str(),
                                                      "insufficient UB for selected tile"),
                return ge::GRAPH_FAILED);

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
    tiling->ubTileRows = ubTileRows;
    tiling->reduceTmpBytes = reduceTmpBytes;
    tiling->reduction = reduction;
    tiling->dtypeKey = static_cast<uint32_t>(DtypeKey(dt));
    tiling->margin = margin;
    tiling->meanCoef = (reduction == 2 && n > 0) ? (1.0f / static_cast<float>(n)) : 1.0f;
    tiling->eps = 1e-12f; // A2/A3 legacy: added inside sqrt(sum(x^2)+eps)

    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WORKSPACE_BYTES;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);
    OP_LOGD(context->GetNodeName(),
            "CEL tiling: N=%ld D=%ld dAlign=%ld cores=%ld rows/core=%ld tail=%ld tile=%ld "
            "explicitUB=%ld reduceTmp=%ld reserve=%ld red=%u",
            n, d, dAlign, usedCoreNum, rowsPerCore, tailRows, ubTileRows, explicitBytes, reduceTmpBytes,
            UB_RESERVED_BYTES, reduction);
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
