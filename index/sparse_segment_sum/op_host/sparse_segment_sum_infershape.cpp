/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>

#include "error_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "runtime/infer_shape_context.h"
#include "runtime/storage_shape.h"
#include "util/const_util.h"
#include "util/shape_util.h"

using namespace ge;
using namespace Ops::Base;
namespace ops {

static constexpr size_t kInputIndex0 = 0U;
static constexpr size_t kInputIndex1 = 1U;
static constexpr size_t kInputIndex2 = 2U;
static constexpr size_t kOutputIndex0 = 0U;
static constexpr int64_t kRank1 = 1;
static constexpr int64_t kUnknownDim = -1;

static ge::graphStatus WithRankAtLeast(const gert::Shape* shape, int64_t rank, const std::string& opName)
{
    if (!IsUnknownRank(*shape) && static_cast<int64_t>(shape->GetDimNum()) < rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName.c_str(), "x", std::to_string(shape->GetDimNum()).c_str(),
                                                 "rank should be at least 1");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus WithRank(const gert::Shape* shape, int64_t rank, const char* inputName,
                                const std::string& opName)
{
    if (!IsUnknownRank(*shape) && static_cast<int64_t>(shape->GetDimNum()) != rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName.c_str(), inputName, std::to_string(shape->GetDimNum()).c_str(),
                                     std::to_string(rank).c_str());
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus MergeVectorShapes(const gert::Shape* indicesShape, const gert::Shape* segmentIdsShape,
                                         const std::string& opName)
{
    if (IsUnknownRank(*indicesShape) || IsUnknownRank(*segmentIdsShape)) {
        return GRAPH_SUCCESS;
    }

    const int64_t indicesDim = indicesShape->GetDim(0);
    const int64_t segmentIdsDim = segmentIdsShape->GetDim(0);
    if (indicesDim != kUnknownDim && segmentIdsDim != kUnknownDim && indicesDim != segmentIdsDim) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName.c_str(), "indices and segment_ids",
            (std::to_string(indicesDim) + " vs " + std::to_string(segmentIdsDim)).c_str(), "shapes must be equal");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus AppendXSubShape(const gert::Shape* xShape, gert::Shape* yShape)
{
    const int64_t xRank = static_cast<int64_t>(xShape->GetDimNum());
    if (xRank < kRank1) {
        return GRAPH_SUCCESS;
    }
    for (size_t i = 1U; i < xShape->GetDimNum(); ++i) {
        yShape->AppendDim(xShape->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

static int64_t GetOutputDim0(gert::InferShapeContext* context, const gert::Shape* segmentIdsShape,
                             bool canGetSegmentIds)
{
    if (!canGetSegmentIds) {
        return kUnknownDim;
    }

    const gert::Tensor* segmentIdsTensor = context->GetInputTensor(kInputIndex2);
    if (segmentIdsTensor == nullptr) {
        return kUnknownDim;
    }
    const int64_t lastIndex = segmentIdsShape->GetShapeSize() - 1;
    if (segmentIdsTensor->GetDataType() == DT_INT32) {
        return static_cast<int64_t>(segmentIdsTensor->GetData<int32_t>()[lastIndex]) + 1;
    }
    return segmentIdsTensor->GetData<int64_t>()[lastIndex] + 1;
}

static ge::graphStatus SparseSegmentSumCheck(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(kInputIndex0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    if (WithRankAtLeast(xShape, kRank1, context->GetNodeName()) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Input x should be at least 1-D.");
        return GRAPH_FAILED;
    }

    const gert::Shape* indicesShape = context->GetInputShape(kInputIndex1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    if (WithRank(indicesShape, kRank1, "indices", context->GetNodeName()) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Input indices must be 1-D.");
        return GRAPH_FAILED;
    }

    const gert::Shape* segmentIdsShape = context->GetInputShape(kInputIndex2);
    OP_CHECK_NULL_WITH_CONTEXT(context, segmentIdsShape);
    if (WithRank(segmentIdsShape, kRank1, "segment_ids", context->GetNodeName()) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Input segment_ids must be 1-D.");
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForSparseSegmentSum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForSparseSegmentSum");
    if (SparseSegmentSumCheck(context) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "SparseSegmentSum input shape check failed.");
        return GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(kInputIndex0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* indicesShape = context->GetInputShape(kInputIndex1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    const gert::Shape* segmentIdsShape = context->GetInputShape(kInputIndex2);
    OP_CHECK_NULL_WITH_CONTEXT(context, segmentIdsShape);
    if (MergeVectorShapes(indicesShape, segmentIdsShape, context->GetNodeName()) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "call merge function failed.");
        return GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(kOutputIndex0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    gert::Shape constShape;
    bool canGetSegmentIds = Ops::Base::GetConstIntToShape(context, kInputIndex2, constShape);
    yShape->SetDimNum(0);
    yShape->AppendDim(GetOutputDim0(context, segmentIdsShape, canGetSegmentIds));
    if (AppendXSubShape(xShape, yShape) != GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "call SubShape function failed.");
        return GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForSparseSegmentSum");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDtypeForSparseSegmentSum(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDtypeForSparseSegmentSum");
    DataType xDataType = context->GetInputDataType(kInputIndex0);
    return context->SetOutputDataType(kOutputIndex0, xDataType);
}

IMPL_OP_INFERSHAPE(SparseSegmentSum)
    .InputsDataDependency({kInputIndex2})
    .InferShape(InferShapeForSparseSegmentSum)
    .InferDataType(InferDtypeForSparseSegmentSum);
} // namespace ops
