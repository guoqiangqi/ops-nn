/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file unsorted_segment_sum_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "util/shape_util.h"
#include "util/const_util.h"

#include <string>

using namespace ge;
using namespace Ops::Base;

namespace ops {
constexpr int64_t UNKNOWN_DIM_VALUE_ = -1LL;

static constexpr size_t INPUT_X_IDX = 0;
static constexpr size_t INPUT_SEGMENTS_ID_IDX = 1;
static constexpr size_t INPUT_NUM_SEGMENTS_IDX = 2;

static ge::graphStatus UnsortedSegmentInferShapeImpl(const int64_t& first_dim, const gert::Shape* x_shape,
                                                     const gert::Shape* segment_ids_shape, gert::Shape* output_shape,
                                                     const char* nodeName)
{
    const size_t x_rank = x_shape->GetDimNum();
    const size_t segment_ids_rank = segment_ids_shape->GetDimNum();

    OP_CHECK_IF(
        x_rank < segment_ids_rank,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            nodeName, "x, segment_ids", (Shape2String(*x_shape) + ", " + Shape2String(*segment_ids_shape)).c_str(),
            "the rank of segment_ids must not be greater than the rank of x"),
        return ge::GRAPH_FAILED);

    // a dim is skipped when either side is unknown (-1), to stay compatible with dynamic shape
    for (size_t i = 0; i < segment_ids_rank; i++) {
        const int64_t x_dim = x_shape->GetDim(i);
        const int64_t ids_dim = segment_ids_shape->GetDim(i);
        OP_CHECK_IF(
            x_dim >= 0 && ids_dim >= 0 && x_dim != ids_dim,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                nodeName, "x, segment_ids", (Shape2String(*x_shape) + ", " + Shape2String(*segment_ids_shape)).c_str(),
                "segment_ids.shape must be a prefix of x.shape"),
            return ge::GRAPH_FAILED);
    }

    size_t output_rank = x_rank - segment_ids_rank + 1;
    output_shape->SetDimNum(output_rank);
    output_shape->SetDim(0, first_dim);
    for (size_t i = 1; i < output_rank; i++) {
        output_shape->SetDim(i, x_shape->GetDim(i + segment_ids_rank - 1));
    }

    return ge::GRAPH_SUCCESS;
}

static graphStatus InferShape4UnsortedSegment(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do unsortedSegmentInferShape");
    const gert::Shape* x_shape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    const gert::Shape* segment_ids_shape = context->GetInputShape(INPUT_SEGMENTS_ID_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, segment_ids_shape);
    const gert::Shape* num_segments_tensor = context->GetInputShape(INPUT_NUM_SEGMENTS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, num_segments_tensor);
    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    OP_CHECK_IF(num_segments_tensor->GetShapeSize() > 1,
                OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "num_segments",
                                             std::to_string(num_segments_tensor->GetShapeSize()).c_str(), "1"),
                return ge::GRAPH_FAILED);

    // dynamic shape is -2
    if (IsUnknownRank(*x_shape)) {
        OP_LOGD(context->GetNodeName(), "x_shape is UnknownRank, set output_shape to -2");
        *output_shape = *x_shape;
        return ge::GRAPH_SUCCESS;
    }

    if (IsUnknownRank(*segment_ids_shape)) {
        OP_LOGD(context->GetNodeName(), "segment_ids_shape is UnknownRank, set output_shape to -2");
        *output_shape = *segment_ids_shape;
        return ge::GRAPH_SUCCESS;
    }

    // dynamic shape is -1 and not dynamic shape
    // pre-check const-ness to avoid misleading ERROR logs from GetConstInt on non-const inputs
    int64_t num_segments = 0;
    const gert::Tensor* numSegmentsTensor = context->GetInputTensor(INPUT_NUM_SEGMENTS_IDX);
    const bool numSegmentsIsConst = numSegmentsTensor != nullptr && numSegmentsTensor->GetAddr() != nullptr;
    if (!numSegmentsIsConst) {
        OP_LOGD(context->GetNodeName(), "num_segments is not a const tensor, set num_segments to -1");
        num_segments = UNKNOWN_DIM_VALUE_;
    } else if (!Ops::Base::GetConstInt(context, INPUT_NUM_SEGMENTS_IDX, num_segments)) {
        OP_LOGD(context->GetNodeName(), "get num_segments_tensor unsuccessful, set num_segments to -1");
        num_segments = UNKNOWN_DIM_VALUE_;
    }
    return UnsortedSegmentInferShapeImpl(num_segments, x_shape, segment_ids_shape, output_shape,
                                         context->GetNodeName());
}

static graphStatus InferShapeRange4UnsortedSegment(gert::InferShapeRangeContext* context)
{
    const gert::Range<gert::Shape>* xShapeRange = context->GetInputShapeRange(INPUT_X_IDX);
    const gert::Range<gert::Shape>* segmentIdsShapeRange = context->GetInputShapeRange(INPUT_SEGMENTS_ID_IDX);
    gert::Range<gert::Shape>* outputShapeRange = context->GetOutputShapeRange(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapeRange);
    OP_CHECK_NULL_WITH_CONTEXT(context, segmentIdsShapeRange);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShapeRange);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapeRange->GetMin());
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapeRange->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, segmentIdsShapeRange->GetMin());
    OP_CHECK_NULL_WITH_CONTEXT(context, segmentIdsShapeRange->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShapeRange->GetMin());
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShapeRange->GetMax());

    const gert::Shape* xMinShape = xShapeRange->GetMin();
    const gert::Shape* xMaxShape = xShapeRange->GetMax();
    const gert::Shape* segmentIdsMaxShape = segmentIdsShapeRange->GetMax();

    const size_t xRank = xMaxShape->GetDimNum();
    const size_t segmentIdsRank = segmentIdsMaxShape->GetDimNum();
    OP_CHECK_IF(xRank < segmentIdsRank,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "x, segment_ids",
                    (Shape2String(*xMaxShape) + ", " + Shape2String(*segmentIdsMaxShape)).c_str(),
                    "the rank of segment_ids must not be greater than the rank of x"),
                return ge::GRAPH_FAILED);

    // read the const num_segments value; when not readable, dim 0 falls back to [0, -1]:
    // num_segments is semantically non-negative, same convention as unique_dim / where
    int64_t numSegments = UNKNOWN_DIM_VALUE_;
    const gert::TensorRange* numSegmentsTensorRange = context->GetInputTensorRange(INPUT_NUM_SEGMENTS_IDX);
    if (numSegmentsTensorRange != nullptr && numSegmentsTensorRange->GetMax() != nullptr) {
        const gert::Tensor* numSegmentsTensor = numSegmentsTensorRange->GetMax();
        const ge::DataType numSegmentsDtype = numSegmentsTensor->GetDataType();
        if (numSegmentsDtype == ge::DT_INT64 && numSegmentsTensor->GetData<int64_t>() != nullptr) {
            numSegments = numSegmentsTensor->GetData<int64_t>()[0];
        } else if (numSegmentsDtype == ge::DT_INT32 && numSegmentsTensor->GetData<int32_t>() != nullptr) {
            numSegments = static_cast<int64_t>(numSegmentsTensor->GetData<int32_t>()[0]);
        }
    }
    const int64_t outputDim0Min = (numSegments >= 0) ? numSegments : 0;
    const int64_t outputDim0Max = (numSegments >= 0) ? numSegments : UNKNOWN_DIM_VALUE_;

    const size_t outputRank = xRank - segmentIdsRank + 1;
    gert::Shape* outputMinShape = outputShapeRange->GetMin();
    gert::Shape* outputMaxShape = outputShapeRange->GetMax();
    outputMinShape->SetDimNum(outputRank);
    outputMaxShape->SetDimNum(outputRank);
    // dim 0 comes from num_segments, the rest inherit the range of x
    outputMinShape->SetDim(0, outputDim0Min);
    outputMaxShape->SetDim(0, outputDim0Max);
    for (size_t i = 1; i < outputRank; i++) {
        const size_t xDimIdx = i + segmentIdsRank - 1;
        outputMinShape->SetDim(i, xMinShape->GetDim(xDimIdx));
        outputMaxShape->SetDim(i, xMaxShape->GetDim(xDimIdx));
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(UnsortedSegmentSum)
    .InferShape(InferShape4UnsortedSegment)
    .InferShapeRange(InferShapeRange4UnsortedSegment)
    .InputsDataDependency({INPUT_NUM_SEGMENTS_IDX});
} // namespace ops
