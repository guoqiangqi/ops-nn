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
 * \file chamfer_distance_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

namespace {
constexpr uint64_t INPUT_XYZ1_IDX = 0;
constexpr uint64_t INPUT_XYZ2_IDX = 1;
constexpr uint64_t OUTPUT_DIST1_IDX = 0;
constexpr uint64_t OUTPUT_DIST2_IDX = 1;
constexpr uint64_t OUTPUT_IDX1_IDX = 2;
constexpr uint64_t OUTPUT_IDX2_IDX = 3;
constexpr size_t XYZ_DIM_NUM = 3;
constexpr size_t DIM_COORD = 0;
constexpr int64_t COORD_NUM = 2;
constexpr size_t DIM_B = 1;
constexpr size_t DIM_N = 2;
} // namespace

namespace ops {
static graphStatus CheckChamferDistanceDtypes(const char* nodeName, DataType xyz1Dtype, DataType xyz2Dtype)
{
    OP_CHECK_IF(
        xyz1Dtype != DT_FLOAT && xyz1Dtype != DT_FLOAT16 && xyz1Dtype != DT_BF16,
        OP_LOGE_FOR_INVALID_DTYPE(nodeName, "xyz1", Ops::Base::ToString(xyz1Dtype).c_str(), "FLOAT, FLOAT16 or BF16"),
        return GRAPH_FAILED);
    OP_CHECK_IF(
        xyz2Dtype != xyz1Dtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            nodeName, "xyz1, xyz2",
            (Ops::Base::ToString(xyz1Dtype) + ", " + Ops::Base::ToString(xyz2Dtype)).c_str(),
            "xyz1 and xyz2 must have the same dtype"),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static graphStatus CheckChamferDistanceShape(const char* nodeName, const char* inputName, const gert::Shape& shape)
{
    if (Ops::Base::IsUnknownRank(shape)) {
        return GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        shape.GetDimNum() != XYZ_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, inputName, std::to_string(shape.GetDimNum()), "3"),
        return GRAPH_FAILED);
    OP_CHECK_IF(
        shape.GetDim(DIM_COORD) != UNKNOWN_DIM && shape.GetDim(DIM_COORD) != COORD_NUM,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            nodeName, inputName, Ops::Base::ToString(shape).c_str(), "dim 0 must be 2 (x/y coordinate planes)"),
        return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static graphStatus CheckChamferDistanceShapes(
    const char* nodeName, const gert::Shape& xyz1Shape, const gert::Shape& xyz2Shape)
{
    if (CheckChamferDistanceShape(nodeName, "xyz1", xyz1Shape) != GRAPH_SUCCESS ||
        CheckChamferDistanceShape(nodeName, "xyz2", xyz2Shape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (Ops::Base::IsUnknownRank(xyz1Shape) || Ops::Base::IsUnknownRank(xyz2Shape)) {
        return GRAPH_SUCCESS;
    }
    for (size_t dim = 0; dim < XYZ_DIM_NUM; ++dim) {
        OP_CHECK_IF(
            xyz1Shape.GetDim(dim) != UNKNOWN_DIM && xyz2Shape.GetDim(dim) != UNKNOWN_DIM &&
                xyz1Shape.GetDim(dim) != xyz2Shape.GetDim(dim),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                nodeName, "xyz1, xyz2",
                (Ops::Base::ToString(xyz1Shape) + ", " + Ops::Base::ToString(xyz2Shape)).c_str(),
                "xyz1 and xyz2 must have the same shape"),
            return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferShape4ChamferDistance(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_LOGD(context, "Begin to do InferShape4ChamferDistance.");
    const gert::Shape* xyzShape = context->GetInputShape(INPUT_XYZ1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xyzShape);
    const gert::Shape* xyz2Shape = context->GetInputShape(INPUT_XYZ2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xyz2Shape);
    const auto* xyz1Desc = context->GetInputDesc(INPUT_XYZ1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xyz1Desc);
    const auto* xyz2Desc = context->GetInputDesc(INPUT_XYZ2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xyz2Desc);
    if (CheckChamferDistanceDtypes(context->GetNodeName(), xyz1Desc->GetDataType(), xyz2Desc->GetDataType()) !=
            GRAPH_SUCCESS ||
        CheckChamferDistanceShapes(context->GetNodeName(), *xyzShape, *xyz2Shape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    gert::Shape* dist1Shape = context->GetOutputShape(OUTPUT_DIST1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dist1Shape);
    gert::Shape* dist2Shape = context->GetOutputShape(OUTPUT_DIST2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dist2Shape);
    gert::Shape* idx1Shape = context->GetOutputShape(OUTPUT_IDX1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, idx1Shape);
    gert::Shape* idx2Shape = context->GetOutputShape(OUTPUT_IDX2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, idx2Shape);

    // 输入布局 (2, B, N): 首维是 x/y 两个坐标平面, 输出取其后两维 → (B, N)
    if (Ops::Base::IsUnknownRank(*xyzShape)) {
        Ops::Base::SetUnknownRank(*dist1Shape);
        Ops::Base::SetUnknownRank(*dist2Shape);
        Ops::Base::SetUnknownRank(*idx1Shape);
        Ops::Base::SetUnknownRank(*idx2Shape);
        return ge::GRAPH_SUCCESS;
    }
    dist1Shape->SetDimNum(0);
    dist1Shape->AppendDim(xyzShape->GetDim(DIM_B));
    dist1Shape->AppendDim(xyzShape->GetDim(DIM_N));
    *dist2Shape = *dist1Shape;
    *idx1Shape = *dist1Shape;
    *idx2Shape = *dist1Shape;

    OP_LOGD(context, "InferShape4ChamferDistance End.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4ChamferDistance(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_LOGD(context, "InferDataType4ChamferDistance Begin.");
    auto xyzDtype = context->GetInputDataType(INPUT_XYZ1_IDX);
    auto xyz2Dtype = context->GetInputDataType(INPUT_XYZ2_IDX);
    if (CheckChamferDistanceDtypes(context->GetNodeName(), xyzDtype, xyz2Dtype) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_DIST1_IDX, xyzDtype);
    context->SetOutputDataType(OUTPUT_DIST2_IDX, xyzDtype);
    context->SetOutputDataType(OUTPUT_IDX1_IDX, ge::DT_INT32);
    context->SetOutputDataType(OUTPUT_IDX2_IDX, ge::DT_INT32);
    OP_LOGD(context, "InferDataType4ChamferDistance End.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ChamferDistance).InferShape(InferShape4ChamferDistance).InferDataType(InferDataType4ChamferDistance);
} // namespace ops
