/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file chamfer_distance_grad.cc
 * \brief InferShape and InferDataType implementation for ChamferDistanceGrad.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace {
constexpr int64_t INDEX_XYZ1 = 0;
constexpr int64_t INDEX_XYZ2 = 1;
constexpr int64_t INDEX_IDX1 = 2;
constexpr int64_t INDEX_IDX2 = 3;
constexpr int64_t INDEX_GRAD_DIST1 = 4;
constexpr int64_t INDEX_GRAD_DIST2 = 5;

constexpr int64_t INDEX_GRAD_XYZ1 = 0;
constexpr int64_t INDEX_GRAD_XYZ2 = 1;

constexpr int64_t XYZ_RANK = 3;
constexpr int64_t POINTWISE_RANK = 2;
constexpr int64_t BATCH_AXIS = 0;
constexpr int64_t POINT_AXIS = 1;
constexpr int64_t COORD_AXIS = 2;
constexpr int64_t COORD_DIM = 3;

/**
 * \brief Check whether two dimensions are compatible.
 *
 * A negative dimension represents an unknown dynamic dimension.
 */
inline bool IsDimCompatible(int64_t lhs, int64_t rhs)
{
    return lhs < 0 || rhs < 0 || lhs == rhs;
}

/**
 * \brief Validate that a pointwise tensor [B, P] matches a point tensor [B, P, 3].
 */
inline bool IsPointwiseShapeCompatible(const gert::Shape* xyzShape, const gert::Shape* pointwiseShape)
{
    return IsDimCompatible(xyzShape->GetDim(BATCH_AXIS), pointwiseShape->GetDim(BATCH_AXIS)) &&
           IsDimCompatible(xyzShape->GetDim(POINT_AXIS), pointwiseShape->GetDim(POINT_AXIS));
}
} // namespace

using namespace ge;

namespace ops {

static ge::graphStatus InferDataType4ChamferDistanceGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "InferDataType4ChamferDistanceGrad start");

    const ge::DataType xyz1Dtype = context->GetInputDataType(INDEX_XYZ1);
    const ge::DataType xyz2Dtype = context->GetInputDataType(INDEX_XYZ2);

    context->SetOutputDataType(INDEX_GRAD_XYZ1, xyz1Dtype);
    context->SetOutputDataType(INDEX_GRAD_XYZ2, xyz2Dtype);

    OP_LOGD(context, "InferDataType4ChamferDistanceGrad end");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ChamferDistanceGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context, "InferShape4ChamferDistanceGrad start");

    const gert::Shape* xyz1Shape = context->GetInputShape(INDEX_XYZ1);
    const gert::Shape* xyz2Shape = context->GetInputShape(INDEX_XYZ2);
    const gert::Shape* idx1Shape = context->GetInputShape(INDEX_IDX1);
    const gert::Shape* idx2Shape = context->GetInputShape(INDEX_IDX2);
    const gert::Shape* gradDist1Shape = context->GetInputShape(INDEX_GRAD_DIST1);
    const gert::Shape* gradDist2Shape = context->GetInputShape(INDEX_GRAD_DIST2);

    OP_CHECK_NULL_WITH_CONTEXT(context, xyz1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xyz2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, idx1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, idx2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradDist1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradDist2Shape);

    gert::Shape* gradXyz1Shape = context->GetOutputShape(INDEX_GRAD_XYZ1);
    gert::Shape* gradXyz2Shape = context->GetOutputShape(INDEX_GRAD_XYZ2);

    OP_CHECK_NULL_WITH_CONTEXT(context, gradXyz1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradXyz2Shape);

    /*
     * Input shape specification:
     *
     * xyz1:       [B, N, 3]
     * xyz2:       [B, M, 3]
     * idx1:       [B, N]
     * idx2:       [B, M]
     * grad_dist1: [B, N]
     * grad_dist2: [B, M]
     *
     * Output shape specification:
     *
     * grad_xyz1:  [B, N, 3], same shape as xyz1
     * grad_xyz2:  [B, M, 3], same shape as xyz2
     */

    if (xyz1Shape->GetDimNum() != XYZ_RANK || xyz2Shape->GetDimNum() != XYZ_RANK) {
        OP_LOGE(context, "xyz1 and xyz2 must be rank-3 tensors.");
        return ge::GRAPH_FAILED;
    }

    if (idx1Shape->GetDimNum() != POINTWISE_RANK || idx2Shape->GetDimNum() != POINTWISE_RANK ||
        gradDist1Shape->GetDimNum() != POINTWISE_RANK ||
        gradDist2Shape->GetDimNum() != POINTWISE_RANK) {
        OP_LOGE(context, "idx1, idx2, grad_dist1 and grad_dist2 must be rank-2 tensors.");
        return ge::GRAPH_FAILED;
    }

    const int64_t xyz1CoordDim = xyz1Shape->GetDim(COORD_AXIS);
    const int64_t xyz2CoordDim = xyz2Shape->GetDim(COORD_AXIS);

    if (xyz1CoordDim >= 0 && xyz1CoordDim != COORD_DIM) {
        OP_LOGE(context, "The last dimension of xyz1 must be 3.");
        return ge::GRAPH_FAILED;
    }

    if (xyz2CoordDim >= 0 && xyz2CoordDim != COORD_DIM) {
        OP_LOGE(context, "The last dimension of xyz2 must be 3.");
        return ge::GRAPH_FAILED;
    }

    if (!IsDimCompatible(xyz1Shape->GetDim(BATCH_AXIS), xyz2Shape->GetDim(BATCH_AXIS))) {
        OP_LOGE(context, "xyz1 and xyz2 must have the same batch dimension.");
        return ge::GRAPH_FAILED;
    }

    if (!IsPointwiseShapeCompatible(xyz1Shape, idx1Shape)) {
        OP_LOGE(context, "idx1 shape must match the first two dimensions of xyz1.");
        return ge::GRAPH_FAILED;
    }

    if (!IsPointwiseShapeCompatible(xyz2Shape, idx2Shape)) {
        OP_LOGE(context, "idx2 shape must match the first two dimensions of xyz2.");
        return ge::GRAPH_FAILED;
    }

    if (!IsPointwiseShapeCompatible(xyz1Shape, gradDist1Shape)) {
        OP_LOGE(context, "grad_dist1 shape must match the first two dimensions of xyz1.");
        return ge::GRAPH_FAILED;
    }

    if (!IsPointwiseShapeCompatible(xyz2Shape, gradDist2Shape)) {
        OP_LOGE(context, "grad_dist2 shape must match the first two dimensions of xyz2.");
        return ge::GRAPH_FAILED;
    }

    /*
     * The gradient of xyz has exactly the same shape as xyz.
     *
     * Do not construct the output from grad_dist1/grad_dist2, because those
     * tensors do not contain the coordinate dimension.
     */
    *gradXyz1Shape = *xyz1Shape;
    *gradXyz2Shape = *xyz2Shape;

    OP_LOGD(context, "InferShape4ChamferDistanceGrad end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ChamferDistanceGrad)
    .InferShape(InferShape4ChamferDistanceGrad)
    .InferDataType(InferDataType4ChamferDistanceGrad);

} // namespace ops