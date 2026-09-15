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
 * \file in_training_update_v2_infershape.cpp
 * \brief INTrainingUpdateV2 InferShape (shared by single-op and graph modes).
 *
 * Output rules (design/InferShapeDtype.md):
 *   y.shape             = x.shape
 *   batch_mean.shape    = sum.shape
 *   batch_variance.shape= sum.shape
 * with rank(x) in {4, 5}, rank(sum) == rank(x), N/C dims equal to x and spatial
 * dims of the statistics inputs equal to 1 (numpy broadcast from [N, C, 1, ...]).
 * Scalar / rank<4 / rank>5 / mismatched / non-broadcastable shapes are rejected.
 */

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"

namespace ops {
namespace {
constexpr size_t X_INPUT = 0;
constexpr size_t SUM_INPUT = 1;
constexpr size_t Y_OUTPUT = 0;
constexpr size_t BATCH_MEAN_OUTPUT = 1;
constexpr size_t BATCH_VARIANCE_OUTPUT = 2;
constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t UNKNOWN_RANK_DIM = -2; // CANN sentinel: dim_num==1 && dims[0]==-2
constexpr size_t CHANNEL_AXIS = 1;

bool IsUnknownRank(const gert::Shape& shape) { return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_RANK_DIM; }
void SetUnknownRank(gert::Shape& shape)
{
    shape.SetDimNum(1);
    shape.SetDim(0, UNKNOWN_RANK_DIM);
}
} // namespace

static ge::graphStatus InferShapeINTrainingUpdateV2(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* sumShape = context->GetInputShape(SUM_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, sumShape);
    gert::Shape* yShape = context->GetOutputShape(Y_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* batchMeanShape = context->GetOutputShape(BATCH_MEAN_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, batchMeanShape);
    gert::Shape* batchVarianceShape = context->GetOutputShape(BATCH_VARIANCE_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, batchVarianceShape);

    // Unknown rank: propagate to every output; nothing further can be derived.
    if (IsUnknownRank(*xShape) || IsUnknownRank(*sumShape)) {
        if (!IsUnknownRank(*xShape)) {
            *yShape = *xShape;
        } else {
            SetUnknownRank(*yShape);
        }
        SetUnknownRank(*batchMeanShape);
        SetUnknownRank(*batchVarianceShape);
        return ge::GRAPH_SUCCESS;
    }

    const size_t xRank = xShape->GetDimNum();
    if (xRank != 4 && xRank != 5) {
        OP_LOGE(context->GetNodeName(), "rank(x) must be 4 (NCHW) or 5 (NCDHW), got %zu.", xRank);
        return ge::GRAPH_FAILED;
    }
    const size_t sumRank = sumShape->GetDimNum();
    if (sumRank != xRank) {
        OP_LOGE(context->GetNodeName(), "rank(sum) must equal rank(x)=%zu, got %zu.", xRank, sumRank);
        return ge::GRAPH_FAILED;
    }

    // y follows x exactly (rank and every dim, including dynamic dims).
    *yShape = *xShape;

    // batch_mean / batch_variance follow sum = [N, C, 1, ...]; validate the
    // stats tensor is numpy-broadcastable onto x for every spatial axis.
    batchMeanShape->SetDimNum(sumRank);
    batchVarianceShape->SetDimNum(sumRank);
    for (size_t i = 0; i < sumRank; ++i) {
        const int64_t sumDim = sumShape->GetDim(i);
        const int64_t xDim = xShape->GetDim(i);
        batchMeanShape->SetDim(i, sumDim);
        batchVarianceShape->SetDim(i, sumDim);
        if (sumDim == UNKNOWN_DIM || xDim == UNKNOWN_DIM) {
            continue; // dynamic dim: nothing to check
        }
        if (i == 0 || i == CHANNEL_AXIS) {
            if (sumDim != xDim) {
                OP_LOGE(context->GetNodeName(), "sum dim %zu (%ld) must equal x dim (%ld).", i, sumDim, xDim);
                return ge::GRAPH_FAILED;
            }
        } else {
            if (xDim <= 0) {
                OP_LOGE(context->GetNodeName(), "spatial dim %zu of x must be >= 1, got %ld.", i, xDim);
                return ge::GRAPH_FAILED;
            }
            if (sumDim != 1) {
                OP_LOGE(context->GetNodeName(), "spatial dim %zu of sum must be 1, got %ld.", i, sumDim);
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

// InferDataType is graph-only and lives in op_graph/in_training_update_v2_graph_infer.cpp.
IMPL_OP_INFERSHAPE(INTrainingUpdateV2).InferShape(InferShapeINTrainingUpdateV2);
} // namespace ops
