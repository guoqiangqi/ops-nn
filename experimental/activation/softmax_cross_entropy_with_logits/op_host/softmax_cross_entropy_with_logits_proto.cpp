/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softmax_cross_entropy_with_logits_proto.cpp
 * \brief InferShape / InferDataType for SoftmaxCrossEntropyWithLogits.
 *
 * loss     : per-example, shape = features shape with the last (class) axis
 *            removed. For a 2-D [N, C] input -> [N]; for a rank-r input the
 *            loss is rank r-1. (TF semantics: loss is a batch-size vector.)
 * backprop : same shape and dtype as features.
 */
#include <cstdint>
#include "register/op_def_registry.h"

using namespace ge;

namespace {
#define OPS_CHECK_NULL_WITH_CONTEXT(context, ptr)        \
    if ((ptr) == nullptr) {                              \
        std::printf("nullptr error!");                   \
        return ge::GRAPH_FAILED;                         \
    }

#define VECTOR_INFER_SHAPE_INNER_ERR_REPORT(op_name, err_msg) \
    do {                                                      \
        std::printf("op[%s], %s", op_name, err_msg);          \
    } while (0)

#define OP_CHECK(cond, log_func, return_expr) \
    do {                                      \
        if (!(cond)) {                        \
            log_func;                         \
            return_expr;                      \
        }                                     \
    } while (false)

constexpr int64_t UNKNOWN_RANK_DIM_VALUE_ = -2;
static inline bool IsUnknownRank(const gert::Shape *check_shape)
{
    return check_shape->GetDimNum() == 1 && check_shape->GetDim(0) == UNKNOWN_RANK_DIM_VALUE_;
}
static inline ge::graphStatus SetUnknownRank(gert::Shape *outShape)
{
    outShape->SetDimNum(0);
    outShape->AppendDim(UNKNOWN_RANK_DIM_VALUE_);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace {
constexpr uint32_t INPUT_FEATURES_IDX = 0;
constexpr uint32_t INPUT_LABELS_IDX = 1;
constexpr uint32_t OUTPUT_LOSS_IDX = 0;
constexpr uint32_t OUTPUT_BACKPROP_IDX = 1;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForSoftmaxCrossEntropyWithLogits(gert::InferShapeContext *context)
{
    const gert::Shape *featuresShape = context->GetInputShape(INPUT_FEATURES_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, featuresShape);
    const gert::Shape *labelsShape = context->GetInputShape(INPUT_LABELS_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, labelsShape);

    gert::Shape *lossShape = context->GetOutputShape(OUTPUT_LOSS_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, lossShape);
    gert::Shape *backpropShape = context->GetOutputShape(OUTPUT_BACKPROP_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, backpropShape);

    if (IsUnknownRank(featuresShape)) {
        SetUnknownRank(lossShape);
        SetUnknownRank(backpropShape);
        return ge::GRAPH_SUCCESS;
    }

    const size_t dimNum = featuresShape->GetDimNum();
    OP_CHECK(dimNum >= 1,
             VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(), "features rank must be >= 1."),
             return ge::GRAPH_FAILED);

    // backprop has exactly the features shape.
    *backpropShape = *featuresShape;

    // loss = features with the last (class) axis removed (a batch-size vector).
    lossShape->SetDimNum(dimNum - 1);
    for (size_t i = 0; i + 1 < dimNum; ++i) {
        lossShape->SetDim(i, featuresShape->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataTypeForSoftmaxCrossEntropyWithLogits(gert::InferDataTypeContext *context)
{
    const auto inputDtype = context->GetInputDataType(INPUT_FEATURES_IDX);
    context->SetOutputDataType(OUTPUT_LOSS_IDX, inputDtype);
    context->SetOutputDataType(OUTPUT_BACKPROP_IDX, inputDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftmaxCrossEntropyWithLogits)
    .InferShape(InferShapeForSoftmaxCrossEntropyWithLogits)
    .InferDataType(InferDataTypeForSoftmaxCrossEntropyWithLogits);
} // namespace ops
