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
 * \file swiglu_group_grad_infershape.cpp
 * \brief SwigluGroupGrad InferShape implementation
 *
 * Shape rules:
 *   gradY:      [T, H]
 *   x:          [T, 2H]
 *   weight:     [T, 1]
 *   yOrigin:    [T, H]
 *   groupIndex: [G]
 *   grad_x:     same as x
 *   grad_weight: [T, 1] when weight present
 *
 * Dtype rules:
 *   gradY/x:     BF16/FP16/FP32 (must be same)
 *   weight:           FP32
 *   yOrigin:          same as gradY
 *   groupIndex:       INT64
 *   grad_x:           same as gradY
 *   grad_weight:      FP32
 *
 * Constraints:
 *   1. gradY and x must both be 2D
 *   2. x.shape == [T, 2H] and gradY.shape == [T, H]
 *   3. weight and yOrigin must be provided together
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace ge;

namespace {
constexpr size_t GRAD_Y_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t WEIGHT_INDEX = 2;
constexpr size_t Y_ORIGIN_INDEX = 3;
constexpr size_t GROUP_INDEX_INDEX = 4;
constexpr size_t GRAD_X_INDEX = 0;
constexpr size_t GRAD_WEIGHT_INDEX = 1;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForSwigluGroupGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForSwigluGroupGrad");

    // ── Get input shapes ──────────────────────────────────────────────────────
    auto grad_y_shape = context->GetInputShape(GRAD_Y_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_y_shape);
    auto x_shape = context->GetInputShape(X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    // ── Shape validation ──────────────────────────────────────────────────────
    // 1. ndim check: only [T, H] / [T, 2H] is supported by both tiling paths.
    size_t grad_y_ndim = grad_y_shape->GetDimNum();
    size_t x_ndim = x_shape->GetDimNum();
    if (grad_y_ndim != 2 || x_ndim != 2) {
        OP_LOGE(context->GetNodeName(), "gradY and x must both be 2D, but got %zuD and %zuD.", grad_y_ndim, x_ndim);
        return ge::GRAPH_FAILED;
    }

    // 2. x.shape[1] == 2 * gradY.shape[1].
    int64_t x_last_dim = x_shape->GetDim(1);
    int64_t grad_y_last_dim = grad_y_shape->GetDim(1);
    if (grad_y_last_dim <= 0) {
        OP_LOGE(context->GetNodeName(), "gradY.shape[1] must be greater than 0.");
        return ge::GRAPH_FAILED;
    }
    if (x_last_dim != 2 * grad_y_last_dim) {
        OP_LOGE(context->GetNodeName(),
                "Shape constraint violation: x.shape[-1](%lld) must be 2 * gradY.shape[-1](%lld).", x_last_dim,
                grad_y_last_dim);
        return ge::GRAPH_FAILED;
    }

    // 3. x.shape[0] == gradY.shape[0].
    if (x_shape->GetDim(0) != grad_y_shape->GetDim(0)) {
        OP_LOGE(context->GetNodeName(), "Shape mismatch: x.shape[0](%lld) != gradY.shape[0](%lld).", x_shape->GetDim(0),
                grad_y_shape->GetDim(0));
        return ge::GRAPH_FAILED;
    }

    // ── grad_x: same shape as x ──────────────────────────────────────────────
    auto grad_x_shape = context->GetOutputShape(GRAD_X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_x_shape);
    *grad_x_shape = *x_shape;

    // ── Optional inputs and grad_weight ────────────────────────────────────
    auto weight_shape = context->GetOptionalInputShape(WEIGHT_INDEX);
    auto y_origin_shape = context->GetOptionalInputShape(Y_ORIGIN_INDEX);
    auto group_index_shape = context->GetOptionalInputShape(GROUP_INDEX_INDEX);

    bool has_weight = (weight_shape != nullptr && weight_shape->GetDimNum() > 0);
    bool has_y_origin = (y_origin_shape != nullptr && y_origin_shape->GetDimNum() > 0);
    bool has_group_index = (group_index_shape != nullptr && group_index_shape->GetDimNum() > 0);

    if (has_weight != has_y_origin) {
        OP_LOGE(context->GetNodeName(), "Invalid inputs: weight and y_origin must both be present or both absent.");
        return ge::GRAPH_FAILED;
    }
    if (has_weight && (weight_shape->GetDimNum() != 2 || weight_shape->GetDim(0) != grad_y_shape->GetDim(0) ||
                       weight_shape->GetDim(1) != 1)) {
        OP_LOGE(context->GetNodeName(), "weight must have shape [T, 1].");
        return ge::GRAPH_FAILED;
    }
    if (has_y_origin && (y_origin_shape->GetDimNum() != 2 || y_origin_shape->GetDim(0) != grad_y_shape->GetDim(0) ||
                         y_origin_shape->GetDim(1) != grad_y_shape->GetDim(1))) {
        OP_LOGE(context->GetNodeName(), "y_origin must have the same shape as gradY.");
        return ge::GRAPH_FAILED;
    }
    if (has_group_index && (group_index_shape->GetDimNum() != 1 || group_index_shape->GetDim(0) < 1)) {
        OP_LOGE(context->GetNodeName(), "group_index must be a non-empty 1D tensor.");
        return ge::GRAPH_FAILED;
    }

    auto grad_weight_shape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_weight_shape);
    if (has_weight) {
        gert::Shape gWeightShape;
        gWeightShape.AppendDim(grad_y_shape->GetDim(0));
        gWeightShape.AppendDim(1);
        *grad_weight_shape = gWeightShape;
    } else {
        gert::Shape emptyGradWeightShape;
        emptyGradWeightShape.AppendDim(0);
        *grad_weight_shape = emptyGradWeightShape;
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForSwigluGroupGrad");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSwigluGroupGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForSwigluGroupGrad");

    // ── Dtype validation ──────────────────────────────────────────────────────
    const ge::DataType grad_y_dtype = context->GetInputDataType(GRAD_Y_INDEX);
    const ge::DataType x_dtype = context->GetInputDataType(X_INDEX);

    // gradY and x must have same dtype
    if (grad_y_dtype != x_dtype) {
        OP_LOGE(context->GetNodeName(), "Dtype mismatch: gradY.dtype(%d) != x.dtype(%d), must be equal.",
                static_cast<int>(grad_y_dtype), static_cast<int>(x_dtype));
        return ge::GRAPH_FAILED;
    }

    // gradY/x must be BF16/FP16/FP32
    if (grad_y_dtype != ge::DT_BF16 && grad_y_dtype != ge::DT_FLOAT16 && grad_y_dtype != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "Invalid dtype: gradY.dtype(%d) must be BF16/FP16/FP32.",
                static_cast<int>(grad_y_dtype));
        return ge::GRAPH_FAILED;
    }

    // grad_x.dtype = grad_y.dtype
    ge::graphStatus ret = context->SetOutputDataType(GRAD_X_INDEX, grad_y_dtype);

    // ── Optional input dtype validation ─────────────────────────────────────
    auto weight_desc = context->GetOptionalInputDesc(WEIGHT_INDEX);
    auto y_origin_desc = context->GetOptionalInputDesc(Y_ORIGIN_INDEX);
    auto group_index_desc = context->GetOptionalInputDesc(GROUP_INDEX_INDEX);

    bool has_weight = weight_desc != nullptr;
    bool has_y_origin = y_origin_desc != nullptr;
    bool has_group_index = group_index_desc != nullptr;

    if (has_weight != has_y_origin) {
        OP_LOGE(context->GetNodeName(), "Invalid inputs: weight and y_origin must both be present or both absent.");
        return ge::GRAPH_FAILED;
    }

    if (has_weight) {
        const ge::DataType weight_dtype = weight_desc->GetDataType();
        const ge::DataType y_origin_dtype = y_origin_desc->GetDataType();
        // weight must be FP32
        if (weight_dtype != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "Invalid dtype: weight.dtype(%d) must be FP32.",
                    static_cast<int>(weight_dtype));
            return ge::GRAPH_FAILED;
        }
        // yOrigin must have same dtype as gradY
        if (y_origin_dtype != grad_y_dtype) {
            OP_LOGE(context->GetNodeName(), "Dtype mismatch: yOrigin.dtype(%d) != gradY.dtype(%d).",
                    static_cast<int>(y_origin_dtype), static_cast<int>(grad_y_dtype));
            return ge::GRAPH_FAILED;
        }
    }
    if (has_group_index && group_index_desc->GetDataType() != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(), "Invalid dtype: groupIndex.dtype(%d) must be INT64.",
                static_cast<int>(group_index_desc->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    ret = context->SetOutputDataType(GRAD_WEIGHT_INDEX, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForSwigluGroupGrad");
    return ret;
}

IMPL_OP_INFERSHAPE(SwigluGroupGrad)
    .InferShape(InferShapeForSwigluGroupGrad)
    .InferDataType(InferDataTypeForSwigluGroupGrad);
} // namespace ops
