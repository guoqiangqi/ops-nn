/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_grad_infershape.cpp
 * \brief SwigluGroupGrad InferShape implementation
 *
 * Shape rules (per DESIGN.md §2):
 *   gradY:  [T, H] or [B, S, H]
 *   x:          [T, 2H] or [B, S, 2H]
 *   weight:     [T, 1] or [B, S, 1]
 *   yOrigin:    [T, H] or [B, S, H]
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
 *   1. x.ndim == gradY.ndim (must be 2 or 3)
 *   2. x.shape[-1] == 2 * gradY.shape[-1]
 *   3. x.shape[0:-1] == gradY.shape[0:-1]
 *   4. weight and yOrigin must both present to compute gradWeight
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/shape_util.h"

using namespace ge;

namespace {
constexpr size_t GRAD_Y_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t WEIGHT_INDEX = 2;
constexpr size_t Y_ORIGIN_INDEX = 3;
constexpr size_t GROUP_INDEX_INDEX = 4;
constexpr size_t GRAD_X_INDEX = 0;
constexpr size_t GRAD_WEIGHT_INDEX = 1;
constexpr int64_t UNKNOWN_DIM_VALUE_ = -1LL;

static ge::graphStatus HandleUnknownShape(
    gert::InferShapeContext* context, const gert::Shape* gradYShape, const gert::Shape* xShape,
    const gert::Shape* weightShape, const gert::Shape* yOriginShape)
{
    size_t xDimNum = xShape->GetDimNum();
    bool hasWeight = (weightShape != nullptr);
    bool hasYOrigin = (yOriginShape != nullptr);

    if (Ops::Base::IsUnknownShape(*gradYShape) || Ops::Base::IsUnknownShape(*xShape) ||
        (hasWeight && Ops::Base::IsUnknownShape(*weightShape)) ||
        (hasYOrigin && Ops::Base::IsUnknownShape(*yOriginShape))) {
        auto gradXOut = context->GetOutputShape(GRAD_X_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, gradXOut);
        gradXOut->SetDimNum(xDimNum);
        for (size_t i = 0; i < xDimNum; ++i) {
            gradXOut->SetDim(i, UNKNOWN_DIM_VALUE_);
        }
        auto gradWOut = context->GetOutputShape(GRAD_WEIGHT_INDEX);
        if (gradWOut != nullptr) {
            gradWOut->SetDimNum(0);
        }
        OP_LOGD(context->GetNodeName(), "runtime2.0 SwigluGroupGrad infershape handle unknown shape.");
        return ge::GRAPH_SUCCESS;
    }
    if (Ops::Base::IsUnknownRank(*gradYShape) || Ops::Base::IsUnknownRank(*xShape) ||
        (hasWeight && Ops::Base::IsUnknownRank(*weightShape)) ||
        (hasYOrigin && Ops::Base::IsUnknownRank(*yOriginShape))) {
        auto gradXOut = context->GetOutputShape(GRAD_X_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, gradXOut);
        Ops::Base::SetUnknownRank(*gradXOut);
        auto gradWOut = context->GetOutputShape(GRAD_WEIGHT_INDEX);
        if (gradWOut != nullptr) {
            Ops::Base::SetUnknownRank(*gradWOut);
        }
        OP_LOGD(context->GetNodeName(), "runtime2.0 SwigluGroupGrad infershape handle unknown rank.");
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}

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

    auto weight_shape = context->GetOptionalInputShape(WEIGHT_INDEX);
    auto y_origin_shape = context->GetOptionalInputShape(Y_ORIGIN_INDEX);

    ge::graphStatus ret = HandleUnknownShape(context, grad_y_shape, x_shape, weight_shape, y_origin_shape);
    if (ret == ge::GRAPH_SUCCESS) {
        return ge::GRAPH_SUCCESS;
    }

    // ── Shape validation ──────────────────────────────────────────────────────
    // 1. ndim check: must be 2 or 3
    size_t grad_y_ndim = grad_y_shape->GetDimNum();
    size_t x_ndim = x_shape->GetDimNum();
    if (grad_y_ndim != x_ndim) {
        OP_LOGE(
            context->GetNodeName(), "Shape mismatch: gradY.ndim(%zu) != x.ndim(%zu), must be equal.", grad_y_ndim,
            x_ndim);
        return ge::GRAPH_FAILED;
    }
    if (grad_y_ndim != 2 && grad_y_ndim != 3) {
        OP_LOGE(context->GetNodeName(), "Invalid ndim: gradY.ndim(%zu) must be 2 or 3.", grad_y_ndim);
        return ge::GRAPH_FAILED;
    }

    // 2. x.shape[-1] == 2 * gradY.shape[-1]
    int64_t x_last_dim = x_shape->GetDim(grad_y_ndim - 1);
    int64_t grad_y_last_dim = grad_y_shape->GetDim(grad_y_ndim - 1);
    if (x_last_dim != 2 * grad_y_last_dim) {
        OP_LOGE(
            context->GetNodeName(), "Shape constraint violation: x.shape[-1](%lld) must be 2 * gradY.shape[-1](%lld).",
            x_last_dim, grad_y_last_dim);
        return ge::GRAPH_FAILED;
    }

    // 3. x.shape[0:-1] == gradY.shape[0:-1]
    for (size_t i = 0; i < grad_y_ndim - 1; i++) {
        int64_t x_dim = x_shape->GetDim(i);
        int64_t grad_y_dim = grad_y_shape->GetDim(i);
        if (x_dim != grad_y_dim) {
            OP_LOGE(
                context->GetNodeName(), "Shape mismatch: x.shape[%zu](%lld) != gradY.shape[%zu](%lld).", i, x_dim, i,
                grad_y_dim);
            return ge::GRAPH_FAILED;
        }
    }

    // ── grad_x: same shape as x ──────────────────────────────────────────────
    auto grad_x_shape = context->GetOutputShape(GRAD_X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_x_shape);
    *grad_x_shape = *x_shape;

    // ── grad_weight: (T, 1) when weight present ────────────────
    // weight and yOrigin must both present to compute gradWeight
    const gert::Tensor* weight_tensor = context->GetOptionalInputTensor(WEIGHT_INDEX);
    bool has_weight =
        (weight_shape != nullptr && weight_shape->GetDimNum() > 0 && weight_tensor != nullptr &&
         weight_tensor->GetDataType() == ge::DT_FLOAT);
    bool has_y_origin = (y_origin_shape != nullptr && y_origin_shape->GetDimNum() > 0);

    if (has_weight && has_y_origin) {
        auto grad_weight_shape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
        OPS_CHECK_NULL_WITH_CONTEXT(context, grad_weight_shape);
        gert::Shape gWeightShape;
        gWeightShape.AppendDim(grad_y_shape->GetDim(0)); // T or B
        if (grad_y_ndim == 3) {
            gWeightShape.AppendDim(grad_y_shape->GetDim(1)); // S
        }
        gWeightShape.AppendDim(1); // 1
        *grad_weight_shape = gWeightShape;
    } else if (has_weight && !has_y_origin) {
        OP_LOGE(
            context->GetNodeName(), "Invalid inputs: weight present but y_origin missing. weight and y_origin must "
                                    "both be present or both absent.");
        return ge::GRAPH_FAILED;
    } else {
        // grad_weight optional and not computed: scalar (0-dim) shape
        auto grad_weight_shape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
        if (grad_weight_shape != nullptr) {
            grad_weight_shape->SetDimNum(0);
        }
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
        OP_LOGE(
            context->GetNodeName(), "Dtype mismatch: gradY.dtype(%d) != x.dtype(%d), must be equal.",
            static_cast<int>(grad_y_dtype), static_cast<int>(x_dtype));
        return ge::GRAPH_FAILED;
    }

    // gradY/x must be BF16/FP16/FP32
    if (grad_y_dtype != ge::DT_BF16 && grad_y_dtype != ge::DT_FLOAT16 && grad_y_dtype != ge::DT_FLOAT) {
        OP_LOGE(
            context->GetNodeName(), "Invalid dtype: gradY.dtype(%d) must be BF16/FP16/FP32.",
            static_cast<int>(grad_y_dtype));
        return ge::GRAPH_FAILED;
    }

    // grad_x.dtype = grad_y.dtype
    ge::graphStatus ret = context->SetOutputDataType(GRAD_X_INDEX, grad_y_dtype);

    // ── grad_weight.dtype = float32 (when weight and yOrigin present) ─────────
    const ge::DataType weight_dtype = context->GetOptionalInputDataType(WEIGHT_INDEX);
    const ge::DataType y_origin_dtype = context->GetOptionalInputDataType(Y_ORIGIN_INDEX);

    const ge::DataType group_index_dtype = context->GetOptionalInputDataType(GROUP_INDEX_INDEX);

    bool has_weight = (weight_dtype == ge::DT_FLOAT);
    bool has_y_origin = (y_origin_dtype != ge::DT_UNDEFINED);
    bool has_group_index = (group_index_dtype != ge::DT_UNDEFINED);

    if (has_weight != has_y_origin) {
        OP_LOGE(context->GetNodeName(), "Invalid inputs: weight and y_origin must both be present or both absent.");
        return ge::GRAPH_FAILED;
    }

    if (has_group_index && group_index_dtype != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(), "group_index dtype must be int64.");
        return ge::GRAPH_FAILED;
    }

    if (has_weight && has_y_origin) {
        // weight must be FP32
        if (weight_dtype != ge::DT_FLOAT) {
            OP_LOGE(
                context->GetNodeName(), "Invalid dtype: weight.dtype(%d) must be FP32.",
                static_cast<int>(weight_dtype));
            return ge::GRAPH_FAILED;
        }
        // yOrigin must have same dtype as gradY
        if (y_origin_dtype != grad_y_dtype) {
            OP_LOGE(
                context->GetNodeName(), "Dtype mismatch: yOrigin.dtype(%d) != gradY.dtype(%d).",
                static_cast<int>(y_origin_dtype), static_cast<int>(grad_y_dtype));
            return ge::GRAPH_FAILED;
        }
        ret = context->SetOutputDataType(GRAD_WEIGHT_INDEX, ge::DT_FLOAT);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForSwigluGroupGrad");
    return ret;
}

IMPL_OP_INFERSHAPE(SwigluGroupGrad)
    .InferShape(InferShapeForSwigluGroupGrad)
    .InferDataType(InferDataTypeForSwigluGroupGrad);
} // namespace ops