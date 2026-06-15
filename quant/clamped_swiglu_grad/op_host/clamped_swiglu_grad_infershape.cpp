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
 * \file clamped_swiglu_grad_infershape.cpp
 * \brief ClampedSwigluGrad InferShape implementation
 *
 * Shape rules (per DESIGN.md §2):
 *   gradOutput:  [T, H] or [B, S, H]
 *   x:          [T, 2H] or [B, S, 2H]
 *   weight:     [T, 1] or [B, S, 1]
 *   yOrigin:    [T, H] or [B, S, H]
 *   groupIndex: [G]
 *   grad_x:     same as x
 *   grad_weight: [T, 1] when weight present
 *
 * Dtype rules:
 *   gradOutput/x:     BF16/FP16/FP32 (must be same)
 *   weight:           FP32
 *   yOrigin:          same as gradOutput
 *   groupIndex:       INT64
 *   grad_x:           same as gradOutput
 *   grad_weight:      FP32
 *
 * Constraints:
 *   1. x.ndim == gradOutput.ndim (must be 2 or 3)
 *   2. x.shape[-1] == 2 * gradOutput.shape[-1]
 *   3. x.shape[0:-1] == gradOutput.shape[0:-1]
 *   4. weight and yOrigin must both present to compute gradWeight
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace ge;

namespace {
constexpr size_t GRAD_OUTPUT_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t WEIGHT_INDEX = 2;
constexpr size_t Y_ORIGIN_INDEX = 3;
constexpr size_t GROUP_INDEX_INDEX = 4;
constexpr size_t GRAD_X_INDEX = 0;
constexpr size_t GRAD_WEIGHT_INDEX = 1;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForClampedSwigluGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForClampedSwigluGrad");

    // ── Get input shapes ──────────────────────────────────────────────────────
    auto grad_output_shape = context->GetInputShape(GRAD_OUTPUT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_output_shape);
    auto x_shape = context->GetInputShape(X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    // ── Shape validation ──────────────────────────────────────────────────────
    // 1. ndim check: must be 2 or 3
    size_t grad_output_ndim = grad_output_shape->GetDimNum();
    size_t x_ndim = x_shape->GetDimNum();
    if (grad_output_ndim != x_ndim) {
        OP_LOGE(
            context->GetNodeName(), "Shape mismatch: gradOutput.ndim(%zu) != x.ndim(%zu), must be equal.",
            grad_output_ndim, x_ndim);
        return ge::GRAPH_FAILED;
    }
    if (grad_output_ndim != 2 && grad_output_ndim != 3) {
        OP_LOGE(context->GetNodeName(), "Invalid ndim: gradOutput.ndim(%zu) must be 2 or 3.", grad_output_ndim);
        return ge::GRAPH_FAILED;
    }

    // 2. x.shape[-1] == 2 * gradOutput.shape[-1]
    int64_t x_last_dim = x_shape->GetDim(grad_output_ndim - 1);
    int64_t grad_output_last_dim = grad_output_shape->GetDim(grad_output_ndim - 1);
    if (x_last_dim != 2 * grad_output_last_dim) {
        OP_LOGE(
            context->GetNodeName(),
            "Shape constraint violation: x.shape[-1](%lld) must be 2 * gradOutput.shape[-1](%lld).", x_last_dim,
            grad_output_last_dim);
        return ge::GRAPH_FAILED;
    }

    // 3. x.shape[0:-1] == gradOutput.shape[0:-1]
    for (size_t i = 0; i < grad_output_ndim - 1; i++) {
        int64_t x_dim = x_shape->GetDim(i);
        int64_t grad_output_dim = grad_output_shape->GetDim(i);
        if (x_dim != grad_output_dim) {
            OP_LOGE(
                context->GetNodeName(), "Shape mismatch: x.shape[%zu](%lld) != gradOutput.shape[%zu](%lld).", i, x_dim,
                i, grad_output_dim);
            return ge::GRAPH_FAILED;
        }
    }

    // ── grad_x: same shape as x ──────────────────────────────────────────────
    auto grad_x_shape = context->GetOutputShape(GRAD_X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_x_shape);
    *grad_x_shape = *x_shape;

    // ── grad_weight: (T, 1) when weight present ────────────────
    auto weight_shape = context->GetInputShape(WEIGHT_INDEX);
    auto y_origin_shape = context->GetInputShape(Y_ORIGIN_INDEX);

    // weight and yOrigin must both present to compute gradWeight
    bool has_weight = (weight_shape != nullptr && weight_shape->GetDimNum() > 0);
    bool has_y_origin = (y_origin_shape != nullptr && y_origin_shape->GetDimNum() > 0);

    if (has_weight && has_y_origin) {
        auto grad_weight_shape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
        OPS_CHECK_NULL_WITH_CONTEXT(context, grad_weight_shape);
        gert::Shape gWeightShape;
        gWeightShape.AppendDim(grad_output_shape->GetDim(0)); // T or B
        if (grad_output_ndim == 3) {
            gWeightShape.AppendDim(grad_output_shape->GetDim(1)); // S
        }
        gWeightShape.AppendDim(1); // 1
        *grad_weight_shape = gWeightShape;
    } else if (has_weight && !has_y_origin) {
        // weight present but yOrigin missing: gradWeight outputs all zeros
        OP_LOGW(
            context->GetNodeName(),
            "Constraint warning: weight present but yOrigin missing. gradWeight will be all zeros.");
        auto grad_weight_shape = context->GetOutputShape(GRAD_WEIGHT_INDEX);
        if (grad_weight_shape != nullptr) {
            gert::Shape gWeightShape;
            gWeightShape.AppendDim(grad_output_shape->GetDim(0));
            if (grad_output_ndim == 3) {
                gWeightShape.AppendDim(grad_output_shape->GetDim(1));
            }
            gWeightShape.AppendDim(1);
            *grad_weight_shape = gWeightShape;
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForClampedSwigluGrad");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForClampedSwigluGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForClampedSwigluGrad");

    // ── Dtype validation ──────────────────────────────────────────────────────
    const ge::DataType grad_output_dtype = context->GetInputDataType(GRAD_OUTPUT_INDEX);
    const ge::DataType x_dtype = context->GetInputDataType(X_INDEX);

    // gradOutput and x must have same dtype
    if (grad_output_dtype != x_dtype) {
        OP_LOGE(
            context->GetNodeName(), "Dtype mismatch: gradOutput.dtype(%d) != x.dtype(%d), must be equal.",
            static_cast<int>(grad_output_dtype), static_cast<int>(x_dtype));
        return ge::GRAPH_FAILED;
    }

    // gradOutput/x must be BF16/FP16/FP32
    if (grad_output_dtype != ge::DT_BF16 && grad_output_dtype != ge::DT_FLOAT16 && grad_output_dtype != ge::DT_FLOAT) {
        OP_LOGE(
            context->GetNodeName(), "Invalid dtype: gradOutput.dtype(%d) must be BF16/FP16/FP32.",
            static_cast<int>(grad_output_dtype));
        return ge::GRAPH_FAILED;
    }

    // grad_x.dtype = grad_output.dtype
    ge::graphStatus ret = context->SetOutputDataType(GRAD_X_INDEX, grad_output_dtype);

    // ── grad_weight.dtype = float32 (when weight and yOrigin present) ─────────
    const ge::DataType weight_dtype = context->GetInputDataType(WEIGHT_INDEX);
    const ge::DataType y_origin_dtype = context->GetInputDataType(Y_ORIGIN_INDEX);

    bool has_weight = (weight_dtype != ge::DT_UNDEFINED);
    bool has_y_origin = (y_origin_dtype != ge::DT_UNDEFINED);

    if (has_weight && has_y_origin) {
        // weight must be FP32
        if (weight_dtype != ge::DT_FLOAT) {
            OP_LOGE(
                context->GetNodeName(), "Invalid dtype: weight.dtype(%d) must be FP32.",
                static_cast<int>(weight_dtype));
            return ge::GRAPH_FAILED;
        }
        // yOrigin must have same dtype as gradOutput
        if (y_origin_dtype != grad_output_dtype) {
            OP_LOGE(
                context->GetNodeName(), "Dtype mismatch: yOrigin.dtype(%d) != gradOutput.dtype(%d).",
                static_cast<int>(y_origin_dtype), static_cast<int>(grad_output_dtype));
            return ge::GRAPH_FAILED;
        }
        ret = context->SetOutputDataType(GRAD_WEIGHT_INDEX, ge::DT_FLOAT);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForClampedSwigluGrad");
    return ret;
}

IMPL_OP_INFERSHAPE(ClampedSwigluGrad)
    .InferShape(InferShapeForClampedSwigluGrad)
    .InferDataType(InferDataTypeForClampedSwigluGrad);
} // namespace ops