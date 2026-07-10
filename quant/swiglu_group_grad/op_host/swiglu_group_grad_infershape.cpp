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
 *   gradY:      [T, H] or [B, S, H]
 *   x:          [T, 2H] or [B, S, 2H]
 *   weight:     [T, 1] or [B, S, 1]
 *   yOrigin:    [T, H] or [B, S, H]
 *   groupIndex: [G]
 *   grad_x:     same as x
 *   grad_weight: [T, 1] or [B, S, 1] when weight/yOrigin present
 *
 * Dtype rules:
 *   gradY/x:          BF16/FP16/FP32 (must be same)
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
#include "op_kernel/platform_util.h"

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

    auto weight_shape = context->GetInputShape(WEIGHT_INDEX);
    auto y_origin_shape = context->GetInputShape(Y_ORIGIN_INDEX);
    auto group_index_shape = context->GetInputShape(GROUP_INDEX_INDEX);

    auto grad_x_shape = context->GetOutputShape(GRAD_X_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grad_x_shape);

    auto grad_weight_shape = context->GetOutputShape(GRAD_WEIGHT_INDEX);

    // Optional input present check.
    // 这里继续沿用原来的判断方式：shape 非空且 dimNum > 0 表示可选输入存在。
    bool has_weight = (weight_shape != nullptr && weight_shape->GetDimNum() > 0);
    bool has_y_origin = (y_origin_shape != nullptr && y_origin_shape->GetDimNum() > 0);
    bool has_group_index = (group_index_shape != nullptr && group_index_shape->GetDimNum() > 0);

    if (has_weight != has_y_origin) {
        OP_LOGE(context->GetNodeName(),
            "Invalid inputs: weight and y_origin must both be present or both absent.");
        return ge::GRAPH_FAILED;
    }

    // ── Unknown rank handling ─────────────────────────────────────────────────
    // unknown rank 需要优先处理，不能继续 GetDim / 做 rank=2/3 的强校验。
    bool grad_y_unknown_rank = Ops::Base::IsUnknownRank(*grad_y_shape);
    bool x_unknown_rank = Ops::Base::IsUnknownRank(*x_shape);
    bool weight_unknown_rank = has_weight && Ops::Base::IsUnknownRank(*weight_shape);
    bool y_origin_unknown_rank = has_y_origin && Ops::Base::IsUnknownRank(*y_origin_shape);
    bool group_index_unknown_rank = has_group_index && Ops::Base::IsUnknownRank(*group_index_shape);

    if (grad_y_unknown_rank || x_unknown_rank) {
        Ops::Base::SetUnknownRank(*grad_x_shape);

        if (has_weight && has_y_origin) {
            OPS_CHECK_NULL_WITH_CONTEXT(context, grad_weight_shape);
            Ops::Base::SetUnknownRank(*grad_weight_shape);
        } else if (grad_weight_shape != nullptr) {
            grad_weight_shape->SetDimNum(0);
        }

        OP_LOGD(context->GetNodeName(),
            "SwigluGroupGrad infershape handle required input unknown rank.");
        return ge::GRAPH_SUCCESS;
    }

    // 可选输入 unknown rank 不影响 grad_x，grad_x 仍然可以等于 x。
    // 但是 grad_weight 依赖 weight/yOrigin 是否存在；如果可选输入 rank unknown，就不要校验其具体 shape。
    if (weight_unknown_rank || y_origin_unknown_rank) {
        *grad_x_shape = *x_shape;

        if (has_weight && has_y_origin) {
            OPS_CHECK_NULL_WITH_CONTEXT(context, grad_weight_shape);
            Ops::Base::SetUnknownRank(*grad_weight_shape);
        } else if (grad_weight_shape != nullptr) {
            grad_weight_shape->SetDimNum(0);
        }

        OP_LOGD(context->GetNodeName(),
            "SwigluGroupGrad infershape handle optional input unknown rank.");
        return ge::GRAPH_SUCCESS;
    }

    // groupIndex 只影响有效行数，不决定输出 shape。
    // 如果 groupIndex unknown rank，这里不做 shape 校验，继续推导 grad_x / grad_weight。
    if (group_index_unknown_rank) {
        OP_LOGD(context->GetNodeName(),
            "SwigluGroupGrad infershape skip groupIndex shape check because groupIndex is unknown rank.");
    }

    // ── Rank validation ───────────────────────────────────────────────────────
    size_t grad_y_ndim = grad_y_shape->GetDimNum();
    size_t x_ndim = x_shape->GetDimNum();

    if (grad_y_ndim != x_ndim) {
        OP_LOGE(
            context->GetNodeName(), "Shape mismatch: gradY.ndim(%zu) != x.ndim(%zu), must be equal.",
            grad_y_ndim, x_ndim);
        return ge::GRAPH_FAILED;
    }

    if (grad_y_ndim != 2 && grad_y_ndim != 3) {
        OP_LOGE(context->GetNodeName(), "Invalid ndim: gradY.ndim(%zu) must be 2 or 3.", grad_y_ndim);
        return ge::GRAPH_FAILED;
    }

    // ── Unknown shape handling ────────────────────────────────────────────────
    // 注意：IsUnknownShape 为 true 时，shape 里可能有 -1 / -2 这种动态标签。
    // 后面所有具体维度比较都必须先判断该 dim 是否 >= 0。
    bool grad_y_unknown_shape = Ops::Base::IsUnknownShape(*grad_y_shape);
    bool x_unknown_shape = Ops::Base::IsUnknownShape(*x_shape);
    bool weight_unknown_shape = has_weight && Ops::Base::IsUnknownShape(*weight_shape);
    bool y_origin_unknown_shape = has_y_origin && Ops::Base::IsUnknownShape(*y_origin_shape);
    bool group_index_unknown_shape = has_group_index && Ops::Base::IsUnknownShape(*group_index_shape);

    if (grad_y_unknown_shape || x_unknown_shape || weight_unknown_shape ||
        y_origin_unknown_shape || group_index_unknown_shape) {
        OP_LOGD(context->GetNodeName(),
            "SwigluGroupGrad infershape detected unknown shape, skip unknown dim value checks.");
    }

    // ── Required input shape validation ───────────────────────────────────────
    // 1. x.shape[-1] == 2 * gradY.shape[-1]
    // 只有两个维度都不是动态标签时才比较，避免 -1/-2 被当真实维度。
    int64_t x_last_dim = x_shape->GetDim(grad_y_ndim - 1);
    int64_t grad_y_last_dim = grad_y_shape->GetDim(grad_y_ndim - 1);

    if (x_last_dim >= 0 && grad_y_last_dim >= 0) {
        if (x_last_dim != 2 * grad_y_last_dim) {
            OP_LOGE(
                context->GetNodeName(),
                "Shape constraint violation: x.shape[-1](%lld) must be 2 * gradY.shape[-1](%lld).",
                x_last_dim, grad_y_last_dim);
            return ge::GRAPH_FAILED;
        }
    }

    // 2. x.shape[0:-1] == gradY.shape[0:-1]
    // 同样只比较已知维度。
    for (size_t i = 0; i < grad_y_ndim - 1; i++) {
        int64_t x_dim = x_shape->GetDim(i);
        int64_t grad_y_dim = grad_y_shape->GetDim(i);

        if (x_dim >= 0 && grad_y_dim >= 0 && x_dim != grad_y_dim) {
            OP_LOGE(
                context->GetNodeName(), "Shape mismatch: x.shape[%zu](%lld) != gradY.shape[%zu](%lld).",
                i, x_dim, i, grad_y_dim);
            return ge::GRAPH_FAILED;
        }
    }

    // ── Optional input shape validation ───────────────────────────────────────
    if (has_weight) {
        size_t weight_ndim = weight_shape->GetDimNum();

        if (weight_ndim != grad_y_ndim) {
            OP_LOGE(
                context->GetNodeName(), "Shape mismatch: weight.ndim(%zu) != gradY.ndim(%zu).",
                weight_ndim, grad_y_ndim);
            return ge::GRAPH_FAILED;
        }

        // weight.shape[0:-1] == gradY.shape[0:-1]
        for (size_t i = 0; i < grad_y_ndim - 1; i++) {
            int64_t weight_dim = weight_shape->GetDim(i);
            int64_t grad_y_dim = grad_y_shape->GetDim(i);

            if (weight_dim >= 0 && grad_y_dim >= 0 && weight_dim != grad_y_dim) {
                OP_LOGE(
                    context->GetNodeName(),
                    "Shape mismatch: weight.shape[%zu](%lld) != gradY.shape[%zu](%lld).",
                    i, weight_dim, i, grad_y_dim);
                return ge::GRAPH_FAILED;
            }
        }

        // weight.shape[-1] == 1
        int64_t weight_last_dim = weight_shape->GetDim(weight_ndim - 1);
        if (weight_last_dim >= 0 && weight_last_dim != 1) {
            OP_LOGE(
                context->GetNodeName(), "Shape mismatch: weight.shape[-1](%lld) must be 1.",
                weight_last_dim);
            return ge::GRAPH_FAILED;
        }
    }

    if (has_y_origin) {
        size_t y_origin_ndim = y_origin_shape->GetDimNum();

        if (y_origin_ndim != grad_y_ndim) {
            OP_LOGE(
                context->GetNodeName(), "Shape mismatch: yOrigin.ndim(%zu) != gradY.ndim(%zu).",
                y_origin_ndim, grad_y_ndim);
            return ge::GRAPH_FAILED;
        }

        // yOrigin.shape == gradY.shape
        for (size_t i = 0; i < grad_y_ndim; i++) {
            int64_t y_origin_dim = y_origin_shape->GetDim(i);
            int64_t grad_y_dim = grad_y_shape->GetDim(i);

            if (y_origin_dim >= 0 && grad_y_dim >= 0 && y_origin_dim != grad_y_dim) {
                OP_LOGE(
                    context->GetNodeName(),
                    "Shape mismatch: yOrigin.shape[%zu](%lld) != gradY.shape[%zu](%lld).",
                    i, y_origin_dim, i, grad_y_dim);
                return ge::GRAPH_FAILED;
            }
        }
    }

    if (has_group_index && !group_index_unknown_rank) {
        size_t group_index_ndim = group_index_shape->GetDimNum();
        if (group_index_ndim != 1) {
            OP_LOGE(
                context->GetNodeName(), "Invalid ndim: groupIndex.ndim(%zu) must be 1.",
                group_index_ndim);
            return ge::GRAPH_FAILED;
        }
    }

    // ── grad_x: same shape as x ──────────────────────────────────────────────
    *grad_x_shape = *x_shape;

    // ── grad_weight: [T, 1] or [B, S, 1] when weight/yOrigin present ──────────
    if (has_weight && has_y_origin) {
        OPS_CHECK_NULL_WITH_CONTEXT(context, grad_weight_shape);

        gert::Shape gWeightShape;
        gWeightShape.AppendDim(grad_y_shape->GetDim(0)); // T or B
        if (grad_y_ndim == 3) {
            gWeightShape.AppendDim(grad_y_shape->GetDim(1)); // S
        }
        gWeightShape.AppendDim(1);
        *grad_weight_shape = gWeightShape;
    } else {
        // grad_weight optional and not computed: scalar 0-dim shape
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

    // ── grad_weight.dtype = float32 when weight and yOrigin present ───────────
    const ge::DataType weight_dtype = context->GetInputDataType(WEIGHT_INDEX);
    const ge::DataType y_origin_dtype = context->GetInputDataType(Y_ORIGIN_INDEX);

    bool has_weight = (weight_dtype != ge::DT_UNDEFINED);
    bool has_y_origin = (y_origin_dtype != ge::DT_UNDEFINED);

    if (has_weight != has_y_origin) {
        OP_LOGE(context->GetNodeName(),
            "Invalid inputs: weight and y_origin must both be present or both absent.");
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