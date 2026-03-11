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
 * \file swiglu_mx_quant_infershape.cpp
 * \brief Shape inference for SwiGLU + MX quantization operator
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/shape_util.h"

using namespace ge;

namespace {
constexpr size_t SWIGLU_MX_QUANT_IN_X = 0;
constexpr size_t SWIGLU_MX_QUANT_OUT_Y = 0;
constexpr size_t SWIGLU_MX_QUANT_OUT_SCALE = 1;
constexpr size_t SWIGLU_MX_QUANT_ATTR_ACTIVATE_DIM = 0;
constexpr size_t SWIGLU_MX_QUANT_ATTR_ACTIVATE_LEFT = 1;
constexpr size_t SWIGLU_MX_QUANT_ATTR_SWIGLU_MODE = 2;
constexpr size_t SWIGLU_MX_QUANT_ATTR_CLAMP_LIMIT = 3;
constexpr size_t SWIGLU_MX_QUANT_ATTR_GLU_ALPHA = 4;
constexpr size_t SWIGLU_MX_QUANT_ATTR_GLU_BIAS = 5;
constexpr size_t SWIGLU_MX_QUANT_ATTR_AXIS = 6;
constexpr size_t SWIGLU_MX_QUANT_ATTR_DST_TYPE = 7;
constexpr size_t SWIGLU_MX_QUANT_ATTR_ROUND_MODE = 8;
constexpr size_t SWIGLU_MX_QUANT_ATTR_SCALE_ALG = 9;
constexpr size_t SWIGLU_MX_QUANT_ATTR_MAX_DTYPE_VALUE = 10;
constexpr size_t SWIGLU_MX_QUANT_ATTR_GROUP_MODE = 11;
constexpr size_t SPLIT_NUM = 2;
constexpr int64_t BLOCK_SIZE = 32;  // 固定块大小，不再作为属性
}  // namespace

namespace ops {

static ge::graphStatus InferShapeForSwigluMxQuant(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(SWIGLU_MX_QUANT_IN_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    auto y_shape = context->GetOutputShape(SWIGLU_MX_QUANT_OUT_Y);
    OPS_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    auto scale_shape = context->GetOutputShape(SWIGLU_MX_QUANT_OUT_SCALE);
    OPS_CHECK_NULL_WITH_CONTEXT(context, scale_shape);

    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto activate_dim_ptr = attrs->GetAttrPointer<int64_t>(SWIGLU_MX_QUANT_ATTR_ACTIVATE_DIM);
    OPS_CHECK_NULL_WITH_CONTEXT(context, activate_dim_ptr);
    auto axis_ptr = attrs->GetAttrPointer<int64_t>(SWIGLU_MX_QUANT_ATTR_AXIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, axis_ptr);

    auto activate_dim = *activate_dim_ptr;
    auto axis = *axis_ptr;
    // block_size 固定为 32，不再作为属性读取

    // Handle negative indices
    int64_t dim_num = static_cast<int64_t>(x_shape->GetDimNum());

    if (Ops::Base::IsUnknownRank(*x_shape)) {
        OP_LOGD("SwigluMxQuant", "Input has unknown rank, no need check.");
        *y_shape = *x_shape;
        *scale_shape = *x_shape;
        return ge::GRAPH_SUCCESS;
    }

    // Normalize activate_dim
    int64_t activate_dim_norm = activate_dim;
    if (activate_dim < 0) {
        activate_dim_norm += dim_num;
    }

    // Validate activate_dim
    if (activate_dim_norm < 0 || activate_dim_norm >= dim_num) {
        OP_LOGE("SwigluMxQuant", "The value of attr [activate_dim] must be in the range [-%ld, %ld], but got [%ld].",
                dim_num, dim_num - 1, activate_dim);
        return ge::GRAPH_FAILED;
    }

    // Validate activate_dim dimension is divisible by 2
    if (x_shape->GetDim(activate_dim_norm) != -1 &&
        x_shape->GetDim(activate_dim_norm) % SPLIT_NUM != 0) {
        OP_LOGE("SwigluMxQuant", "The dimension [%ld] at activate_dim must be divisible by 2, but got [%ld].",
                activate_dim_norm, x_shape->GetDim(activate_dim_norm));
        return ge::GRAPH_FAILED;
    }

    // Step 1: Compute y shape (SwiGLU output)
    *y_shape = *x_shape;
    if (x_shape->GetDim(activate_dim_norm) != -1) {
        y_shape->SetDim(activate_dim_norm, x_shape->GetDim(activate_dim_norm) / SPLIT_NUM);
    }

    // Step 2: Compute mxscale shape (quantization scale factors)
    // Normalize axis for y shape (after SwiGLU)
    int64_t axis_norm = axis;
    int64_t y_dim_num = static_cast<int64_t>(y_shape->GetDimNum());
    if (axis < 0) {
        axis_norm += y_dim_num;
    }

    // Validate axis
    if (axis_norm < 0 || axis_norm >= y_dim_num) {
        OP_LOGE("SwigluMxQuant", "The value of attr [axis] must be in the range [-%ld, %ld], but got [%ld].",
                y_dim_num, y_dim_num - 1, axis);
        return ge::GRAPH_FAILED;
    }

    // Calculate mxscale shape
    *scale_shape = *y_shape;

    // mxscale.shape[axis] = ceil(y.shape[axis] / blockSize)
    if (y_shape->GetDim(axis_norm) != -1) {
        int64_t y_axis_dim = y_shape->GetDim(axis_norm);
        int64_t mxscale_axis_dim = (y_axis_dim + BLOCK_SIZE - 1) / BLOCK_SIZE;
        scale_shape->SetDim(axis_norm, mxscale_axis_dim);
    }

    // Add new dimension at the end for packed storage (real/imaginary parts)
    // mxscale.shape = mxscale.shape + [2]
    int64_t old_dim_num = scale_shape->GetDimNum();
    scale_shape->SetDimNum(old_dim_num + 1);
    scale_shape->SetDim(old_dim_num, 2);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSwigluMxQuant(gert::InferDataTypeContext* context)
{
    (void)context;  // Unused parameter, required by framework interface
    // y and mxscale data types are determined by dst_type attribute and fixed to FLOAT8_E8M0
    // No need to infer from input
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluMxQuant)
    .InferShape(InferShapeForSwigluMxQuant)
    .InferDataType(InferDataTypeForSwigluMxQuant);

}  // namespace ops
