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
 * \file  rms_norm_grad_dynamic_mx_quant_with_dual_axis_infershape.cpp
 * \brief
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/math_util.h"
#include "graph/utils/type_utils.h"

using namespace ge;

namespace ops {
constexpr size_t INDEX_ATTR_DST_TYPE = 1;
constexpr int64_t ALIGN_NUM = 2;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t UNKNOWN_DIM_VALUE_ = -1LL;

constexpr int64_t INDEX_INPUT_X = 1;
constexpr int64_t INDEX_INPUT_GAMMA = 3;

constexpr int64_t INDEX_OUTPUT_DGAMMA = 0;
constexpr int64_t INDEX_OUTPUT_DX1 = 1;
constexpr int64_t INDEX_OUTPUT_MXSCALE1 = 2;
constexpr int64_t INDEX_OUTPUT_DX2 = 3;
constexpr int64_t INDEX_OUTPUT_MXSCALE2 = 4;

static const std::initializer_list<ge::DataType> DX_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

static ge::graphStatus InferShape4RmsNormGradDynamicMxQuantWithDualAxis(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4RmsNormGradDynamicMxQuantWithDualAxis.");
    const gert::Shape* xShape = context->GetInputShape(INDEX_INPUT_X);
    const gert::Shape* gammaShape = context->GetInputShape(INDEX_INPUT_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    OP_CHECK_IF(
        xShape->GetDimNum() < 2,
        OP_LOGE(context, "Input x rank[%lu] should be >= 2.", xShape->GetDimNum()),
        return ge::GRAPH_FAILED);

    // output[0]: dgamma shape = gamma shape
    gert::Shape* dgammaShape = context->GetOutputShape(INDEX_OUTPUT_DGAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgammaShape);
    *dgammaShape = *gammaShape;

    // output[1]: dx1 shape = x shape
    gert::Shape* dx1Shape = context->GetOutputShape(INDEX_OUTPUT_DX1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dx1Shape);
    *dx1Shape = *xShape;

    // output[3]: dx2 shape = x shape
    gert::Shape* dx2Shape = context->GetOutputShape(INDEX_OUTPUT_DX2);
    OP_CHECK_NULL_WITH_CONTEXT(context, dx2Shape);
    *dx2Shape = *xShape;

    // output[2]: mxscale1 shape — quantize along axis=-1 (last dim)
    gert::Shape* mxscale1Shape = context->GetOutputShape(INDEX_OUTPUT_MXSCALE1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxscale1Shape);

    size_t dim1 = static_cast<size_t>(xShape->GetDimNum() - 1);
    int64_t dimSize1 = 0;
    if (xShape->GetDim(dim1) == UNKNOWN_DIM_VALUE_) {
        dimSize1 = UNKNOWN_DIM_VALUE_;
    } else {
        dimSize1 = Ops::Base::CeilDiv(xShape->GetDim(dim1), BLOCK_SIZE);
        dimSize1 = (dimSize1 + ALIGN_NUM - 1) / ALIGN_NUM;
    }
    *mxscale1Shape = *xShape;
    mxscale1Shape->SetDim(dim1, dimSize1);
    mxscale1Shape->AppendDim(ALIGN_NUM);

    // output[4]: mxscale2 shape — quantize along axis=-2 (second-to-last dim)
    gert::Shape* mxscale2Shape = context->GetOutputShape(INDEX_OUTPUT_MXSCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxscale2Shape);

    size_t dim2 = static_cast<size_t>(xShape->GetDimNum() - 2);
    int64_t dimSize2 = 0;
    if (xShape->GetDim(dim2) == UNKNOWN_DIM_VALUE_) {
        dimSize2 = UNKNOWN_DIM_VALUE_;
    } else {
        dimSize2 = Ops::Base::CeilDiv(xShape->GetDim(dim2), BLOCK_SIZE);
        dimSize2 = (dimSize2 + ALIGN_NUM - 1) / ALIGN_NUM;
    }
    *mxscale2Shape = *xShape;
    mxscale2Shape->SetDim(dim2, dimSize2);
    mxscale2Shape->AppendDim(ALIGN_NUM);

    OP_LOGD(context, "End to do InferShape4RmsNormGradDynamicMxQuantWithDualAxis.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4RmsNormGradDynamicMxQuantWithDualAxis(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4RmsNormGradDynamicMxQuantWithDualAxis");

    // output[0]: dgamma is always DT_FLOAT
    context->SetOutputDataType(INDEX_OUTPUT_DGAMMA, DT_FLOAT);

    // Read dst_type from attr to determine dx1/dx2 dtype
    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);
    const int32_t* dstDtype = attrsPtr->GetAttrPointer<int32_t>(INDEX_ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstDtype);
    ge::DataType outDtype = static_cast<ge::DataType>(*dstDtype);

    OP_CHECK_IF(
        std::find(DX_SUPPORT_DTYPE_SET.begin(), DX_SUPPORT_DTYPE_SET.end(), outDtype) == DX_SUPPORT_DTYPE_SET.end(),
        OP_LOGE(
            context,
            "dst_type is illegal, only supports 40(FLOAT4_E2M1), 41(FLOAT4_E1M2), "
            "36(FLOAT8_E4M3FN) or 35(FLOAT8_E5M2), but got %d.",
            *dstDtype),
        return ge::GRAPH_FAILED);

    // output[1]: dx1 dtype from attr
    context->SetOutputDataType(INDEX_OUTPUT_DX1, outDtype);
    // output[2]: mxscale1 is always DT_FLOAT8_E8M0
    context->SetOutputDataType(INDEX_OUTPUT_MXSCALE1, ge::DT_FLOAT8_E8M0);
    // output[3]: dx2 dtype from attr
    context->SetOutputDataType(INDEX_OUTPUT_DX2, outDtype);
    // output[4]: mxscale2 is always DT_FLOAT8_E8M0
    context->SetOutputDataType(INDEX_OUTPUT_MXSCALE2, ge::DT_FLOAT8_E8M0);

    OP_LOGD(context, "End to do InferDataType4RmsNormGradDynamicMxQuantWithDualAxis");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormGradDynamicMxQuantWithDualAxis)
    .InferShape(InferShape4RmsNormGradDynamicMxQuantWithDualAxis)
    .InferDataType(InferDataType4RmsNormGradDynamicMxQuantWithDualAxis);
} // namespace ops
