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
 * \file add_rms_norm_mxfp8_quant_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

static constexpr int INPUT_X1_IDX = 0;
static constexpr int INPUT_GAMMA_IDX = 2;
static constexpr int OUTPUT_Y_IDX = 0;
static constexpr int OUTPUT_Y_SCALE_IDX = 1;
static constexpr int OUTPUT_X_IDX = 2;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 1;
static constexpr int64_t MX_BLOCK_SIZE = 32;

using namespace ge;

namespace ops {

static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {
    DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2};

static int64_t CeilDiv64(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

static int64_t CeilAlign64(int64_t x, int64_t y)
{
    return CeilDiv64(x, y) * y;
}

static ge::graphStatus InferShape4AddRmsNormMxfp8Quant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormMxfp8Quant");

    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    const gert::Shape* gammaShape = context->GetInputShape(INPUT_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_IDX);
    gert::Shape* yScaleShape = context->GetOutputShape(OUTPUT_Y_SCALE_IDX);
    gert::Shape* xShape = context->GetOutputShape(OUTPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yScaleShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // y shape = x1 shape (but dtype is fp8)
    *yShape = *x1Shape;
    // x shape = x1 shape (residual output)
    *xShape = *x1Shape;

    // y_scale shape: same leading dims as x1, last dim = ceil_align(ceil(hidden_size/32), 2)
    size_t x1DimNum = x1Shape->GetDimNum();
    int64_t hiddenSize = gammaShape->GetShapeSize();
    int64_t scaleDim = CeilAlign64(CeilDiv64(hiddenSize, MX_BLOCK_SIZE), 2);

    *yScaleShape = *x1Shape;
    if (x1DimNum > 0) {
        yScaleShape->SetDim(x1DimNum - 1, scaleDim);
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormMxfp8Quant");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormMxfp8Quant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormMxfp8Quant");

    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (pDstDtype != nullptr) {
            int32_t dstDtype = *pDstDtype;
            yDtype = static_cast<ge::DataType>(dstDtype);
            OP_CHECK_IF(
                std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE(context, "attr dst_type only support float8_e4m3fn(36), float8_e5m2(35)"),
                return ge::GRAPH_FAILED);
        }
    }

    context->SetOutputDataType(OUTPUT_Y_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_Y_SCALE_IDX, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetInputDataType(INPUT_X1_IDX));

    OP_LOGD(context, "End to do InferDataType4AddRmsNormMxfp8Quant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormMxfp8Quant)
    .InferShape(InferShape4AddRmsNormMxfp8Quant)
    .InferDataType(InferDataType4AddRmsNormMxfp8Quant);
} // namespace ops
