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
 * \file rms_norm_grad_quant_infershape.cpp
 * \brief
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static constexpr int ATTR_INDEX_OF_DST_TYPE = 2;

static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {
    ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_HIFLOAT8};
    
static ge::graphStatus InferShape4RmsNormGradQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4RmsNormGradQuant.");
    const gert::Shape* x_shape = context->GetInputShape(1);
    const gert::Shape* gamma_shape = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);

    // get output shapes
    gert::Shape* dx_shape = context->GetOutputShape(0);
    gert::Shape* dgamma_shape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dx_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgamma_shape);
    *dx_shape = *x_shape;
    *dgamma_shape = *gamma_shape;

    OP_LOGD(context, "End to do InferShape4RmsNormGradQuant.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4RmsNormGradQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4RmsNormGradQuant");

    ge::DataType yDtype = ge::DT_FLOAT;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* pDstDtype = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_OF_DST_TYPE);
        if (pDstDtype != nullptr) {
            yDtype = static_cast<ge::DataType>(*pDstDtype);
            OP_CHECK_IF(
                std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE(context,
                        "attr dst_type only support 0(float32), 1(float16), 27(Bfloat16), 34(hifloat8)"),
                return ge::GRAPH_FAILED);
        }
    }

    context->SetOutputDataType(0, yDtype);

    context->SetOutputDataType(1, DT_FLOAT);
    OP_LOGD(context, "End to do InferDataType4RmsNormGradQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormGradQuant).InferShape(InferShape4RmsNormGradQuant).InferDataType(InferDataType4RmsNormGradQuant);
} // namespace ops
