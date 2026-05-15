/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_grad_infershape.cpp
 * \brief LayerNormGrad算子的shape推理和数据类型推理实现
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShapeLayerNormGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLayerNormGrad");

    const gert::Shape* dyShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);
    const gert::Shape* gammaShape = context->GetInputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    gert::Shape* dxShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);
    gert::Shape* dgammaShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgammaShape);
    gert::Shape* dbetaShape = context->GetOutputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, dbetaShape);

    auto dyShapeSize = dyShape->GetDimNum();
    dxShape->SetDimNum(dyShapeSize);
    for (size_t i = 0; i < dyShapeSize; i++) {
        int64_t dim = dyShape->GetDim(i);
        dxShape->SetDim(i, dim);
    }

    auto gammaShapeSize = gammaShape->GetDimNum();
    dgammaShape->SetDimNum(gammaShapeSize);
    dbetaShape->SetDimNum(gammaShapeSize);
    for (size_t i = 0; i < gammaShapeSize; i++) {
        int64_t dim = gammaShape->GetDim(i);
        dgammaShape->SetDim(i, dim);
        dbetaShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeLayerNormGrad");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLayerNormGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeLayerNormGrad");

    ge::DataType dtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, dtype);
    context->SetOutputDataType(IDX_1, dtype);
    context->SetOutputDataType(IDX_2, dtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeLayerNormGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LayerNormGrad).InferShape(InferShapeLayerNormGrad).InferDataType(InferDataTypeLayerNormGrad);
} // namespace ops
