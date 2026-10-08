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
 * \file elu_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "graph/operator_reg.h"
#include "infershape_elewise_util.h"

using namespace Ops::Base;
using namespace ge;
namespace ops {

static ge::graphStatus InferShapeAndType4Elu(ge::Operator& op)
{
    const ge::TensorDesc inputDesc = op.GetInputDesc(0);
    ge::TensorDesc outputDesc = op.GetOutputDesc(0);
    outputDesc.SetShape(inputDesc.GetShape());
    outputDesc.SetOriginShape(inputDesc.GetOriginShape());
    outputDesc.SetDataType(inputDesc.GetDataType());
    return op.UpdateOutputDesc(0U, outputDesc);
}

COMMON_INFER_FUNC_REG(Elu, InferShapeAndType4Elu);

static ge::graphStatus InferShape4Elu(gert::InferShapeContext* context) { return InferShape4Elewise(context); }

static ge::graphStatus InferDataType4Elu(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Elu).InferShape(InferShape4Elu).InferDataType(InferDataType4Elu);

} // namespace ops
