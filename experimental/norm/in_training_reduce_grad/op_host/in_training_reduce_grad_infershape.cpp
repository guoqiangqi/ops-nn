/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_reduce_grad_infershape.cpp
 * \brief InTrainingReduceGrad 形状/dtype 推导
 *
 * 输出 pd_x 与第 0 个输入 dy 同 shape、同 dtype。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t INPUT_IDX_DY = 0;
static constexpr size_t OUTPUT_IDX_PD_X = 0;

static ge::graphStatus InferShape4InTrainingReduceGrad(gert::InferShapeContext* context)
{
    const gert::Shape* dyShape = context->GetInputShape(INPUT_IDX_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);
    gert::Shape* pdxShape = context->GetOutputShape(OUTPUT_IDX_PD_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdxShape);

    *pdxShape = *dyShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4InTrainingReduceGrad(gert::InferDataTypeContext* context)
{
    const ge::DataType dyDtype = context->GetInputDataType(INPUT_IDX_DY);
    context->SetOutputDataType(OUTPUT_IDX_PD_X, dyDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InTrainingReduceGrad)
    .InferShape(InferShape4InTrainingReduceGrad)
    .InferDataType(InferDataType4InTrainingReduceGrad);

}  // namespace ops
