/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file p_relu_grad_reduce_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/util/shape_util.h"
#include "op_host/infershape_util.h"

using namespace ge;
namespace ops {
static constexpr size_t PRELU_GRAD_REDUCE_IN_WEIGHTS_IDX = 2;
static constexpr size_t PRELU_GRAD_REDUCE_IN_GRADS_IDX = 0;
static constexpr size_t PRELU_GRAD_REDUCE_OUT_DA_IDX = 0;

static ge::graphStatus InferShape4PReluGradReduce(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape of PReluGradReduce.");
    const gert::Shape* weightsShape = context->GetInputShape(PRELU_GRAD_REDUCE_IN_WEIGHTS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightsShape);

    gert::Shape* daShape = context->GetOutputShape(PRELU_GRAD_REDUCE_OUT_DA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, daShape);

    if (Ops::Base::IsUnknownRank(*weightsShape)) {
        OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to (-2, )");
        Ops::Base::SetUnknownRank(*daShape);
        return ge::GRAPH_SUCCESS;
    }

    *daShape = *weightsShape;
    OP_LOGD(context->GetNodeName(), "output_shape = %s.", Ops::Base::ToString(*daShape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do InferShape of PReluGradReduce.");
    return ge::GRAPH_SUCCESS;
}


IMPL_OP_INFERSHAPE(PReluGradReduce).InferShape(InferShape4PReluGradReduce).InferDataType(Ops::Base::InferDataType4Elewise);
} // namespace ops
