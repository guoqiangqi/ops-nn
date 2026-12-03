/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_infershape.cpp
 * \brief LRNGrad算子的shape推理实现
 *
 * 推导语义与canndev的ELMTWISE_INFER_SHAPEANDTYPE("grads", "z")一致：
 * 输出z的Shape直接复制输入grads。三输入同形同型的合法性由
 * LrnGradTilingFunc在tiling阶段前置校验（与GEIR原型LRNGradVerify语义一致）。
 * DataType推导注册在op_graph/lrn_grad_graph_infer.cpp（IMPL_OP独立链）。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

// 常量索引定义
static constexpr int64_t IDX_0 = 0;

/*!
 * \brief 推理LRNGrad算子的输出shape，输出shape与输入grads相同
 */
static ge::graphStatus InferShapeLRNGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLRNGrad");

    const gert::Shape* gradsShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsShape);

    gert::Shape* zShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShape);

    auto gradsShapeSize = gradsShape->GetDimNum();
    zShape->SetDimNum(gradsShapeSize);
    for (size_t i = 0; i < gradsShapeSize; i++) {
        zShape->SetDim(i, gradsShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeLRNGrad");
    return GRAPH_SUCCESS;
}

// infershape注册入口（仅InferShape；InferDataType在op_graph/lrn_grad_graph_infer.cpp）
IMPL_OP_INFERSHAPE(LRNGrad).InferShape(InferShapeLRNGrad);
} // namespace ops
