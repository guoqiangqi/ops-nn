/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static ge::graphStatus InferShape4Bucketize(gert::InferShapeContext *context)
{
    auto *inputShape = context->GetInputShape(0);
    auto *outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Bucketize).InferShape(InferShape4Bucketize);

static ge::graphStatus InferDataType4Bucketize(gert::InferDataTypeContext *context)
{
    ge::DataType dtype = ge::DT_INT32;
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto *dtypeAttr = attrs->GetAttrPointer<ge::DataType>(0);
    if (dtypeAttr != nullptr) {
        dtype = *dtypeAttr;
    }
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Bucketize).InferDataType(InferDataType4Bucketize);

} // namespace ops
