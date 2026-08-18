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
 * \file group_quant.cc
 * \brief
 */
#include <numeric>
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShape4GroupQuant(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("GroupQuant", "InferShapeContext is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "InferShape4GroupQuant begin");

    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *xShape;

    OP_LOGI(context, "[InferShape] outputDimNum=%lu", yShape->GetDimNum());
    for (size_t i = 0; i < yShape->GetDimNum(); i++) {
        OP_LOGI(context, "[InferShape] outputDim[%zu]=%ld", i, yShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "InferShape4GroupQuant end. y shape:%s", Ops::Base::ToString(*yShape).c_str());
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupQuant).InferShape(InferShape4GroupQuant);
} // namespace ops