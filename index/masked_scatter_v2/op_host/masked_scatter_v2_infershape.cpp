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
 * \file masked_scatter_v2_infershape.cpp
 * \brief
 */
#include "op_host/infershape_elewise_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr uint32_t IDX_0 = 0;
static constexpr uint32_t IDY_0 = 0;

static ge::graphStatus InferDataType4MaskedScatterV2(gert::InferDataTypeContext *context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4MaskedScatterV2 enter");
    auto input_x_dtype = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDY_0, input_x_dtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4MaskedScatterV2 end");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeMaskedScatterV2(gert::InferShapeContext* context)
{
    OP_LOGD("Begin InferShapeMaskedScatterV2");
    return Ops::Base::InferShape4Elewise(context);
}

IMPL_OP_INFERSHAPE(MaskedScatterV2).InferShape(InferShapeMaskedScatterV2).InferDataType(InferDataType4MaskedScatterV2);
} // namespace ops