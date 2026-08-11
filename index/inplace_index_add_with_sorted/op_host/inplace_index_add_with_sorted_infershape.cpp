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
 * \file inplace_index_add_with_sorted_infershape.cpp
 * \brief InplaceIndexAddWithSorted 形状 / 数据类型推导：单输出 var
 *
 * Output shape identical to input var (in-place update).
 * Output dtype inherits input var dtype (fp32 / fp16 / bf16 / int32 / int16).
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t VAR_INDEX = 0;

static ge::graphStatus InferShape4InplaceIndexAddWithSorted(gert::InferShapeContext* context)
{
    const gert::Shape* varShape = context->GetInputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    gert::Shape* varOutShape = context->GetOutputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    *varOutShape = *varShape;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4InplaceIndexAddWithSorted(gert::InferDataTypeContext* context)
{
    // Inplace 语义：输出 var 的 dtype 与输入 var 一致
    context->SetOutputDataType(VAR_INDEX, context->GetInputDataType(VAR_INDEX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InplaceIndexAddWithSorted)
    .InferShape(InferShape4InplaceIndexAddWithSorted)
    .InferDataType(InferDataType4InplaceIndexAddWithSorted);

} // namespace ops
