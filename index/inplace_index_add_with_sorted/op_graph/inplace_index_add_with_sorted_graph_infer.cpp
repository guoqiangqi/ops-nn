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
 * \file inplace_index_add_with_sorted_graph_infer.cpp
 * \brief InplaceIndexAddWithSorted graph infer resource (InferDataType)
 */

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_VAR = 0;

static ge::graphStatus InferDataTypeInplaceIndexAddWithSorted(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeInplaceIndexAddWithSorted");

    // Inplace 语义：输出 var 的 dtype 与输入 var 一致
    ge::DataType varDtype = context->GetInputDataType(IDX_VAR);
    context->SetOutputDataType(IDX_VAR, varDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeInplaceIndexAddWithSorted");
    return GRAPH_SUCCESS;
}

IMPL_OP(InplaceIndexAddWithSorted).InferDataType(InferDataTypeInplaceIndexAddWithSorted);

} // namespace ops
