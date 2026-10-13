/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ascend_dequant_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/infershape_elewise_util.h"

using namespace ge;
using namespace Ops::Base;
namespace ops {

static ge::graphStatus InferShape4AscendDequant(gert::InferShapeContext* context)
{
    return InferShape4Elewise(context);
}

static ge::graphStatus InferDataType4AscendDequant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do AscendDequantInferDataType");
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    ge::DataType output_dtype = ge::DT_FLOAT16;
    const int64_t* dtype_attr = attrs->GetAttrPointer<int64_t>(2);
    if (dtype_attr != nullptr) {
        output_dtype = static_cast<ge::DataType>(*dtype_attr);
    }
    context->SetOutputDataType(0, output_dtype);
    OP_LOGD(context->GetNodeName(), "End to do AscendDequantInferDataType");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AscendDequant).InferShape(InferShape4AscendDequant).InferDataType(InferDataType4AscendDequant);
} // namespace ops
