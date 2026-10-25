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
 * \file logit_infershape.cc
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShape4Logit(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4Logit");

    // get input shapes
    auto xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    auto yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    size_t xDimNum = xShape->GetDimNum();
    yShape->SetDimNum(xDimNum);

    *yShape = *xShape;

    OP_LOGD(context, "End to do InferShape4Logit");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4Logit(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4Logit");

    auto input_dtype = context->GetInputDataType(IDX_0);

    // int8/uint8/int16 输入按 host def 设计映射为 FLOAT 输出
    // （KernelLogit<T> 的输出 GM 为 float，host def Output 对 int 输入亦映射 FLOAT）
    ge::DataType out_dtype = input_dtype;
    if (input_dtype == ge::DT_INT8 || input_dtype == ge::DT_UINT8 || input_dtype == ge::DT_INT16) {
        out_dtype = ge::DT_FLOAT;
    }
    context->SetOutputDataType(IDX_0, out_dtype);

    OP_LOGD(context, "End to do InferDataType4Logit");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Logit).InferShape(InferShape4Logit).InferDataType(InferDataType4Logit);
} // namespace ops
