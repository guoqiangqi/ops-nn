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
 * \file acts_ulq_graph_infer.cpp
 * \brief ActsULQ InferDataType: 输出 dtype 推导——y/x_clamped_loss=x.dtype；mask 未声明（UNDEFINED）取
 * x.dtype，已声明保留
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputX = 0;
constexpr size_t kOutputY = 0;
constexpr size_t kOutputClampMinMask = 1;
constexpr size_t kOutputClampMaxMask = 2;
constexpr size_t kOutputLoss = 3;
} // namespace

// 输出 dtype 推导：y / x_clamped_loss = dtype(x)；mask 逐个独立，未声明取 dtype(x)，已声明保留。
static ge::graphStatus InferDataType4ActsULQ(gert::InferDataTypeContext* context)
{
    const ge::DataType xDtype = context->GetInputDataType(kInputX);
    context->SetOutputDataType(kOutputY, xDtype);
    context->SetOutputDataType(kOutputLoss, xDtype);
    const size_t maskOutputs[] = {kOutputClampMinMask, kOutputClampMaxMask};
    for (size_t mask : maskOutputs) {
        if (context->GetOutputDataType(mask) == ge::DT_UNDEFINED) {
            context->SetOutputDataType(mask, xDtype); // 未声明才推；已声明（BOOL 等）保留
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsULQ).InferDataType(InferDataType4ActsULQ);

} // namespace ops
