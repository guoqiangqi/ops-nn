/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file elewise.cc
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_common/op_host/infershape_broadcast_util.h"
#include "op_common/op_host/util/shape_util.h"

namespace {
// EZ1008 正式上报：入口 context 为空属于框架调用异常（Arglist: opName, reason）
ge::graphStatus ReportInfershapeFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}
} // namespace

using namespace ge;
using namespace Ops::Base;
namespace ops {

// 形状契约：输出y为self(index 1)与target(index 2) broadcast后的shape，self与target须满足broadcast关系；
// grad与self的shape须满足broadcast关系，且grad的shape须能广播到y的shape。
// 动态shape（未知维-1按通配处理，未知rank-2传播到输出）由BroadcastShape保证，编译期不误报。
static ge::graphStatus InferShape4InIdx1AndOutIdx0(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("KlDivLossGrad", "infershape context is nullptr");
    }
    constexpr size_t input_index = 1;
    constexpr size_t output_index = 0;
    auto input_shape = context->GetInputShape(input_index);
    OP_CHECK_IF(input_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName()
                                                                              : "KlDivLossGrad"),
                                           "input"),
                return ge::GRAPH_FAILED);
    auto out_shape = context->GetOutputShape(output_index);
    OP_CHECK_IF(out_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName()
                                                                              : "KlDivLossGrad"),
                                           "y"),
                return ge::GRAPH_FAILED);

    auto grad_shape = context->GetInputShape(0);
    OP_CHECK_IF(grad_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName()
                                                                              : "KlDivLossGrad"),
                                           "grad"),
                return ge::GRAPH_FAILED);
    auto target_shape = context->GetInputShape(2);
    OP_CHECK_IF(target_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName()
                                                                              : "KlDivLossGrad"),
                                           "target"),
                return ge::GRAPH_FAILED);

    // 输出y为self与target broadcast后的shape（self与target须满足broadcast关系）
    OP_CHECK_IF(!BroadcastShape(input_shape, target_shape, out_shape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "input and target",
                                                       (ToString(*input_shape) + " and " + ToString(*target_shape))
                                                           .c_str(),
                                                       "shapes of input and target must be broadcastable"),
                return ge::GRAPH_FAILED);

    // grad与self须满足broadcast关系
    gert::Shape gradBroadcast;
    OP_CHECK_IF(!BroadcastShape(grad_shape, input_shape, &gradBroadcast),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "grad and input",
                                                       (ToString(*grad_shape) + " and " + ToString(*input_shape))
                                                           .c_str(),
                                                       "shapes of grad and input must be broadcastable"),
                return ge::GRAPH_FAILED);

    // grad的shape须能广播到y的shape
    gert::Shape gradOutBroadcast;
    OP_CHECK_IF(!BroadcastShape(grad_shape, out_shape, &gradOutBroadcast) || gradOutBroadcast != *out_shape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "grad and y",
                                                       (ToString(*grad_shape) + " and " + ToString(*out_shape))
                                                           .c_str(),
                                                       "shape of grad must broadcast to the shape of y"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

graphStatus InferDtypeForKlDivLossGrad(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("KlDivLossGrad", "infer dtype context is nullptr");
    }
    auto xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KlDivLossGrad).InferShape(InferShape4InIdx1AndOutIdx0).InferDataType(InferDtypeForKlDivLossGrad);
} // namespace ops
