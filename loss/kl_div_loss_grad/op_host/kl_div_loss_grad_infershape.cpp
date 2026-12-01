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
 * \file elewise.cc
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_common/op_host/infershape_broadcast_util.h"
#include "op_common/op_host/util/shape_util.h"

using namespace ge;
using namespace Ops::Base;
namespace ops {

ge::graphStatus CopyShapeInput2OutputWithForKlDivLossGrad(gert::InferShapeContext* context, int64_t input_idx,
                                                           int64_t output_idx)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_IF(in_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    (context != nullptr && context->GetNodeName() != nullptr ? context->GetNodeName()
                                                                             : "KlDivLossGrad"),
                    "input"),
                return ge::GRAPH_FAILED);
    auto out_shape = context->GetOutputShape(output_idx);
    OP_CHECK_IF(out_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    (context != nullptr && context->GetNodeName() != nullptr ? context->GetNodeName()
                                                                             : "KlDivLossGrad"),
                    "y"),
                return ge::GRAPH_FAILED);
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}

// 形状契约：输出y与input(index 1)同shape；grad与target的shape需能分别广播到input的shape，
// 即broadcast(input, grad)与broadcast(input, target)的结果shape均与input的shape相同。
// 动态shape（未知维-1/未知rank-2）不在编译期校验广播关系，由执行期tiling/aclnn保证。
static ge::graphStatus InferShape4InIdx1AndOutIdx0(gert::InferShapeContext* context)
{
    constexpr size_t input_index = 1;
    constexpr size_t output_index = 0;
    auto ret = CopyShapeInput2OutputWithForKlDivLossGrad(context, input_index, output_index);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    auto grad_shape = context->GetInputShape(0);
    auto input_shape = context->GetInputShape(1);
    auto target_shape = context->GetInputShape(2);
    if (grad_shape == nullptr || input_shape == nullptr || target_shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (IsUnknownShape(*grad_shape) || IsUnknownRank(*grad_shape) || IsUnknownShape(*input_shape) ||
        IsUnknownRank(*input_shape) || IsUnknownShape(*target_shape) || IsUnknownRank(*target_shape)) {
        return ge::GRAPH_SUCCESS;
    }

    gert::Shape gradBroadcast;
    OP_CHECK_IF(!BroadcastShape({grad_shape, input_shape}, &gradBroadcast) || gradBroadcast != *input_shape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grad and input",
                    (ToString(*grad_shape) + " and " + ToString(*input_shape)).c_str(),
                    "shape of grad must broadcast to the shape of input"),
                return ge::GRAPH_FAILED);

    gert::Shape targetBroadcast;
    OP_CHECK_IF(!BroadcastShape({target_shape, input_shape}, &targetBroadcast) || targetBroadcast != *input_shape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "target and input",
                    (ToString(*target_shape) + " and " + ToString(*input_shape)).c_str(),
                    "shape of target must broadcast to the shape of input"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

graphStatus InferDtypeForKlDivLossGrad(gert::InferDataTypeContext* context)
{
    auto xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KlDivLossGrad).InferShape(InferShape4InIdx1AndOutIdx0).InferDataType(InferDtypeForKlDivLossGrad);
} // namespace ops
