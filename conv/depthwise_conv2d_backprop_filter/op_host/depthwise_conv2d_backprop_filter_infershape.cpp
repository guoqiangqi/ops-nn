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
 * \file depthwise_conv2d_backprop_filter_infershape.cpp
 * \brief InferShape registration for legacy DepthwiseConv2DBackpropFilter, which is converted to
 *        Conv3DBackpropFilterV2 via a fusion pass. The shared infer helpers are reused from
 *        conv_backprop_infershape.h in conv/common.
 */

#include "common/op_host/conv_backprop_infershape.h"

namespace Ops {
namespace NN {
namespace Conv {

static constexpr size_t kConv2dDimSizeLimit = 4;

static ge::graphStatus InferShape4DepthwiseConv2DBackpropFilter(gert::InferShapeContext* context)
{
    const auto filter_size_tensor = context->GetInputTensor(1);
    OP_CHECK_IF(filter_size_tensor == nullptr,
                CUBE_INNER_ERR_REPORT(context->GetNodeName(), "get null filter_size tensor"),
                return ge::GRAPH_FAILED);
    auto y_shape = context->GetOutputShape(0);
    OP_CHECK_IF(y_shape == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "y shape is null"),
                return ge::GRAPH_FAILED);
    y_shape->SetDimNum(kConv2dDimSizeLimit);

    auto is_const_tensor = [](const gert::Tensor* t) -> bool {
        if (t == nullptr) {
            return false;
        }
        if (t->GetAddr() == nullptr) {
            return t->GetShapeSize() == 0;
        }
        return true;
    };
    if (is_const_tensor(filter_size_tensor)) {
        const auto dtype = filter_size_tensor->GetDataType();
        if (dtype == ge::DT_INT32) {
            const auto data = filter_size_tensor->GetData<int32_t>();
            for (size_t idx = 0; idx < kConv2dDimSizeLimit; ++idx) {
                y_shape->SetDim(idx, data[idx]);
            }
        } else if (dtype == ge::DT_INT64) {
            const auto data = filter_size_tensor->GetData<int64_t>();
            for (size_t idx = 0; idx < kConv2dDimSizeLimit; ++idx) {
                y_shape->SetDim(idx, data[idx]);
            }
        } else {
            CUBE_INNER_ERR_REPORT(context->GetNodeName(), "filter_size dtype %s not support, only int32/int64.",
                                  ge::TypeUtils::DataTypeToAscendString(dtype).GetString());
            return ge::GRAPH_FAILED;
        }
    } else {
        for (size_t idx = 0; idx < kConv2dDimSizeLimit; ++idx) {
            y_shape->SetDim(idx, -1);
        }
    }
    OP_LOGD(context->GetNodeName(), "[InferShape] DepthwiseConv2DBackpropFilter y_shape: %s",
            Ops::Base::ToString(*y_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

} // namespace Conv

IMPL_OP_INFERSHAPE(DepthwiseConv2DBackpropFilter)
    .InferShape(Ops::NN::Conv::InferShape4DepthwiseConv2DBackpropFilter)
    .InferDataType(Ops::NN::Conv::InferDataTypeForConv2DBackpropFilter)
    .InputsDataDependency({1})
    .PrivateAttr("padding", "")
    .PrivateAttr("_op_impl_mode_enum", 0L);

} // namespace NN
} // namespace Ops
