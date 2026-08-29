/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_transpose_legacy_infershape.cpp
 * \brief InferShape/InferDataType registrations for legacy (non-V2) conv transpose operator names.
 *        These operators are converted to V2 variants via fusion passes, but the original
 *        op types still require infer registrations so that the GEIR path can infer shapes
 *        before fusion. The shared infer functions are reused from conv_backprop_infershape.h.
 */

#include <vector>
#include "conv/common/op_host/conv_backprop_infershape.h"

namespace Ops {
namespace NN {
namespace Conv {

static constexpr size_t kConv2dDimSizeLimit = 4;
static constexpr size_t kConv3dDimSizeLimit = 5;

static ge::graphStatus InferShape4Conv2DTranspose(gert::InferShapeContext* context)
{
    auto ret = InferShapeForConvBackprop(context, 0, "input_size", kConv2dDimSizeLimit);
    if (ret == ge::GRAPH_SUCCESS) {
        auto yShape = context->GetOutputShape(0);
        if (yShape != nullptr) {
            OP_LOGD(context->GetNodeName(), "[InferShape] Conv2DTranspose y_shape: %s",
                    Ops::Base::ToString(*yShape).c_str());
        }
    }
    return ret;
}

static ge::graphStatus InferShape4Conv3DTranspose(gert::InferShapeContext* context)
{
    auto const_tensor = context->GetInputTensor(0);
    OP_CHECK_IF(const_tensor == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "get null tensor"),
                return ge::GRAPH_FAILED);
    size_t const_tensor_dim_num = static_cast<size_t>(const_tensor->GetOriginShape().GetShapeSize());

    auto ret = ge::GRAPH_SUCCESS;
    if (const_tensor_dim_num == kConv2dDimSizeLimit) {
        ret = InferShapeForConvBackpropExtend3D(context, 0, "input_size");
    } else {
        ret = InferShapeForConvBackprop(context, 0, "input_size", kConv3dDimSizeLimit);
    }
    if (ret == ge::GRAPH_SUCCESS) {
        auto yShape = context->GetOutputShape(0);
        if (yShape != nullptr) {
            OP_LOGD(context->GetNodeName(), "[InferShape] Conv3DTranspose y_shape: %s",
                    Ops::Base::ToString(*yShape).c_str());
        }
    }
    return ret;
}

} // namespace Conv

IMPL_OP_INFERSHAPE(Conv2DTranspose)
    .InferShape(Ops::NN::Conv::InferShape4Conv2DTranspose)
    .InferDataType(Ops::NN::Conv::InferDataTypeForConvTransposeV2)
    .InputsDataDependency({0})
    .PrivateAttr("padding", "")
    .PrivateAttr("auto_pad", "NOTSET")
    .PrivateAttr("output_shape", std::vector<int64_t>{})
    .PrivateAttr("_op_impl_mode_enum", -1L);

IMPL_OP_INFERSHAPE(Conv3DTranspose)
    .InferShape(Ops::NN::Conv::InferShape4Conv3DTranspose)
    .InferDataType(Ops::NN::Conv::InferDataTypeForConvTransposeV2)
    .InputsDataDependency({0})
    .PrivateAttr("padding", "")
    .PrivateAttr("_op_impl_mode_enum", 0L);

} // namespace NN
} // namespace Ops
