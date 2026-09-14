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
 * \file conv3d_backprop_filter_infershape.cpp
 * \brief InferShape registration for legacy Conv3DBackpropFilter, which is converted to
 *        Conv3DBackpropFilterV2 via a fusion pass. The shared infer helpers are reused from
 *        conv_backprop_infershape.h in conv/common.
 */

#include "common/op_host/conv_backprop_infershape.h"

namespace Ops {
namespace NN {
namespace Conv {

static constexpr size_t kConv2dDimSizeLimit = 4;
static constexpr size_t kConv3dDimSizeLimit = 5;

static ge::graphStatus InferShape4Conv3DBackpropFilter(gert::InferShapeContext* context)
{
    auto const_tensor = context->GetInputTensor(1);
    OP_CHECK_IF(const_tensor == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "get null tensor"),
                return ge::GRAPH_FAILED);
    size_t const_tensor_dim_num = static_cast<size_t>(const_tensor->GetOriginShape().GetShapeSize());

    auto ret = ge::GRAPH_SUCCESS;
    if (const_tensor_dim_num == kConv2dDimSizeLimit) {
        ret = InferShapeForConvBackpropExtend3D(context, 1, "filter_size");
    } else {
        ret = InferShapeForConvBackprop(context, 1, "filter_size", kConv3dDimSizeLimit);
    }
    if (ret == ge::GRAPH_SUCCESS) {
        auto yShape = context->GetOutputShape(0);
        if (yShape != nullptr) {
            OP_LOGD(context->GetNodeName(), "[InferShape] Conv3DBackpropFilter y_shape: %s",
                    Ops::Base::ToString(*yShape).c_str());
        }
    }
    return ret;
}

} // namespace Conv

namespace {
// 属性槽位: strides(0) pads(1) dilations(2) groups(3) data_format(4) padding(5) _op_impl_mode_enum(6)
// from_depthwise(7) dtype_y(8)
constexpr int32_t DTYPE_Y_INDEX = 8;

ge::graphStatus InferDataType4Conv3DBackpropFilter(gert::InferDataTypeContext* context)
{
    // 声明dtype由to_v3 fusion pass经dtype_y属性透传，避免硬编码覆盖后污染下游pass读取的desc
    const auto runtime_attrs = context->GetAttrs();
    if (runtime_attrs != nullptr && runtime_attrs->GetAttrNum() > DTYPE_Y_INDEX) {
        const auto dtype_y = runtime_attrs->GetAttrPointer<int64_t>(DTYPE_Y_INDEX);
        if (dtype_y != nullptr && *dtype_y >= 0) {
            ge::graphStatus ret = context->SetOutputDataType(0, static_cast<ge::DataType>(*dtype_y));
            OP_LOGI(context->GetNodeName(), "[dtype_debug] Conv3DBackpropFilter attr path: dtype_y=%ld", *dtype_y);
            OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                        CUBE_INNER_ERR_REPORT(context->GetNodeName(), "[InferDataType] Failed."),
                        return ge::GRAPH_FAILED);
            return ge::GRAPH_SUCCESS;
        }
    }
    OP_LOGI(context->GetNodeName(), "[dtype_debug] Conv3DBackpropFilter default fp32 path: attrs=%p num=%zu",
            runtime_attrs, (runtime_attrs == nullptr ? 0 : runtime_attrs->GetAttrNum()));
    ge::graphStatus ret = context->SetOutputDataType(0, ge::DT_FLOAT);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "[InferDataType] Failed."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(Conv3DBackpropFilter)
    .InferShape(Ops::NN::Conv::InferShape4Conv3DBackpropFilter)
    .InferDataType(InferDataType4Conv3DBackpropFilter)
    .InputsDataDependency({1})
    .PrivateAttr("padding", "")
    .PrivateAttr("_op_impl_mode_enum", 0L)
    .PrivateAttr("from_depthwise", false)
    .PrivateAttr("dtype_y", -1L);

} // namespace NN
} // namespace Ops
