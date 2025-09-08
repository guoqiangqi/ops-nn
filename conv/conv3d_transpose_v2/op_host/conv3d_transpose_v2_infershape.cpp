/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file conv3d_transpose_v2_infershape.cpp
 * \brief
 */

#include "common/op_host/conv_backprop_infershape.h"
#include "common/op_host/cube_util.h"

namespace Ops {
namespace NN {
namespace Conv {

constexpr size_t kConv3dDimSizeLimit = 5;
constexpr size_t kConv2dDimSizeLimit = 4;
constexpr size_t kConv3DTransposeFilterIdx = 2;
constexpr size_t kConv3DTransposePadsIdx = 1;
constexpr size_t kConv3DTransposeGroupsIdx = 3;
constexpr size_t kConv3DTransposeOutputPaddingIdx = 5;
constexpr size_t kConv3DTransposePaddingIdx = 7;

static bool GetConv3DTransposeOutputPadding(const gert::InferShapeContext* const context,
                                            ge::Format x_format, int64_t output_padding[3],
                                            size_t output_padding_length)
{   
    constexpr size_t output_padding_length_limit = 3;
    OP_LOGE_IF(output_padding == nullptr, false, context->GetNodeName(), "utput_padding is nullptr");
    OP_LOGE_IF(output_padding_length < output_padding_length_limit, false, context->GetNodeName(),
              "output_padding_length is less 3");
    // 3: DHW
    const auto runtime_attrs = context->GetAttrs();
    OP_LOGE_IF(runtime_attrs == nullptr, false, context->GetNodeName(), "failed to get runtime attrs");
    const auto output_padding_list =
        runtime_attrs->GetAttrPointer<gert::ContinuousVector>(kConv3DTransposeOutputPaddingIdx);
    OP_LOGE_IF(output_padding_list == nullptr, false, context->GetNodeName(), "failed to get output_padding attrs");
    OP_LOGE_IF(
        output_padding_list->GetSize() != kConv3dDimSizeLimit, false, context->GetNodeName(), "invalid output_padding");

    const auto output_padding_data = static_cast<const int64_t*>(output_padding_list->GetData());
    size_t idx = 0;
    if (x_format == ge::FORMAT_NCDHW) {
        output_padding[idx++] = output_padding_data[kDDimNCDHWIdx];
        output_padding[idx++] = output_padding_data[kHDimNCDHWIdx];
        output_padding[idx++] = output_padding_data[kWDimNCDHWIdx];
    } else {
        // FORMAT_NDHWC, already checked in GetConv3DXShape, else is enough
        output_padding[idx++] = output_padding_data[kDDimNDHWCIdx];
        output_padding[idx++] = output_padding_data[kHDimNDHWCIdx];
        output_padding[idx++] = output_padding_data[kWDimNDHWCIdx];
    }

    return true;
}

static ge::graphStatus InferShapeForConv3DTranspose(gert::InferShapeContext* context)
{
    auto const_tensor = context->GetInputTensor(0);
    OP_CHECK_IF(
        const_tensor == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "get null tensor"),
        return ge::GRAPH_FAILED);
    size_t const_tensor_dim_num = static_cast<size_t>(const_tensor->GetOriginShape().GetShapeSize());
    auto ret = ge::GRAPH_SUCCESS;
    if (const_tensor_dim_num == kConv2dDimSizeLimit) {
        ret = InferShapeForConvBackpropExtend3D(context, 0, "input_size");
    } else {
        ret = InferShapeForConvBackprop(context, 0, "input_size", kConv3dDimSizeLimit);
    }
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    auto y_shape = context->GetOutputShape(0);
    OP_CHECK_IF(
        y_shape == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "y shape is null"), return ge::GRAPH_FAILED);

    if (CheckOutputAllZero(y_shape)) {
        const auto x_desc = context->GetInputDesc(0);
        OP_CHECK_IF(
            x_desc == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "x desc is null"),
            return ge::GRAPH_FAILED);
        const auto x_format = x_desc->GetOriginFormat();

        Conv3DInputShapes shapes;
        Conv3DAttrs attrs;
        int64_t output_padding[3]; // 3: DHW
        if (GetConv3DXShape(context, 1UL, x_format, false, shapes) &&
            GetConv3DFilterShape(context, kConv3DTransposeFilterIdx, shapes) &&
            GetConv3DStridesAndDilations(context, x_format, attrs) &&
            GetConvGroups(context, kConv3DTransposeGroupsIdx, attrs) &&
            GetConv3DPads(context, shapes, kConv3DTransposePadsIdx, kConv3DTransposePaddingIdx, attrs) &&
            GetConv3DTransposeOutputPadding(context, x_format, output_padding, sizeof(output_padding)/sizeof(int64_t))) {
            int64_t output_d = attrs.strd * (shapes.id - 1) + output_padding[0] + ((shapes.kd - 1) * attrs.dild + 1) -
                               (attrs.padf + attrs.padb);
            int64_t output_h = attrs.strh * (shapes.ih - 1) + output_padding[1] + ((shapes.kh - 1) * attrs.dilh + 1) -
                               (attrs.padu + attrs.padd);
            // 2: w dim
            int64_t output_w = attrs.strw * (shapes.iw - 1) + output_padding[2] + ((shapes.kw - 1) * attrs.dilw + 1) -
                               (attrs.padl + attrs.padr);

            y_shape->SetDimNum(0);
            if (x_format == ge::FORMAT_NCDHW) {
                y_shape->AppendDim(shapes.in);
                y_shape->AppendDim(shapes.kc * attrs.groups);
                y_shape->AppendDim(output_d);
                y_shape->AppendDim(output_h);
                y_shape->AppendDim(output_w);
            } else if (x_format == ge::FORMAT_NDHWC) {
                y_shape->AppendDim(shapes.in);
                y_shape->AppendDim(output_d);
                y_shape->AppendDim(output_h);
                y_shape->AppendDim(output_w);
                y_shape->AppendDim(shapes.kc * attrs.groups);
            } else {
                OP_LOGE(
                    context->GetNodeName(), "The format of output y not support format %s.",
                    ge::TypeUtils::FormatToAscendString(x_format).GetString());
                return false;
            }

            OP_LOGD(context->GetNodeName(), "y_shape: %s", Ops::NN::Conv::Shape2String(*y_shape).c_str());
            return ge::GRAPH_SUCCESS;
        }

        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace Conv

IMPL_OP_INFERSHAPE(Conv3DTransposeV2)
    .InferShape(Ops::NN::Conv::InferShapeForConv3DTranspose)
    .InferDataType(Ops::NN::Conv::InferDataTypeForConvTransposeV2)
    .InputsDataDependency({0})
    .PrivateAttr("padding", "")
    .PrivateAttr("_op_impl_mode_enum", 0L);

}  // namespace NN
}  // namespace Ops
