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
 * \file conv3d_backprop_filter_v2_infershape.cpp
 * \brief
 */
#include <string>
#include <vector>
#include "op_common/log/log.h"
#include "common/op_host/conv_backprop_infershape.h"

namespace {
void ReportConvolutionInferFailure(const char* opName, const std::string& reason)
{
    const char* safeOpName = opName == nullptr ? "Convolution" : opName;
    OP_LOGE_WITHOUT_REPORT(safeOpName, "%s", reason.c_str());
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {safeOpName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1014", keys, values);
}
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

constexpr size_t kConv3dDimSizeLimit = 5;
constexpr size_t kConv2dDimSizeLimit = 4;
constexpr int32_t NCDHW_N_INDEX = 0;
constexpr int32_t NCDHW_C_INDEX = 1;
constexpr int32_t DHWCN_N_INDEX = 4;
constexpr int32_t DHWCN_C_INDEX = 3;
constexpr int32_t FROM_DEPTHWISE_INDEX = 9;

static ge::graphStatus InferShapeForDepthwiseConv2DBackpropFilter(gert::InferShapeContext* context, ge::graphStatus ret)
{
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    OP_CHECK_IF(context == nullptr, OP_LOGE_WITHOUT_REPORT("", "Get %s failed", "context"), return ge::GRAPH_FAILED);
    auto y_shape = context->GetOutputShape(0);
    OP_CHECK_IF(y_shape == nullptr, OP_LOGE_WITHOUT_REPORT("", "Get %s failed", "y shape"), return ge::GRAPH_FAILED);

    const auto runtime_attrs = context->GetAttrs();
    OP_CHECK_IF(
        runtime_attrs == nullptr,
        ReportConvolutionInferFailure(
            context->GetNodeName(), "InferShapeForDepthwiseConv2DBackpropFilter: failed to get runtime attrs; "
                                    "actual=null, required non-null framework metadata. Rebuild the operator context"),
        return ge::GRAPH_FAILED);
    if (runtime_attrs->GetAttrNum() <= FROM_DEPTHWISE_INDEX) {
        return ret;
    }

    const bool* from_depthwise = runtime_attrs->GetAttrPointer<bool>(FROM_DEPTHWISE_INDEX);
    OP_CHECK_IF(from_depthwise == nullptr,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "failed to get runtime attrs from_depthwise"),
                return ge::GRAPH_FAILED);

    if (!*from_depthwise) {
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGD(context->GetNodeName(), "transfer from DepthwiseConv2DBackpropFilter, need to reset y shape");
    const auto y_desc = context->GetOutputDesc(0);
    OP_CHECK_IF(y_desc == nullptr,
                ReportConvolutionInferFailure(
                    context->GetNodeName(), "InferShapeForDepthwiseConv2DBackpropFilter: y desc is null; actual=null, "
                                            "required non-null framework metadata. Rebuild the operator context"),
                return ge::GRAPH_FAILED);
    const auto y_format = y_desc->GetOriginFormat();
    if (y_format == ge::FORMAT_NCDHW) {
        y_shape->SetDim(NCDHW_N_INDEX, y_shape->GetDim(NCDHW_N_INDEX) * y_shape->GetDim(NCDHW_C_INDEX));
        y_shape->SetDim(NCDHW_C_INDEX, 1);
    } else if (y_format == ge::FORMAT_DHWCN) {
        y_shape->SetDim(DHWCN_N_INDEX, y_shape->GetDim(DHWCN_C_INDEX) * y_shape->GetDim(DHWCN_N_INDEX));
        y_shape->SetDim(DHWCN_C_INDEX, 1);
    }

    OP_LOGD(context->GetNodeName(), "y_shape: %s", Ops::Base::ToString(*y_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForConv3DBackpropFilter(gert::InferShapeContext* context)
{
    auto const_tensor = context->GetInputTensor(1);
    OP_CHECK_IF(const_tensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "filter_size"),
                return ge::GRAPH_FAILED);
    size_t const_tensor_dim_num = static_cast<size_t>(const_tensor->GetOriginShape().GetShapeSize());

    auto ret = ge::GRAPH_SUCCESS;
    if (const_tensor_dim_num == kConv2dDimSizeLimit) {
        ret = InferShapeForConvBackpropExtend3D(context, 1, "filter_size");
        ret = InferShapeForDepthwiseConv2DBackpropFilter(context, ret);
    } else {
        ret = InferShapeForConvBackprop(context, 1, "filter_size", kConv3dDimSizeLimit);
    }
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // filter_size const编译期不可见时补推C/N维(from_depthwise场景语义不同，跳过)
    const auto runtime_attrs = context->GetAttrs();
    if (runtime_attrs != nullptr && runtime_attrs->GetAttrNum() > FROM_DEPTHWISE_INDEX) {
        const bool* from_depthwise = runtime_attrs->GetAttrPointer<bool>(FROM_DEPTHWISE_INDEX);
        if (from_depthwise == nullptr || !*from_depthwise) {
            return PartialInferFilterShapeWhenConstInvisible(context);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForConv3DBackpropFilterV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataTypeForConv3DBackpropFilterV2 enter");
    // V2 kernel仅注册fp32-y组合，输出固定fp32；声明dtype由fusion pass插入的Cast节点恢复
    ge::graphStatus ret = context->SetOutputDataType(0, ge::DT_FLOAT);
    if (ret != ge::GRAPH_SUCCESS) {
        const char* name = context->GetNodeName() == nullptr ? "Conv3DBackpropFilterV2" : context->GetNodeName();
        const std::string reason = "InferDataType: SetOutputDataType(index=0, dtype=DT_FLOAT) failed; rc=" +
                                   std::to_string(ret) +
                                   "; required output dtype holder is missing. Rebuild the operator context";
        OP_LOGE_WITHOUT_REPORT(name, "%s", reason.c_str());
        const std::vector<const char*> keys = {"opName", "reason"};
        const std::vector<const char*> values = {name, reason.c_str()};
        REPORT_PREDEFINED_ERR_MSG("EZ1009", keys, values);
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "InferDataTypeForConv3DBackpropFilterV2 end");
    return ge::GRAPH_SUCCESS;
}
} // namespace Conv

IMPL_OP_INFERSHAPE(Conv3DBackpropFilterV2)
    .InferShape(Ops::NN::Conv::InferShapeForConv3DBackpropFilter)
    .InferDataType(Ops::NN::Conv::InferDataTypeForConv3DBackpropFilterV2)
    .InputsDataDependency({1})
    .PrivateAttr("padding", "")
    .PrivateAttr("_op_impl_mode_enum", 0L)
    .PrivateAttr("from_depthwise", false);
} // namespace NN
} // namespace Ops
