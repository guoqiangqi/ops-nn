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
 * \file mean_variance_normalization_plugin.cpp
 * \brief
 */
#include "onnx_common.h"
#include <sstream>

namespace domi {
static const int OUTPUT_SIZE = 1;
struct MeanVarianceNormalizationAttr {
    std::vector<int64_t> v_axes = {};
    std::vector<int64_t> DefaultAxes = {0, 2, 3};
    // The delivered MVNV2 route is rank-4. Tiling rejects any other rank before axes validation.
    std::vector<int64_t> AllAxes = {0, 1, 2, 3};

    bool set_axes_flag = false;
};

static Status UpdateAttrFromOnnx(const ge::onnx::NodeProto* node, MeanVarianceNormalizationAttr& node_attr)
{
    for (const auto& attr : node->attribute()) {
        if (attr.name() != "axes") {
            continue;
        }
        if (attr.type() != ge::onnx::AttributeProto::INTS) {
            OP_LOGE(node->name().c_str(), "MeanVarianceNormalization axes must be an INTS attribute, got type %d.",
                    static_cast<int>(attr.type()));
            return FAILED;
        }
        node_attr.set_axes_flag = true;
        for (int i = 0; i < attr.ints_size(); i++) {
            node_attr.v_axes.push_back(attr.ints(i));
        }
    }
    return SUCCESS;
}

static Status SetAttrToDesc(ge::Operator& op_dest, MeanVarianceNormalizationAttr& node_attr)
{
    if (node_attr.set_axes_flag) {
        op_dest.SetAttr("axes", node_attr.v_axes.empty() ? node_attr.AllAxes : node_attr.v_axes);
    } else {
        OP_LOGD(GetOpName(op_dest).c_str(), "onnx MeanVarianceNormalization op has no axes attr, set it to [0, 2, 3].");
        op_dest.SetAttr("axes", node_attr.DefaultAxes);
    }
    op_dest.SetAttr("eps", 1.0e-9f);

    return SUCCESS;
}

static std::string AxesToString(const std::vector<int64_t>& axes)
{
    std::ostringstream stream;
    stream << "[";
    for (size_t index = 0; index < axes.size(); ++index) {
        if (index != 0) {
            stream << ",";
        }
        stream << axes[index];
    }
    stream << "]";
    return stream.str();
}

static Status ParseParamsMeanVarianceNormalization(const Message* op_src, ge::Operator& op_dest)
{
    const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }
    if (node->input_size() != 1) {
        OP_LOGE(GetOpName(op_dest).c_str(), "MeanVarianceNormalization expects exactly 1 input, got %d.",
                node->input_size());
        return FAILED;
    }
    int op_output_size = node->output_size();
    if (op_output_size != OUTPUT_SIZE) {
        OP_LOGE(GetOpName(op_dest).c_str(), "MeanVarianceNormalization expects exactly 1 output, got %d.",
                op_output_size);
        return FAILED;
    }
    MeanVarianceNormalizationAttr node_attr;
    if (UpdateAttrFromOnnx(node, node_attr) != SUCCESS) {
        return FAILED;
    }

    if (SetAttrToDesc(op_dest, node_attr) != SUCCESS) {
        return FAILED;
    }
    const auto& mappedAxes = node_attr.set_axes_flag ?
                                 (node_attr.v_axes.empty() ? node_attr.AllAxes : node_attr.v_axes) :
                                 node_attr.DefaultAxes;
    const std::string mappedAxesText = AxesToString(mappedAxes);
    OP_LOGI(GetOpName(op_dest).c_str(),
            "Mapped ONNX MeanVarianceNormalization to MVNV2 with explicit_axes=%d, axes=%s, eps=1e-9, "
            "registered_opsets=9-18.",
            node_attr.set_axes_flag ? 1 : 0, mappedAxesText.c_str());

    return SUCCESS;
}

REGISTER_CUSTOM_OP("MVNV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::10::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::11::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::12::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::13::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::14::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::15::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::16::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::17::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::18::MeanVarianceNormalization")})
    .ParseParamsFn(ParseParamsMeanVarianceNormalization)
    .ImplyType(ImplyType::TVM);
} // namespace domi
