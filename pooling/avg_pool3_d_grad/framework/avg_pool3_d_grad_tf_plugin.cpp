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
 * \file avg_pool3_d_grad_tf_plugin.cpp
 * \brief
 */
#include "register/register.h"
#include "framework/plugin_util.h"
#include "log/log.h"

namespace domi {
// TF AvgPool3DGrad: auto mapping plus data_format on input/output and default pads/ceil_mode attrs.
static Status ParseParamsAvgPool3DGrad(const ge::Operator& op_src, ge::Operator& op)
{
    if (AutoMappingByOpFn(op_src, op) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "auto mapping failed.");
        return FAILED;
    }

    ge::AscendString tf_padding;
    if (op_src.GetAttr("padding", tf_padding) == ge::GRAPH_SUCCESS && tf_padding.GetString() != nullptr) {
        OP_LOGI(GetOpName(op).c_str(), "AvgPool3DGrad plugin: TF raw padding attr = '%s'.", tf_padding.GetString());
    } else {
        OP_LOGI(GetOpName(op).c_str(), "AvgPool3DGrad plugin: TF raw padding attr NOT present.");
    }

    std::string padding_probe;
    if (op.GetAttr("padding", padding_probe) == ge::GRAPH_SUCCESS) {
        OP_LOGI(GetOpName(op).c_str(), "AvgPool3DGrad plugin: node attr 'padding' = '%s' (mapped by AutoMappingFn).",
                padding_probe.c_str());
    } else {
        OP_LOGI(GetOpName(op).c_str(), "AvgPool3DGrad plugin: node attr 'padding' NOT present (TF padding mode dropped).");
    }

    ge::Format data_format = ge::FORMAT_NDHWC;
    std::string data_format_attr;
    if (op.GetAttr("data_format", data_format_attr) == ge::GRAPH_SUCCESS) {
        if (data_format_attr != "NCDHW" && data_format_attr != "NDHWC") {
            OP_LOGE(GetOpName(op).c_str(), "data_format only support NCDHW and NDHWC.");
            return FAILED;
        }
        data_format = data_format_attr == "NCDHW" ? ge::FORMAT_NCDHW : ge::FORMAT_NDHWC;
    }
    OP_LOGI(GetOpName(op).c_str(), "AvgPool3DGrad plugin: data_format = %s.",
            data_format == ge::FORMAT_NCDHW ? "NCDHW" : "NDHWC");

    auto tensor_grads = op.GetInputDesc(1);
    tensor_grads.SetOriginFormat(data_format);
    tensor_grads.SetFormat(data_format);
    if (op.UpdateInputDesc(static_cast<uint32_t>(0), tensor_grads) != ge::GRAPH_SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update input:grads desc failed.");
        return FAILED;
    }

    auto tensor_out = op.GetOutputDesc(0);
    tensor_out.SetOriginFormat(data_format);
    tensor_out.SetFormat(data_format);
    if (op.UpdateOutputDesc(static_cast<uint32_t>(0), tensor_out) != ge::GRAPH_SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "update output desc failed.");
        return FAILED;
    }

    // Escape GE require attr [pads] check here, and set default attrs for avg_pool3d_grad.
    std::vector<int32_t> pad_list = {0, 0, 0, 0, 0, 0};
    (void)op.SetAttr("pads", pad_list);
    (void)op.SetAttr("ceil_mode", false);
    (void)op.SetAttr("count_include_pad", false);
    (void)op.SetAttr("divisor_override", 0);
    OP_LOGI(GetOpName(op).c_str(),
            "AvgPool3DGrad plugin: pads set to [0, 0, 0, 0, 0, 0] (placeholder; TF padding mode NOT converted to pads).");
    return SUCCESS;
}

REGISTER_CUSTOM_OP("AvgPool3DGrad")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("AvgPool3DGrad")
    .ParseParamsByOperatorFn(ParseParamsAvgPool3DGrad)
    .ImplyType(ImplyType::TVM);
} // namespace domi
