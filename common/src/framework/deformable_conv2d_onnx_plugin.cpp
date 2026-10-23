/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ops_nn_onnx_plugin_utils.h"
#include "nlohmann/json.hpp"
#include "op_nn_proto_extend.h"

using namespace ge;
namespace domi {
using json = nlohmann::json;
static Status ParseParamsDeformableConv2D(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::vector<int> strides = {};
    std::vector<int> pads = {};
    std::vector<int> dilations = {1, 1, 1, 1};
    std::string data_format = "NHWC";
    int deformable_groups = 1;
    int groups = 0;
    bool modulated = true;
    bool set_strides = false;
    bool set_pads = false;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const auto& attr : attrs["attribute"]) {
                    const std::string name = attr.value("name", "");
                    const int type = attr.value("type", 0);
                    if (type == 7 && (name == "strides" || name == "pads" || name == "dilations")) {
                        const auto values = attr.value("ints", std::vector<int64_t>());
                        if (values.size() != 1 && values.size() != 2) {
                            OP_LOGE("DeformableConv2D", "the %s attr shape is wrong.", name.c_str());
                            return FAILED;
                        }
                        if (name == "strides") {
                            strides.insert(strides.end(), {1, 1, static_cast<int>(values[0]),
                                                           static_cast<int>(values[values.size() - 1])});
                            set_strides = true;
                        } else if (name == "pads") {
                            pads.insert(pads.end(), {static_cast<int>(values[0]), static_cast<int>(values[0]),
                                                     static_cast<int>(values[values.size() - 1]),
                                                     static_cast<int>(values[values.size() - 1])});
                            set_pads = true;
                        } else {
                            dilations = {1, 1, static_cast<int>(values[0]),
                                         static_cast<int>(values[values.size() - 1])};
                        }
                    } else if (name == "data_format" && type == 3) {
                        data_format = UnescapeOnnxString(attr.value("s", std::string()));
                    } else if (name == "deformable_groups" && type == 2) {
                        deformable_groups = static_cast<int>(attr.value("i", int64_t(0)));
                    } else if (name == "groups" && type == 2) {
                        groups = static_cast<int>(attr.value("i", int64_t(0)));
                    } else if (name == "modulated" && type == 2) {
                        modulated = attr.value("i", int64_t(0)) != 0;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }
    if (set_strides) {
        op_dest.SetAttr("strides", strides);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no strides attr.");
    }
    if (set_pads) {
        op_dest.SetAttr("pads", pads);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no pads attr.");
    }

    op_dest.SetAttr("dilations", dilations);
    op_dest.SetAttr("groups", groups);
    op_dest.SetAttr("data_format", data_format);
    op_dest.SetAttr("deformable_groups", deformable_groups);
    op_dest.SetAttr("modulated", modulated);

    if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 1, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 2, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("DeformableConv2D")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::9::DeformableConv2D", "ai.onnx::10::DeformableConv2D", "ai.onnx::11::DeformableConv2D",
                   "ai.onnx::12::DeformableConv2D", "ai.onnx::13::DeformableConv2D", "ai.onnx::14::DeformableConv2D",
                   "ai.onnx::15::DeformableConv2D", "ai.onnx::16::DeformableConv2D"})
    .ParseParamsByOperatorFn(ParseParamsDeformableConv2D)
    .ImplyType(ImplyType::TVM);
} // namespace domi
