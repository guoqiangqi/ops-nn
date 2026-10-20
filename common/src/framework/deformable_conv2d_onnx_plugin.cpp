/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"
#include "op_nn_proto_extend.h"

using namespace ge;
namespace domi {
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
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const json ints_arr = (attr.contains("ints") && attr["ints"].is_array()) ? attr["ints"] :
                                                                                               json::array();
                    if (attr.value("name", "") == "strides" && attr.value("type", 0) == 7) {
                        if (ints_arr.size() == 1) {
                            strides.push_back(1);
                            strides.push_back(1);
                            strides.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            strides.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                        } else if (ints_arr.size() == 2) {
                            strides.push_back(1);
                            strides.push_back(1);
                            strides.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            strides.push_back(static_cast<int>(ints_arr[1].get<int64_t>()));
                        } else {
                            OP_LOGE("DeformableConv2D", "the strides attr shape is wrong.");
                            return FAILED;
                        }
                        set_strides = true;
                    }
                    if (attr.value("name", "") == "pads" && attr.value("type", 0) == 7) {
                        if (ints_arr.size() == 1) {
                            pads.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            pads.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            pads.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            pads.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                        } else if (ints_arr.size() == 2) {
                            pads.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            pads.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            pads.push_back(static_cast<int>(ints_arr[1].get<int64_t>()));
                            pads.push_back(static_cast<int>(ints_arr[1].get<int64_t>()));
                        } else {
                            OP_LOGE("DeformableConv2D", "the pads attr shape is wrong.");
                            return FAILED;
                        }
                        set_pads = true;
                    }
                    if (attr.value("name", "") == "dilations" && attr.value("type", 0) == 7) {
                        dilations.clear();
                        if (ints_arr.size() == 1) {
                            dilations.push_back(1);
                            dilations.push_back(1);
                            dilations.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            dilations.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                        } else if (ints_arr.size() == 2) {
                            dilations.push_back(1);
                            dilations.push_back(1);
                            dilations.push_back(static_cast<int>(ints_arr[0].get<int64_t>()));
                            dilations.push_back(static_cast<int>(ints_arr[1].get<int64_t>()));
                        } else {
                            OP_LOGE("DeformableConv2D", "the dilations attr shape is wrong.");
                            return FAILED;
                        }
                    }
                    if (attr.value("name", "") == "data_format" && attr.value("type", 0) == 3) {
                        data_format = attr.value("s", std::string(""));
                    }
                    if (attr.value("name", "") == "deformable_groups" && attr.value("type", 0) == 2) {
                        deformable_groups = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    }
                    if (attr.value("name", "") == "groups" && attr.value("type", 0) == 2) {
                        groups = static_cast<int>(attr.value("i", static_cast<int64_t>(0)));
                    }
                    if (attr.value("name", "") == "modulated" && attr.value("type", 0) == 2) {
                        modulated = attr.value("i", static_cast<int64_t>(0)) != 0;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("DeformableConv2D", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("DeformableConv2D", "get unknown exception, please check attribute json.");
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
