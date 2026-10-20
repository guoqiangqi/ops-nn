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
 * \file basic_gru_inplace_fill_window_cache.cpp
 * \brief
 */

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
struct BasicGRUInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    int linear_before_reset = 1;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicGRUInplaceFillWindowCacheAttrFromOnnx(const ge::Operator& op_src,
                                                         BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                                         ge::Operator& op_dest)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    std::string attr_name = attr.value("name", "");
                    const json floats_list = (attr.contains("floats") && attr["floats"].is_array()) ? attr["floats"] :
                                                                                                      json::array();
                    const json strings_list = (attr.contains("strings") && attr["strings"].is_array()) ?
                                                  attr["strings"] :
                                                  json::array();
                    if (attr_name == "hidden_size" && attr.value("type", 0) == 2) {
                        op_dest.SetAttr("hidden_size", attr.value("i", static_cast<int64_t>(0)));
                    } else if (attr_name == "activation_alpha" && attr.value("type", 0) == 6) {
                        for (const auto& fv : floats_list) {
                            nodeAttr.activation_alpha.push_back(fv.get<float>());
                        }
                        op_dest.SetAttr("activation_alpha", nodeAttr.activation_alpha);
                    } else if (attr_name == "activation_beta" && attr.value("type", 0) == 6) {
                        for (const auto& fv : floats_list) {
                            nodeAttr.activation_beta.push_back(fv.get<float>());
                        }
                        op_dest.SetAttr("activation_beta", nodeAttr.activation_beta);
                    } else if (attr_name == "activations" && attr.value("type", 0) == 8) {
                        for (const auto& sv : strings_list) {
                            nodeAttr.activations.push_back(sv.get<std::string>());
                        }
                        op_dest.SetAttr("activations", nodeAttr.activations);
                    } else if (attr_name == "clip" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            float clip_v = 0.0f;
                            if (!JsonValToFloat(attr["f"], clip_v)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid clip value");
                                return FAILED;
                            }
                            op_dest.SetAttr("clip", clip_v);
                        } else {
                            op_dest.SetAttr("clip", 0.0f);
                        }
                    } else if (attr_name == "direction" && attr.value("type", 0) == 3) {
                        nodeAttr.direction = attr.value("s", std::string(""));
                        op_dest.SetAttr("direction", nodeAttr.direction);
                    } else if (attr_name == "linear_before_reset" && attr.value("type", 0) == 2) {
                        op_dest.SetAttr("linear_before_reset", attr.value("i", static_cast<int64_t>(0)));
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const ge::Operator& op_src, BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                      ge::Operator& op_dest)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    std::string attr_name = attr.value("name", "");
                    if (attr_name == "quant_scale_x" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            float v = 0.0f;
                            if (!JsonValToFloat(attr["f"], v)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_x value");
                                return FAILED;
                            }
                            op_dest.SetAttr("quant_scale_x", v);
                        } else {
                            op_dest.SetAttr("quant_scale_x", 0.0f);
                        }
                    } else if (attr_name == "quant_offset_x" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            float v = 0.0f;
                            if (!JsonValToFloat(attr["f"], v)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_x value");
                                return FAILED;
                            }
                            op_dest.SetAttr("quant_offset_x", v);
                        } else {
                            op_dest.SetAttr("quant_offset_x", 0.0f);
                        }
                    } else if (attr_name == "quant_sqrt_mode_x" && attr.value("i", static_cast<int64_t>(0)) != 0) {
                        nodeAttr.quant_sqrt_mode_x = true;
                    } else if (attr_name == "quant_scale_h" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            float v = 0.0f;
                            if (!JsonValToFloat(attr["f"], v)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_h value");
                                return FAILED;
                            }
                            op_dest.SetAttr("quant_scale_h", v);
                        } else {
                            op_dest.SetAttr("quant_scale_h", 0.0f);
                        }
                    } else if (attr_name == "quant_offset_h" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            float v = 0.0f;
                            if (!JsonValToFloat(attr["f"], v)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_h value");
                                return FAILED;
                            }
                            op_dest.SetAttr("quant_offset_h", v);
                        } else {
                            op_dest.SetAttr("quant_offset_h", 0.0f);
                        }
                    } else if (attr_name == "quant_sqrt_mode_h" && attr.value("i", static_cast<int64_t>(0)) != 0) {
                        nodeAttr.quant_sqrt_mode_h = true;
                    } else if (attr_name == "quant_dtype" && attr.value("type", 0) == 2) {
                        op_dest.SetAttr("quant_dtype", attr.value("i", static_cast<int64_t>(0)));
                    }
                    op_dest.SetAttr("quant_sqrt_mode_x", nodeAttr.quant_sqrt_mode_x);
                    op_dest.SetAttr("quant_sqrt_mode_h", nodeAttr.quant_sqrt_mode_h);
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }
    return SUCCESS;
}

static Status ParseParamBasicGRUInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    BasicGRUInplaceFillWindowCacheAttr nodeAttr;
    if (BasicGRUInplaceFillWindowCacheAttrFromOnnx(op_src, nodeAttr, op_dest) != SUCCESS) {
        return FAILED;
    }
    if (QuantUpdateAttrFromOnnx(op_src, nodeAttr, op_dest) != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("BasicGRUInplaceFillWindowCache")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::9::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::10::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::11::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::12::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::13::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::14::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::15::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::16::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::17::BasicGRUInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::18::BasicGRUInplaceFillWindowCache")})
    .ParseParamsByOperatorFn(ParseParamBasicGRUInplaceFillWindowCache)
    .ImplyType(ImplyType::TVM);
} // namespace domi
