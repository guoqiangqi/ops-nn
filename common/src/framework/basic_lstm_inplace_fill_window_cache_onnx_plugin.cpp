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
 * \file basic_lstm_inplace_fill_window_cache.cpp
 * \brief
 */

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
struct BasicLSTMInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicLSTMInplaceFillWindowCacheAttrFromOnnx(const ge::Operator& op_src,
                                                          BasicLSTMInplaceFillWindowCacheAttr& node_attr,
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
                            node_attr.activation_alpha.push_back(fv.get<float>());
                        }
                        op_dest.SetAttr("activation_alpha", node_attr.activation_alpha);
                    } else if (attr_name == "activation_beta" && attr.value("type", 0) == 6) {
                        for (const auto& fv : floats_list) {
                            node_attr.activation_beta.push_back(fv.get<float>());
                        }
                        op_dest.SetAttr("activation_beta", node_attr.activation_beta);
                    } else if (attr_name == "activations" && attr.value("type", 0) == 8) {
                        for (const auto& sv : strings_list) {
                            node_attr.activations.push_back(sv.get<std::string>());
                        }
                        op_dest.SetAttr("activations", node_attr.activations);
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
                        node_attr.direction = attr.value("s", std::string(""));
                        op_dest.SetAttr("direction", node_attr.direction);
                    } else if (attr_name == "input_forget" && attr.value("type", 0) == 2) {
                        op_dest.SetAttr("input_forget", attr.value("i", static_cast<int64_t>(0)));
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

static Status QuantUpdateAttrFromOnnx(const ge::Operator& op_src, BasicLSTMInplaceFillWindowCacheAttr& node_attr,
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
                        node_attr.quant_sqrt_mode_x = true;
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
                        node_attr.quant_sqrt_mode_h = true;
                    } else if (attr_name == "quant_dtype" && attr.value("type", 0) == 2) {
                        op_dest.SetAttr("quant_dtype", attr.value("i", static_cast<int64_t>(0)));
                    }
                    op_dest.SetAttr("quant_sqrt_mode_x", node_attr.quant_sqrt_mode_x);
                    op_dest.SetAttr("quant_sqrt_mode_h", node_attr.quant_sqrt_mode_h);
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

static Status ParseParamBasicLSTMInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    BasicLSTMInplaceFillWindowCacheAttr node_attr;
    if (BasicLSTMInplaceFillWindowCacheAttrFromOnnx(op_src, node_attr, op_dest) != SUCCESS) {
        return FAILED;
    }
    if (QuantUpdateAttrFromOnnx(op_src, node_attr, op_dest) != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("BasicLSTMInplaceFillWindowCache")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::9::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::10::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::11::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::12::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::13::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::14::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::15::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::16::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::17::BasicLSTMInplaceFillWindowCache"),
                   ge::AscendString("ai.onnx::18::BasicLSTMInplaceFillWindowCache")})
    .ParseParamsByOperatorFn(ParseParamBasicLSTMInplaceFillWindowCache)
    .ImplyType(ImplyType::TVM);
} // namespace domi
