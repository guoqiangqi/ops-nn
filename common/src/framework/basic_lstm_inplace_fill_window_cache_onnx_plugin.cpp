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

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
struct BasicLSTMInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicLSTMInplaceFillWindowCacheAttrFromOnnx(const json& attrs,
                                                          BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                                          ge::Operator& op_dest)
{
    for (const auto& attr : attrs) {
        const std::string name = attr.value("name", "");
        const int type = attr.value("type", 0);
        if (name == "hidden_size" && type == 2) {
            op_dest.SetAttr("hidden_size", attr.value("i", int64_t(0)));
        }
        if (name == "activation_alpha" && type == 6) {
            for (float s : attr.value("floats", std::vector<float>())) {
                node_attr.activation_alpha.push_back(s);
            }
            op_dest.SetAttr("activation_alpha", node_attr.activation_alpha);
        }
        if (name == "activation_beta" && type == 6) {
            for (float s : attr.value("floats", std::vector<float>())) {
                node_attr.activation_beta.push_back(s);
            }
            op_dest.SetAttr("activation_beta", node_attr.activation_beta);
        }
        if (name == "activations" && type == 8) {
            for (const auto& s : attr.value("strings", std::vector<std::string>())) {
                node_attr.activations.push_back(s);
            }
            op_dest.SetAttr("activations", node_attr.activations);
        }
        if (name == "clip" && type == 1) {
            float value = 0.0f;
            if (attr.contains("f")) {
                const std::string value_string = attr["f"];
                if (!StrToFloat(value_string, value)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid clip value: %s", value_string.c_str());
                    return FAILED;
                }
            }
            op_dest.SetAttr("clip", value);
        }
        if (name == "direction" && type == 3) {
            node_attr.direction = attr.value("s", std::string());
            op_dest.SetAttr("direction", node_attr.direction);
        }
        if (name == "input_forget" && type == 2) {
            op_dest.SetAttr("input_forget", attr.value("i", int64_t(0)));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const json& attrs, BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                      ge::Operator& op_dest)
{
    for (const auto& attr : attrs) {
        const std::string name = attr.value("name", "");
        const int type = attr.value("type", 0);
        if ((name == "quant_scale_x" || name == "quant_offset_x" || name == "quant_scale_h" ||
             name == "quant_offset_h") &&
            type == 1) {
            float value = 0.0f;
            if (attr.contains("f")) {
                const std::string value_string = attr["f"];
                if (!StrToFloat(value_string, value)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid %s value: %s", name.c_str(), value_string.c_str());
                    return FAILED;
                }
            }
            op_dest.SetAttr(name.c_str(), value);
        }
        if (name == "quant_sqrt_mode_x" && attr.value("i", int64_t(0)) != 0) {
            node_attr.quant_sqrt_mode_x = true;
        }
        if (name == "quant_sqrt_mode_h" && attr.value("i", int64_t(0)) != 0) {
            node_attr.quant_sqrt_mode_h = true;
        }
        if (name == "quant_dtype" && type == 2) {
            op_dest.SetAttr("quant_dtype", attr.value("i", int64_t(0)));
        }
        op_dest.SetAttr("quant_sqrt_mode_x", node_attr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", node_attr.quant_sqrt_mode_h);
    }
    return SUCCESS;
}

static Status ParseParamBasicLSTMInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    BasicLSTMInplaceFillWindowCacheAttr node_attr;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                const json& values = attrs["attribute"];
                if (BasicLSTMInplaceFillWindowCacheAttrFromOnnx(values, node_attr, op_dest) != SUCCESS ||
                    QuantUpdateAttrFromOnnx(values, node_attr, op_dest) != SUCCESS) {
                    return FAILED;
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
