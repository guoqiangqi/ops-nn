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

#include "ops_nn_onnx_json.h"

namespace domi {
struct BasicLSTMInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicLSTMInplaceFillWindowCacheAttrFromOnnx(const nlohmann::json& attrs,
                                                          BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                                          ge::Operator& op_dest)
{
    for (const auto& attr : attrs) {
        if (attr.value("name", "") == "hidden_size" && attr.value("type", 0) == OpsNnOnnx::INT) {
            op_dest.SetAttr("hidden_size", attr.value("i", int64_t{0}));
        }
        if (attr.value("name", "") == "activation_alpha" && attr.value("type", 0) == OpsNnOnnx::FLOATS) {
            for (auto s : attr.value("floats", std::vector<float>{})) {
                node_attr.activation_alpha.push_back(s);
            }
            op_dest.SetAttr("activation_alpha", node_attr.activation_alpha);
        }
        if (attr.value("name", "") == "activation_beta" && attr.value("type", 0) == OpsNnOnnx::FLOATS) {
            for (auto s : attr.value("floats", std::vector<float>{})) {
                node_attr.activation_beta.push_back(s);
            }
            op_dest.SetAttr("activation_beta", node_attr.activation_beta);
        }
        if (attr.value("name", "") == "activations" && attr.value("type", 0) == OpsNnOnnx::STRINGS) {
            for (auto s : attr.value("strings", std::vector<std::string>{})) {
                s = UnescapeOnnxString(s);
                node_attr.activations.push_back(s);
            }
            op_dest.SetAttr("activations", node_attr.activations);
        }
        if (attr.value("name", "") == "clip" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("clip", ReadOnnxFloat(attr));
        }
        if (attr.value("name", "") == "direction" && attr.value("type", 0) == OpsNnOnnx::STRING) {
            node_attr.direction = UnescapeOnnxString(attr.value("s", std::string{}));
            op_dest.SetAttr("direction", node_attr.direction);
        }
        if (attr.value("name", "") == "input_forget" && attr.value("type", 0) == OpsNnOnnx::INT) {
            op_dest.SetAttr("input_forget", attr.value("i", int64_t{0}));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const nlohmann::json& attrs, BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                      ge::Operator& op_dest)
{
    for (const auto& attr : attrs) {
        if (attr.value("name", "") == "quant_scale_x" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_scale_x", ReadOnnxFloat(attr));
        }
        if (attr.value("name", "") == "quant_offset_x" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_offset_x", ReadOnnxFloat(attr));
        }
        if (attr.value("name", "") == "quant_sqrt_mode_x" && attr.value("i", int64_t{0}) != 0) {
            node_attr.quant_sqrt_mode_x = true;
        }
        if (attr.value("name", "") == "quant_scale_h" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_scale_h", ReadOnnxFloat(attr));
        }
        if (attr.value("name", "") == "quant_offset_h" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_offset_h", ReadOnnxFloat(attr));
        }
        if (attr.value("name", "") == "quant_sqrt_mode_h" && attr.value("i", int64_t{0}) != 0) {
            node_attr.quant_sqrt_mode_h = true;
        }
        if (attr.value("name", "") == "quant_dtype" && attr.value("type", 0) == OpsNnOnnx::INT) {
            op_dest.SetAttr("quant_dtype", attr.value("i", int64_t{0}));
        }
        op_dest.SetAttr("quant_sqrt_mode_x", node_attr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", node_attr.quant_sqrt_mode_h);
    }
    return SUCCESS;
}

static Status ParseParamBasicLSTMInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        BasicLSTMInplaceFillWindowCacheAttr node_attr;
        const auto attrs = ReadOnnxAttributes(op_src);
        if (BasicLSTMInplaceFillWindowCacheAttrFromOnnx(attrs, node_attr, op_dest) != SUCCESS) {
            return FAILED;
        }
        if (QuantUpdateAttrFromOnnx(attrs, node_attr, op_dest) != SUCCESS) {
            return FAILED;
        }
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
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
