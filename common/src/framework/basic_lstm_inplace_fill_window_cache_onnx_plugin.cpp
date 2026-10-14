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

#include "nn_onnx_plugin_util.h"

namespace domi {
struct BasicLSTMInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicLSTMInplaceFillWindowCacheAttrFromOnnx(const ge::Operator& node,
                                                          BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                                          ge::Operator& op_dest)
{
    for (const auto& attr : GetOnnxAttributes(node)) {
        if (attr.value("name", std::string{}) == "hidden_size" && attr.value("type", 0) == 2) {
            op_dest.SetAttr("hidden_size", attr.value("i", int64_t{0}));
        }
        if (attr.value("name", std::string{}) == "activation_alpha" && attr.value("type", 0) == 6) {
            for (auto s : GetOnnxFloats(attr)) {
                node_attr.activation_alpha.push_back(s);
            }
            op_dest.SetAttr("activation_alpha", node_attr.activation_alpha);
        }
        if (attr.value("name", std::string{}) == "activation_beta" && attr.value("type", 0) == 6) {
            for (auto s : GetOnnxFloats(attr)) {
                node_attr.activation_beta.push_back(s);
            }
            op_dest.SetAttr("activation_beta", node_attr.activation_beta);
        }
        if (attr.value("name", std::string{}) == "activations" && attr.value("type", 0) == 8) {
            for (auto s : GetOnnxStrings(attr)) {
                node_attr.activations.push_back(s);
            }
            op_dest.SetAttr("activations", node_attr.activations);
        }
        if (attr.value("name", std::string{}) == "clip" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("clip", GetOnnxFloat(attr));
        }
        if (attr.value("name", std::string{}) == "direction" && attr.value("type", 0) == 3) {
            node_attr.direction = attr.value("s", std::string{});
            op_dest.SetAttr("direction", node_attr.direction);
        }
        if (attr.value("name", std::string{}) == "input_forget" && attr.value("type", 0) == 2) {
            op_dest.SetAttr("input_forget", attr.value("i", int64_t{0}));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const ge::Operator& node, BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                      ge::Operator& op_dest)
{
    for (const auto& attr : GetOnnxAttributes(node)) {
        if (attr.value("name", std::string{}) == "quant_scale_x" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_scale_x", GetOnnxFloat(attr));
        }
        if (attr.value("name", std::string{}) == "quant_offset_x" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_offset_x", GetOnnxFloat(attr));
        }
        if (attr.value("name", std::string{}) == "quant_sqrt_mode_x" && attr.value("i", int64_t{0}) != 0) {
            node_attr.quant_sqrt_mode_x = true;
        }
        if (attr.value("name", std::string{}) == "quant_scale_h" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_scale_h", GetOnnxFloat(attr));
        }
        if (attr.value("name", std::string{}) == "quant_offset_h" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_offset_h", GetOnnxFloat(attr));
        }
        if (attr.value("name", std::string{}) == "quant_sqrt_mode_h" && attr.value("i", int64_t{0}) != 0) {
            node_attr.quant_sqrt_mode_h = true;
        }
        if (attr.value("name", std::string{}) == "quant_dtype" && attr.value("type", 0) == 2) {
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
        const auto& node = op_src;

        BasicLSTMInplaceFillWindowCacheAttr node_attr;
        if (BasicLSTMInplaceFillWindowCacheAttrFromOnnx(node, node_attr, op_dest) != SUCCESS) {
            return FAILED;
        }
        if (QuantUpdateAttrFromOnnx(node, node_attr, op_dest) != SUCCESS) {
            return FAILED;
        }
        return SUCCESS;

    } catch (const nlohmann::json::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX JSON parse error: %s", error.what());
        return FAILED;
    } catch (const std::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX attribute error: %s", error.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_src).c_str(), "Unexpected ONNX attribute parsing error.");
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
