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

#include "nn_onnx_plugin_util.h"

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

static Status BasicGRUInplaceFillWindowCacheAttrFromOnnx(const ge::Operator& node,
                                                         BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                                         ge::Operator& op_dest)
{
    for (const auto& attr : GetOnnxAttributes(node)) {
        if (attr.value("name", std::string{}) == "hidden_size" && attr.value("type", 0) == 2) {
            op_dest.SetAttr("hidden_size", attr.value("i", int64_t{0}));
        } else if (attr.value("name", std::string{}) == "activation_alpha" && attr.value("type", 0) == 6) {
            for (auto s : GetOnnxFloats(attr)) {
                nodeAttr.activation_alpha.push_back(s);
            }
            op_dest.SetAttr("activation_alpha", nodeAttr.activation_alpha);
        } else if (attr.value("name", std::string{}) == "activation_beta" && attr.value("type", 0) == 6) {
            for (auto s : GetOnnxFloats(attr)) {
                nodeAttr.activation_beta.push_back(s);
            }
            op_dest.SetAttr("activation_beta", nodeAttr.activation_beta);
        } else if (attr.value("name", std::string{}) == "activations" && attr.value("type", 0) == 8) {
            for (auto s : GetOnnxStrings(attr)) {
                nodeAttr.activations.push_back(s);
            }
            op_dest.SetAttr("activations", nodeAttr.activations);
        } else if (attr.value("name", std::string{}) == "clip" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("clip", GetOnnxFloat(attr));
        } else if (attr.value("name", std::string{}) == "direction" && attr.value("type", 0) == 3) {
            nodeAttr.direction = attr.value("s", std::string{});
            op_dest.SetAttr("direction", nodeAttr.direction);
        } else if (attr.value("name", std::string{}) == "linear_before_reset" && attr.value("type", 0) == 2) {
            op_dest.SetAttr("linear_before_reset", attr.value("i", int64_t{0}));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const ge::Operator& node, BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                      ge::Operator& op_dest)
{
    for (const auto& attr : GetOnnxAttributes(node)) {
        if (attr.value("name", std::string{}) == "quant_scale_x" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_scale_x", GetOnnxFloat(attr));
        } else if (attr.value("name", std::string{}) == "quant_offset_x" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_offset_x", GetOnnxFloat(attr));
        } else if (attr.value("name", std::string{}) == "quant_sqrt_mode_x" && attr.value("i", int64_t{0}) != 0) {
            nodeAttr.quant_sqrt_mode_x = true;
        } else if (attr.value("name", std::string{}) == "quant_scale_h" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_scale_h", GetOnnxFloat(attr));
        } else if (attr.value("name", std::string{}) == "quant_offset_h" && attr.value("type", 0) == 1) {
            op_dest.SetAttr("quant_offset_h", GetOnnxFloat(attr));
        } else if (attr.value("name", std::string{}) == "quant_sqrt_mode_h" && attr.value("i", int64_t{0}) != 0) {
            nodeAttr.quant_sqrt_mode_h = true;
        } else if (attr.value("name", std::string{}) == "quant_dtype" && attr.value("type", 0) == 2) {
            op_dest.SetAttr("quant_dtype", attr.value("i", int64_t{0}));
        }
        op_dest.SetAttr("quant_sqrt_mode_x", nodeAttr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", nodeAttr.quant_sqrt_mode_h);
    }
    return SUCCESS;
}

static Status ParseParamBasicGRUInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        BasicGRUInplaceFillWindowCacheAttr nodeAttr;
        if (BasicGRUInplaceFillWindowCacheAttrFromOnnx(node, nodeAttr, op_dest) != SUCCESS) {
            return FAILED;
        }
        if (QuantUpdateAttrFromOnnx(node, nodeAttr, op_dest) != SUCCESS) {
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
