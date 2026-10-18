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

#include "ops_nn_onnx_json.h"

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

static Status BasicGRUInplaceFillWindowCacheAttrFromOnnx(const nlohmann::json& attrs,
                                                         BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                                         ge::Operator& op_dest)
{
    for (const auto& attr : attrs) {
        if (attr.value("name", "") == "hidden_size" && attr.value("type", 0) == OpsNnOnnx::INT) {
            op_dest.SetAttr("hidden_size", attr.value("i", int64_t{0}));
        } else if (attr.value("name", "") == "activation_alpha" && attr.value("type", 0) == OpsNnOnnx::FLOATS) {
            for (auto s : attr.value("floats", std::vector<float>{})) {
                nodeAttr.activation_alpha.push_back(s);
            }
            op_dest.SetAttr("activation_alpha", nodeAttr.activation_alpha);
        } else if (attr.value("name", "") == "activation_beta" && attr.value("type", 0) == OpsNnOnnx::FLOATS) {
            for (auto s : attr.value("floats", std::vector<float>{})) {
                nodeAttr.activation_beta.push_back(s);
            }
            op_dest.SetAttr("activation_beta", nodeAttr.activation_beta);
        } else if (attr.value("name", "") == "activations" && attr.value("type", 0) == OpsNnOnnx::STRINGS) {
            for (auto s : attr.value("strings", std::vector<std::string>{})) {
                s = UnescapeOnnxString(s);
                nodeAttr.activations.push_back(s);
            }
            op_dest.SetAttr("activations", nodeAttr.activations);
        } else if (attr.value("name", "") == "clip" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("clip", ReadOnnxFloat(attr));
        } else if (attr.value("name", "") == "direction" && attr.value("type", 0) == OpsNnOnnx::STRING) {
            nodeAttr.direction = UnescapeOnnxString(attr.value("s", std::string{}));
            op_dest.SetAttr("direction", nodeAttr.direction);
        } else if (attr.value("name", "") == "linear_before_reset" && attr.value("type", 0) == OpsNnOnnx::INT) {
            op_dest.SetAttr("linear_before_reset", attr.value("i", int64_t{0}));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const nlohmann::json& attrs, BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                      ge::Operator& op_dest)
{
    for (const auto& attr : attrs) {
        if (attr.value("name", "") == "quant_scale_x" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_scale_x", ReadOnnxFloat(attr));
        } else if (attr.value("name", "") == "quant_offset_x" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_offset_x", ReadOnnxFloat(attr));
        } else if (attr.value("name", "") == "quant_sqrt_mode_x" && attr.value("i", int64_t{0}) != 0) {
            nodeAttr.quant_sqrt_mode_x = true;
        } else if (attr.value("name", "") == "quant_scale_h" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_scale_h", ReadOnnxFloat(attr));
        } else if (attr.value("name", "") == "quant_offset_h" && attr.value("type", 0) == OpsNnOnnx::FLOAT) {
            op_dest.SetAttr("quant_offset_h", ReadOnnxFloat(attr));
        } else if (attr.value("name", "") == "quant_sqrt_mode_h" && attr.value("i", int64_t{0}) != 0) {
            nodeAttr.quant_sqrt_mode_h = true;
        } else if (attr.value("name", "") == "quant_dtype" && attr.value("type", 0) == OpsNnOnnx::INT) {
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
        BasicGRUInplaceFillWindowCacheAttr nodeAttr;
        const auto attrs = ReadOnnxAttributes(op_src);
        if (BasicGRUInplaceFillWindowCacheAttrFromOnnx(attrs, nodeAttr, op_dest) != SUCCESS) {
            return FAILED;
        }
        if (QuantUpdateAttrFromOnnx(attrs, nodeAttr, op_dest) != SUCCESS) {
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
