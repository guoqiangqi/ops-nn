/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file basic_gru_inplace_fill_window_cache.cpp
 * \brief
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using json = nlohmann::json;
const int kTypeFloat = 1;
const int kTypeInt = 2;
const int kTypeString = 3;
const int kTypeFloats = 6;
const int kTypeStrings = 8;

struct BasicGRUInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    int linear_before_reset = 1;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicGRUInplaceFillWindowCacheAttrFromOnnx(const json& attr_array,
                                                         BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                                         ge::Operator& op_dest)
{
    for (const json& attr : attr_array) {
        const std::string attr_name = attr.value("name", "");
        const int64_t attr_type = attr.value("type", static_cast<int64_t>(0));
        if (attr_name == "hidden_size" && attr_type == kTypeInt) {
            op_dest.SetAttr("hidden_size", attr.value("i", static_cast<int64_t>(0)));
        } else if (attr_name == "activation_alpha" && attr_type == kTypeFloats) {
            const std::vector<double> floats = attr.value("floats", std::vector<double>{});
            for (const double s : floats) {
                nodeAttr.activation_alpha.push_back(static_cast<float>(s));
            }
            op_dest.SetAttr("activation_alpha", nodeAttr.activation_alpha);
        } else if (attr_name == "activation_beta" && attr_type == kTypeFloats) {
            const std::vector<double> floats = attr.value("floats", std::vector<double>{});
            for (const double s : floats) {
                nodeAttr.activation_beta.push_back(static_cast<float>(s));
            }
            op_dest.SetAttr("activation_beta", nodeAttr.activation_beta);
        } else if (attr_name == "activations" && attr_type == kTypeStrings) {
            const std::vector<std::string> strings = attr.value("strings", std::vector<std::string>{});
            for (const std::string& s : strings) {
                nodeAttr.activations.push_back(s);
            }
            op_dest.SetAttr("activations", nodeAttr.activations);
        } else if (attr_name == "clip" && attr_type == kTypeFloat) {
            float clip = 0.0f;
            if (attr.contains("f")) {
                // float type in json has accuracy loss, so we use string type to store it
                std::string clip_str = attr["f"];
                if (!StrToFloat(clip_str, clip)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid clip value: %s", clip_str.c_str());
                    return FAILED;
                }
            } else {
                // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时 clip 实际值为 0
                clip = 0.0f;
            }
            op_dest.SetAttr("clip", clip);
        } else if (attr_name == "direction" && attr_type == kTypeString) {
            nodeAttr.direction = attr.value("s", "");
            op_dest.SetAttr("direction", nodeAttr.direction);
        } else if (attr_name == "linear_before_reset" && attr_type == kTypeInt) {
            op_dest.SetAttr("linear_before_reset", attr.value("i", static_cast<int64_t>(0)));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const json& attr_array, BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                      ge::Operator& op_dest)
{
    for (const json& attr : attr_array) {
        const std::string attr_name = attr.value("name", "");
        const int64_t attr_type = attr.value("type", static_cast<int64_t>(0));
        if (attr_name == "quant_scale_x" && attr_type == kTypeFloat) {
            float quant_scale_x = 0.0f;
            if (attr.contains("f")) {
                // float type in json has accuracy loss, so we use string type to store it
                std::string quant_scale_x_str = attr["f"];
                if (!StrToFloat(quant_scale_x_str, quant_scale_x)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_x value: %s", quant_scale_x_str.c_str());
                    return FAILED;
                }
            } else {
                // "f" 字段缺省时 quant_scale_x 实际值为 0
                quant_scale_x = 0.0f;
            }
            op_dest.SetAttr("quant_scale_x", quant_scale_x);
        } else if (attr_name == "quant_offset_x" && attr_type == kTypeFloat) {
            float quant_offset_x = 0.0f;
            if (attr.contains("f")) {
                std::string quant_offset_x_str = attr["f"];
                if (!StrToFloat(quant_offset_x_str, quant_offset_x)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_x value: %s", quant_offset_x_str.c_str());
                    return FAILED;
                }
            } else {
                // "f" 字段缺省时 quant_offset_x 实际值为 0
                quant_offset_x = 0.0f;
            }
            op_dest.SetAttr("quant_offset_x", quant_offset_x);
        } else if (attr_name == "quant_sqrt_mode_x" && attr.value("i", static_cast<int64_t>(0)) != 0) {
            nodeAttr.quant_sqrt_mode_x = true;
        } else if (attr_name == "quant_scale_h" && attr_type == kTypeFloat) {
            float quant_scale_h = 0.0f;
            if (attr.contains("f")) {
                std::string quant_scale_h_str = attr["f"];
                if (!StrToFloat(quant_scale_h_str, quant_scale_h)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_h value: %s", quant_scale_h_str.c_str());
                    return FAILED;
                }
            } else {
                // "f" 字段缺省时 quant_scale_h 实际值为 0
                quant_scale_h = 0.0f;
            }
            op_dest.SetAttr("quant_scale_h", quant_scale_h);
        } else if (attr_name == "quant_offset_h" && attr_type == kTypeFloat) {
            float quant_offset_h = 0.0f;
            if (attr.contains("f")) {
                std::string quant_offset_h_str = attr["f"];
                if (!StrToFloat(quant_offset_h_str, quant_offset_h)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_h value: %s", quant_offset_h_str.c_str());
                    return FAILED;
                }
            } else {
                // "f" 字段缺省时 quant_offset_h 实际值为 0
                quant_offset_h = 0.0f;
            }
            op_dest.SetAttr("quant_offset_h", quant_offset_h);
        } else if (attr_name == "quant_sqrt_mode_h" && attr.value("i", static_cast<int64_t>(0)) != 0) {
            nodeAttr.quant_sqrt_mode_h = true;
        } else if (attr_name == "quant_dtype" && attr_type == kTypeInt) {
            op_dest.SetAttr("quant_dtype", attr.value("i", static_cast<int64_t>(0)));
        }
        op_dest.SetAttr("quant_sqrt_mode_x", nodeAttr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", nodeAttr.quant_sqrt_mode_h);
    }
    return SUCCESS;
}

static Status ParseParamBasicGRUInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    BasicGRUInplaceFillWindowCacheAttr nodeAttr;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                if (BasicGRUInplaceFillWindowCacheAttrFromOnnx(attrs["attribute"], nodeAttr, op_dest) != SUCCESS) {
                    return FAILED;
                }
                if (QuantUpdateAttrFromOnnx(attrs["attribute"], nodeAttr, op_dest) != SUCCESS) {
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
