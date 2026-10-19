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

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static constexpr int ONNX_ATTR_FLOAT = 1;
static constexpr int ONNX_ATTR_INT = 2;
static constexpr int ONNX_ATTR_STRING = 3;
static constexpr int ONNX_ATTR_FLOATS = 6;
static constexpr int ONNX_ATTR_INTS = 7;
static constexpr int ONNX_ATTR_STRINGS = 8;

struct BasicGRUInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    int linear_before_reset = 1;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status ParseParamBasicGRUInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    BasicGRUInplaceFillWindowCacheAttr nodeAttr;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) != ge::GRAPH_SUCCESS) {
        return SUCCESS;
    }
    try {
        json attrs = json::parse(attrs_string.GetString());
        if (!attrs.contains("attribute") || !attrs["attribute"].is_array()) {
            return SUCCESS;
        }
        if (attrs["attribute"].empty()) {
            return SUCCESS;
        }
        // 迁移前为两轮独立遍历；属性名两轮互不相交，合并单循环等价
        for (json& attr : attrs["attribute"]) {
            std::string attr_name = attr.value("name", "");
            int64_t attr_type = attr.value("type", 0);
            if (attr_name == "hidden_size" && attr_type == ONNX_ATTR_INT) {
                op_dest.SetAttr("hidden_size", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
            } else if (attr_name == "activation_alpha" && attr_type == ONNX_ATTR_FLOATS) {
                if (attr.contains("floats") && attr["floats"].is_array()) {
                    for (auto& v : attr["floats"]) {
                        nodeAttr.activation_alpha.push_back(v.get<float>());
                    }
                }
                op_dest.SetAttr("activation_alpha", nodeAttr.activation_alpha);
            } else if (attr_name == "activation_beta" && attr_type == ONNX_ATTR_FLOATS) {
                if (attr.contains("floats") && attr["floats"].is_array()) {
                    for (auto& v : attr["floats"]) {
                        nodeAttr.activation_beta.push_back(v.get<float>());
                    }
                }
                op_dest.SetAttr("activation_beta", nodeAttr.activation_beta);
            } else if (attr_name == "activations" && attr_type == ONNX_ATTR_STRINGS) {
                if (attr.contains("strings") && attr["strings"].is_array()) {
                    for (auto& v : attr["strings"]) {
                        nodeAttr.activations.push_back(v.get<std::string>());
                    }
                }
                op_dest.SetAttr("activations", nodeAttr.activations);
            } else if (attr_name == "clip" && attr_type == ONNX_ATTR_FLOAT) {
                float clip_value = 0.0f;
                if (attr.contains("f")) {
                    std::string clip_str = attr["f"];
                    if (!StrToFloat(clip_str, clip_value)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "invalid clip value: %s", clip_str.c_str());
                        return FAILED;
                    }
                }
                op_dest.SetAttr("clip", clip_value);
            } else if (attr_name == "direction" && attr_type == ONNX_ATTR_STRING) {
                nodeAttr.direction = attr.contains("s") ? attr["s"].get<std::string>() : "";
                op_dest.SetAttr("direction", nodeAttr.direction);
            } else if (attr_name == "linear_before_reset" && attr_type == ONNX_ATTR_INT) {
                op_dest.SetAttr("linear_before_reset", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
            } else if (attr_name == "quant_scale_x" && attr_type == ONNX_ATTR_FLOAT) {
                float val = 0.0f;
                if (attr.contains("f")) {
                    std::string s = attr["f"];
                    if (!StrToFloat(s, val)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_x value: %s", s.c_str());
                        return FAILED;
                    }
                }
                op_dest.SetAttr("quant_scale_x", val);
            } else if (attr_name == "quant_offset_x" && attr_type == ONNX_ATTR_FLOAT) {
                float val = 0.0f;
                if (attr.contains("f")) {
                    std::string s = attr["f"];
                    if (!StrToFloat(s, val)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_x value: %s", s.c_str());
                        return FAILED;
                    }
                }
                op_dest.SetAttr("quant_offset_x", val);
            } else if (attr_name == "quant_sqrt_mode_x" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
                nodeAttr.quant_sqrt_mode_x = true;
            } else if (attr_name == "quant_scale_h" && attr_type == ONNX_ATTR_FLOAT) {
                float val = 0.0f;
                if (attr.contains("f")) {
                    std::string s = attr["f"];
                    if (!StrToFloat(s, val)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_h value: %s", s.c_str());
                        return FAILED;
                    }
                }
                op_dest.SetAttr("quant_scale_h", val);
            } else if (attr_name == "quant_offset_h" && attr_type == ONNX_ATTR_FLOAT) {
                float val = 0.0f;
                if (attr.contains("f")) {
                    std::string s = attr["f"];
                    if (!StrToFloat(s, val)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_h value: %s", s.c_str());
                        return FAILED;
                    }
                }
                op_dest.SetAttr("quant_offset_h", val);
            } else if (attr_name == "quant_sqrt_mode_h" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
                nodeAttr.quant_sqrt_mode_h = true;
            } else if (attr_name == "quant_dtype" && attr_type == ONNX_ATTR_INT) {
                op_dest.SetAttr("quant_dtype", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
            }
        }
        // 迁移前在第二轮循环体内每条属性后无条件 SetAttr；数组非空即写出
        op_dest.SetAttr("quant_sqrt_mode_x", nodeAttr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", nodeAttr.quant_sqrt_mode_h);
    } catch (const nlohmann::json::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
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
