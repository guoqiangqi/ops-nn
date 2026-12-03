/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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

#include <cstdint>
#include <string>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

// ge::onnx::AttributeProto 的 type 取值：FLOAT = 1，INT = 2，STRING = 3，FLOATS = 6，STRINGS = 8
static constexpr int64_t ONNX_ATTR_TYPE_FLOAT = 1;
static constexpr int64_t ONNX_ATTR_TYPE_INT = 2;
static constexpr int64_t ONNX_ATTR_TYPE_STRING = 3;
static constexpr int64_t ONNX_ATTR_TYPE_FLOATS = 6;
static constexpr int64_t ONNX_ATTR_TYPE_STRINGS = 8;

struct BasicGRUInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    int linear_before_reset = 1;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

static Status BasicGRUInplaceFillWindowCacheAttrFromOnnx(const json& attrs,
                                                         BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                                         ge::Operator& op_dest)
{
    if (!attrs.contains("attribute") || !attrs["attribute"].is_array()) {
        return SUCCESS;
    }
    for (const json& attr : attrs["attribute"]) {
        const std::string attr_name = attr.value("name", "");
        // 属性 type 与声明不符时按缺失处理（不比较类型时取 0，必然不匹配任何声明类型）
        const int64_t attr_type = attr.contains("type") ? attr["type"].get<int64_t>() : 0;
        if (attr_name == "hidden_size" && attr_type == ONNX_ATTR_TYPE_INT) {
            // GE 序列化 int 属性时会省略值为 0 的 "i" 字段，此时取值 0，不回落默认值
            op_dest.SetAttr("hidden_size", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
        } else if (attr_name == "activation_alpha" && attr_type == ONNX_ATTR_TYPE_FLOATS) {
            // GE 序列化 floats 属性时会省略空列表的 "floats" 字段，此时等价于空列表；
            // 属性命中即写出（含空向量），同名属性重复出现时按序累加
            if (attr.contains("floats") && attr["floats"].is_array()) {
                for (const json& value : attr["floats"]) {
                    nodeAttr.activation_alpha.push_back(static_cast<float>(value.get<double>()));
                }
            }
            op_dest.SetAttr("activation_alpha", nodeAttr.activation_alpha);
        } else if (attr_name == "activation_beta" && attr_type == ONNX_ATTR_TYPE_FLOATS) {
            if (attr.contains("floats") && attr["floats"].is_array()) {
                for (const json& value : attr["floats"]) {
                    nodeAttr.activation_beta.push_back(static_cast<float>(value.get<double>()));
                }
            }
            op_dest.SetAttr("activation_beta", nodeAttr.activation_beta);
        } else if (attr_name == "activations" && attr_type == ONNX_ATTR_TYPE_STRINGS) {
            if (attr.contains("strings") && attr["strings"].is_array()) {
                for (const json& value : attr["strings"]) {
                    nodeAttr.activations.push_back(value.get<std::string>());
                }
            }
            op_dest.SetAttr("activations", nodeAttr.activations);
        } else if (attr_name == "clip" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            float clip = 0.0f;
            if (attr.contains("f")) {
                std::string clip_str = attr["f"];
                if (!StrToFloat(clip_str, clip)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid clip value: %s", clip_str.c_str());
                    return FAILED;
                }
            } else {
                // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                // 此时 clip 实际值为 0，不能用默认值兜底。
                clip = 0.0f;
            }
            op_dest.SetAttr("clip", clip);
        } else if (attr_name == "direction" && attr_type == ONNX_ATTR_TYPE_STRING) {
            nodeAttr.direction = attr.contains("s") ? attr["s"].get<std::string>() : "";
            op_dest.SetAttr("direction", nodeAttr.direction);
        } else if (attr_name == "linear_before_reset" && attr_type == ONNX_ATTR_TYPE_INT) {
            op_dest.SetAttr("linear_before_reset", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const json& attrs, BasicGRUInplaceFillWindowCacheAttr& nodeAttr,
                                      ge::Operator& op_dest)
{
    if (!attrs.contains("attribute") || !attrs["attribute"].is_array()) {
        return SUCCESS;
    }
    for (const json& attr : attrs["attribute"]) {
        const std::string attr_name = attr.value("name", "");
        const int64_t attr_type = attr.contains("type") ? attr["type"].get<int64_t>() : 0;
        if (attr_name == "quant_scale_x" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            float quant_scale_x = 0.0f;
            if (attr.contains("f")) {
                std::string quant_scale_x_str = attr["f"];
                if (!StrToFloat(quant_scale_x_str, quant_scale_x)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_x value: %s", quant_scale_x_str.c_str());
                    return FAILED;
                }
            } else {
                // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                // 此时 quant_scale_x 实际值为 0，不能用默认值兜底。
                quant_scale_x = 0.0f;
            }
            op_dest.SetAttr("quant_scale_x", quant_scale_x);
        } else if (attr_name == "quant_offset_x" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            float quant_offset_x = 0.0f;
            if (attr.contains("f")) {
                std::string quant_offset_x_str = attr["f"];
                if (!StrToFloat(quant_offset_x_str, quant_offset_x)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_x value: %s", quant_offset_x_str.c_str());
                    return FAILED;
                }
            } else {
                quant_offset_x = 0.0f;
            }
            op_dest.SetAttr("quant_offset_x", quant_offset_x);
        } else if (attr_name == "quant_sqrt_mode_x" && (attr.contains("i") ? attr["i"].get<int64_t>() : 0) != 0) {
            // 该分支不校验 type，只看 i 是否为 0；置 true 后不再回置 false
            nodeAttr.quant_sqrt_mode_x = true;
        } else if (attr_name == "quant_scale_h" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            float quant_scale_h = 0.0f;
            if (attr.contains("f")) {
                std::string quant_scale_h_str = attr["f"];
                if (!StrToFloat(quant_scale_h_str, quant_scale_h)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_scale_h value: %s", quant_scale_h_str.c_str());
                    return FAILED;
                }
            } else {
                quant_scale_h = 0.0f;
            }
            op_dest.SetAttr("quant_scale_h", quant_scale_h);
        } else if (attr_name == "quant_offset_h" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            float quant_offset_h = 0.0f;
            if (attr.contains("f")) {
                std::string quant_offset_h_str = attr["f"];
                if (!StrToFloat(quant_offset_h_str, quant_offset_h)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid quant_offset_h value: %s", quant_offset_h_str.c_str());
                    return FAILED;
                }
            } else {
                quant_offset_h = 0.0f;
            }
            op_dest.SetAttr("quant_offset_h", quant_offset_h);
        } else if (attr_name == "quant_sqrt_mode_h" && (attr.contains("i") ? attr["i"].get<int64_t>() : 0) != 0) {
            nodeAttr.quant_sqrt_mode_h = true;
        } else if (attr_name == "quant_dtype" && attr_type == ONNX_ATTR_TYPE_INT) {
            op_dest.SetAttr("quant_dtype", attr.contains("i") ? attr["i"].get<int64_t>() : 0);
        }
        // 每处理完一条属性即无条件写出这两个 bool 标志（属性列表非空才写出）
        op_dest.SetAttr("quant_sqrt_mode_x", nodeAttr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", nodeAttr.quant_sqrt_mode_h);
    }
    return SUCCESS;
}

static Status ParseParamBasicGRUInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            BasicGRUInplaceFillWindowCacheAttr nodeAttr;
            if (BasicGRUInplaceFillWindowCacheAttrFromOnnx(attrs, nodeAttr, op_dest) != SUCCESS) {
                return FAILED;
            }
            if (QuantUpdateAttrFromOnnx(attrs, nodeAttr, op_dest) != SUCCESS) {
                return FAILED;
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
