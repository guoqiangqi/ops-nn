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
 * \file basic_lstm_inplace_fill_window_cache.cpp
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

// 对应 ONNX AttributeProto 的属性类型枚举值
static constexpr int32_t ATTR_TYPE_FLOAT = 1;
static constexpr int32_t ATTR_TYPE_INT = 2;
static constexpr int32_t ATTR_TYPE_STRING = 3;
static constexpr int32_t ATTR_TYPE_FLOATS = 6;
static constexpr int32_t ATTR_TYPE_STRINGS = 8;

struct BasicLSTMInplaceFillWindowCacheAttr {
    bool quant_sqrt_mode_x = false;
    bool quant_sqrt_mode_h = false;
    std::vector<float> activation_alpha;
    std::vector<float> activation_beta;
    std::vector<std::string> activations;
    std::string direction = "forward";
};

// proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，不落回默认值
static int64_t GetIntAttrValue(const json& attr) { return attr.contains("i") ? attr["i"].get<int64_t>() : 0; }

// FLOAT 属性以字符串承载：GE 序列化会省略值为 0 的 "f" 字段，键缺省时属性实际值为 0；
// 字符串非法时返回 FAILED
static Status SetFloatAttrFromOnnx(const json& attr, const std::string& attr_name, ge::Operator& op_dest)
{
    float attr_value = 0.0f;
    if (attr.contains("f")) {
        std::string attr_value_str = attr["f"];
        if (!StrToFloat(attr_value_str, attr_value)) {
            OP_LOGE(GetOpName(op_dest).c_str(), "invalid %s value: %s", attr_name.c_str(), attr_value_str.c_str());
            return FAILED;
        }
    }
    op_dest.SetAttr(attr_name.c_str(), attr_value);
    return SUCCESS;
}

static Status BasicLSTMInplaceFillWindowCacheAttrFromOnnx(const json& attrs,
                                                          BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                                          ge::Operator& op_dest)
{
    for (const json& attr : attrs) {
        const std::string attr_name = attr.value("name", "");
        // 属性 type 与声明不符时按缺失处理，该属性不写出
        const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
        if (attr_name == "hidden_size" && attr_type == ATTR_TYPE_INT) {
            op_dest.SetAttr("hidden_size", GetIntAttrValue(attr));
        }
        if (attr_name == "activation_alpha" && attr_type == ATTR_TYPE_FLOATS) {
            // GE 序列化空 repeated 字段时会省略 "floats" 键，键缺省等价于空列表，仍写出空向量；
            // 同名属性重复出现时累计追加
            if (attr.contains("floats") && attr["floats"].is_array()) {
                for (const json& value : attr["floats"]) {
                    node_attr.activation_alpha.push_back(value.get<float>());
                }
            }
            op_dest.SetAttr("activation_alpha", node_attr.activation_alpha);
        }
        if (attr_name == "activation_beta" && attr_type == ATTR_TYPE_FLOATS) {
            if (attr.contains("floats") && attr["floats"].is_array()) {
                for (const json& value : attr["floats"]) {
                    node_attr.activation_beta.push_back(value.get<float>());
                }
            }
            op_dest.SetAttr("activation_beta", node_attr.activation_beta);
        }
        if (attr_name == "activations" && attr_type == ATTR_TYPE_STRINGS) {
            if (attr.contains("strings") && attr["strings"].is_array()) {
                for (const json& value : attr["strings"]) {
                    node_attr.activations.push_back(value.get<std::string>());
                }
            }
            op_dest.SetAttr("activations", node_attr.activations);
        }
        if (attr_name == "clip" && attr_type == ATTR_TYPE_FLOAT) {
            if (SetFloatAttrFromOnnx(attr, attr_name, op_dest) != SUCCESS) {
                return FAILED;
            }
        }
        if (attr_name == "direction" && attr_type == ATTR_TYPE_STRING) {
            node_attr.direction = attr.contains("s") ? attr["s"].get<std::string>() : "";
            op_dest.SetAttr("direction", node_attr.direction);
        }
        if (attr_name == "input_forget" && attr_type == ATTR_TYPE_INT) {
            op_dest.SetAttr("input_forget", GetIntAttrValue(attr));
        }
    }
    return SUCCESS;
}

static Status QuantUpdateAttrFromOnnx(const json& attrs, BasicLSTMInplaceFillWindowCacheAttr& node_attr,
                                      ge::Operator& op_dest)
{
    for (const json& attr : attrs) {
        const std::string attr_name = attr.value("name", "");
        // 属性 type 与声明不符时按缺失处理，该属性不写出
        const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
        if (attr_name == "quant_scale_x" && attr_type == ATTR_TYPE_FLOAT) {
            if (SetFloatAttrFromOnnx(attr, attr_name, op_dest) != SUCCESS) {
                return FAILED;
            }
        }
        if (attr_name == "quant_offset_x" && attr_type == ATTR_TYPE_FLOAT) {
            if (SetFloatAttrFromOnnx(attr, attr_name, op_dest) != SUCCESS) {
                return FAILED;
            }
        }
        // 该属性不校验 type，只看 i 是否为 0；置 true 后不再回置 false
        if (attr_name == "quant_sqrt_mode_x" && GetIntAttrValue(attr) != 0) {
            node_attr.quant_sqrt_mode_x = true;
        }
        if (attr_name == "quant_scale_h" && attr_type == ATTR_TYPE_FLOAT) {
            if (SetFloatAttrFromOnnx(attr, attr_name, op_dest) != SUCCESS) {
                return FAILED;
            }
        }
        if (attr_name == "quant_offset_h" && attr_type == ATTR_TYPE_FLOAT) {
            if (SetFloatAttrFromOnnx(attr, attr_name, op_dest) != SUCCESS) {
                return FAILED;
            }
        }
        if (attr_name == "quant_sqrt_mode_h" && GetIntAttrValue(attr) != 0) {
            node_attr.quant_sqrt_mode_h = true;
        }
        if (attr_name == "quant_dtype" && attr_type == ATTR_TYPE_INT) {
            op_dest.SetAttr("quant_dtype", GetIntAttrValue(attr));
        }
        // 这两个写入位于循环内、无条件执行：属性列表非空时必然写出，
        // 属性列表为空或无 "attribute" 键时不写出
        op_dest.SetAttr("quant_sqrt_mode_x", node_attr.quant_sqrt_mode_x);
        op_dest.SetAttr("quant_sqrt_mode_h", node_attr.quant_sqrt_mode_h);
    }
    return SUCCESS;
}

static Status ParseParamBasicLSTMInplaceFillWindowCache(const ge::Operator& op_src, ge::Operator& op_dest)
{
    BasicLSTMInplaceFillWindowCacheAttr node_attr;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) != ge::GRAPH_SUCCESS) {
        return SUCCESS;
    }
    try {
        const char* attrs_cstr = attrs_string.GetString();
        if (attrs_cstr == nullptr) {
            return FAILED;
        }
        json attrs = json::parse(attrs_cstr);
        if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
            if (BasicLSTMInplaceFillWindowCacheAttrFromOnnx(attrs["attribute"], node_attr, op_dest) != SUCCESS) {
                return FAILED;
            }
            if (QuantUpdateAttrFromOnnx(attrs["attribute"], node_attr, op_dest) != SUCCESS) {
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
