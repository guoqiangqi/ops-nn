/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_ONNX_JSON_H
#define OPS_NN_ONNX_JSON_H

#include <stdexcept>
#include "ops_nn_onnx_util.h"
#include "nlohmann/json.hpp"

namespace domi {
namespace OpsNnOnnx {
// ONNX AttributeProto wire values; no generated protobuf types are required.
enum AttributeType { FLOAT = 1, INT = 2, STRING = 3, TENSOR = 4, FLOATS = 6, INTS = 7, STRINGS = 8 };
}

// GE carries NodeProto input/output names as attributes before tensor ports exist.
// Fall back to registered ports for callers constructing an Operator directly.
inline size_t ReadOnnxInputCount(const ge::Operator& op_src)
{
    std::vector<ge::AscendString> names;
    if (op_src.GetAttr("input", names) == ge::GRAPH_SUCCESS) {
        return names.size();
    }
    return op_src.GetInputsSize();
}

inline size_t ReadOnnxOutputCount(const ge::Operator& op_src)
{
    std::vector<ge::AscendString> names;
    if (op_src.GetAttr("output", names) == ge::GRAPH_SUCCESS) {
        return names.size();
    }
    return op_src.GetOutputsSize();
}

inline std::string ReadOnnxNodeName(const ge::Operator& op_src)
{
    ge::AscendString name;
    if (op_src.GetAttr("name", name) == ge::GRAPH_SUCCESS) {
        return name.GetString();
    }
    return GetOpName(op_src);
}

inline nlohmann::json ReadOnnxAttributes(const ge::Operator& op_src)
{
    ge::AscendString text;
    if (op_src.GetAttr("attribute", text) != ge::GRAPH_SUCCESS) {
        return nlohmann::json::array();
    }
    const auto attrs = nlohmann::json::parse(text.GetString());
    if (attrs.contains("attribute") && attrs.at("attribute").is_array()) {
        auto objects = nlohmann::json::array();
        for (const auto& attr : attrs.at("attribute")) {
            if (attr.is_object()) {
                objects.push_back(attr);
            }
        }
        return objects;
    }
    return nlohmann::json::array();
}

inline float ReadOnnxFloat(const nlohmann::json& attr)
{
    // An existing FLOAT attribute without f represents zero, not an operator default.
    if (!attr.contains("f")) {
        return 0.0f;
    }
    const auto text = attr.at("f").get<std::string>();
    float value = 0.0f;
    if (!StrToFloat(text, value)) {
        throw std::invalid_argument("Invalid ONNX float attribute: " + attr.value("name", ""));
    }
    return value;
}

inline int64_t GetEnableUncacheFromAttrs(const nlohmann::json& attrs)
{
    for (const auto& attr : attrs) {
        if (attr.value("name", "") == "enable_uncache" && attr.value("type", 0) == OpsNnOnnx::INT) {
            return attr.value("i", int64_t{0});
        }
    }
    return 0;
}
} // namespace domi
#endif // OPS_NN_ONNX_JSON_H
