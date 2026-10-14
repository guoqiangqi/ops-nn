/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_ONNX_UTIL_H
#define OPS_NN_ONNX_UTIL_H

#include <map>
#include <stdexcept>
#include "stub_ops.h"
#include "graph/graph.h"
#include "base/err_msg.h"
#include "plugin_util.h"
#include "nlohmann/json.hpp"

namespace domi {

inline nlohmann::json GetOnnxAttributes(const ge::Operator& op_src)
{
    ge::AscendString text;
    if (op_src.GetAttr("attribute", text) != ge::GRAPH_SUCCESS) {
        return nlohmann::json::array();
    }
    auto node = nlohmann::json::parse(text.GetString());
    if (!node.contains("attribute") || !node["attribute"].is_array()) {
        return nlohmann::json::array();
    }
    nlohmann::json attrs = nlohmann::json::array();
    for (auto& attr : node["attribute"]) {
        if (attr.is_object()) {
            attrs.push_back(std::move(attr));
        }
    }
    return attrs;
}

// ATC stores ONNX node edges as attributes, before GE IO descriptors exist.
inline int32_t GetOnnxInputSize(const ge::Operator& op_src)
{
    std::vector<ge::AscendString> inputs;
    if (op_src.GetAttr("input", inputs) == ge::GRAPH_SUCCESS) {
        return static_cast<int32_t>(inputs.size());
    }
    return static_cast<int32_t>(op_src.GetInputsSize());
}

inline int32_t GetOnnxOutputSize(const ge::Operator& op_src)
{
    std::vector<ge::AscendString> outputs;
    if (op_src.GetAttr("output", outputs) == ge::GRAPH_SUCCESS) {
        return static_cast<int32_t>(outputs.size());
    }
    return static_cast<int32_t>(op_src.GetOutputsSize());
}

// GE serializes FLOAT scalars as strings and omits the field for zero.
inline float GetOnnxFloat(const nlohmann::json& attr)
{
    if (!attr.contains("f")) {
        return 0.0f;
    }
    const auto text = attr.at("f").get<std::string>();
    float value = 0.0f;
    if (!StrToFloat(text, value)) {
        throw std::invalid_argument("invalid ONNX float attribute: " + text);
    }
    return value;
}

inline int64_t GetEnableUncacheFromOperator(const ge::Operator& op_src)
{
    for (const auto& attr : GetOnnxAttributes(op_src)) {
        if (attr.value("name", "") == "enable_uncache" && attr.value("type", 0) == 2) {
            return attr.value("i", int64_t{0});
        }
    }
    return 0;
}

} // namespace domi
#endif // OPS_NN_ONNX_UTIL_H
