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
 * \file nn_onnx_plugin_util.h
 * \brief
 */

#ifndef NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
#define NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H

#include <map>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <vector>

#include "stub_ops.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "base/err_msg.h"
#include "log/log.h"
#include "plugin_util.h"
#include "nlohmann/json.hpp"
#include <stdexcept>

namespace domi {

template <typename T>
inline ge::Tensor Vec2Tensor(vector<T>& vals, const vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
    return tensor;
}

template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}

inline Status ChangeFormatFromOnnx(ge::Operator& op, const int idx, ge::Format format, bool is_input)
{
    if (is_input) {
        ge::TensorDesc org_tensor = op.GetInputDesc(idx);
        org_tensor.SetOriginFormat(format);
        org_tensor.SetFormat(format);
        auto ret = op.UpdateInputDesc(idx, org_tensor);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change input format failed.");
            return FAILED;
        }
    } else {
        ge::TensorDesc org_tensor_y = op.GetOutputDesc(idx);
        org_tensor_y.SetOriginFormat(format);
        org_tensor_y.SetFormat(format);
        auto ret_y = op.UpdateOutputDesc(idx, org_tensor_y);
        if (ret_y != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change output format failed.");
            return FAILED;
        }
    }
    return SUCCESS;
}

template <typename T>
inline Status GetOpNameChecked(const T& source, std::string& name)
{
    ge::AscendString value;
    if (source.GetName(value) != ge::GRAPH_SUCCESS || value.GetString() == nullptr) {
        OP_LOGE("ONNX", "Failed to get source operator name.");
        return FAILED;
    }
    name = value.GetString();
    return SUCCESS;
}

inline int GetOnnxInputCount(const ge::Operator& source)
{
    std::vector<ge::AscendString> names;
    if (source.GetAttr("input", names) == ge::GRAPH_SUCCESS) {
        return static_cast<int>(names.size());
    }
    return static_cast<int>(source.GetInputsSize());
}

inline int GetOnnxOutputCount(const ge::Operator& source)
{
    std::vector<ge::AscendString> names;
    if (source.GetAttr("output", names) == ge::GRAPH_SUCCESS) {
        return static_cast<int>(names.size());
    }
    return static_cast<int>(source.GetOutputsSize());
}

inline nlohmann::json GetOnnxAttributes(const ge::Operator& source)
{
    ge::AscendString encoded;
    if (source.GetAttr("attribute", encoded) != ge::GRAPH_SUCCESS) {
        return nlohmann::json::array();
    }
    const auto value = nlohmann::json::parse(encoded.GetString());
    if (value.contains("attribute") && value["attribute"].is_array()) {
        return value["attribute"];
    }
    return nlohmann::json::array();
}

inline std::string UnescapeOnnxString(const std::string& raw)
{
    std::string bytes;
    for (size_t index = 0; index < raw.size(); ++index) {
        if (raw[index] != '\\') {
            bytes.push_back(raw[index]);
            continue;
        }
        if (++index == raw.size()) {
            throw std::invalid_argument("Incomplete ONNX string escape");
        }
        const char escaped = raw[index];
        if (escaped >= '0' && escaped <= '7') {
            unsigned int value = static_cast<unsigned int>(escaped - '0');
            for (int digit = 1; digit < 3 && index + 1 < raw.size() && raw[index + 1] >= '0' && raw[index + 1] <= '7';
                 ++digit) {
                value = value * 8 + static_cast<unsigned int>(raw[++index] - '0');
            }
            if (value > 255) {
                throw std::invalid_argument("Invalid ONNX octal byte");
            }
            bytes.push_back(static_cast<char>(value));
            continue;
        }
        switch (escaped) {
            case 'a':
                bytes.push_back('\a');
                break;
            case 'b':
                bytes.push_back('\b');
                break;
            case 'f':
                bytes.push_back('\f');
                break;
            case 'n':
                bytes.push_back('\n');
                break;
            case 'r':
                bytes.push_back('\r');
                break;
            case 't':
                bytes.push_back('\t');
                break;
            case 'v':
                bytes.push_back('\v');
                break;
            case '\\':
                bytes.push_back('\\');
                break;
            case '\"':
                bytes.push_back('\"');
                break;
            case '\'':
                bytes.push_back('\'');
                break;
            default:
                throw std::invalid_argument("Invalid ONNX string escape");
        }
    }
    return bytes;
}

inline std::string GetOnnxString(const nlohmann::json& attribute)
{
    return UnescapeOnnxString(attribute.value("s", std::string{}));
}

inline float GetOnnxFloat(const nlohmann::json& attribute)
{
    float value = 0.0f;
    if (!StrToFloat(attribute.value("f", std::string{"0"}), value)) {
        throw std::invalid_argument("Invalid ONNX FLOAT attribute");
    }
    return value;
}

inline std::vector<int64_t> GetOnnxInts(const nlohmann::json& attribute)
{
    return attribute.value("ints", std::vector<int64_t>{});
}

inline std::vector<float> GetOnnxFloats(const nlohmann::json& attribute)
{
    return attribute.value("floats", std::vector<float>{});
}

inline std::vector<std::string> GetOnnxStrings(const nlohmann::json& attribute)
{
    return attribute.value("strings", std::vector<std::string>{});
}

inline int64_t GetEnableUncacheFromOperator(const ge::Operator& source)
{
    for (const auto& attr : GetOnnxAttributes(source)) {
        if (attr.value("name", std::string{}) == "enable_uncache" && attr.value("type", 0) == 2) {
            return attr.value("i", int64_t{0});
        }
    }
    return 0;
}

} // namespace domi

#endif //  NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
