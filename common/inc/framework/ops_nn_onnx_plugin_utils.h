/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_ONNX_PLUGIN_UTILS_H
#define OPS_NN_ONNX_PLUGIN_UTILS_H

#include <cstdint>
#include <string>
#include <vector>

#include "stub_ops.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "base/err_msg.h"
#include "log/log.h"
#include "plugin_util.h"

namespace domi {

inline size_t GetOnnxInputSize(const ge::Operator& op)
{
    std::vector<ge::AscendString> inputs;
    if (op.GetAttr("input", inputs) == ge::GRAPH_SUCCESS) {
        return inputs.size();
    }
    return op.GetInputsSize();
}

inline size_t GetOnnxOutputSize(const ge::Operator& op)
{
    std::vector<ge::AscendString> outputs;
    if (op.GetAttr("output", outputs) == ge::GRAPH_SUCCESS) {
        return outputs.size();
    }
    return op.GetOutputsSize();
}

// GE serializes ONNX string attributes with protobuf CEscape inside JSON.
inline std::string UnescapeOnnxString(const std::string& escaped)
{
    std::string value;
    value.reserve(escaped.size());
    for (size_t i = 0; i < escaped.size(); ++i) {
        if (escaped[i] != '\\' || i + 1 == escaped.size()) {
            value.push_back(escaped[i]);
            continue;
        }
        const char next = escaped[++i];
        switch (next) {
            case 'a':
                value.push_back('\a');
                break;
            case 'b':
                value.push_back('\b');
                break;
            case 'f':
                value.push_back('\f');
                break;
            case 'n':
                value.push_back('\n');
                break;
            case 'r':
                value.push_back('\r');
                break;
            case 't':
                value.push_back('\t');
                break;
            case 'v':
                value.push_back('\v');
                break;
            case '\\':
                value.push_back('\\');
                break;
            case '\'':
                value.push_back('\'');
                break;
            case '"':
                value.push_back('"');
                break;
            default:
                if (next >= '0' && next <= '7') {
                    int byte = next - '0';
                    for (int digit = 0;
                         digit < 2 && i + 1 < escaped.size() && escaped[i + 1] >= '0' && escaped[i + 1] <= '7';
                         ++digit) {
                        byte = byte * 8 + escaped[++i] - '0';
                    }
                    value.push_back(static_cast<char>(byte));
                } else if (next == 'x') {
                    int byte = 0;
                    int digits = 0;
                    while (digits < 2 && i + 1 < escaped.size()) {
                        const char hex = escaped[i + 1];
                        const int nibble = hex >= '0' && hex <= '9' ? hex - '0' :
                                           hex >= 'a' && hex <= 'f' ? hex - 'a' + 10 :
                                           hex >= 'A' && hex <= 'F' ? hex - 'A' + 10 :
                                                                      -1;
                        if (nibble < 0) {
                            break;
                        }
                        byte = byte * 16 + nibble;
                        ++i;
                        ++digits;
                    }
                    if (digits == 0) {
                        value += "\\x";
                    } else {
                        value.push_back(static_cast<char>(byte));
                    }
                } else {
                    value.push_back('\\');
                    value.push_back(next);
                }
        }
    }
    return value;
}

template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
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
    std::vector<int64_t> dims_scalar = {};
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

} // namespace domi

#endif // OPS_NN_ONNX_PLUGIN_UTILS_H
