/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "nn_onnx_plugin_util.h"
#include <cstring>
#include "op_nn_proto_extend.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {
enum OnnxDataType {
    UNDEFINED = 0,
    FLOAT = 1,
    UINT_8 = 2,
    INT_8 = 3,
    UINT_16 = 4,
    INT_16 = 5,
    INT_32 = 6,
    INT_64 = 7,
    STRING = 8,
    BOOL = 9,
    FLOAT_16 = 10,
    DOUBLE = 11,
    UINT_32 = 12,
    UINT_64 = 13,
    BFLOAT_16 = 16
};

static DataType GetGeDataType(int32_t data_type)
{
    static DataType onnxToGeDataType[UINT_64 + 1] = {DT_UNDEFINED, DT_FLOAT,  DT_UINT8,  DT_INT8,   DT_UINT16,
                                                     DT_INT16,     DT_INT32,  DT_INT64,  DT_STRING, DT_BOOL,
                                                     DT_FLOAT16,   DT_DOUBLE, DT_UINT32, DT_UINT64};
    if (data_type == BFLOAT_16) {
        return DT_BF16;
    } else if (data_type > UINT_64 || data_type < 0) {
        return DT_UNDEFINED;
    }
    return onnxToGeDataType[data_type];
}

template <typename T>
static std::vector<uint8_t> ParseTypedTensorValue(const nlohmann::json& tensor, const char* key)
{
    const auto values = tensor.value(key, std::vector<T>{});
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
}

static std::vector<uint8_t> ParseTensorValue(const nlohmann::json& tensor)
{
    const auto raw = tensor.value("raw_data", std::string{});
    if (!raw.empty()) {
        // GE represents protobuf bytes with C-style escapes, including octal bytes.
        std::vector<uint8_t> bytes;
        for (size_t index = 0; index < raw.size(); ++index) {
            if (raw[index] != '\\') {
                bytes.push_back(static_cast<uint8_t>(raw[index]));
                continue;
            }
            if (++index == raw.size()) {
                throw std::invalid_argument("Incomplete ONNX tensor byte escape");
            }
            const char escaped = raw[index];
            if (escaped >= '0' && escaped <= '7') {
                unsigned int value = static_cast<unsigned int>(escaped - '0');
                for (int digit = 1; digit < 3 && index + 1 < raw.size() &&
                    raw[index + 1] >= '0' && raw[index + 1] <= '7'; ++digit) {
                    value = value * 8 + static_cast<unsigned int>(raw[++index] - '0');
                }
                if (value > 255) {
                    throw std::invalid_argument("Invalid ONNX tensor octal byte");
                }
                bytes.push_back(static_cast<uint8_t>(value));
                continue;
            }
            switch (escaped) {
                case 'a': bytes.push_back('\a'); break;
                case 'b': bytes.push_back('\b'); break;
                case 'f': bytes.push_back('\f'); break;
                case 'n': bytes.push_back('\n'); break;
                case 'r': bytes.push_back('\r'); break;
                case 't': bytes.push_back('\t'); break;
                case 'v': bytes.push_back('\v'); break;
                case '\\': bytes.push_back('\\'); break;
                case '\"': bytes.push_back('\"'); break;
                case '\'': bytes.push_back('\''); break;
                default: throw std::invalid_argument("Invalid ONNX tensor byte escape");
            }
        }
        return bytes;
    }
    switch (tensor.value("data_type", 0)) {
        case INT_64: return ParseTypedTensorValue<int64_t>(tensor, "int64_data");
        case INT_32: return ParseTypedTensorValue<int32_t>(tensor, "int32_data");
        case FLOAT: return ParseTypedTensorValue<float>(tensor, "float_data");
        case DOUBLE: return ParseTypedTensorValue<double>(tensor, "double_data");
        default: return {};
    }
}

static Status ParseParamsConstantOfShape(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("args", 1);
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::ConstantOfShape");
    try {
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_NCHW, ge::DT_FLOAT);
        desc.SetOriginShape(ge::Shape(std::vector<int64_t>{}));
        desc.SetOriginFormat(ge::FORMAT_NCHW);
        size_t size = sizeof(float);
        std::vector<uint8_t> bytes(size, 0);
        for (const auto& attr : GetOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "value" && attr.value("type", 0) == 4) {
                const auto tensor = attr.value("t", nlohmann::json::object());
                const auto dtype = GetGeDataType(tensor.value("data_type", 0));
                desc.SetDataType(dtype);
                size = dtype == ge::DT_UNDEFINED ? 0 : GetSizeByDataType(dtype);
                bytes = ParseTensorValue(tensor);
                // A null payload stays empty, matching the original TensorProto path.
                if (!bytes.empty()) {
                    bytes.resize(size, 0);
                }
            }
        }
        op_dest.SetAttr("value", ge::Tensor(desc, bytes.empty() ? nullptr : bytes.data(), size));
        op_dest.SetAttr("name", GetOpName(op_src));
        return SUCCESS;
    } catch (const std::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "Invalid ONNX tensor attribute: %s", error.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_src).c_str(), "Invalid ONNX tensor attribute");
        return FAILED;
    }
}

static Status ParseOpToGraphConstantOfShape(const Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0 = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    ge::Tensor value;
    if (op.GetAttr("value", value) != SUCCESS) {
        OP_LOGE("ConstantOfShape", "get value from op failed");
        return FAILED;
    }
    auto data1 = op::Const((ori_name + "_data1").c_str()).set_attr_value(value);
    auto fill = op::Fill((ori_name + "_Fill").c_str()).set_input_dims(data0).set_input_value(data1);

    std::vector<Operator> inputs{data0};
    std::vector<std::pair<Operator, std::vector<size_t> > > output_indexs;
    output_indexs.emplace_back(fill, vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::ConstantOfShape"), ge::AscendString("ai.onnx::9::ConstantOfShape"),
                   ge::AscendString("ai.onnx::10::ConstantOfShape"), ge::AscendString("ai.onnx::11::ConstantOfShape"),
                   ge::AscendString("ai.onnx::12::ConstantOfShape"), ge::AscendString("ai.onnx::13::ConstantOfShape"),
                   ge::AscendString("ai.onnx::14::ConstantOfShape"), ge::AscendString("ai.onnx::15::ConstantOfShape"),
                   ge::AscendString("ai.onnx::16::ConstantOfShape"), ge::AscendString("ai.onnx::17::ConstantOfShape"),
                   ge::AscendString("ai.onnx::18::ConstantOfShape")})
    .ParseParamsByOperatorFn(ParseParamsConstantOfShape)
    .ParseOpToGraphFn(ParseOpToGraphConstantOfShape)
    .ImplyType(ImplyType::TVM);
} // namespace domi
