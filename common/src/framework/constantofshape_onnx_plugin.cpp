/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ops_nn_onnx_json.h"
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
static void CopyTensorScalar(const nlohmann::json& tensor, const char* key, std::vector<uint8_t>& data)
{
    if (tensor.contains(key) && !tensor.at(key).empty()) {
        const T value = tensor.at(key).at(0).get<T>();
        std::memcpy(data.data(), &value, sizeof(value));
    }
}

// GE serializes TensorProto byte strings using C-style escapes inside JSON.
// JSON decoding alone therefore does not recover the original tensor bytes.
static std::string DecodeTensorBytes(const std::string& encoded)
{
    std::string decoded;
    decoded.reserve(encoded.size());
    for (size_t i = 0; i < encoded.size(); ++i) {
        char c = encoded[i];
        if (c != '\\') {
            decoded.push_back(c);
            continue;
        }
        if (++i == encoded.size()) {
            throw std::invalid_argument("Incomplete tensor byte escape");
        }
        c = encoded[i];
        if (c >= '0' && c <= '7') {
            unsigned int value = c - '0';
            for (int digit = 1; digit < 3 && i + 1 < encoded.size() &&
                                encoded[i + 1] >= '0' && encoded[i + 1] <= '7'; ++digit) {
                value = value * 8 + encoded[++i] - '0';
            }
            if (value > 255) {
                throw std::invalid_argument("Tensor byte escape exceeds uint8");
            }
            decoded.push_back(static_cast<char>(value));
            continue;
        }
        switch (c) {
            case 'a': decoded.push_back('\a'); break;
            case 'b': decoded.push_back('\b'); break;
            case 'f': decoded.push_back('\f'); break;
            case 'n': decoded.push_back('\n'); break;
            case 'r': decoded.push_back('\r'); break;
            case 't': decoded.push_back('\t'); break;
            case 'v': decoded.push_back('\v'); break;
            case '\\': case '\'': case '"': decoded.push_back(c); break;
            default: throw std::invalid_argument("Invalid tensor byte escape");
        }
    }
    return decoded;
}

static std::vector<uint8_t> ParseTensorValue(const nlohmann::json& tensor, ge::DataType dtype)
{
    const auto size = GetSizeByDataType(dtype);
    std::vector<uint8_t> data(size > 0 ? size : 0, 0);
    const auto raw = DecodeTensorBytes(tensor.value("raw_data", std::string{}));
    if (!raw.empty()) {
        // Keep the scalar byte count defined by dtype, irrespective of tensor dims.
        std::memcpy(data.data(), raw.data(), std::min(data.size(), raw.size()));
        return data;
    }
    switch (dtype) {
        case DT_INT64:
            CopyTensorScalar<int64_t>(tensor, "int64_data", data);
            break;
        case DT_INT32:
            CopyTensorScalar<int32_t>(tensor, "int32_data", data);
            break;
        case DT_FLOAT:
            CopyTensorScalar<float>(tensor, "float_data", data);
            break;
        case DT_DOUBLE:
            CopyTensorScalar<double>(tensor, "double_data", data);
            break;
        default:
            break;
    }
    return data;
}

static Status ParseParamsConstantOfShape(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("args", 1);
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::ConstantOfShape");
    try {
        ge::TensorDesc tensorDesc;
        ge::Shape shape(std::vector<int64_t>{});
        tensorDesc.SetShape(shape);
        tensorDesc.SetDataType(DT_FLOAT);
        tensorDesc.SetFormat(ge::FORMAT_NCHW);
        tensorDesc.SetOriginShape(shape);
        tensorDesc.SetOriginFormat(ge::FORMAT_NCHW);
        std::vector<uint8_t> data(sizeof(float), 0);
        const auto attrs = ReadOnnxAttributes(op_src);
        for (const auto& attr : attrs) {
            if (attr.value("name", "") == "value" && attr.value("type", 0) == OpsNnOnnx::TENSOR) {
                const auto tensor = attr.value("t", nlohmann::json::object());
                const auto dtype = GetGeDataType(tensor.value("data_type", 0));
                tensorDesc.SetDataType(dtype);
                data = ParseTensorValue(tensor, dtype);
            }
        }
        const ge::Tensor valueTensor(tensorDesc, data.data(), data.size());
        op_dest.SetAttr("value", valueTensor);
        op_dest.SetAttr("name", ReadOnnxNodeName(op_src));
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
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
