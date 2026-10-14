/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include "ops_nn_onnx_util.h"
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
static std::vector<uint8_t> ReadTensorData(const nlohmann::json& tensor, const char* field)
{
    const auto values = tensor.value(field, std::vector<T>{});
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
}

// GE uses protobuf-style C escapes for bytes in attribute JSON.
static std::vector<uint8_t> DecodeTensorBytes(const std::string& raw)
{
    std::vector<uint8_t> bytes;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] != '\\') {
            bytes.push_back(static_cast<uint8_t>(raw[i]));
            continue;
        }
        if (++i == raw.size()) {
            throw std::invalid_argument("truncated ONNX tensor byte escape");
        }
        const auto ch = raw[i];
        if (ch >= '0' && ch <= '7') {
            unsigned int value = ch - '0';
            for (int digit = 1; digit < 3 && i + 1 < raw.size() && raw[i + 1] >= '0' && raw[i + 1] <= '7'; ++digit) {
                value = value * 8 + raw[++i] - '0';
            }
            if (value > 255) {
                throw std::invalid_argument("ONNX tensor byte escape overflow");
            }
            bytes.push_back(static_cast<uint8_t>(value));
        } else {
            const std::string escapes = "abfnrtv\\\"'";
            const std::string values = "\a\b\f\n\r\t\v\\\"'";
            const auto pos = escapes.find(ch);
            if (pos == std::string::npos) {
                throw std::invalid_argument("invalid ONNX tensor byte escape");
            }
            bytes.push_back(static_cast<uint8_t>(values[pos]));
        }
    }
    return bytes;
}

static std::vector<uint8_t> ParseTensorValue(const nlohmann::json& tensor)
{
    const auto raw = tensor.value("raw_data", std::string{});
    if (!raw.empty()) {
        return DecodeTensorBytes(raw);
    }
    switch (tensor.value("data_type", 0)) {
        case INT_64:
            return ReadTensorData<int64_t>(tensor, "int64_data");
        case INT_32:
            return ReadTensorData<int32_t>(tensor, "int32_data");
        case FLOAT:
            return ReadTensorData<float>(tensor, "float_data");
        case DOUBLE:
            return ReadTensorData<double>(tensor, "double_data");
        default:
            return {};
    }
}

static Status ParseParamsConstantOfShape(const ge::Operator& op_src, ge::Operator& op_dest)
try {
    op_dest.DynamicInputRegister("args", 1);
    op_dest.DynamicOutputRegister("output", 1);
    op_dest.SetAttr("original_type", "ai.onnx::11::ConstantOfShape");
    ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_NCHW, DT_FLOAT);
    desc.SetOriginShape(ge::Shape(std::vector<int64_t>{}));
    desc.SetOriginFormat(ge::FORMAT_NCHW);
    std::vector<uint8_t> data(sizeof(float), 0);
    size_t size = sizeof(float);
    for (const auto& attr : GetOnnxAttributes(op_src)) {
        if (attr.value("name", "") == "value" && attr.value("type", 0) == 4) {
            const auto tensor = attr.value("t", nlohmann::json::object());
            const auto dtype = GetGeDataType(tensor.value("data_type", 0));
            desc.SetDataType(dtype);
            size = dtype == DT_UNDEFINED ? 0 : GetSizeByDataType(dtype);
            data = ParseTensorValue(tensor);
            // Unsupported typed payloads retain the old empty/null-data behavior.
            if (data.empty()) {
                data.resize(size, 0);
            } else if (data.size() < size) {
                OP_LOGE(GetOpName(op_dest).c_str(), "ONNX tensor payload is shorter than one scalar.");
                return FAILED;
            }
        }
    }
    const ge::Tensor value(desc, data.data(), size);
    op_dest.SetAttr("value", value);
    op_dest.SetAttr("name", GetOpName(op_src));
    return SUCCESS;
} catch (const std::exception& e) {
    OP_LOGE(GetOpName(op_dest).c_str(), "ONNX tensor parse error: %s", e.what());
    return FAILED;
} catch (...) {
    OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX tensor parse exception.");
    return FAILED;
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
