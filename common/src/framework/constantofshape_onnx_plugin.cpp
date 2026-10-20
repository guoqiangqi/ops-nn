/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"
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

// base64 解码（raw_data 按 protobuf JSON 约定以 base64 承载）
static std::vector<uint8_t> Base64Decode(const std::string& in)
{
    static const std::string kChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<uint8_t> out;
    uint32_t val = 0;
    int valb = -8;
    for (char c : in) {
        size_t pos = kChars.find(c);
        if (pos == std::string::npos) {
            continue; // 跳过 '=' 与非法字符
        }
        val = (val << 6) + static_cast<uint32_t>(pos);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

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

static uint8_t* ParseTensorValue(const json& tp, std::vector<uint8_t>& buffer)
{
    int32_t data_type = tp.value("data_type", 0);
    OP_LOGD("ConstantOfShape", "Datatype[%d.]", data_type);
    switch (data_type) {
        case 7: { // INT64
            const json& arr = (tp.contains("int64_data") && tp["int64_data"].is_array()) ? tp["int64_data"] :
                                                                                           json::array();
            std::vector<int64_t> tmp = arr.get<std::vector<int64_t>>();
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(tmp.data());
            buffer.assign(raw, raw + tmp.size() * sizeof(int64_t));
            return buffer.data();
        }
        case 6: { // INT32
            const json& arr = (tp.contains("int32_data") && tp["int32_data"].is_array()) ? tp["int32_data"] :
                                                                                           json::array();
            std::vector<int32_t> tmp = arr.get<std::vector<int32_t>>();
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(tmp.data());
            buffer.assign(raw, raw + tmp.size() * sizeof(int32_t));
            return buffer.data();
        }
        case 1: { // FLOAT
            const json& arr = (tp.contains("float_data") && tp["float_data"].is_array()) ? tp["float_data"] :
                                                                                           json::array();
            std::vector<float> tmp = arr.get<std::vector<float>>();
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(tmp.data());
            buffer.assign(raw, raw + tmp.size() * sizeof(float));
            return buffer.data();
        }
        case 11: { // DOUBLE
            const json& arr = (tp.contains("double_data") && tp["double_data"].is_array()) ? tp["double_data"] :
                                                                                             json::array();
            std::vector<double> tmp = arr.get<std::vector<double>>();
            const uint8_t* raw = reinterpret_cast<const uint8_t*>(tmp.data());
            buffer.assign(raw, raw + tmp.size() * sizeof(double));
            return buffer.data();
        }
        default:
            OP_LOGE("ConstantOfShape", "Datatype[%d] don't support.", data_type);
    }
    return const_cast<uint8_t*>(static_cast<const uint8_t*>(nullptr));
}

static Status ParseParamsConstantOfShape(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 1.add dynamic input and out
    op_dest.DynamicInputRegister("args", 1);
    op_dest.DynamicOutputRegister("output", 1);
    // 2.set original_type
    op_dest.SetAttr("original_type", "ai.onnx::11::ConstantOfShape");
    // 3.set attr if needed
    ge::TensorDesc tensorDesc;
    std::vector<int64_t> dims = {};
    ge::Shape shape(dims);
    tensorDesc.SetShape(shape);
    tensorDesc.SetDataType(DT_FLOAT);
    tensorDesc.SetFormat(ge::FORMAT_NCHW);
    tensorDesc.SetOriginShape(shape);
    tensorDesc.SetOriginFormat(ge::FORMAT_NCHW);
    size_t size = sizeof(float);
    uint8_t* data = nullptr;
    std::vector<float> data_dim = {0};
    data = reinterpret_cast<uint8_t*>(data_dim.data());
    std::vector<uint8_t> payload;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "value" && attr.value("type", 0) == 4) {
                        if (attr.contains("t") && attr["t"].is_object()) {
                            const json& tp = attr["t"];
                            std::string raw_data = tp.value("raw_data", std::string(""));
                            if (!raw_data.empty()) {
                                payload = Base64Decode(raw_data);
                                data = payload.data();
                            } else {
                                data = ParseTensorValue(tp, payload);
                            }
                        } else {
                            // "t" 键缺省等价空 TensorProto：data_type=0
                            data = ParseTensorValue(json::object(), payload);
                        }
                        int32_t onnx_dtype = 0;
                        if (attr.contains("t") && attr["t"].is_object()) {
                            onnx_dtype = attr["t"].value("data_type", 0);
                        }
                        DataType datatype0 = GetGeDataType(onnx_dtype);
                        size = GetSizeByDataType(datatype0);
                        tensorDesc.SetDataType(datatype0);
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("ConstantOfShape", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("ConstantOfShape", "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }
    const ge::Tensor valueTensor(tensorDesc, data, size);
    op_dest.SetAttr("value", valueTensor);
    op_dest.SetAttr("name", GetOpName(op_src));
    return SUCCESS;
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
    std::vector<std::pair<Operator, std::vector<size_t>>> output_indexs;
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
