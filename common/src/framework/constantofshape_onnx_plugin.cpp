/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "op_nn_proto_extend.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {
using json = nlohmann::json;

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

// 从 JSON "t" 对象提取张量数据指针到 out_buf；迁移前 ParseTensorValue 等价
static uint8_t* ParseTensorValueFromJson(const json& t, std::vector<uint8_t>& out_buf)
{
    int64_t data_type = t.value("data_type", 0);
    if (data_type == INT_64) {
        if (t.contains("int64_data") && t["int64_data"].is_array()) {
            std::vector<int64_t> vals;
            for (const auto& v : t["int64_data"]) {
                vals.push_back(v.get<int64_t>());
            }
            out_buf.assign(reinterpret_cast<uint8_t*>(vals.data()),
                           reinterpret_cast<uint8_t*>(vals.data()) + vals.size() * sizeof(int64_t));
            return out_buf.data();
        }
    } else if (data_type == INT_32) {
        if (t.contains("int32_data") && t["int32_data"].is_array()) {
            std::vector<int32_t> vals;
            for (const auto& v : t["int32_data"]) {
                vals.push_back(v.get<int32_t>());
            }
            out_buf.assign(reinterpret_cast<uint8_t*>(vals.data()),
                           reinterpret_cast<uint8_t*>(vals.data()) + vals.size() * sizeof(int32_t));
            return out_buf.data();
        }
    } else if (data_type == FLOAT) {
        if (t.contains("float_data") && t["float_data"].is_array()) {
            std::vector<float> vals;
            for (const auto& v : t["float_data"]) {
                vals.push_back(v.get<float>());
            }
            out_buf.assign(reinterpret_cast<uint8_t*>(vals.data()),
                           reinterpret_cast<uint8_t*>(vals.data()) + vals.size() * sizeof(float));
            return out_buf.data();
        }
    } else if (data_type == DOUBLE) {
        if (t.contains("double_data") && t["double_data"].is_array()) {
            std::vector<double> vals;
            for (const auto& v : t["double_data"]) {
                vals.push_back(v.get<double>());
            }
            out_buf.assign(reinterpret_cast<uint8_t*>(vals.data()),
                           reinterpret_cast<uint8_t*>(vals.data()) + vals.size() * sizeof(double));
            return out_buf.data();
        }
    } else {
        OP_LOGE("ConstantOfShape", "Datatype[%ld] don't support.", static_cast<int64_t>(data_type));
    }
    return nullptr;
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
    vector<int64_t> dims = {};
    ge::Shape shape(dims);
    tensorDesc.SetShape(shape);
    tensorDesc.SetDataType(DT_FLOAT);
    tensorDesc.SetFormat(ge::FORMAT_NCHW);
    tensorDesc.SetOriginShape(shape);
    tensorDesc.SetOriginFormat(ge::FORMAT_NCHW);
    size_t size = sizeof(float);
    vector<float> data_dim = {0};
    uint8_t* data = reinterpret_cast<uint8_t*>(data_dim.data());
    std::vector<uint8_t> tensor_buf;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (attr.value("name", "") == "value" && attr.value("type", 0) == 4) {
                        if (attr.contains("t") && attr["t"].is_object()) {
                            const json& t = attr["t"];
                            if (t.contains("raw_data") && t["raw_data"].is_string() &&
                                !t["raw_data"].get<std::string>().empty()) {
                                std::string raw = t["raw_data"].get<std::string>();
                                tensor_buf.assign(raw.begin(), raw.end());
                                data = tensor_buf.data();
                            } else {
                                data = ParseTensorValueFromJson(t, tensor_buf);
                            }
                            int32_t data_type = static_cast<int32_t>(t.value("data_type", 0));
                            DataType datatype0 = GetGeDataType(data_type);
                            size = GetSizeByDataType(datatype0);
                            tensorDesc.SetDataType(datatype0);
                        } else {
                            // "t" 键缺省：等价空 TensorProto，data_type=0 → DT_UNDEFINED
                            DataType datatype0 = GetGeDataType(0);
                            size = GetSizeByDataType(datatype0);
                            tensorDesc.SetDataType(datatype0);
                            data = nullptr;
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("ConstantOfShape", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("ConstantOfShape", "get unknown exception, please check compile info json.");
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
