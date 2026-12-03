/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "nn_onnx_plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/types.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"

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

static const int32_t ATTR_TYPE_TENSOR = 4;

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

// TensorProto 的 typed 数据由本地容器持有，
// ge::Tensor 构造时按字节数拷贝数据，容器生命周期覆盖该构造即可。
struct TensorProtoData {
    vector<int64_t> int64_data;
    vector<int32_t> int32_data;
    vector<float> float_data;
    vector<double> double_data;
};

template <typename T>
static void GetTypedData(const json& tp, const char* data_key, vector<T>& data)
{
    // 容器在属性循环中复用：本属性没有该字段时必须清空并释放容量，
    // 否则会读到上一条属性的数据，且 data() 仍指向旧缓冲导致长度判断失真
    data.clear();
    data.shrink_to_fit();
    if (tp.contains(data_key) && tp[data_key].is_array()) {
        data = tp[data_key].get<vector<T>>();
    }
}

// "t" 键缺省时等价于空 TensorProto：data_type 默认 0（DT_UNDEFINED）
static int32_t GetTensorDataType(const json& tp)
{
    if (tp.contains("data_type") && tp["data_type"].is_number()) {
        return tp["data_type"].get<int32_t>();
    }
    return static_cast<int32_t>(UNDEFINED);
}

static uint8_t* ParseTensorValue(const json& tp, TensorProtoData& tp_data)
{
    const uint8_t* data = nullptr;
    const int32_t data_type = GetTensorDataType(tp);
    OP_LOGD("ConstantOfShape", "Datatype[%d.]", data_type);
    switch (data_type) {
        case INT_64:
            GetTypedData(tp, "int64_data", tp_data.int64_data);
            data = reinterpret_cast<const uint8_t*>(tp_data.int64_data.data());
            break;
        case INT_32:
            GetTypedData(tp, "int32_data", tp_data.int32_data);
            data = reinterpret_cast<const uint8_t*>(tp_data.int32_data.data());
            break;
        case FLOAT:
            GetTypedData(tp, "float_data", tp_data.float_data);
            data = reinterpret_cast<const uint8_t*>(tp_data.float_data.data());
            break;
        case DOUBLE:
            GetTypedData(tp, "double_data", tp_data.double_data);
            data = reinterpret_cast<const uint8_t*>(tp_data.double_data.data());
            break;
        default:
            OP_LOGE("ConstantOfShape", "Datatype[%d] don't support.", data_type);
    }
    return const_cast<uint8_t*>(data);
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
    uint8_t* data = nullptr;
    vector<float> data_dim = {0};
    data = reinterpret_cast<uint8_t*>(data_dim.data());
    // typed 数据与 raw_data 由这里持有：data 指向的缓冲区必须活到下面 Tensor 构造完成
    TensorProtoData tp_data;
    std::string raw_data;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 逐条扫描全部属性、命中后不 break：同名属性重复出现时后出现者生效
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") != "value") {
                        continue;
                    }
                    const int32_t attr_type = (attr.contains("type") && attr["type"].is_number()) ?
                                                  attr["type"].get<int32_t>() :
                                                  0;
                    // 属性 type 与声明不符（非 TENSOR）时按缺失处理，保留初始 TensorDesc
                    if (attr_type != ATTR_TYPE_TENSOR) {
                        continue;
                    }
                    // "t" 键缺省时等价于空 TensorProto：data_type=0（DT_UNDEFINED）
                    const json tp = (attr.contains("t") && attr["t"].is_object()) ? attr["t"] : json::object();
                    if (tp.contains("raw_data") && tp["raw_data"].is_string() &&
                        (tp["raw_data"].get<std::string>().size() > 0U)) {
                        // "s"/"raw_data" 是 protobuf CEscape 转义文本，须还原成原始字节再当载荷
                        raw_data = UnescapeOnnxString(tp["raw_data"].get<std::string>());
                        data = reinterpret_cast<uint8_t*>(const_cast<char*>(raw_data.data()));
                    } else {
                        data = ParseTensorValue(tp, tp_data);
                    }
                    DataType datatype0 = GetGeDataType(GetTensorDataType(tp));
                    tensorDesc.SetDataType(datatype0);
                    // 值载荷字节数由 ParseTensorValue 的 switch 决定：只有 INT64/INT32/FLOAT/DOUBLE
                    // 给出有效数据指针（对应 8/4/4/8 字节）；其余 dtype（含 BF16）指针为空 → GetSize() 为 0
                    size = (data != nullptr && datatype0 != DT_UNDEFINED) ?
                               static_cast<size_t>(GetSizeByDataType(datatype0)) :
                               0U;
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }
    // data 指向本地容器：未命中属性时用默认 value（float 0，长度 4）；
    // 命中属性但 dtype 不受支持（如 BF16）时数据指针为空、长度 0，这里不再补齐，保持 GetSize() 语义
    const ge::Tensor valueTensor(tensorDesc, data, size);
    op_dest.SetAttr("value", valueTensor);
    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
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
