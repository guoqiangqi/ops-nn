/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "op_nn_proto_extend.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {
using json = nlohmann::json;
const int kTypeTensor = 4;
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

// JSON 张量表示（与任务包 UT 一致）："t" 对象内含 TensorProto 同名字段：
// data_type / raw_data（字符串）/ float_data / int32_data / int64_data / double_data（数值数组）。
// typed data 的存储由调用方持有，保证 Tensor 构造（拷贝数据）前指针有效。
// GE 侧 Pb2Json 将 bytes 字段序列化为转义 ASCII 文本（不可打印字节 → \NNN 三位八进制，
// \n \r \t \f \v \b \a \" \' \\ 命名转义，可打印字节直通），与 protobuf CEscape 同族；
// raw_data 须按该约定还原为原始字节，等价于迁移前 attr.t().raw_data() 直接透传字节。
static std::string UnescapeRawData(const std::string& escaped)
{
    std::string out;
    out.reserve(escaped.size());
    for (size_t i = 0; i < escaped.size(); ++i) {
        const char c = escaped[i];
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i + 1 >= escaped.size()) {
            out.push_back(c); // 尾部孤立反斜杠：按字面保留
            break;
        }
        const char n = escaped[i + 1];
        switch (n) {
            case '\\':
                out.push_back('\\');
                i += 1;
                break;
            case '"':
                out.push_back('"');
                i += 1;
                break;
            case '\'':
                out.push_back('\'');
                i += 1;
                break;
            case 'n':
                out.push_back('\n');
                i += 1;
                break;
            case 'r':
                out.push_back('\r');
                i += 1;
                break;
            case 't':
                out.push_back('\t');
                i += 1;
                break;
            case 'f':
                out.push_back('\f');
                i += 1;
                break;
            case 'v':
                out.push_back('\v');
                i += 1;
                break;
            case 'b':
                out.push_back('\b');
                i += 1;
                break;
            case 'a':
                out.push_back('\a');
                i += 1;
                break;
            default:
                if (n >= '0' && n <= '7' && i + 3 < escaped.size() && escaped[i + 2] >= '0' && escaped[i + 2] <= '7' &&
                    escaped[i + 3] >= '0' && escaped[i + 3] <= '7') {
                    out.push_back(
                        static_cast<char>((n - '0') * 64 + (escaped[i + 2] - '0') * 8 + (escaped[i + 3] - '0')));
                    i += 3;
                } else {
                    // 未知转义：按字面保留两个字符
                    out.push_back(c);
                    out.push_back(n);
                    i += 1;
                }
                break;
        }
    }
    return out;
}

static uint8_t* ParseTensorValue(const json& tp, std::vector<float>& float_data, std::vector<int32_t>& int32_data,
                                 std::vector<int64_t>& int64_data, std::vector<double>& double_data)
{
    uint8_t* data = nullptr;
    const int64_t data_type = tp.value("data_type", static_cast<int64_t>(0));
    OP_LOGD("ConstantOfShape", "Datatype[%d.]", static_cast<int>(data_type));
    switch (data_type) {
        case OnnxDataType::INT_64:
            int64_data = tp.value("int64_data", std::vector<int64_t>{});
            data = int64_data.empty() ? nullptr : reinterpret_cast<uint8_t*>(int64_data.data());
            break;
        case OnnxDataType::INT_32:
            int32_data = tp.value("int32_data", std::vector<int32_t>{});
            data = int32_data.empty() ? nullptr : reinterpret_cast<uint8_t*>(int32_data.data());
            break;
        case OnnxDataType::FLOAT:
            float_data = tp.value("float_data", std::vector<float>{});
            data = float_data.empty() ? nullptr : reinterpret_cast<uint8_t*>(float_data.data());
            break;
        case OnnxDataType::DOUBLE:
            double_data = tp.value("double_data", std::vector<double>{});
            data = double_data.empty() ? nullptr : reinterpret_cast<uint8_t*>(double_data.data());
            break;
        default:
            OP_LOGE("ConstantOfShape", "Datatype[%d] don't support.", static_cast<int>(data_type));
    }
    return data;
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
    std::vector<float> float_data;
    std::vector<int32_t> int32_data;
    std::vector<int64_t> int64_data;
    std::vector<double> double_data;
    std::string raw_data;
    std::string raw_data_decoded;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    if (attr.value("name", "") == "value" && attr.value("type", 0) == kTypeTensor) {
                        // "t" 键缺省等价迁移前空 TensorProto（各字段取 proto3 零值）
                        const json tp = attr.value("t", json::object());
                        raw_data = tp.value("raw_data", std::string(""));
                        if (!raw_data.empty()) {
                            raw_data_decoded = UnescapeRawData(raw_data);
                            data = reinterpret_cast<uint8_t*>(const_cast<char*>(raw_data_decoded.c_str()));
                        } else {
                            data = ParseTensorValue(tp, float_data, int32_data, int64_data, double_data);
                            if (data == nullptr) {
                                // 无载荷（不支持 dtype / typed data 缺失）时以默认 0 值存储兜底，
                                // 保证张量字节数仍由 data_type 决定（GE Tensor 对空指针数据会将 size 归零）
                                data = reinterpret_cast<uint8_t*>(data_dim.data());
                            }
                        }
                        DataType datatype0 = GetGeDataType(
                            static_cast<int32_t>(tp.value("data_type", static_cast<int64_t>(0))));
                        const int data_type_size = GetSizeByDataType(datatype0);
                        // 未定义类型 GetSizeByDataType 返回 -1，size_t 下溢会得到非法超大字节数，按 0 处理
                        size = data_type_size > 0 ? static_cast<size_t>(data_type_size) : 0UL;
                        tensorDesc.SetDataType(datatype0);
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
