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
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"

using namespace ge;
namespace domi {
using json = nlohmann::json;

static const uint32_t INPUT_NUM = 2;
static const uint32_t OUTPUT_NUM = 1;

// onnx::AttributeProto::AttributeType::INTS
static const int64_t ATTR_TYPE_INTS = 7;

// 解耦 protobuf 后内联原 onnx_common.h 中的 Vec2Tensor
template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
    return tensor;
}

static Status ParseParamsInt8Transpose(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("x", INPUT_NUM);
    op_dest.DynamicOutputRegister("y", OUTPUT_NUM);
    op_dest.SetAttr("original_type", "ai.onnx::11::Int8Transpose");

    std::vector<int64_t> axes = {};
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前逐条扫描全部属性、无 break：仅 type 为 INTS(7) 的 "axes" 参与解析，
                // 同名属性重复出现时元素依次追加
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name != "axes") {
                        continue;
                    }
                    // 迁移前按 attr.type() == INTS 判定，type 缺省(0)/不符时按缺失处理
                    const int64_t attr_type = attr.contains("type") ? attr["type"].get<int64_t>() : 0;
                    if (attr_type != ATTR_TYPE_INTS) {
                        continue;
                    }
                    // GE 序列化空 ints 属性时会省略 "ints" 字段，此时等价于空列表
                    if (attr.contains("ints") && attr["ints"].is_array()) {
                        for (const json& value : attr["ints"]) {
                            axes.push_back(value.get<int64_t>());
                        }
                    }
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

    const int64_t num = static_cast<int64_t>(axes.size());
    std::vector<int64_t> dims = {num};
    ge::Tensor tensor = Vec2Tensor(axes, dims, ge::DT_INT64);
    op_dest.SetAttr("axes", tensor);
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));
    return SUCCESS;
}

static Status ParseOpToGraphInt8Transpose(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0 = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);

    ge::Tensor perm;
    if (op.GetAttr("axes", perm) != SUCCESS) {
        OP_LOGE("Int8Transpose", "get perm from op failed");
        return FAILED;
    }

    auto data1 = op::Const((ori_name + "_data1").c_str()).set_attr_value(perm);
    auto int8transpose = op::Transpose((ori_name + "_Transpose").c_str()).set_input_x(data0).set_input_perm(data1);

    std::vector<ge::Operator> inputs{data0, data1};
    std::vector<std::pair<ge::Operator, std::vector<size_t> > > outputs;
    outputs.emplace_back(int8transpose, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

// register int8transpose op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Int8Transpose"), ge::AscendString("ai.onnx::9::Int8Transpose"),
                   ge::AscendString("ai.onnx::10::Int8Transpose"), ge::AscendString("ai.onnx::11::Int8Transpose"),
                   ge::AscendString("ai.onnx::12::Int8Transpose"), ge::AscendString("ai.onnx::13::Int8Transpose"),
                   ge::AscendString("ai.onnx::14::Int8Transpose"), ge::AscendString("ai.onnx::15::Int8Transpose"),
                   ge::AscendString("ai.onnx::16::Int8Transpose")})
    .ParseParamsByOperatorFn(ParseParamsInt8Transpose)
    .ParseOpToGraphFn(ParseOpToGraphInt8Transpose)
    .ImplyType(ImplyType::TVM);
} // namespace domi
