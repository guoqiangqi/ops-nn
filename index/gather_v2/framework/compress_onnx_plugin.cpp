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
 * \file compress_plugin.cpp
 * \brief
 */
#include <cstdint>
#include <string>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "index/gather_v2/op_graph/gather_v2_proto.h"

using namespace ge;
namespace domi {
using json = nlohmann::json;

// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
static constexpr int32_t ATTR_TYPE_INT = 2;

// 解耦 protobuf 后内联原 onnx_common.h 中的 CreateScalar，供 parseParamsCompress 构造 axis 标量张量
template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    std::vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}

static Status parseParamsCompress(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int input = 3;
    int output = 1;
    op_dest.SetAttr("original_type", "ai.onnx::11::Compress");
    op_dest.DynamicInputRegister("x", input);
    op_dest.DynamicOutputRegister("y", output);
    int32_t axis_val = 0;
    int32_t need_flatten = 1;

    // 解耦 protobuf：属性改由 op_src 的 "attribute" JSON 字符串解析
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 迁移前逐条扫描属性、无 break：同名 axis 属性后出现者覆盖先出现者
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    // 迁移前的 attr.type() 校验：type 与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "axis" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化会省略值为 0 的 "i" 字段，此时属性取 0，不回落默认值
                        axis_val = static_cast<int32_t>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                        need_flatten = 0;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "parse attribute json failed: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception when parsing attribute json.");
            return FAILED;
        }
    }

    ge::Tensor scalar_axis = CreateScalar(axis_val, DT_INT32);

    op_dest.SetAttr("need_flatten", need_flatten);
    op_dest.SetAttr("axis_value", scalar_axis);
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));
    return SUCCESS;
}

static Status ParseOpToGraphCompress(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0 = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    auto data1 = op::Data((ori_name + "_data1").c_str()).set_attr_index(1);

    int need_flatten = 0;
    if (op.GetAttr("need_flatten", need_flatten) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get the switch of whether inserting flatten from op failed");
        return FAILED;
    }

    ge::Tensor const_value;
    if (op.GetAttr("axis_value", const_value) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get const_value from op failed");
        return FAILED;
    }

    auto const_op = op::Const((ori_name + "_axis_data").c_str()).set_attr_value(const_value);

    ge::Operator compress;
    auto where = op::Where((ori_name + "_compress_condition").c_str()).set_input_x(data1);

    ge::Operator::OpListInt axis = {1};
    auto squeeze_where = op::Squeeze((ori_name + "_squeeze_where").c_str()).set_input_x(where).set_attr_axis(axis);

    if (need_flatten) {
        auto flatten = op::Flatten((ori_name + "_compress_flatten").c_str()).set_input_x(data0).set_attr_axis(0);
        auto squeeze = op::Squeeze((ori_name + "_squeeze").c_str()).set_input_x(flatten).set_attr_axis(0);
        compress = op::GatherV2((ori_name + "_compress").c_str())
                       .set_input_x(squeeze)
                       .set_input_indices(squeeze_where)
                       .set_input_axis(const_op);
    } else {
        compress = op::GatherV2((ori_name + "_compress").c_str())
                       .set_input_x(data0)
                       .set_input_indices(squeeze_where)
                       .set_input_axis(const_op);
    }

    std::vector<ge::Operator> inputs = {data0, data1, const_op};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
    output_indexs.emplace_back(compress, std::vector<size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::Compress"), ge::AscendString("ai.onnx::10::Compress"),
                   ge::AscendString("ai.onnx::11::Compress"), ge::AscendString("ai.onnx::12::Compress"),
                   ge::AscendString("ai.onnx::13::Compress"), ge::AscendString("ai.onnx::14::Compress"),
                   ge::AscendString("ai.onnx::15::Compress"), ge::AscendString("ai.onnx::16::Compress"),
                   ge::AscendString("ai.onnx::17::Compress"), ge::AscendString("ai.onnx::18::Compress")})
    .ParseParamsByOperatorFn(parseParamsCompress)
    .ParseOpToGraphFn(ParseOpToGraphCompress)
    .ImplyType(ImplyType::TVM);
} // namespace domi
