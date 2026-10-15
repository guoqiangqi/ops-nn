/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_lstm_plugin.cc
 * \brief onnx plugin for custom operator npu_lstm
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "rnn/dynamic_rnnv2/op_graph/dynamic_rnnv2_proto.h"
#include "nn_onnx_plugin_util.h"

namespace {
const int OUTPUT_SIZE = 8;
// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
const int32_t ATTR_TYPE_INT = 2;
} // namespace

namespace domi {
using json = nlohmann::json;

// 解耦 protobuf 后内联原 onnx_common.h 中的 Vec2Tensor，供 ParseOpToGraphNpuLSTMCell 构造 axis 常量
template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
    return tensor;
}

static Status ParseParamsNpuLSTMCell(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::string direction = "UNIDIRECTIONAL";
    std::string gate_order = "ifco";
    bool train = false;
    bool flag_bias = true;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 与声明不符时按缺失处理（迁移前 type() != INT 的属性不参与判定）
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    // 迁移前无 break，逐条扫描：任一 hasBias==0 即置 false，其后出现的非零值不再回置 true
                    if (attr_name == "hasBias" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化 attr 时会省略值为 0 的 "i" 字段，此时实际取值为 0
                        const int64_t has_bias = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                        if (has_bias == 0) {
                            flag_bias = false;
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

    op_dest.SetAttr("direction", direction);
    op_dest.SetAttr("gate_order", gate_order);
    op_dest.SetAttr("is_training", train);
    op_dest.SetAttr("flag_bias", flag_bias);
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("original_type", "npu::1::NPULstmCell");

    // 迁移前取 node->input_size()，解耦后优先读 ONNX 声明的输入个数（input 属性列表），取不到时回退描述符计数
    auto input_size = static_cast<int>(GetOnnxInputCount(op_src));
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", OUTPUT_SIZE);

    return SUCCESS;
}

static Status GetNpuLSTMCellAttrs(const ge::Operator& op, std::string& ori_name, std::string& direction,
                                  std::string& gate_order, bool& train, bool& flag_bias)
{
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }
    if (op.GetAttr("direction", direction) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get direction from op failed.");
        return FAILED;
    }
    if (op.GetAttr("gate_order", gate_order) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get gate_order from op failed.");
        return FAILED;
    }
    if (op.GetAttr("is_training", train) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get is_training from op failed.");
        return FAILED;
    }
    if (op.GetAttr("flag_bias", flag_bias) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get flag_bias from op failed.");
        return FAILED;
    }
    return SUCCESS;
}

static Status SetNpuLSTMCellGraphIO(ge::Graph& graph, const ge::op::DynamicRNNV2& dynamic_rnn_v2,
                                    const std::vector<ge::Operator>& inputs)
{
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexes;
    for (size_t i = 0; i < OUTPUT_SIZE; i++) {
        output_indexes.emplace_back(dynamic_rnn_v2, std::vector<size_t>{i});
    }
    graph.SetInputs(inputs).SetOutputs(output_indexes);
    return SUCCESS;
}

static Status ParseOpToGraphNpuLSTMCell(const ge::Operator& op, ge::Graph& graph)
{
    std::string ori_name, direction, gate_order;
    bool train, flag_bias;
    if (GetNpuLSTMCellAttrs(op, ori_name, direction, gate_order, train, flag_bias) != SUCCESS) {
        return FAILED;
    }

    auto data_x = ge::op::Data((ori_name + "_x").c_str()).set_attr_index(0);
    auto data_weight_input = ge::op::Data((ori_name + "_weight_input").c_str()).set_attr_index(1);
    auto data_weight_hidden = ge::op::Data((ori_name + "_weight_hidden").c_str()).set_attr_index(2);
    auto data_h = ge::op::Data((ori_name + "_h").c_str()).set_attr_index(3);
    auto data_c = ge::op::Data((ori_name + "_c").c_str()).set_attr_index(4);
    auto data_bias_input = ge::op::Data((ori_name + "_bias_input").c_str()).set_attr_index(5);
    auto data_bias_hidden = ge::op::Data((ori_name + "_bias_hidden").c_str()).set_attr_index(6);

    auto dynamic_rnn_v2 = ge::op::DynamicRNNV2((ori_name + "_DynamicRNNV2").c_str());
    auto add_op = ge::op::Add((ori_name + "_Bias_Add").c_str());

    std::vector<int32_t> axis = {0};
    auto tensor_zero = Vec2Tensor(axis, {1}, ge::DT_INT32);
    auto const_zero = ge::op::Const((ori_name + "_Const_zero").c_str()).set_attr_value(tensor_zero);
    auto expand_x_op = ge::op::ExpandDims((ori_name + "_ExpandDims_x").c_str());
    auto expand_h_op = ge::op::ExpandDims((ori_name + "_ExpandDims_h").c_str());
    auto expand_c_op = ge::op::ExpandDims((ori_name + "_ExpandDims_c").c_str());

    expand_x_op.set_input_x(data_x).set_input_axis(const_zero);
    expand_h_op.set_input_x(data_h).set_input_axis(const_zero);
    expand_c_op.set_input_x(data_c).set_input_axis(const_zero);

    dynamic_rnn_v2.set_input_x(expand_x_op)
        .set_input_weight_input(data_weight_input)
        .set_input_weight_hidden(data_weight_hidden)
        .set_input_init_h(expand_h_op)
        .set_input_init_c(expand_c_op)
        .set_attr_direction(direction)
        .set_attr_gate_order(gate_order)
        .set_attr_is_training(train);

    if (flag_bias) {
        add_op.set_input_x1(data_bias_input).set_input_x2(data_bias_hidden);
        dynamic_rnn_v2.set_input_b(add_op);
    } else {
        auto identity_bi = ge::op::Identity((ori_name + "_identity_bi").c_str()).set_input_x(data_bias_input);
        auto identity_bh = ge::op::Identity((ori_name + "_identity_bh").c_str()).set_input_x(data_bias_hidden);
    }

    std::vector<ge::Operator> inputs{data_x, data_weight_input, data_weight_hidden, data_h,
                                     data_c, data_bias_input,   data_bias_hidden};
    return SetNpuLSTMCellGraphIO(graph, dynamic_rnn_v2, inputs);
}

// register npu_lstm op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPULstmCell"), ge::AscendString("ai.onnx::11::NPULstmCell"),
                   ge::AscendString("ai.onnx::12::NPULstmCell"), ge::AscendString("ai.onnx::13::NPULstmCell"),
                   ge::AscendString("ai.onnx::14::NPULstmCell"), ge::AscendString("ai.onnx::15::NPULstmCell"),
                   ge::AscendString("ai.onnx::16::NPULstmCell"), ge::AscendString("ai.onnx::17::NPULstmCell"),
                   ge::AscendString("ai.onnx::18::NPULstmCell")})
    .ParseParamsByOperatorFn(ParseParamsNpuLSTMCell)
    .ParseOpToGraphFn(ParseOpToGraphNpuLSTMCell)
    .ImplyType(ImplyType::TVM);
} // namespace domi
