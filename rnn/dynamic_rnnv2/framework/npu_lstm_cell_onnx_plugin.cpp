/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file npu_lstm_plugin.cc
 * \brief onnx plugin for custom operator npu_lstm
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "rnn/dynamic_rnnv2/op_graph/dynamic_rnnv2_proto.h"

namespace {
const int OUTPUT_SIZE = 8;
}
namespace domi {
using json = nlohmann::json;
const int kTypeInt = 2;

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
                for (const json& attr : attrs["attribute"]) {
                    // 迁移前判据：name 命中 + type==INT + i==0 才置 false（只复位不回置，无 break）；
                    // i 键缺省（proto3 省略零值）按 0 读取，命中 ==0
                    if (attr.value("name", "") == "hasBias" && attr.value("type", 0) == kTypeInt &&
                        attr.value("i", static_cast<int64_t>(0)) == 0) {
                        flag_bias = false;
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
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("original_type", "npu::1::NPULstmCell");

    // 迁移前 node->input_size()：ByOperator 路径下 GE 将节点输入名挂在 op_src 的 "input" 列表属性上，
    // 优先按其长度取值；未挂载该属性（如 UT 直接构造的算子）时回退 op_src.GetInputsSize()，语义一致
    int input_size = GetOnnxNodeInputSize(op_src);
    if (input_size == 0) {
        input_size = static_cast<int>(op_src.GetInputsSize());
    }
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
