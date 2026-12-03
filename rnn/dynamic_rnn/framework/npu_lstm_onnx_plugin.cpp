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
#include "rnn/dynamic_rnn/op_graph/dynamic_rnn_proto.h"
#include "nn_onnx_plugin_util.h"

namespace {
const int OUTPUT_SIZE = 8;
// 对应 ONNX AttributeProto 的 type 枚举值
const int32_t ATTR_TYPE_INT = 2;
} // namespace

namespace domi {
using json = nlohmann::json;

static Status ParseParamsNpuLSTM(const ge::Operator& op_src, ge::Operator& op_dest)
{
    std::string direction = "UNIDIRECTIONAL";
    std::string gate_order = "ifjo";
    bool train = false;
    bool flag_seq = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 与算子声明不符时按缺失处理，保持默认值
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    // 三个分支均为"仅 i()==1 才置位"，i != 1（含 "i" 键缺省读 0）不改变已有值：
                    // 同名属性重复出现时先出现的 i==1 生效，后者不会复位
                    if (attr_name == "direction" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化 attr 时会省略值为 0 的 "i" 字段，此时实际取值为 0
                        if ((attr.contains("i") ? attr["i"].get<int64_t>() : 0) == 1) {
                            direction = "REDIRECTIONAL";
                        }
                    }
                    if (attr_name == "flagSeq" && attr_type == ATTR_TYPE_INT) {
                        if ((attr.contains("i") ? attr["i"].get<int64_t>() : 0) == 1) {
                            flag_seq = true;
                        }
                    }
                    if (attr_name == "train" && attr_type == ATTR_TYPE_INT) {
                        if ((attr.contains("i") ? attr["i"].get<int64_t>() : 0) == 1) {
                            train = true;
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
    op_dest.SetAttr("flag_seq", flag_seq);
    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
    op_dest.SetAttr("original_type", "npu::1::NPULstm");

    // 优先读 ONNX 声明的输入个数（input 属性列表），取不到时回退描述符计数
    auto input_size = static_cast<int>(GetOnnxInputCount(op_src));
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", OUTPUT_SIZE);

    return SUCCESS;
}

static Status GetNpuLSTMAttrs(const ge::Operator& op, std::string& ori_name, std::string& direction,
                              std::string& gate_order, bool& train, bool& flag_seq)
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
    if (op.GetAttr("flag_seq", flag_seq) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get flag_seq from op failed.");
        return FAILED;
    }
    return SUCCESS;
}

static Status SetNpuLSTMGraphIO(ge::Graph& graph, const ge::op::DynamicRNN& dynamic_rnn,
                                const std::vector<ge::Operator>& inputs)
{
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexes;
    for (size_t i = 0; i < OUTPUT_SIZE; i++) {
        output_indexes.emplace_back(dynamic_rnn, std::vector<size_t>{i});
    }
    graph.SetInputs(inputs).SetOutputs(output_indexes);
    return SUCCESS;
}

static Status ParseOpToGraphNpuLSTM(const ge::Operator& op, ge::Graph& graph)
{
    std::string ori_name, direction, gate_order;
    bool train, flag_seq;
    if (GetNpuLSTMAttrs(op, ori_name, direction, gate_order, train, flag_seq) != SUCCESS) {
        return FAILED;
    }

    auto data_x = ge::op::Data((ori_name + "_x").c_str()).set_attr_index(0);
    auto data_weight = ge::op::Data((ori_name + "_weight").c_str()).set_attr_index(1);
    auto data_bias = ge::op::Data((ori_name + "_bias").c_str()).set_attr_index(2);
    auto data_seq_length = ge::op::Data((ori_name + "_seq_length").c_str()).set_attr_index(3);
    auto data_h = ge::op::Data((ori_name + "_h").c_str()).set_attr_index(4);
    auto data_c = ge::op::Data((ori_name + "_c").c_str()).set_attr_index(5);
    auto dynamic_rnn = ge::op::DynamicRNN((ori_name + "_DynamicRnn").c_str());
    if (flag_seq == true) {
        dynamic_rnn.set_input_x(data_x)
            .set_input_w(data_weight)
            .set_input_b(data_bias)
            .set_input_seq_length(data_seq_length)
            .set_input_init_h(data_h)
            .set_input_init_c(data_c)
            .set_attr_direction(direction)
            .set_attr_gate_order(gate_order)
            .set_attr_is_training(train);
    } else {
        auto identity = ge::op::Identity((ori_name + "_identity").c_str()).set_input_x(data_seq_length);
        dynamic_rnn.set_input_x(data_x)
            .set_input_w(data_weight)
            .set_input_b(data_bias)
            .set_input_init_h(data_h)
            .set_input_init_c(data_c)
            .set_attr_direction(direction)
            .set_attr_gate_order(gate_order)
            .set_attr_is_training(train);
    }

    std::vector<ge::Operator> inputs{data_x, data_weight, data_bias, data_seq_length, data_h, data_c};
    return SetNpuLSTMGraphIO(graph, dynamic_rnn, inputs);
}

// register npu_lstm op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPULstm"), ge::AscendString("ai.onnx::11::NPULstm"),
                   ge::AscendString("ai.onnx::12::NPULstm"), ge::AscendString("ai.onnx::13::NPULstm"),
                   ge::AscendString("ai.onnx::14::NPULstm"), ge::AscendString("ai.onnx::15::NPULstm"),
                   ge::AscendString("ai.onnx::16::NPULstm"), ge::AscendString("ai.onnx::17::NPULstm"),
                   ge::AscendString("ai.onnx::18::NPULstm")})
    .ParseParamsByOperatorFn(ParseParamsNpuLSTM)
    .ParseOpToGraphFn(ParseOpToGraphNpuLSTM)
    .ImplyType(ImplyType::TVM);
} // namespace domi
