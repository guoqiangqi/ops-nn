/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
// 仅提供拆图所需的 op::AxpyWithSoftmaxAndDropOutDoMask（本仓无对应 *_proto.h），不涉及 protobuf
#include "op_nn_proto_extend.h"
#include "nn_onnx_plugin_util.h"

namespace domi {
using ge::Operator;
using json = nlohmann::json;

namespace {
// 对应 ONNX AttributeProto 的 type 枚举值
constexpr int32_t ATTR_TYPE_FLOAT = 1;
constexpr int32_t ATTR_TYPE_INT = 2;
} // namespace

static Status ParseParamsNpuDropoutWithAddSoftmax(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 输入/输出个数读取 op_src 已挂载的动态个数
    const int input_size = static_cast<int>(GetOnnxInputCount(op_src));
    const int output_size = static_cast<int>(GetOnnxOutputCount(op_src));
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", output_size);

    int required_attr_num = 0;
    float alpha = 0;
    int dim = -1;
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
                    // 属性 type 与算子声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    // 保持 if/else-if 结构：alpha 计数 FLOAT 类型的出现次数，dim 无计数、后出现者生效
                    if (attr_name == "alpha" && attr_type == ATTR_TYPE_FLOAT) {
                        required_attr_num++;
                        // 浮点属性以字符串承载；"f" 键缺省（proto3 省略值为 0 的标量）时取 0.0，
                        // alpha 无默认值可回落
                        if (attr.contains("f")) {
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            alpha = 0.0f;
                        }
                    } else if (attr_name == "dim" && attr_type == ATTR_TYPE_INT) {
                        // 属性在而 "i" 键缺省时取值为 0（attr.i() 语义等价），不回落默认值 -1
                        dim = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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
    if (required_attr_num != 1) {
        OP_LOGE(GetOpName(op_dest).c_str(), "attr alpha is required.");
        return FAILED;
    }

    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
    op_dest.SetAttr("alpha", alpha);
    op_dest.SetAttr("dim", dim);
    op_dest.SetAttr("original_type", "npu::1::NPUDropoutWithAddSoftmax");
    return SUCCESS;
}

static Status ParseOpToGraphNpuDropoutWithAddSoftmax(const ge::Operator& op, ge::Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0 = ge::op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    auto data1 = ge::op::Data((ori_name + "_data1").c_str()).set_attr_index(1);

    float alpha = 0;
    if (op.GetAttr("alpha", alpha) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get alpha from op failed");
        return FAILED;
    }
    int dim = -1;
    if (op.GetAttr("dim", dim) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get dim from op failed");
        return FAILED;
    }

    auto identity_data0_op = ge::op::Identity((ori_name + "_Identity_data0").c_str()).set_input_x(data0);
    auto identity_data1_op = ge::op::Identity((ori_name + "_Identity_data1").c_str()).set_input_x(data1);

    // output[0] mask dtype shoule be uint8.
    auto oneslike_op = ge::op::OnesLike((ori_name + "_OnesLike").c_str()).set_input_x(identity_data0_op);
    auto oneslike_cast_op = ge::op::Cast((ori_name + "_Cast_oneslike").c_str())
                                .set_input_x(oneslike_op)
                                .set_attr_dst_type(4);

    // opType[AxpyWithSoftmaxAndDropOutDoMask] only supports fp16.
    auto data0_cast_op = ge::op::Cast((ori_name + "_Cast_data0").c_str())
                             .set_input_x(identity_data0_op)
                             .set_attr_dst_type(1);
    auto data1_cast_op = ge::op::Cast((ori_name + "_Cast_data1").c_str())
                             .set_input_x(identity_data1_op)
                             .set_attr_dst_type(1);

    // retain = 1 is applied for inferencing.
    float retain = 1;
    auto AxpyWithSoftmaxAndDropOutDoMask = ge::op::AxpyWithSoftmaxAndDropOutDoMask(
                                               (ori_name + "_AxpyWithSoftmaxAndDropOutDoMask").c_str())
                                               .set_input_x1(data1_cast_op)
                                               .set_input_x2(data0_cast_op)
                                               .set_input_mask(oneslike_cast_op)
                                               .set_attr_alpha(alpha)
                                               .set_attr_input_keep_prob(retain)
                                               .set_attr_axis({dim});

    std::vector<ge::Operator> inputs{data0, data1};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> outputs;
    outputs.emplace_back(oneslike_cast_op, std::vector<std::size_t>{0});
    outputs.emplace_back(AxpyWithSoftmaxAndDropOutDoMask, std::vector<std::size_t>{0});
    outputs.emplace_back(AxpyWithSoftmaxAndDropOutDoMask, std::vector<std::size_t>{1});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

// register npu_dropout_with_add_softmax op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::11::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::12::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::13::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::14::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::15::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::16::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::17::NPUDropoutWithAddSoftmax"),
                   ge::AscendString("ai.onnx::18::NPUDropoutWithAddSoftmax")})
    .ParseParamsByOperatorFn(ParseParamsNpuDropoutWithAddSoftmax)
    .ParseOpToGraphFn(ParseOpToGraphNpuDropoutWithAddSoftmax)
    .ImplyType(ImplyType::TVM);
} // namespace domi
