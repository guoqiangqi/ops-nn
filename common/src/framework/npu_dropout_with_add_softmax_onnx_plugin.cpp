/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "op_nn_proto_extend.h"

namespace domi {
using json = nlohmann::json;
const int kTypeFloat = 1;
const int kTypeInt = 2;

static Status ParseParamsNpuDropoutWithAddSoftmax(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int input_size = GetOnnxNodeInputSize(op_src);
    if (input_size == 0) {
        // "input" 列表属性未挂载（本地/UT 场景以 DynamicInputRegister 模拟）时，退化为动态输入个数
        input_size = static_cast<int>(op_src.GetInputsSize());
    }
    int output_size = GetOnnxNodeOutputSize(op_src);
    if (output_size == 0) {
        // "output" 列表属性未挂载（本地/UT 场景以 DynamicOutputRegister 模拟）时，退化为动态输出个数
        output_size = static_cast<int>(op_src.GetOutputsSize());
    }
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", output_size);

    int required_attr_num = 0;
    float alpha = 0;
    int dim = -1;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    if (attr.value("name", "") == "alpha" && attr.value("type", 0) == kTypeFloat) {
                        if (attr.contains("f")) {
                            // float type in json has accuracy loss, so we use string type to store it
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时 alpha 实际值为 0
                            alpha = 0.0f;
                        }
                        required_attr_num++;
                    } else if (attr.value("name", "") == "dim" && attr.value("type", 0) == kTypeInt) {
                        dim = attr.value("i", static_cast<int64_t>(0));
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

    op_dest.SetAttr("name", GetOpName(op_src));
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
