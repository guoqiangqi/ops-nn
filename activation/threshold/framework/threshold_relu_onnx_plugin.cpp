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
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "activation/threshold/op_graph/threshold_relu_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using json = nlohmann::json;

static Status ParseParamsThresholdedRelu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float alpha = 1.0;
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
                    // 对 alpha 无 type 校验、无 break：任何 name=="alpha" 的属性都参与解析，
                    // 同名属性重复出现时后出现者生效。
                    if (attr.value("name", "") == "alpha") {
                        if (attr.contains("f")) {
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，
                            // 此时 alpha 实际值为 0，不能用默认值 1.0 兜底。
                            alpha = 0.0f;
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

    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
    op_dest.SetAttr("alpha", alpha);
    op_dest.SetAttr("original_type", "ai.onnx::11::ThresholdedRelu");

    op_dest.DynamicInputRegister("x", 1);
    op_dest.DynamicOutputRegister("y", 1);

    return SUCCESS;
}

static Status ParseOpToThresholdedRelu(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    float alpha = 1.0f;
    op.GetAttr("alpha", alpha);
    auto data = op::Data((ori_name + "_data1").c_str()).set_attr_index(0);
    auto identity_op = op::Identity((ori_name + "_identity").c_str()).set_input_x(data);
    auto threshold_op = op::Threshold((ori_name + "_threshold").c_str())
                            .set_input_x(identity_op)
                            .set_attr_threshold(alpha);
    auto mul_op = op::Mul((ori_name + "_mul").c_str()).set_input_x1(identity_op).set_input_x2(threshold_op);
    std::vector<ge::Operator> inputs{data};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
    output_indexs.emplace_back(mul_op, std::vector<size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::10::ThresholdedRelu"), ge::AscendString("ai.onnx::11::ThresholdedRelu"),
                   ge::AscendString("ai.onnx::12::ThresholdedRelu"), ge::AscendString("ai.onnx::13::ThresholdedRelu"),
                   ge::AscendString("ai.onnx::14::ThresholdedRelu"), ge::AscendString("ai.onnx::15::ThresholdedRelu"),
                   ge::AscendString("ai.onnx::16::ThresholdedRelu"), ge::AscendString("ai.onnx::17::ThresholdedRelu"),
                   ge::AscendString("ai.onnx::18::ThresholdedRelu")})
    .ParseParamsByOperatorFn(ParseParamsThresholdedRelu)
    .ParseOpToGraphFn(ParseOpToThresholdedRelu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
