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
#include "nlohmann/json.hpp"
#include "op_nn_proto_extend.h"
#include "norm/layer_norm/op_graph/layer_norm_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace {
constexpr int INPUT_NUM = 3;
constexpr int OUTPUT_NUM = 3;
constexpr int REQUIRED_INPUT_NUM = 2;
} // namespace

namespace domi {
using json = nlohmann::json;

static constexpr int ONNX_ATTR_FLOAT = 1;
static constexpr int ONNX_ATTR_INT = 2;

static Status ParseParamsLayerNormalization(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("input", INPUT_NUM);
    op_dest.DynamicOutputRegister("output", OUTPUT_NUM);

    op_dest.SetAttr("original_type", "ai.onnx::17::LayerNormalization");

    bool no_beta = false;
    int input_num = static_cast<int>(op_src.GetInputsSize());
    if (input_num == REQUIRED_INPUT_NUM) {
        no_beta = true;
    }

    int begin_norm_axis = -1;
    float epsilon = 0.00001f;
    int stash_type = 1;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    std::string attr_name = attr.value("name", "");
                    int64_t attr_type = attr.value("type", 0);
                    if (attr_name == "axis" && attr_type == ONNX_ATTR_INT) {
                        begin_norm_axis = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    }
                    if (attr_name == "epsilon" && attr_type == ONNX_ATTR_FLOAT) {
                        float val = 0.0f;
                        if (attr.contains("f")) {
                            std::string f_str = attr["f"];
                            if (!StrToFloat(f_str, val)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid epsilon value: %s", f_str.c_str());
                                return FAILED;
                            }
                        }
                        epsilon = val;
                    }
                    if (attr_name == "stash_type" && attr_type == ONNX_ATTR_INT) {
                        stash_type = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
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
    op_dest.SetAttr("begin_norm_axis", begin_norm_axis);
    op_dest.SetAttr("epsilon", epsilon);
    op_dest.SetAttr("stash_type", stash_type);

    op_dest.SetAttr("no_beta", no_beta);
    op_dest.SetAttr("name", GetOpName(op_src));

    return SUCCESS;
}

static Status ParseOpToGraphLayerNormalization(const Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    int begin_norm_axis = -1;
    if (op.GetAttr("begin_norm_axis", begin_norm_axis) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get begin_norm_axis from op failed.");
        return FAILED;
    }

    float epsilon = 0.00001f;
    if (op.GetAttr("epsilon", epsilon) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get epsilon from op failed.");
        return FAILED;
    }

    int stash_type = 1;
    if (op.GetAttr("stash_type", stash_type) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get stash_type from op failed.");
        return FAILED;
    }

    auto data0 = op::Data(ori_name + "_x").set_attr_index(0);
    auto identity_0 = op::Identity(ori_name + "identity_0").set_input_x(data0);
    auto shape_op = op::Shape(ori_name + "_shape").set_input_x(identity_0).set_attr_dtype(ge::DT_INT32);
    auto data1 = op::Data(ori_name + "_gamma").set_attr_index(1);
    auto identity_1 = op::Identity(ori_name + "identity_1").set_input_x(data1);
    auto data1_op = op::BroadcastTo(ori_name + "_broadcastto1").set_input_x(identity_1).set_input_shape(shape_op);

    bool no_beta = false;
    op.GetAttr("no_beta", no_beta);
    Operator beta_op;
    if (no_beta) {
        float beta = 0.0f;
        ge::Tensor scalar_beta = CreateScalar(beta, ge::DT_FLOAT);
        beta_op = op::Const(ori_name + "_beta").set_attr_value(scalar_beta);
    } else {
        beta_op = op::Data(ori_name + "_beta").set_attr_index(REQUIRED_INPUT_NUM);
    }

    auto identity_2 = op::Identity(ori_name + "identity_2").set_input_x(beta_op);
    auto beta1_op = op::BroadcastTo(ori_name + "_broadcastto2").set_input_x(identity_2).set_input_shape(shape_op);

    auto layer_norm = op::LayerNorm(ori_name + "_LayerNorm")
                          .set_input_x(identity_0)
                          .set_input_gamma(data1_op)
                          .set_input_beta(beta1_op)
                          .set_attr_begin_norm_axis(begin_norm_axis)
                          .set_attr_epsilon(epsilon);

    std::vector<Operator> inputs{data0, data1, beta_op};
    std::vector<std::pair<Operator, std::vector<size_t>>> output_indexs;

    auto variance_add = op::Adds(ori_name + "_Adds").set_input_x(layer_norm, 2).set_attr_value(epsilon);
    auto inv_std_dev = op::Rsqrt(ori_name + "_Rsqrt").set_input_x(variance_add);
    Operator inv_std_dev_op;
    Operator mean_op;
    if (stash_type) {
        auto identity_3 = op::Identity(ori_name + "identity_3").set_input_x(inv_std_dev);
        auto identity_4 = op::Identity(ori_name + "identity_4").set_input_x(layer_norm, 1);
        inv_std_dev_op = op::Cast(ori_name + "_cast1").set_input_x(identity_3).set_attr_dst_type(ge::DT_FLOAT);
        mean_op = op::Cast(ori_name + "_cast2").set_input_x(identity_4).set_attr_dst_type(ge::DT_FLOAT);
    } else {
        inv_std_dev_op = op::Identity(ori_name + "_Identity3").set_input_x(inv_std_dev);
        mean_op = op::Identity(ori_name + "_Identity4").set_input_x(layer_norm, 1);
    }

    output_indexs.emplace_back(layer_norm, vector<std::size_t>{0});
    output_indexs.emplace_back(mean_op, vector<std::size_t>{0});
    output_indexs.emplace_back(inv_std_dev_op, vector<std::size_t>{0});

    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::17::LayerNormalization", "ai.onnx::18::LayerNormalization"})
    .ParseParamsByOperatorFn(ParseParamsLayerNormalization)
    .ParseOpToGraphFn(ParseOpToGraphLayerNormalization)
    .ImplyType(ImplyType::TVM);
} // namespace domi
