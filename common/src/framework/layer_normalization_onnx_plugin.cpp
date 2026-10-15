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
#include <utility>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "norm/layer_norm/op_graph/layer_norm_proto.h"
#include "nn_onnx_plugin_util.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace {
constexpr int INPUT_NUM = 3;
constexpr int OUTPUT_NUM = 3;
constexpr int REQUIRED_INPUT_NUM = 2;
// 对应迁移前 ge::onnx::AttributeProto 的 type 取值
constexpr int32_t ATTR_TYPE_FLOAT = 1;
constexpr int32_t ATTR_TYPE_INT = 2;
} // namespace

namespace domi {
using json = nlohmann::json;

namespace {
// 解耦 protobuf 后内联原 onnx_common.h 中的 CreateScalar（ParseOpToGraph 构造 beta 标量常量使用）
template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}
} // namespace

static Status ParseParamsLayerNormalization(const ge::Operator& op_src, ge::Operator& op_dest)
{
    op_dest.DynamicInputRegister("input", INPUT_NUM);
    op_dest.DynamicOutputRegister("output", OUTPUT_NUM);

    op_dest.SetAttr("original_type", "ai.onnx::17::LayerNormalization");

    // 迁移前 no_beta 由 NodeProto::input_size() 判定，解耦后优先读 ONNX 声明的输入个数（input 属性列表），取不到时回退描述符计数
    bool no_beta = (GetOnnxInputCount(op_src) == REQUIRED_INPUT_NUM);

    int begin_norm_axis = -1;
    float epsilon = 0.00001;
    int stash_type = 1;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 与算子声明不符时按缺失处理，保留默认值
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    // 三个属性分支相互独立（迁移前为逐个 if）；同名属性重复出现时后出现者生效
                    if (attr_name == "axis" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化 attr 时会省略值为 0 的 "i" 字段，此时取值为 0，不回落默认值 -1
                        begin_norm_axis = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                    }
                    if (attr_name == "epsilon" && attr_type == ATTR_TYPE_FLOAT) {
                        // 浮点属性以字符串承载；"f" 键缺省（proto3 省略值为 0 的标量）时取 0.0，
                        // 不回落默认值 1e-5
                        if (attr.contains("f")) {
                            std::string epsilon_str = attr["f"];
                            if (!StrToFloat(epsilon_str, epsilon)) {
                                OP_LOGE(GetOpName(op_dest).c_str(), "invalid epsilon value: %s",
                                        epsilon_str.c_str());
                                return FAILED;
                            }
                        } else {
                            epsilon = 0.0f;
                        }
                    }
                    if (attr_name == "stash_type" && attr_type == ATTR_TYPE_INT) {
                        // 同 axis：属性在而 "i" 键缺省时取值为 0，不回落默认值 1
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
    // 迁移前取 node->name()，解耦后取 op_src 的算子名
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

    float epsilon = 0.00001;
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
        float beta = 0.0;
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
