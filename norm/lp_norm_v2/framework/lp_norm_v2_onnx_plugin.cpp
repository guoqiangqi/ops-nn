/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lp_normalization_plugin.cc
 * \brief
 */
#include "plugin_util.h"
#include "nn_onnx_plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "norm/lp_norm_v2/op_graph/lp_norm_v2_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {
using json = nlohmann::json;

static const int32_t ATTR_TYPE_INT = 2;

static Status parse_params_lp_normalization(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 1.add dynamic input and out
    op_dest.DynamicInputRegister("x", 1);
    op_dest.DynamicOutputRegister("y", 1);
    // 2.set original_type
    op_dest.SetAttr("original_type", "ai.onnx::1::LpNormalization");
    // 3.set attrs
    int axis = -1;
    int p = 2;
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
                    // 属性 type 与算子声明不符（非 INT）时按缺失处理，保留默认值
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "axis" && attr_type == ATTR_TYPE_INT) {
                        // GE 序列化 attr 时会省略值为 0 的 "i" 字段，此时取值为 0，不回落默认值 -1
                        axis = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
                    } else if (attr_name == "p" && attr_type == ATTR_TYPE_INT) {
                        // 同 axis：属性在而 "i" 键缺省时取值为 0，不回落默认值 2
                        p = attr.contains("i") ? static_cast<int>(attr["i"].get<int64_t>()) : 0;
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
    op_dest.SetAttr("p", p);
    op_dest.SetAttr("axis", axis);
    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
    return SUCCESS;
}

static Status parse_op_to_graph_lp_normalization(const Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0_op = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    auto identity_op = op::Identity((ori_name + "_Identity").c_str()).set_input_x(data0_op);
    auto lp_norm_op = op::LpNormV2((ori_name + "_LpNormV2").c_str()).set_input_x(identity_op);
    auto div_op = op::Div((ori_name + "_Div").c_str()).set_input_x1(identity_op).set_input_x2(lp_norm_op);

    int p_num = 2;
    int axis = -1;
    if (op.GetAttr("p", p_num) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr p from op failed");
        return FAILED;
    }
    if (op.GetAttr("axis", axis) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr axis from op failed");
        return FAILED;
    }
    lp_norm_op.set_attr_p(static_cast<float>(p_num));
    lp_norm_op.set_attr_axes({axis});
    lp_norm_op.set_attr_keepdim(true);
    lp_norm_op.set_attr_epsilon(0);

    std::vector<Operator> inputs{data0_op};
    std::vector<std::pair<Operator, std::vector<size_t> > > output_indexs;
    output_indexs.emplace_back(div_op, vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

// register LpNormalization op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::1::LpNormalization"), ge::AscendString("ai.onnx::8::LpNormalization"),
                   ge::AscendString("ai.onnx::9::LpNormalization"), ge::AscendString("ai.onnx::10::LpNormalization"),
                   ge::AscendString("ai.onnx::11::LpNormalization"), ge::AscendString("ai.onnx::12::LpNormalization"),
                   ge::AscendString("ai.onnx::13::LpNormalization"), ge::AscendString("ai.onnx::14::LpNormalization"),
                   ge::AscendString("ai.onnx::15::LpNormalization"), ge::AscendString("ai.onnx::16::LpNormalization"),
                   ge::AscendString("ai.onnx::17::LpNormalization"), ge::AscendString("ai.onnx::18::LpNormalization")})
    .ParseParamsByOperatorFn(parse_params_lp_normalization)
    .ParseOpToGraphFn(parse_op_to_graph_lp_normalization)
    .ImplyType(ImplyType::TVM);
} // namespace domi
