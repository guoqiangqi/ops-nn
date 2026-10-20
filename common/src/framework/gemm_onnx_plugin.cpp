/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <limits>
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"
#include "matmul/mat_mul_v3/op_graph/mat_mul_proto_extend.h"
using namespace ge;

namespace domi {

static constexpr int64_t FIXED_SHIFT_VALUE_DEFAULT = 42;
static constexpr int64_t FIXED_SHIFT_VALUE_MAX = 43;
static constexpr int64_t FIXED_SHIFT_VALUE_MIN = 34;

// 首个命中的 enable_uncache INT 属性（自 onnx_common.h 的 protobuf 版本改为 JSON 版）
static int64_t GetEnableUncacheFromNode(const ge::Operator& op_src)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) != ge::GRAPH_SUCCESS) {
        return 0;
    }
    try {
        json attrs = json::parse(attrs_string.GetString());
        if (!attrs.is_object() || !attrs.contains("attribute") || !attrs["attribute"].is_array()) {
            return 0;
        }
        for (json& attr : attrs["attribute"]) {
            if (!attr.is_object()) {
                continue;
            }
            if (attr.value("name", "") == "enable_uncache" && attr.value("type", 0) == 2) {
                return attr.value("i", static_cast<int64_t>(0));
            }
        }
    } catch (...) {
        return 0;
    }
    return 0;
}

static Status ParseParamsGemm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    ge::AscendString op_name;
    if (op_dest.GetName(op_name) != ge::GRAPH_SUCCESS) {
        OP_LOGE("", "failed to get op_name");
        return FAILED;
    }
    bool trans_a = false;
    bool trans_b = false;
    float alpha_value = 1.0;
    float beta_value = 1.0;
    int64_t fixed_shift_value = FIXED_SHIFT_VALUE_DEFAULT;
    bool trans_a_found = false;
    bool trans_b_found = false;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    std::string attr_name = attr.value("name", "");
                    if (!trans_a_found && attr_name == "transA" && attr.value("i", static_cast<int64_t>(0)) != 0) {
                        trans_a = true;
                        trans_a_found = true;
                    } else if (!trans_b_found && attr_name == "transB" &&
                               attr.value("i", static_cast<int64_t>(0)) != 0) {
                        trans_b = true;
                        trans_b_found = true;
                    } else if (attr_name == "alpha" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], alpha_value)) {
                                OP_LOGE(op_name.GetString(), "invalid alpha value");
                                return FAILED;
                            }
                        } else {
                            alpha_value = 0.0f;
                        }
                    } else if (attr_name == "beta" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            if (!JsonValToFloat(attr["f"], beta_value)) {
                                OP_LOGE(op_name.GetString(), "invalid beta value");
                                return FAILED;
                            }
                        } else {
                            beta_value = 0.0f;
                        }
                    } else if (attr_name == "fixed_shift_value" && attr.value("type", 0) == 2) {
                        int64_t shift = attr.value("i", static_cast<int64_t>(0));
                        if (shift <= FIXED_SHIFT_VALUE_MAX && shift >= FIXED_SHIFT_VALUE_MIN) {
                            fixed_shift_value = shift;
                        } else {
                            OP_LOGW(op_name.GetString(),
                                    "fixed_shift_value %ld is out of range [%ld, %ld], use default %ld.", shift,
                                    FIXED_SHIFT_VALUE_MIN, FIXED_SHIFT_VALUE_MAX, FIXED_SHIFT_VALUE_DEFAULT);
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(op_name.GetString(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(op_name.GetString(), "get unknown exception, please check attribute json.");
            return FAILED;
        }
    }
    op_dest.SetAttr("alpha", alpha_value);
    op_dest.SetAttr("beta", beta_value);
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("transpose_x1", trans_a);
    op_dest.SetAttr("transpose_x2", trans_b);
    int input_size = GetOnnxNodeInputSize(op_src);
    op_dest.SetAttr("input_size", input_size);
    int64_t enable_uncache = GetEnableUncacheFromNode(op_src);
    op_dest.SetAttr("enable_uncache", enable_uncache);
    op_dest.SetAttr("fixed_shift_value", fixed_shift_value);
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", 1);
    op_dest.SetAttr("original_type", "ai.onnx::14::Gemm");
    return SUCCESS;
}

static Status ParseOpToGraphGemm(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    bool trans_a = false;
    bool trans_b = false;
    float alpha_value = 1.0;
    float beta_value = 1.0;
    int64_t fixed_shift_value = FIXED_SHIFT_VALUE_DEFAULT;
    op.GetAttr("transpose_x1", trans_a);
    op.GetAttr("transpose_x2", trans_b);
    op.GetAttr("alpha", alpha_value);
    op.GetAttr("beta", beta_value);
    int64_t enable_uncache = 0;
    op.GetAttr("fixed_shift_value", fixed_shift_value);
    op.GetAttr("enable_uncache", enable_uncache);

    auto data_0 = op::Data(ori_name + "_data0").set_attr_index(0);
    auto data_1 = op::Data(ori_name + "_data1").set_attr_index(1);

    auto matmul_op = op::MatMulV2(ori_name + "_MatMulV2")
                         .set_input_x1(data_0)
                         .set_input_x2(data_1)
                         .set_attr_transpose_x1(trans_a)
                         .set_attr_transpose_x2(trans_b);
    matmul_op.SetAttr("fixed_shift_value", fixed_shift_value);
    matmul_op.SetAttr("enable_uncache", enable_uncache);

    int input_size = 0;
    int len_size = 3;
    op.GetAttr("input_size", input_size);
    std::vector<ge::Operator> inputs;
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
    if (input_size == len_size) {
        auto data_2 = op::Data(ori_name + "_data2").set_attr_index(2);
        inputs = {data_0, data_1, data_2};
        if (std::abs(alpha_value - 1.0f) <= std::numeric_limits<float>::epsilon() &&
            std::abs(beta_value - 1.0f) <= std::numeric_limits<float>::epsilon()) {
            auto matmul_add_op = op::Add(ori_name + "_add").set_input_x1(matmul_op).set_input_x2(data_2);
            output_indexs.emplace_back(matmul_add_op, std::vector<std::size_t>{0});
        } else {
            auto mul1_op = op::Muls(ori_name + "_Muls1").set_input_x(matmul_op).set_attr_value(alpha_value);
            auto mul2_op = op::Muls(ori_name + "_Muls2").set_input_x(data_2).set_attr_value(beta_value);
            auto matmul_add_op = op::Add(ori_name + "_add").set_input_x1(mul1_op).set_input_x2(mul2_op);
            output_indexs.emplace_back(matmul_add_op, std::vector<std::size_t>{0});
        }
    } else {
        inputs = {data_0, data_1};
        output_indexs.emplace_back(matmul_op, std::vector<std::size_t>{0});
    }
    graph.SetInputs(inputs).SetOutputs(output_indexs);

    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Gemm"), ge::AscendString("ai.onnx::9::Gemm"),
                   ge::AscendString("ai.onnx::10::Gemm"), ge::AscendString("ai.onnx::11::Gemm"),
                   ge::AscendString("ai.onnx::12::Gemm"), ge::AscendString("ai.onnx::13::Gemm"),
                   ge::AscendString("ai.onnx::14::Gemm"), ge::AscendString("ai.onnx::15::Gemm"),
                   ge::AscendString("ai.onnx::16::Gemm"), ge::AscendString("ai.onnx::17::Gemm"),
                   ge::AscendString("ai.onnx::18::Gemm")})
    .ParseParamsByOperatorFn(ParseParamsGemm)
    .ParseOpToGraphFn(ParseOpToGraphGemm)
    .ImplyType(ImplyType::TVM);
} // namespace domi
