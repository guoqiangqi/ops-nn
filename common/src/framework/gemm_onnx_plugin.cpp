/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
#include "matmul/mat_mul_v3/op_graph/mat_mul_proto_extend.h"

using namespace ge;

namespace domi {
using json = nlohmann::json;

static constexpr int64_t FIXED_SHIFT_VALUE_DEFAULT = 42;
static constexpr int64_t FIXED_SHIFT_VALUE_MAX = 43;
static constexpr int64_t FIXED_SHIFT_VALUE_MIN = 34;
static constexpr int ONNX_ATTR_TYPE_FLOAT = 1;
static constexpr int ONNX_ATTR_TYPE_INT = 2;

static Status ParseFloatValue(const json& value, float& parsed)
{
    if (value.is_string()) {
        std::string value_str = value;
        if (!StrToFloat(value_str, parsed)) {
            return FAILED;
        }
        return SUCCESS;
    }
    parsed = value.get<float>();
    return SUCCESS;
}

static Status ParseGemmAttrs(const json& attrs, ge::Operator& op_dest, bool& trans_a, bool& trans_b, float& alpha_value,
                             float& beta_value, int64_t& fixed_shift_value, int64_t& enable_uncache)
{
    if (!attrs.contains("attribute") || !attrs["attribute"].is_array()) {
        return SUCCESS;
    }
    for (const json& attr : attrs["attribute"]) {
        const std::string attr_name = attr.value("name", "");
        if (attr_name == "transA" || attr_name == "transB") {
            const bool trans_flag = attr.contains("i") && attr["i"].get<int64_t>() != 0;
            if (attr_name == "transA") {
                trans_a = trans_flag;
            } else {
                trans_b = trans_flag;
            }
            continue;
        }
        const int attr_type = attr.value("type", 0);
        if (attr_name == "alpha" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时实际值为 0
            if (attr.contains("f")) {
                if (ParseFloatValue(attr["f"], alpha_value) != SUCCESS) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid alpha value.");
                    return FAILED;
                }
            } else {
                alpha_value = 0.0f;
            }
        } else if (attr_name == "beta" && attr_type == ONNX_ATTR_TYPE_FLOAT) {
            if (attr.contains("f")) {
                if (ParseFloatValue(attr["f"], beta_value) != SUCCESS) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "invalid beta value.");
                    return FAILED;
                }
            } else {
                beta_value = 0.0f;
            }
        } else if (attr_name == "fixed_shift_value" && attr_type == ONNX_ATTR_TYPE_INT) {
            const int64_t shift_value = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
            if (shift_value <= FIXED_SHIFT_VALUE_MAX && shift_value >= FIXED_SHIFT_VALUE_MIN) {
                fixed_shift_value = shift_value;
            } else {
                OP_LOGW(GetOpName(op_dest).c_str(),
                        "fixed_shift_value %ld is out of range [%ld, %ld], use default %ld.", shift_value,
                        FIXED_SHIFT_VALUE_MIN, FIXED_SHIFT_VALUE_MAX, FIXED_SHIFT_VALUE_DEFAULT);
            }
        } else if (attr_name == "enable_uncache" && attr_type == ONNX_ATTR_TYPE_INT) {
            enable_uncache = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
        }
    }
    return SUCCESS;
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
    int64_t enable_uncache = 0;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const json attrs = json::parse(attrs_string.GetString());
            if (ParseGemmAttrs(attrs, op_dest, trans_a, trans_b, alpha_value, beta_value, fixed_shift_value,
                               enable_uncache) != SUCCESS) {
                OP_LOGE(op_name.GetString(), "parse gemm attributes failed.");
                return FAILED;
            }
        } catch (const json::parse_error& e) {
            OP_LOGE(op_name.GetString(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (const json::exception& e) {
            OP_LOGE(op_name.GetString(), "JSON processing error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(op_name.GetString(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    std::string ori_name;
    ge::AscendString name_attr;
    if (op_src.GetAttr("name", name_attr) == ge::GRAPH_SUCCESS) {
        ori_name = name_attr.GetString();
    } else {
        ori_name = GetOpName(op_src);
    }
    int input_size = 0;
    std::vector<ge::AscendString> node_inputs;
    if (op_src.GetAttr("input", node_inputs) == ge::GRAPH_SUCCESS) {
        input_size = static_cast<int>(node_inputs.size());
    }

    op_dest.SetAttr("alpha", alpha_value);
    op_dest.SetAttr("beta", beta_value);
    op_dest.SetAttr("name", ori_name);
    op_dest.SetAttr("transpose_x1", trans_a);
    op_dest.SetAttr("transpose_x2", trans_b);
    op_dest.SetAttr("input_size", input_size);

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
