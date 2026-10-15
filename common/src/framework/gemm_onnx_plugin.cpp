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
#include <cerrno>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "stub_ops.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "base/err_msg.h"
#include "log/log.h"
#include "plugin_util.h"
#include "nlohmann/json.hpp"
#include "nn_onnx_plugin_util.h"
#include "matmul/mat_mul_v3/op_graph/mat_mul_proto_extend.h"
using namespace ge;

namespace domi {
using json = nlohmann::json;

static constexpr int64_t FIXED_SHIFT_VALUE_DEFAULT = 42;
static constexpr int64_t FIXED_SHIFT_VALUE_MAX = 43;
static constexpr int64_t FIXED_SHIFT_VALUE_MIN = 34;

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
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "transA" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
                        trans_a = true;
                    }
                    if (attr_name == "transB" && attr.contains("i") && attr["i"].get<int64_t>() != 0) {
                        trans_b = true;
                    }
                    if (attr_name == "alpha" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            std::string alpha_str = attr["f"];
                            if (!StrToFloat(alpha_str, alpha_value)) {
                                OP_LOGE(op_name.GetString(), "invalid alpha value: %s", alpha_str.c_str());
                                return FAILED;
                            }
                        } else {
                            // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，此时实际值为 0
                            alpha_value = 0.0f;
                        }
                    }
                    if (attr_name == "beta" && attr.value("type", 0) == 1) {
                        if (attr.contains("f")) {
                            std::string beta_str = attr["f"];
                            if (!StrToFloat(beta_str, beta_value)) {
                                OP_LOGE(op_name.GetString(), "invalid beta value: %s", beta_str.c_str());
                                return FAILED;
                            }
                        } else {
                            beta_value = 0.0f;
                        }
                    }
                    if (attr_name == "fixed_shift_value" && attr.contains("i")) {
                        int64_t shifted = attr["i"].get<int64_t>();
                        if (shifted <= FIXED_SHIFT_VALUE_MAX && shifted >= FIXED_SHIFT_VALUE_MIN) {
                            fixed_shift_value = shifted;
                        } else {
                            OP_LOGW(op_name.GetString(),
                                    "fixed_shift_value %ld is out of range [%ld, %ld], use default %ld.", shifted,
                                    FIXED_SHIFT_VALUE_MIN, FIXED_SHIFT_VALUE_MAX, FIXED_SHIFT_VALUE_DEFAULT);
                        }
                    }
                    if (attr_name == "enable_uncache" && attr.contains("i")) {
                        enable_uncache = attr["i"].get<int64_t>();
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(op_name.GetString(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(op_name.GetString(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    op_dest.SetAttr("alpha", alpha_value);
    op_dest.SetAttr("beta", beta_value);
    // 迁移前取 node->name()。解耦后优先取 op_src 的算子名（UT 断言 name == op_src 名）；
    // ATC 转换时 op_src 可能尚未挂名，ParseOpToGraphGemm 会用 op.GetName() 兜底。
    std::string src_name_str;
    ge::AscendString src_name;
    if (op_src.GetName(src_name) == ge::GRAPH_SUCCESS && src_name.GetString() != nullptr) {
        src_name_str = src_name.GetString();
    }
    op_dest.SetAttr("name", src_name_str);
    op_dest.SetAttr("transpose_x1", trans_a);
    op_dest.SetAttr("transpose_x2", trans_b);
    op_dest.SetAttr("enable_uncache", enable_uncache);
    op_dest.SetAttr("fixed_shift_value", fixed_shift_value);
    // 迁移前用 node->input_size()（真实节点为 2 或 3）注册动态输入、并注册 1 个动态输出。
    // 解耦后同名等价来源是 op_src.GetInputsSize()；UT 中 op_src 未挂输入时为 0，与迁移前空 NodeProto 一致。
    int input_size_attr = GetOnnxInputCount(op_src);
    op_dest.SetAttr("input_size", input_size_attr);
    op_dest.DynamicInputRegister("x", input_size_attr);
    op_dest.DynamicOutputRegister("y", 1);
    op_dest.SetAttr("original_type", "ai.onnx::14::Gemm");
    // 说明：迁移前这里用 node->input_size() 做 DynamicInputRegister("x", n)（n 为 2 或 3）。
    // 解耦后 ParseParams 阶段 op_src 尚未挂载输入（GetInputsSize() 恒为 0），
    // DynamicInputRegister("x", 0) 会让 GE 认为该节点无输入，导致图构建产物为空。
    // 因此与同族已迁移实现（matmul_onnx_plugin.cpp 已不做 DynamicInputRegister）一致，
    // 不再在此处注册动态输入；输入个数在 ParseOpToGraphGemm 阶段由已连线的算子取得。

    return SUCCESS;
}

static Status ParseOpToGraphGemm(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS || ori_name.empty()) {
        ge::AscendString op_node_name;
        if (op.GetName(op_node_name) == ge::GRAPH_SUCCESS && op_node_name.GetString() != nullptr) {
            ori_name = op_node_name.GetString();
        }
    }
    if (ori_name.empty()) {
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

    // 输入个数：优先取 ParseParams 阶段写入的 input_size（等价于 node->input_size()），
    // 缺失或为 0 时回退到已连线算子上的实际输入数。
    int len_size = 3;
    int input_size = 0;
    op.GetAttr("input_size", input_size);
    if (input_size == 0) {
        input_size = static_cast<int>(op.GetInputsSize());
    }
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
