/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "../../../src/framework/gemm_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& name, const std::string& attrs, int inputSize)
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    op_src.SetAttr("name", ge::AscendString(name.c_str()));
    std::vector<ge::AscendString> inputs;
    for (int i = 0; i < inputSize; i++) {
        inputs.emplace_back(ge::AscendString(std::string("x" + std::to_string(i)).c_str()));
    }
    op_src.SetAttr("input", inputs);
    return op_src;
}

// 构造 ParseParamsGemm 解析成功后的算子状态，供 ParseOpToGraphGemm 使用
ge::Operator CreateParsedGemmOp(int inputSize, float alpha, float beta)
{
    ge::Operator op = CreateOperator("gemm");
    op.SetAttr("name", std::string("gemm_node"));
    op.SetAttr("transpose_x1", false);
    op.SetAttr("transpose_x2", true);
    op.SetAttr("alpha", alpha);
    op.SetAttr("beta", beta);
    op.SetAttr("input_size", inputSize);
    op.SetAttr("fixed_shift_value", static_cast<int64_t>(42));
    op.SetAttr("enable_uncache", static_cast<int64_t>(0));
    return op;
}
} // namespace

TEST(OnnxGemmPluginTest, ParseParamsWithFullAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        "gemm_node",
        R"({"attribute":[{"name":"transA","type":2,"i":1},{"name":"transB","type":2,"i":1},{"name":"alpha","type":1,"f":"0.5"},{"name":"beta","type":1,"f":"2.0"},{"name":"fixed_shift_value","type":2,"i":40},{"name":"enable_uncache","type":2,"i":1}]})",
        3);
    ge::Operator op_dest = CreateOperator("gemm");

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "gemm_node");
    bool trans_a = false;
    bool trans_b = false;
    EXPECT_EQ(op_dest.GetAttr("transpose_x1", trans_a), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_a);
    EXPECT_EQ(op_dest.GetAttr("transpose_x2", trans_b), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_b);
    float alpha_value = 0.0f;
    float beta_value = 0.0f;
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha_value, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta_value, 2.0f);
    int32_t input_size = 0;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 3);
    int64_t fixed_shift_value = 0;
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift_value, 40);
    int64_t enable_uncache = 0;
    EXPECT_EQ(op_dest.GetAttr("enable_uncache", enable_uncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enable_uncache, 1);
}

TEST(OnnxGemmPluginTest, KeepsDefaultsWithoutAttributes)
{
    ge::Operator op_src = CreateSourceOperator("gemm_node", R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("gemm");

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    bool trans_a = true;
    bool trans_b = true;
    EXPECT_EQ(op_dest.GetAttr("transpose_x1", trans_a), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_a);
    EXPECT_EQ(op_dest.GetAttr("transpose_x2", trans_b), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_b);
    float alpha_value = 0.0f;
    float beta_value = 0.0f;
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha_value, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta_value, 1.0f);
    int32_t input_size = 0;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 2);
    int64_t fixed_shift_value = 0;
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift_value, 42);
    int64_t enable_uncache = -1;
    EXPECT_EQ(op_dest.GetAttr("enable_uncache", enable_uncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enable_uncache, 0);
}

TEST(OnnxGemmPluginTest, KeepsDefaultWhenFixedShiftOutOfRange)
{
    ge::Operator op_src = CreateSourceOperator("gemm_node",
                                               R"({"attribute":[{"name":"fixed_shift_value","type":2,"i":100}]})", 2);
    ge::Operator op_dest = CreateOperator("gemm");

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    int64_t fixed_shift_value = 0;
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift_value, 42);
}

TEST(OnnxGemmPluginTest, ParseZeroAlphaWithoutFField)
{
    // GE 序列化 float 属性时会省略值为 0 的 "f" 字段，alpha 应为 0 而非默认 1.0
    ge::Operator op_src = CreateSourceOperator("gemm_node", R"({"attribute":[{"name":"alpha","type":1}]})", 2);
    ge::Operator op_dest = CreateOperator("gemm");

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::SUCCESS);
    float alpha_value = -1.0f;
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha_value, 0.0f);
}

TEST(OnnxGemmPluginTest, FailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("gemm_node", "not a json", 2);
    ge::Operator op_dest = CreateOperator("gemm");

    EXPECT_EQ(domi::ParseParamsGemm(op_src, op_dest), domi::FAILED);
}

TEST(OnnxGemmPluginTest, ParseOpToGraphWithTwoInputs)
{
    ge::Operator op = CreateParsedGemmOp(2, 1.0f, 1.0f);
    ge::Graph graph("gemm_graph");
    EXPECT_EQ(domi::ParseOpToGraphGemm(op, graph), domi::SUCCESS);
}

TEST(OnnxGemmPluginTest, ParseOpToGraphWithThreeInputsAndUnitScale)
{
    // alpha == beta == 1.0 时走 Add 直连路径
    ge::Operator op = CreateParsedGemmOp(3, 1.0f, 1.0f);
    ge::Graph graph("gemm_graph");
    EXPECT_EQ(domi::ParseOpToGraphGemm(op, graph), domi::SUCCESS);
}

TEST(OnnxGemmPluginTest, ParseOpToGraphWithThreeInputsAndNonUnitScale)
{
    // alpha/beta 非 1.0 时走 Muls + Add 路径
    ge::Operator op = CreateParsedGemmOp(3, 0.5f, 2.0f);
    ge::Graph graph("gemm_graph");
    EXPECT_EQ(domi::ParseOpToGraphGemm(op, graph), domi::SUCCESS);
}

TEST(OnnxGemmPluginTest, ParseOpToGraphFailedWithoutName)
{
    ge::Operator op = CreateOperator("gemm");
    ge::Graph graph("gemm_graph");
    EXPECT_EQ(domi::ParseOpToGraphGemm(op, graph), domi::FAILED);
}
