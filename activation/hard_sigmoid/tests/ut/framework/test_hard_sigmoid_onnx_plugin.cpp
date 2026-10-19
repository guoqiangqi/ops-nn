/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */



#include <gtest/gtest.h>

#include <string>

#include "../../../framework/hard_sigmoid_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——alpha/beta 均存在时按实际值写入
TEST(OnnxHardSigmoidPluginTest, ParseAlphaBeta)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"},{"name":"beta","type":1,"f":"0.75"}]})");
    ge::Operator op_dest = CreateOperator("hardsigmoid");
    float alpha = 0.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.25f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.75f);
}

// 场景2：alpha/beta 均缺失——保持迁移前语义，使用默认值 0.2 / 0.5
TEST(OnnxHardSigmoidPluginTest, UseDefaultAlphaBetaWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("hardsigmoid");
    float alpha = 0.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.2f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.5f);
}

// 场景2：仅缺失其中一个——缺失项取默认值，存在项取实际值
TEST(OnnxHardSigmoidPluginTest, UseDefaultWhenOnlyAlphaMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"beta","type":1,"f":"0.75"}]})");
    ge::Operator op_dest = CreateOperator("hardsigmoid");
    float alpha = 0.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.2f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.75f);
}

// 场景2：仅缺失 beta——alpha 取实际值，beta 取默认值
TEST(OnnxHardSigmoidPluginTest, UseDefaultWhenOnlyBetaMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("hardsigmoid");
    float alpha = 0.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.25f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.5f);
}

// 场景4：alpha 类型不符（误标为 INT）——按缺失处理，alpha 取默认值 0.2
TEST(OnnxHardSigmoidPluginTest, IgnoreAlphaWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("hardsigmoid");
    float alpha = 0.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.2f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.5f);
}

// 场景4：alpha 存在但省略 f 字段（alpha=0.0）——按 0.0 写入，不取默认 0.2
TEST(OnnxHardSigmoidPluginTest, ParseZeroAlphaWithoutFField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1}]})");
    ge::Operator op_dest = CreateOperator("hardsigmoid");
    float alpha = 1.0f;
    float beta = 0.0f;

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(alpha, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("beta", beta), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(beta, 0.5f);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxHardSigmoidPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("hardsigmoid");

    EXPECT_EQ(domi::parse_params_hard_sigmoid(op_src, op_dest), domi::FAILED);
}
