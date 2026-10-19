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

#include "../../../framework/instance_norm_v3_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——epsilon 以 JSON 字符串形式（"f":"0.001"）写出到 op_dest
TEST(OnnxInstanceNormalizationPluginTest, ParseEpsilonFromFloatAttr)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.001"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 0.001f);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
}

// 场景1：负值透传（迁移前不做合法性校验，float 属性唯一合法变体是负数/0）
TEST(OnnxInstanceNormalizationPluginTest, ParseNegativeEpsilon)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"-0.5"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 1.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, -0.5f);
}

// 场景4：proto3 零值缺键——属性在但 "f" 键缺省时按 0.0 取值，不回落默认值 1e-05
TEST(OnnxInstanceNormalizationPluginTest, EpsilonZeroWithoutFKey)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 1.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 0.0f);
}

// 场景2：attribute 数组为空——使用默认值 1e-05
TEST(OnnxInstanceNormalizationPluginTest, UseDefaultEpsilonWhenAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 1e-05f);
}

// 场景2：op_src 无 attribute 键——使用默认值 1e-05，data_format 仍写出
TEST(OnnxInstanceNormalizationPluginTest, UseDefaultEpsilonWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 1e-05f);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
}

// 场景4：type 不符（epsilon 误标为 INT）——迁移前 type 校验不通过按缺失处理，用默认值
TEST(OnnxInstanceNormalizationPluginTest, IgnoreEpsilonWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 1e-05f);
}

// 场景4：同名属性重复出现——后者生效（迁移前按 attribute 顺序遍历覆盖）
TEST(OnnxInstanceNormalizationPluginTest, DuplicateEpsilonLastOneWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.5"},)"
                                               R"({"name":"epsilon","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 0.25f);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxInstanceNormalizationPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("instance_norm");

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::FAILED);
}

// 场景3：f 为非数字字符串——StrToFloat 解析失败返回 FAILED（解耦后新增失败分支）
TEST(OnnxInstanceNormalizationPluginTest, ReturnFailedWhenFloatStringInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"abc"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::FAILED);
}

// 场景3：f 为空字符串——StrToFloat 解析失败返回 FAILED
TEST(OnnxInstanceNormalizationPluginTest, ReturnFailedWhenFloatStringEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":""}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::FAILED);
}
