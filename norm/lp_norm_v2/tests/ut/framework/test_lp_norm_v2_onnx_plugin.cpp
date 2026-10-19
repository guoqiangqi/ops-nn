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

#include "../../../framework/lp_norm_v2_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=1、p=1 分别写入各自属性
TEST(OnnxLpNormalizationPluginTest, ParseAxisAndP)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"p","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = 0;
    int32_t p = 0;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_EQ(p, 1);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：负 axis（ONNX 允许，默认值即 -1）按原值透传
TEST(OnnxLpNormalizationPluginTest, ParseNegativeAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":-2},{"name":"p","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = 0;
    int32_t p = 0;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -2);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_EQ(p, 2);
}

// 场景2：attribute 数组为空——使用默认值 axis=-1、p=2
TEST(OnnxLpNormalizationPluginTest, UseDefaultsWhenAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = 0;
    int32_t p = 0;
    std::string original_type;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -1);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_EQ(p, 2);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::1::LpNormalization");
}

// 场景2：op_src 无 attribute 键——同样使用默认值
TEST(OnnxLpNormalizationPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = 0;
    int32_t p = 0;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -1);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_EQ(p, 2);
}

// 场景4：proto3 零值缺键——属性在但 "i" 键缺省时按 0 处理，不回落默认值 -1 / 2
TEST(OnnxLpNormalizationPluginTest, ZeroValueWithoutIKey)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2},{"name":"p","type":2}]})");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = -1;
    int32_t p = 2;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_EQ(p, 0);
}

// 场景4：type 不符（axis 误标 FLOAT、p 误标 STRING）——迁移前 type 校验不通过按缺失处理
TEST(OnnxLpNormalizationPluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":1,"f":"1.0"},{"name":"p","type":3,"s":"1"}]})");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = 0;
    int32_t p = 0;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -1);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_EQ(p, 2);
}

// 场景4：同名属性重复出现——后者生效
TEST(OnnxLpNormalizationPluginTest, DuplicateAxisLastOneWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":0},{"name":"axis","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("lp_norm");
    int32_t axis = -1;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 3);
}

// 场景1：name 属性——迁移前取 node->name()，解耦后取 op_src 的算子名
TEST(OnnxLpNormalizationPluginTest, NameAttrComesFromSourceOperatorName)
{
    ge::Operator op_src = CreateOperator("lp_norm_src");
    op_src.SetAttr("attribute", ge::AscendString(R"({"attribute":[{"name":"axis","type":2,"i":1}]})"));
    ge::Operator op_dest = CreateOperator("lp_norm");
    std::string name;

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "lp_norm_src");
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxLpNormalizationPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("lp_norm");

    EXPECT_EQ(domi::parse_params_lp_normalization(op_src, op_dest), domi::FAILED);
    // 注册与 original_type 先于属性解析：失败路径上已写出
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}
