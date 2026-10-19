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

#include "../../../src/framework/ascend_requant_s16_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——两个属性均取非 0 值，逐属性校验
TEST(OnnxAscendRequantS16PluginTest, ParseBothFlagsTrue)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dual_output","type":2,"i":1},{"name":"relu_flag","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景1：负值 i 视为非 0 → true；属性顺序（relu_flag 在前）不影响结果
TEST(OnnxAscendRequantS16PluginTest, ParseNegativeValuesReversedOrder)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"relu_flag","type":2,"i":-1},{"name":"dual_output","type":2,"i":-3}]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景2：无 attribute 键——两个属性均默认 false，返回 SUCCESS
TEST(OnnxAscendRequantS16PluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = true;
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景2：attribute 为空数组——两个属性均默认 false
TEST(OnnxAscendRequantS16PluginTest, UseDefaultsWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = true;
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景4：i 键缺省（proto3 省略 0 值）与显式 i=0 均为 false——两属性独立判定
TEST(OnnxAscendRequantS16PluginTest, ZeroOrMissingIKeepsFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dual_output","type":2,"i":0},{"name":"relu_flag","type":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = true;
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景4：两个属性各自独立命中即 break（迁移前是两个循环）——首个 i=1 生效，
// 后续同名 i=0 不复位
TEST(OnnxAscendRequantS16PluginTest, EachFlagKeepsFirstHit)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dual_output","type":2,"i":1},{"name":"relu_flag","type":2,"i":1},)"
        R"({"name":"dual_output","type":2,"i":0},{"name":"relu_flag","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景4：两属性无 type 校验，误标为 STRING 但带 i 字段仍生效
TEST(OnnxAscendRequantS16PluginTest, FlagsIgnoreAttributeType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dual_output","type":1,"i":2},{"name":"relu_flag","type":3,"i":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景2：只有 relu_flag 时 dual_output 保持默认 false（两属性互不牵连）
TEST(OnnxAscendRequantS16PluginTest, OnlyReluFlagPresent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"relu_flag","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = true;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(dual_output);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景2：没有 attribute 键的 JSON 根对象——按"无属性"处理，返回 SUCCESS + 默认值
TEST(OnnxAscendRequantS16PluginTest, UseDefaultsWhenNoAttributeField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"dual_output":1})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");
    bool dual_output = true;

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dual_output", dual_output), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(dual_output);
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED
TEST(OnnxAscendRequantS16PluginTest, ReturnFailedWhenJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dual_output","type":2,"i":1},]})");
    ge::Operator op_dest = CreateOperator("ascend_requant_s16");

    EXPECT_EQ(domi::ParseParamsAscendRequantS16(op_src, op_dest), domi::FAILED);
}
