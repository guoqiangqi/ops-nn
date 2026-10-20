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

#include "../../../framework/gather_elements_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectDimAttr(const ge::Operator& op_dest, int32_t expect)
{
    int32_t dim = 0;
    ASSERT_EQ(op_dest.GetAttr("dim", dim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim, expect);
}
} // namespace

// 场景1：正常解析——axis=1 改写为 dim=1（键名由 axis 改为 dim）
TEST(OnnxGatherElementsPluginTest, ParseAxisPositive)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, 1);
}

// 场景1：axis 为负值——按原值透传，不做归一化
TEST(OnnxGatherElementsPluginTest, ParseNegativeAxisPassThrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, -1);
}

// 场景4：axis 属性存在但省略 i 键（proto3 省略值为 0 的标量）——按 0 取值
TEST(OnnxGatherElementsPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, 0);
}

// 场景2：axis 缺失（attribute 为空数组）——使用默认值 0，返回 SUCCESS
TEST(OnnxGatherElementsPluginTest, UseDefaultAxisWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, 0);
}

// 场景2：无 attribute 键——使用默认值 0，返回 SUCCESS
TEST(OnnxGatherElementsPluginTest, UseDefaultAxisWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, 0);
}

// 场景4：axis 的 type 不是 INT（误标为 FLOAT，且误带 i=7）——按缺失处理，取默认值 0；
// 属性名匹配但类型不符时不得取用 i 字段
TEST(OnnxGatherElementsPluginTest, IgnoreAxisWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"3.0","i":7}]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, 0);
}

// 场景4：同名 axis 属性重复出现——迁移前 for 循环无 break，后者覆盖前者（取 -1）；
// 无关属性（名不匹配）被忽略
TEST(OnnxGatherElementsPluginTest, LastAxisWinsWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":2},)"
                                               R"({"name":"batch_dims","type":2,"i":9},)"
                                               R"({"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::SUCCESS);
    ExpectDimAttr(op_dest, -1);
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxGatherElementsPluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::FAILED);
}

// 场景3/4：JSON 语法合法但 i 字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxGatherElementsPluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");
    ge::Operator op_dest = CreateOperator("gather_elements");

    EXPECT_EQ(domi::ParseParamsGatherElements(op_src, op_dest), domi::FAILED);
}
