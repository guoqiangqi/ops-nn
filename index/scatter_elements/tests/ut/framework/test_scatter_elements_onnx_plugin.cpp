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

#include "../../../framework/scatter_elements_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectIntAttr(const ge::Operator& op_dest, const char* name, int expect)
{
    int value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectStringAttr(const ge::Operator& op_dest, const char* name, const std::string& expect)
{
    std::string value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——axis（INT）与 reduction（STRING，opset16+）同时生效
TEST(OnnxScatterElementsPluginTest, ParseAxisAndReduction)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"reduction","type":3,"s":"add"}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", 1);
    ExpectStringAttr(op_dest, "reduction", "add");
}

// 场景2：属性缺失（空属性数组 / 无 attribute 键）→ axis=0、reduction="none"
TEST(OnnxScatterElementsPluginTest, UseDefaultsWhenAttributesMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 0);
        ExpectStringAttr(op_dest, "reduction", "none");
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 0);
        ExpectStringAttr(op_dest, "reduction", "none");
    }
}

// 场景1/4：负 axis 原样透传（不做归一化、不做范围校验）
TEST(OnnxScatterElementsPluginTest, ParseNegativeAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", -1);
}

// 场景4：reduction 属性存在但缺 s 键（proto3 省略空串，含显式 "s":""）→ ""，
// 不得落回默认值 "none"
TEST(OnnxScatterElementsPluginTest, ParseEmptyReductionWhenSKeyMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":""}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "");
    }
}

// 场景4：axis 属性存在但缺 i 键（proto3 零值省略）→ 0
TEST(OnnxScatterElementsPluginTest, ParseZeroAxisWhenIKeyMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", 0);
}

// 场景4：同名 axis 重复——迁移前无 break，后出现者覆盖前者（2，不是 1）
TEST(OnnxScatterElementsPluginTest, LastAxisWinsWithoutBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", 2);
}

// 场景4：同名 reduction 重复——迁移前有 break，先出现者生效（"add"，不是 "mul"）
TEST(OnnxScatterElementsPluginTest, FirstReductionStringWinsWithBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"add"},)"
                                               R"({"name":"reduction","type":3,"s":"mul"}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectStringAttr(op_dest, "reduction", "add");
}

// 场景4：reduction 的 type 与声明不符按缺失处理——首个 FLOAT 类型的 reduction 被跳过，
// 继续扫到合法的 STRING；全部不符则保留默认值 "none"
TEST(OnnxScatterElementsPluginTest, SkipReductionWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":1,"f":"0.5"},)"
                                                   R"({"name":"reduction","type":3,"s":"add"}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "add");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":2,"i":1}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "none");
    }
}

// 场景4：axis 无 type 校验——任何名为 axis 的属性都参与，取值只看 i 键：
// INTS 类型（无 i 键）→ 0；FLOAT 类型但带 i 键 → 原样取 i 值
TEST(OnnxScatterElementsPluginTest, ParseAxisWithoutTypeCheck)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":7,"ints":[3]}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 0);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"i":5}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 5);
    }
}

// 场景3：字段类型非法——axis 的 "i":"1"（字符串）/ reduction 的 s 为数组 → nlohmann 类型异常
// → FAILED
TEST(OnnxScatterElementsPluginTest, ReturnFailedWhenFieldTypeInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":[1]}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
}

// 场景3：非法 attribute JSON——截断 / 非法字面量 → FAILED
TEST(OnnxScatterElementsPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("scatterelements");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1})");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator("not json at all");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
}
