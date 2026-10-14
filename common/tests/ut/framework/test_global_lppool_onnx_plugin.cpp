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

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/global_lppool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectPFloatAttr(const ge::Operator& op_dest, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr("p", value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——唯一属性 p=3 被读到，写出 float p=3
TEST(OnnxGlobalLpPoolPluginTest, ParseExplicitP)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, 3.0f);
}

// 场景1/4：p 为负值原样透传（无范围校验）
TEST(OnnxGlobalLpPoolPluginTest, ParseNegativeP)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2,"i":-4}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, -4.0f);
}

// 场景4：**读最后一个属性、不比较属性名**——p 在最后时生效
TEST(OnnxGlobalLpPoolPluginTest, LastAttributeWinsWhenPIsLast)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},{"name":"p","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, 3.0f);
}

// 场景4：**读最后一个属性、不比较属性名**——p 在前而后面还有其它属性时，p 被后面的属性覆盖为
// 其 i 字段值（浮点属性无 i 键 → 0），证明插件确实"遍历所有属性逐个覆盖"
TEST(OnnxGlobalLpPoolPluginTest, LastAttributeOverridesP)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"p","type":2,"i":3},{"name":"alpha","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, 0.0f);
}

// 场景4：proto3 零值缺键——属性在但 i 键缺省 → 取值 0（**不回落默认值 2**）
TEST(OnnxGlobalLpPoolPluginTest, ParseZeroWhenIKeyOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, 0.0f);
}

// 场景4：无 type 校验——type=INTS(7) 的属性带的 ints 列表不读，i 键缺省 → 0
TEST(OnnxGlobalLpPoolPluginTest, ReadIKeyWithoutTypeCheck)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, 0.0f);
}

// 场景4：int64→float 精度边界——2^24+1 = 16777217 不可被 float 精确表示，
// 四舍六入五成双后为 16777216.0f
TEST(OnnxGlobalLpPoolPluginTest, ParseLargeIntRoundedToFloat)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2,"i":16777217}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    ExpectPFloatAttr(op_dest, 16777216.0f);
}

// 场景2：默认值——无 attribute 键 / 空数组 / attribute 非数组：p 保持初值 2
TEST(OnnxGlobalLpPoolPluginTest, UseDefaultPWhenNoAttributes)
{
    {
        ge::Operator op_src = CreateOperator("src"); // 完全无 "attribute" 键
        ge::Operator op_dest = CreateOperator("global_lppool");
        EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectPFloatAttr(op_dest, 2.0f);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("global_lppool");
        EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectPFloatAttr(op_dest, 2.0f);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        ge::Operator op_dest = CreateOperator("global_lppool");
        EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
        ExpectPFloatAttr(op_dest, 2.0f);
    }
}

// 场景1/4：只写 "p" 一个属性——不写 name / original_type / attribute，也不写属性名以外的键
TEST(OnnxGlobalLpPoolPluginTest, OnlyPAttributeWritten)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("global_lppool");
    std::string str_value;
    int32_t int_value = 0;

    EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("p", int_value), ge::GRAPH_FAILED); // p 必须是 float，不是 int
    ExpectPFloatAttr(op_dest, 2.0f);
}

// 场景3：非法 attribute JSON——语法错误 → FAILED（迁移后新增分支）
TEST(OnnxGlobalLpPoolPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("global_lppool");
        EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2,"i":3})");
        ge::Operator op_dest = CreateOperator("global_lppool");
        EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"p","type":2,"i":"3"}]})");
        ge::Operator op_dest = CreateOperator("global_lppool");
        EXPECT_EQ(domi::ParseParamsGlobalLpPool(op_src, op_dest), domi::FAILED);
    }
}
