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

#include "../../../src/framework/layer_normalization_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前 no_beta 来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
ge::Operator CreateSourceOperatorWithInputs(size_t input_num)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op_dest, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——axis/epsilon/stash_type 全部生效；axis 改名写为 begin_norm_axis（int32），
// epsilon 为 float，name 取自 op_src，no_beta=false（op_src 未挂载输入）
TEST(OnnxLayerNormalizationPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"epsilon","type":1,"f":"0.25"},)"
                                               R"({"name":"stash_type","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("layernorm");
    int32_t axis_alias = 0;

    EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "begin_norm_axis", 1);
    ExpectFloatAttr(op_dest, "epsilon", 0.25f);
    ExpectInt32Attr(op_dest, "stash_type", 0);
    ExpectBoolAttr(op_dest, "no_beta", false);
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::17::LayerNormalization");
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 3);   // 常量 INPUT_NUM
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 3); // 常量 OUTPUT_NUM
    // 只写改名后的 begin_norm_axis，不写 "axis"
    EXPECT_EQ(op_dest.GetAttr("axis", axis_alias), ge::GRAPH_FAILED);
}

// 场景2：属性缺失——无 attribute 键 / 空数组：begin_norm_axis=-1、epsilon=1e-5、stash_type=1，
// no_beta=false，返回 SUCCESS
TEST(OnnxLayerNormalizationPluginTest, UseDefaultsWhenAttributeMissing)
{
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("layernorm");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "begin_norm_axis", -1);
        ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
        ExpectInt32Attr(op_dest, "stash_type", 1);
        ExpectBoolAttr(op_dest, "no_beta", false);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("layernorm");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "begin_norm_axis", -1);
        ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
        ExpectInt32Attr(op_dest, "stash_type", 1);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        ge::Operator op_dest = CreateOperator("layernorm");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectInt32Attr(op_dest, "begin_norm_axis", -1);
        ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
    }
}

// 场景2：no_beta 由输入个数决定——输入个数为 2 时 no_beta=true；3/1/0 时 false
TEST(OnnxLayerNormalizationPluginTest, SetNoBetaWhenTwoInputs)
{
    {
        ge::Operator op_src = CreateSourceOperatorWithInputs(2);
        ge::Operator op_dest = CreateOperator("layernorm");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "no_beta", true);
    }
    {
        ge::Operator op_src = CreateSourceOperatorWithInputs(3);
        ge::Operator op_dest = CreateOperator("layernorm");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "no_beta", false);
    }
    {
        ge::Operator op_src = CreateSourceOperatorWithInputs(1);
        ge::Operator op_dest = CreateOperator("layernorm");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
        ExpectBoolAttr(op_dest, "no_beta", false);
    }
}

// 场景4：proto3 零值缺键——axis/stash_type 属性存在但 i 键缺省 → 取 0（**不是**默认值 -1/1）；
// 输入个数为 2 时 no_beta 仍为 true
TEST(OnnxLayerNormalizationPluginTest, ParseZeroIntKeysOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2},{"name":"stash_type","type":2}]})");
    ge::Operator op_dest = CreateOperator("layernorm");

    EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "begin_norm_axis", 0);
    ExpectInt32Attr(op_dest, "stash_type", 0);
    ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
}

// 场景4：属性存在但 f 键缺省（proto3 省略值为 0 的标量）→ epsilon 取 0.0，
// **不回落默认值 0.00001**（迁移前 attr.f() 即 0.0）
TEST(OnnxLayerNormalizationPluginTest, ParseZeroEpsilonWhenFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1}]})");
    ge::Operator op_dest = CreateOperator("layernorm");

    EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 0.0f);
    ExpectInt32Attr(op_dest, "begin_norm_axis", -1);
}

// 场景3：epsion 的 f 值非法（非数字 / 空串）→ FAILED
TEST(OnnxLayerNormalizationPluginTest, ReturnFailedWhenEpsilonFFieldInvalid)
{
    ge::Operator op_dest = CreateOperator("layernorm");

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"not-float"}]})");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":""}]})");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::FAILED);
    }
}

// 场景4：属性 type 与声明不符按缺失处理——axis 误标 FLOAT、epsilon 误标 INT、stash_type 误标 INTS，
// 均不参与解析（保留默认值 -1 / 1e-5 / 1）
TEST(OnnxLayerNormalizationPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"1"},)"
                                               R"({"name":"epsilon","type":2,"i":1},)"
                                               R"({"name":"stash_type","type":7,"ints":[0]}]})");
    ge::Operator op_dest = CreateOperator("layernorm");

    EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "begin_norm_axis", -1);
    ExpectFloatAttr(op_dest, "epsilon", 0.00001f);
    ExpectInt32Attr(op_dest, "stash_type", 1);
}

// 场景4：负值/非默认值原样透传——axis=-3 不归一化，stash_type=2 原样写出，epsilon 为显式 0
TEST(OnnxLayerNormalizationPluginTest, ParseNegativeAxisAndExplicitValues)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-3},)"
                                               R"({"name":"epsilon","type":1,"f":"0"},)"
                                               R"({"name":"stash_type","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("layernorm");

    EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "begin_norm_axis", -3);
    ExpectFloatAttr(op_dest, "epsilon", 0.0f);
    ExpectInt32Attr(op_dest, "stash_type", 2);
}

// 场景1/4：同名属性重复出现——顺序遍历、直接覆盖，后出现者生效（epsilon 0.5 → 0.25）
TEST(OnnxLayerNormalizationPluginTest, LastDuplicateWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.5"},)"
                                               R"({"name":"epsilon","type":1,"f":"0.25"},)"
                                               R"({"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("layernorm");

    EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 0.25f);
    ExpectInt32Attr(op_dest, "begin_norm_axis", 2);
}

// 场景3：非法 attribute JSON——截断 / 语法错误 → FAILED
TEST(OnnxLayerNormalizationPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("layernorm");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1})");
        EXPECT_EQ(domi::ParseParamsLayerNormalization(op_src, op_dest), domi::FAILED);
    }
}
