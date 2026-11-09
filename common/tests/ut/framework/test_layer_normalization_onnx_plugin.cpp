/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 用例说明：LayerNormalization onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/layer_normalization_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsLayerNormalization，迁移后保持同名，UT 直接调用
 * domi::ParseParamsLayerNormalization(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_layer_normalization_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/layer_normalization_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsLayerNormalization）：
 *   - 无条件写 original_type（"ai.onnx::17::LayerNormalization"）、DynamicInputRegister("input",3)/
 *     DynamicOutputRegister("output",3)（常量 3/3；UT 以 GetDynamicInputNum/GetDynamicOutputNum 断言）；
 *   - no_beta 由**输入个数**决定（迁移前 node->input_size()==2，解耦后等价读取
 *     op_src.GetInputsSize()==2）：仅 X/Scale 两个输入时为 true，否则 false；该属性不来自
 *     "attribute" JSON；
 *   - axis（仅 type=INT，即 JSON type=2，默认 -1）：i 键缺省按 0；负值原样透传（不归一化）；
 *     写出时**改名为 begin_norm_axis**（int32），不写 "axis"；
 *   - epsilon（仅 type=FLOAT，即 JSON type=1，默认 0.00001）：f 值以 JSON 字符串承载，
 *     解析失败（非数字/空串）→ FAILED；f 键缺省（proto3 省略值为 0 的标量）→ 取 0.0，
 *     **不回落默认值 1e-5**；
 *   - stash_type（仅 type=INT，默认 1）：i 键缺省按 0；
 *   - 三个属性分支相互独立（迁移前为逐个 if，非 else-if）；同名属性重复出现时后出现者生效；
 *   - 写出属性：begin_norm_axis（int32）、epsilon（float）、stash_type（int32）、no_beta（bool）、
 *     name（GetOpName(op_src)）；
 *   - 无 attribute 键 / attribute 非数组 / 空数组：全部保留默认值（-1 / 1e-5 / 1），SUCCESS；
 *   - 非法 attribute JSON（语法错误）→ FAILED（迁移前无此分支，protobuf 由框架保证；迁移后显式判失败）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，构造"op_src 已挂载 n 个输入"；
 *   - 本插件不读取输入数据（无 GetInputConstData / GetInputDesc），全部属性语义来自
 *     op_src 的 "attribute" JSON 字符串；迁移前 node == nullptr → FAILED 的分支在迁移后签名
 *     （const ge::Operator&）下不可能触发，不在覆盖范围；
 *   - 拆图函数 ParseOpToGraphLayerNormalization 不在本次迁移范围，UT 不覆盖。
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
