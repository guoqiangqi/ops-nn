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
 * 用例说明：Celu onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：activation/celu/framework/celu_onnx_plugin.cpp（迁移前函数名 domi::ParseParamsCelu，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsCelu(const ge::Operator&, ge::Operator&)）。
 * 建议放置：activation/celu/tests/ut/framework/test_celu_onnx_plugin.cpp，
 * include 路径为 "../../../framework/celu_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 同仓另有第二条同算子条目 activation/celu_v2/framework/celu_onnx_plugin.cpp：两者语义**不一致**，
 * 本 UT 只覆盖 celu（v1），未覆盖 celu_v2：
 *   - celu（本文件覆盖）：始终写 alpha1/alpha2/alpha3 三个 float 属性（默认均 1.0），alpha 只驱动
 *     alpha1/alpha2 且与 alpha3 相互独立，从不写 "alpha" 属性；注册 opset 12~18，ImplyType::CUSTOM；
 *   - celu_v2（未覆盖，另一份实现）：始终写 "alpha"（默认 1.0），alpha1/alpha2 仅在存在 alpha 属性时
 *     才写，且不存在 alpha3；注册 opset 8~18，ImplyType::TVM。为 v2 单独建 UT 需按其自身语义另写。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsCelu）：
 *   - 始终向 op_dest 写入属性 alpha1/alpha2/alpha3（float，默认值均为 1.0），返回 SUCCESS；
 *   - 属性 alpha（仅 type=FLOAT，即 JSON type=1）→ alpha1 = alpha2 = alpha，alpha3 不受影响；
 *   - 属性 alpha3（仅 type=FLOAT，即 JSON type=1）→ alpha3 = alpha3，alpha1/alpha2 不受影响；
 *     两者相互独立（alpha3 不是 alpha 的别名）；
 *   - alpha（或 alpha3）值为 0 时按 0.0 透传（值以 JSON 字符串承载，如 "f":"0"；GE/proto3 序列化会
 *     省略值为 0 的 f 字段，此时缺键也必须写 0.0，不能落回默认 1.0）——「值为 0 / 缺 f 键」
 *     不等于「属性缺失」，迁移前无任何 0 值特殊处理；
 *   - alpha/alpha3 的 type 不是 FLOAT（含 type 键缺省为 0=UNDEFINED）时按缺失处理，保留默认值 1.0，
 *     返回 SUCCESS；
 *   - 负值等任意浮点值原样透传，迁移前无范围校验、无夹取；
 *   - attribute 逐条扫描且无 break：同名属性重复出现时后出现者生效；
 *   - 无 attribute 键 / attribute 为空数组 / attribute 非数组：全部保留默认值 1.0，返回 SUCCESS；
 *   - attribute JSON 非法：返回 FAILED（迁移新增的显式失败分支）。
 *
 * 覆盖边界说明：本插件不读取任何输入（无 GetInputConstData / GetInputDesc / GetInputsSize），
 * 全部语义来自 op_src 的 "attribute" JSON 字符串属性，UT 可完整覆盖；迁移前 op_src 为空指针时
 * 返回 FAILED 的分支在迁移后签名（const ge::Operator&）下不可能触发，不在覆盖范围。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/celu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 float、数值等于 expect
// （GE 的 GetAttr 整型与浮点不可互读：可抓出把 float 写成整数的问题）
void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——alpha 与 alpha3 均存在时各写各的属性（alpha 驱动 alpha1/alpha2，alpha3 独立）
TEST(OnnxCeluPluginTest, ParseAlphaAndAlpha3)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},{"name":"alpha3","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 0.5f);
    ExpectFloatAttr(op_dest, "alpha2", 0.5f);
    ExpectFloatAttr(op_dest, "alpha3", 2.0f);
}

// 场景1：仅 alpha——alpha1/alpha2 取实际值，alpha3 保持默认 1.0（alpha 不透传给 alpha3）
TEST(OnnxCeluPluginTest, ParseAlphaOnlyKeepsDefaultAlpha3)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 0.25f);
    ExpectFloatAttr(op_dest, "alpha2", 0.25f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景1：仅 alpha3——alpha3 取实际值，alpha1/alpha2 保持默认 1.0（alpha3 不透传给 alpha1/alpha2）
TEST(OnnxCeluPluginTest, ParseAlpha3OnlyKeepsDefaultAlpha)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha3","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 1.0f);
    ExpectFloatAttr(op_dest, "alpha2", 1.0f);
    ExpectFloatAttr(op_dest, "alpha3", 3.0f);
}

// 场景4：proto3 零值缺键——alpha/alpha3 的值为 0 时 GE 序列化省略 "f" 字段，
// 必须按 0.0 写入，不能落回默认 1.0（对齐迁移前 attr.f() 取到 0.0 的语义）
TEST(OnnxCeluPluginTest, ParseZeroValuesWithFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1},{"name":"alpha3","type":1}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 0.0f);
    ExpectFloatAttr(op_dest, "alpha2", 0.0f);
    ExpectFloatAttr(op_dest, "alpha3", 0.0f);
}

// 场景2：属性缺失 / 无 attribute 键——全部使用默认值 1.0，返回 SUCCESS；
// 且迁移前只写 alpha1/alpha2/alpha3，不写 "alpha" 属性（写入 "alpha" 属 celu_v2 语义，属迁移走样）
TEST(OnnxCeluPluginTest, UseDefaultValuesWhenNoAttributeData)
{
    ge::Operator op_dest = CreateOperator("celu");
    float alpha = 0.0f;

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    }
    ExpectFloatAttr(op_dest, "alpha1", 1.0f);
    ExpectFloatAttr(op_dest, "alpha2", 1.0f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
    EXPECT_EQ(op_dest.GetAttr("alpha", alpha), ge::GRAPH_FAILED);

    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest2 = CreateOperator("celu2");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest2), domi::SUCCESS);
        ExpectFloatAttr(op_dest2, "alpha1", 1.0f);
        ExpectFloatAttr(op_dest2, "alpha2", 1.0f);
        ExpectFloatAttr(op_dest2, "alpha3", 1.0f);
    }
}

// 场景2：attribute 键存在但不是数组（{"attribute":{}}）——同样保留默认值 1.0，返回 SUCCESS
TEST(OnnxCeluPluginTest, KeepDefaultsWhenAttributeIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 1.0f);
    ExpectFloatAttr(op_dest, "alpha2", 1.0f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景4：alpha 的 type 不是 FLOAT（误标为 INT）——迁移前 type 校验不通过按缺失处理，取默认值 1.0
TEST(OnnxCeluPluginTest, IgnoreAlphaWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 1.0f);
    ExpectFloatAttr(op_dest, "alpha2", 1.0f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景4：type 键缺省（proto3 零值，type=0=UNDEFINED ≠ FLOAT）——按缺失处理，取默认值 1.0
TEST(OnnxCeluPluginTest, IgnoreAttributesWithTypeFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","i":5},{"name":"alpha3","f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 1.0f);
    ExpectFloatAttr(op_dest, "alpha2", 1.0f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景4：alpha3 的 type 不是 FLOAT（误标为 INTS 列表）——alpha3 取默认值 1.0，且不影响 alpha 的写入
TEST(OnnxCeluPluginTest, IgnoreAlpha3WithMismatchedTypeKeepsAlpha)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"},{"name":"alpha3","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 0.25f);
    ExpectFloatAttr(op_dest, "alpha2", 0.25f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景4：负值边界——迁移前无范围校验、无夹取，alpha 为负时原样透传给 alpha1/alpha2
TEST(OnnxCeluPluginTest, ParseNegativeAlphaWithoutValidation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"-0.5"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", -0.5f);
    ExpectFloatAttr(op_dest, "alpha2", -0.5f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景4：同名属性重复出现——迁移前为无 break 的顺序遍历，后出现者生效（alpha1/alpha2 = 0.25）
TEST(OnnxCeluPluginTest, LastDuplicateAlphaWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},{"name":"alpha","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha1", 0.25f);
    ExpectFloatAttr(op_dest, "alpha2", 0.25f);
    ExpectFloatAttr(op_dest, "alpha3", 1.0f);
}

// 场景3：非法 attribute JSON——截断 / 语法错误均返回 FAILED
TEST(OnnxCeluPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("celu");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"})");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::FAILED);
    }
}
