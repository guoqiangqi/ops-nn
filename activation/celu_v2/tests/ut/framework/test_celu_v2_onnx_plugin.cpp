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
 * 用例说明：Celu（activation/celu_v2 版）onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：activation/celu_v2/framework/celu_onnx_plugin.cpp（迁移前函数名 domi::ParseParamsCelu，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsCelu(const ge::Operator&, ge::Operator&)）。
 * 建议放置：activation/celu_v2/tests/ut/framework/test_celu_v2_onnx_plugin.cpp，
 * include 路径为 "../../../framework/celu_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 注意：同仓 activation/celu/framework/celu_onnx_plugin.cpp（celu 版，另有一份同 basename 文件）
 * 的语义与本文件覆盖的 celu_v2 版**不同**，本 UT 只覆盖 celu_v2 版自身语义，不得按 celu 版的
 * alpha1/alpha2/alpha3 假设改写：
 *   - 迁移前（本文件覆盖的 celu_v2）**无条件**先写 "alpha"（float，默认 1.0）；alpha 属性命中时
 *     只更新 alpha1/alpha2，**不更新 "alpha"**——"alpha" 恒为 1.0；
 *   - 迁移前（celu 版）无条件写 alpha1/alpha2/alpha3 三个 float，从不写 "alpha"。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsCelu）：
 *   - 无条件向 op_dest 写属性 "alpha"（float，值恒为 1.0），返回 SUCCESS；
 *   - 仅当属性 alpha 存在且 type=FLOAT（JSON type=1）时，才写 alpha1 = alpha2 = 该值；
 *     属性缺失 / type 不符（含 type 键缺省，proto3 零值为 0=UNDEFINED）时**不写** alpha1/alpha2
 *     （op_dest 上不存在这两个属性，而非写默认值）——与迁移前 SetAttr 只在 if 分支内执行一致；
 *   - alpha 值为 0 时 GE/proto3 序列化省略 "f" 字段：必须按 0.0 写入 alpha1/alpha2，
 *     不能落回默认 1.0（"缺 f 键"不等于"属性缺失"，迁移前 attr.f() 取到 0.0）；
 *   - 负值等任意浮点值原样透传，迁移前无范围校验、无夹取（负 alpha 也照写）；
 *   - attribute 逐条扫描且无 break：同名 alpha 重复出现时后出现者生效；后出现的同名属性若
 *     type 不符则整条忽略，不影响先前已写入的值；
 *   - 无 attribute 键 / attribute 为空数组 / attribute 非数组 / 数组元素不是对象：
 *     仅保留 "alpha"=1.0 默认，返回 SUCCESS；
 *   - attribute JSON 非法、或 alpha 的 f 字符串不可解析为浮点：返回 FAILED
 *     （f 以 JSON 字符串承载，如 "f":"0.5"；迁移前 protobuf 恒合法，此为迁移后显式失败分支）。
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

// 校验 op_dest 上不存在名为 name 的属性（迁移前条件不命中时不 SetAttr，可观测为属性缺失）
void ExpectAttrAbsent(const ge::Operator& op_dest, const char* name)
{
    float value = 0.0f;
    EXPECT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——alpha=0.5 透传给 alpha1/alpha2；"alpha" 属性恒为默认 1.0（不被 alpha 覆盖）
TEST(OnnxCeluV2PluginTest, ParseAlphaWritesAlpha1AndAlpha2)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 1.0f);
    ExpectFloatAttr(op_dest, "alpha1", 0.5f);
    ExpectFloatAttr(op_dest, "alpha2", 0.5f);
}

// 场景1：负值合法变体——迁移前无范围校验，alpha=-2.5 原样写入 alpha1/alpha2；"alpha" 仍为 1.0
TEST(OnnxCeluV2PluginTest, ParseNegativeAlphaWithoutValidation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"-2.5"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 1.0f);
    ExpectFloatAttr(op_dest, "alpha1", -2.5f);
    ExpectFloatAttr(op_dest, "alpha2", -2.5f);
}

// 场景4：proto3 零值缺键——alpha 值为 0 时 GE 序列化省略 "f" 字段（属性在但 f 缺省），
// 必须写入 alpha1=alpha2=0.0，不能落回默认 1.0（对齐迁移前 attr.f() 取到 0.0）
TEST(OnnxCeluV2PluginTest, ParseAlphaZeroWithFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 1.0f);
    ExpectFloatAttr(op_dest, "alpha1", 0.0f);
    ExpectFloatAttr(op_dest, "alpha2", 0.0f);
}

// 场景2：alpha 缺失（attribute 里有其它属性）——只写 "alpha"=1.0，alpha1/alpha2 不存在，返回 SUCCESS
TEST(OnnxCeluV2PluginTest, UseDefaultsWhenAlphaMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"beta","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 1.0f);
    ExpectAttrAbsent(op_dest, "alpha1");
    ExpectAttrAbsent(op_dest, "alpha2");
}

// 场景2：无 attribute 键 / 空数组——op_dest 只有 "alpha"=1.0，alpha1/alpha2 不存在，返回 SUCCESS
TEST(OnnxCeluV2PluginTest, UseDefaultsWhenNoAttributeData)
{
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("celu");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
        ExpectAttrAbsent(op_dest, "alpha1");
        ExpectAttrAbsent(op_dest, "alpha2");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("celu2");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
        ExpectAttrAbsent(op_dest, "alpha1");
        ExpectAttrAbsent(op_dest, "alpha2");
    }
}

// 场景4：type 不符按缺失处理——type=2(INT) 与 type 键缺省(0=UNDEFINED) 两种形态都不写 alpha1/alpha2
TEST(OnnxCeluV2PluginTest, IgnoreAlphaWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"i":5}]})");
        ge::Operator op_dest = CreateOperator("celu");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
        ExpectAttrAbsent(op_dest, "alpha1");
        ExpectAttrAbsent(op_dest, "alpha2");
    }
    {
        // type 键缺省：proto3 零值序列化省略，JSON 里 type 缺省即 0=UNDEFINED ≠ FLOAT
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","f":"0.5"}]})");
        ge::Operator op_dest = CreateOperator("celu2");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
        ExpectAttrAbsent(op_dest, "alpha1");
        ExpectAttrAbsent(op_dest, "alpha2");
    }
}

// 场景4：同名属性重复出现——迁移前为无 break 的顺序遍历，后出现者生效（0.5 → 2.0）；
// 其后出现的同名属性 type 不符（STRING）则整条忽略，不覆盖已写入的 2.0
TEST(OnnxCeluV2PluginTest, LastDuplicateAlphaWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},{"name":"alpha","type":1,"f":"2.0"},)"
        R"({"name":"alpha","type":3,"s":"9.0"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 1.0f);
    ExpectFloatAttr(op_dest, "alpha1", 2.0f);
    ExpectFloatAttr(op_dest, "alpha2", 2.0f);
}

// 场景2/4：attribute 键存在但不是数组（对象 / 数字）、数组元素不是对象——均按默认处理，返回 SUCCESS
TEST(OnnxCeluV2PluginTest, NonArrayOrNonObjectAttributeUsesDefaults)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        ge::Operator op_dest = CreateOperator("celu");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
        ExpectAttrAbsent(op_dest, "alpha1");
        ExpectAttrAbsent(op_dest, "alpha2");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[5]})");
        ge::Operator op_dest = CreateOperator("celu2");
        EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
        ExpectAttrAbsent(op_dest, "alpha1");
        ExpectAttrAbsent(op_dest, "alpha2");
    }
}

// 场景3：非法 attribute JSON——截断 / 语法错误均返回 FAILED
TEST(OnnxCeluV2PluginTest, ReturnFailedWhenAttributeJsonInvalid)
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

// 场景3：alpha 存在但 f 字符串不可解析为浮点（"f":"abc"）——StrToFloat 失败返回 FAILED
TEST(OnnxCeluV2PluginTest, ReturnFailedWhenAlphaStringNotNumeric)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"abc"}]})");
    ge::Operator op_dest = CreateOperator("celu");

    EXPECT_EQ(domi::ParseParamsCelu(op_src, op_dest), domi::FAILED);
}
