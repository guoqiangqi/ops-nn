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
 * 用例说明：Selu onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：activation/selu/framework/selu_onnx_plugin.cpp（迁移前函数名 domi::ParseParamsSelu，
 * PascalCase，迁移后保持同名，UT 直接调用 domi::ParseParamsSelu(const ge::Operator&, ge::Operator&)）。
 * 建议放置：activation/selu/tests/ut/framework/test_selu_onnx_plugin.cpp，
 * include 路径为 "../../../framework/selu_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsSelu）：
 *   - 属性 alpha / gamma（仅 type=FLOAT，即 JSON type=1；迁移前有 attr.type() 校验）：
 *     读取为局部变量，内置默认值 alpha=1.67326324235、gamma=1.05070098736（float 字面量）；
 *   - 属性缺失 / 无 attribute 键 / attribute 非数组 / type 非 FLOAT（含 type 键缺省=0）：
 *     按缺失处理，保持内置默认值，返回 SUCCESS；
 *   - 属性存在但 "f" 键缺省：按 0.0 取值（proto3 序列化省略值为 0 的 f 字段，迁移前 attr.f() 也取到 0.0），
 *     **不回落**内置默认值 —— "属性存在但 f 缺省"与"属性缺失"是两种不同场景，必须区分覆盖；
 *   - 校验分支（迁移前原样保留）：|alpha - 1.67326324235| > 1e-5 或 |gamma - 1.05070098736| > 1e-5
 *     即记录日志并返回 FAILED。Ascend Selu 算子无 alpha/gamma 属性（op def 中 alpha/scale 为固定常数），
 *     迁移前即"只接受默认值"：显式非默认 alpha/gamma 的模型转换必须失败，这是本算子最关键的失败分支；
 *     容差为 1e-5（不是精确相等），默认值附近 1e-5 以内的取值仍返回 SUCCESS；
 *   - 与迁移前一致：解析函数**不向 op_dest 写任何属性**（迁移前没有 SetAttr），校验通过返回 SUCCESS；
 *   - attribute JSON 非法（截断/语法错误）：返回 FAILED（迁移新增的显式失败分支）。
 *
 * 覆盖边界说明：本插件不读取任何输入（无 GetInputConstData / GetInputDesc / GetInputsSize），全部语义
 * 来自 op_src 的 "attribute" JSON 字符串属性，UT 可完整覆盖。迁移前 op_src 为空指针时返回 FAILED 的
 * 分支，在迁移后签名（const ge::Operator&）下不可能触发，不在覆盖范围。
 * attribute JSON 中 float 属性按字符串承载（如 "f":"0.25"），非数值；对应仓内迁移参考实现的
 * StrToFloat 读取（f 为非数字字符串时解析失败 → FAILED）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/selu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上不存在名为 name 的属性：迁移前 Selu 解析函数不向 op_dest 写任何属性
void ExpectAttrAbsent(const ge::Operator& op_dest, const char* name)
{
    float value = 0.0f;
    EXPECT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_FAILED);
}
} // namespace

// 场景2：属性缺失——alpha/gamma 均保留内置默认值（1.67326324235 / 1.05070098736），返回 SUCCESS；
// 且迁移前不向 op_dest 写任何属性（写了 alpha/gamma 即迁移走样，任务书要求 op_dest 参数序列一致）
TEST(OnnxSeluPluginTest, UseDefaultAlphaGammaWhenAttributesEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::SUCCESS);
    ExpectAttrAbsent(op_dest, "alpha");
    ExpectAttrAbsent(op_dest, "gamma");
}

// 场景2：op_src 上完全没有 "attribute" 键——同样保留默认值，返回 SUCCESS
TEST(OnnxSeluPluginTest, UseDefaultAlphaGammaWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::SUCCESS);
}

// 场景2：attribute 键存在但不是数组（{"attribute":{}}）——按属性缺失处理，返回 SUCCESS
TEST(OnnxSeluPluginTest, KeepDefaultsWhenAttributeKeyNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::SUCCESS);
}

// 场景1：正常解析——alpha/gamma 显式写为默认值（ONNX 导出器常显式写出默认属性），
// 与插件内置常量在 float 精度下相等，返回 SUCCESS
TEST(OnnxSeluPluginTest, AcceptExplicitDefaultAlphaGamma)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.67326324235"},)"
                                               R"({"name":"gamma","type":1,"f":"1.05070098736"}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::SUCCESS);
}

// 场景4：容差边界（容差之内）——取值与默认值相差约 2.03e-06（< 1e-5），返回 SUCCESS；
// 迁移前判据是 fabs(alpha - ALPHA_DEFAULT) > 1e-5 而非精确相等，改成 == 比较即会被本用例抓住
TEST(OnnxSeluPluginTest, AcceptAlphaGammaWithinTolerance)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.6732652"},)"
                                               R"({"name":"gamma","type":1,"f":"1.050703"}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::SUCCESS);
}

// 场景3：alpha 显式非默认（1.7）——迁移前校验不通过，返回 FAILED（gamma 显式默认，排除干扰）
TEST(OnnxSeluPluginTest, RejectNonDefaultAlpha)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.7"},)"
                                               R"({"name":"gamma","type":1,"f":"1.05070098736"}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
}

// 场景3：gamma 显式非默认（1.2）——返回 FAILED（alpha 显式默认，排除干扰；两侧判据相互独立）
TEST(OnnxSeluPluginTest, RejectNonDefaultGamma)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.67326324235"},)"
                                               R"({"name":"gamma","type":1,"f":"1.2"}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
}

// 场景4：容差边界（容差之外）——alpha 与默认值相差约 1.68e-05（> 1e-5，但仍很接近默认值），
// 返回 FAILED；容差被放大（如按 1e-3 判）或判据写反都会被本用例抓住
TEST(OnnxSeluPluginTest, RejectAlphaDiffBeyondTolerance)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.67328"},)"
                                               R"({"name":"gamma","type":1,"f":"1.05070098736"}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
}

// 场景4：proto3 零值缺键——alpha 属性存在（type=FLOAT）但省略 "f" 字段，实际值按 0.0，
// 与默认值相差远超容差，返回 FAILED（若实现让缺键回落默认值，本用例失败）
TEST(OnnxSeluPluginTest, RejectZeroAlphaWhenFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
}

// 场景4：proto3 零值缺键——gamma 属性存在但省略 "f" 字段，按 0.0 取值，返回 FAILED
// （alpha 显式默认，排除干扰；"属性存在但 f 缺省"不等于"属性缺失"）
TEST(OnnxSeluPluginTest, RejectZeroGammaWhenFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"1.67326324235"},{"name":"gamma","type":1}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
}

// 场景4：type 与声明不符按缺失处理——alpha 误标为 INT（type=2，i=0）、gamma 缺省 type 键（=0）
// 但带 f 值：两条都不满足 type==FLOAT，均按缺失处理保持默认值，返回 SUCCESS
// （若实现漏掉 type 校验，alpha 会被置 0、gamma 会被置 5.0，均超出容差返回 FAILED，本用例即失败）
TEST(OnnxSeluPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":2,"i":0},{"name":"gamma","f":"5.0"}]})");
    ge::Operator op_dest = CreateOperator("selu");

    EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::SUCCESS);
}

// 场景3：非法 attribute JSON——截断 / 语法错误均返回 FAILED
TEST(OnnxSeluPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("selu");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.6732652"})");
        EXPECT_EQ(domi::ParseParamsSelu(op_src, op_dest), domi::FAILED);
    }
}
