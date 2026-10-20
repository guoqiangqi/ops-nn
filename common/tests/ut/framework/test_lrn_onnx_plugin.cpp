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
 * 用例说明：LRN onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/lrn_onnx_plugin.cpp（迁移前函数名 domi::ParseParamsLRN，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsLRN(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_lrn_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/lrn_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsLRN）：
 *   - 属性按 name **命中即取，不做任何 type 校验**（迁移前 if/else-if 链直接取 attr.f()/attr.i()，
 *     与 alpha 属性真实 type 无关）：alpha（float，默认 0.0001）、beta（float，默认 0.75）、
 *     bias（float，默认 1.0）取 f 值；size（int32）取 i 值；
 *   - f 值以 JSON 字符串承载（"f":"0.25"），StrToFloat 解析失败（非数字/空串）→ FAILED；
 *     f 键缺省（proto3 省略值为 0 的标量）→ 该属性取 0.0（如 alpha=0），**不回落默认值**；
 *   - size 为**必选属性**：无任何名为 size 的属性（含无 attribute 键 / 空数组 / 非数组）→ FAILED；
 *   - size==0 → FAILED（迁移前注释为 "Attr size must be odd num"，但**并不校验奇数**，size 为偶数
 *     同样通过）；
 *   - 解析阶段数值变换：写出的 alpha = 属性 alpha / size；depth_radius = (size-1)/2（整数除法），
 *     写错必然改变内核行为；
 *   - 写出属性：depth_radius（int32）、bias（float）、alpha（float，已除 size）、beta（float）、
 *     norm_region（string，恒 "ACROSS_CHANNELS"）；不写 name/original_type；
 *   - 无范围校验：alpha 为负等原值参与运算；
 *   - 同名属性重复出现时后出现者生效（顺序遍历、直接覆盖）；
 *   - 其它属性名一律忽略；
 *   - 非法 attribute JSON（语法错误）→ FAILED（迁移前无此分支，protobuf 由框架保证；迁移后显式判失败）。
 *
 * 覆盖边界说明：本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc），全部属性语义
 * 来自 op_src 的 "attribute" JSON 字符串，UT 可完整覆盖；迁移前 node == nullptr → FAILED 的
 * 分支在迁移后签名（const ge::Operator&）下不可能触发，不在覆盖范围。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../src/framework/lrn_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}

// depth_radius 按 int32_t 读取（迁移前即 int32_t 直传；GE 整型按数值存取，写出值与读取值一致）
void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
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

// 场景1：正常解析——alpha/beta/bias 与 size 全部生效；alpha 写完后再除以 size（1.0/5=0.2）、
// depth_radius=(5-1)/2=2，norm_region 恒 ACROSS_CHANNELS
TEST(OnnxLrnPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.0"},)"
                                               R"({"name":"beta","type":1,"f":"0.75"},)"
                                               R"({"name":"bias","type":1,"f":"2.0"},)"
                                               R"({"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("lrn");

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "depth_radius", 2);
    ExpectFloatAttr(op_dest, "alpha", 0.2f);
    ExpectFloatAttr(op_dest, "beta", 0.75f);
    ExpectFloatAttr(op_dest, "bias", 2.0f);
    ExpectStringAttr(op_dest, "norm_region", "ACROSS_CHANNELS");
}

// 场景2：仅 size（其余属性缺失）——alpha/beta/bias 取迁移前默认值（0.0001/0.75/1.0），
// 写出的 alpha 仍为"默认值 / size"，depth_radius 由 size 推导
TEST(OnnxLrnPluginTest, UseDefaultFloatValuesWhenAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("lrn");

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "depth_radius", 2);
    ExpectFloatAttr(op_dest, "alpha", 0.0001f / 5.0f);
    ExpectFloatAttr(op_dest, "beta", 0.75f);
    ExpectFloatAttr(op_dest, "bias", 1.0f);
}

// 场景3：size 必选——无 attribute 键 / 空属性数组 / attribute 非数组 / 只有其它属性名，均 FAILED
TEST(OnnxLrnPluginTest, ReturnFailedWhenSizeAttributeMissing)
{
    ge::Operator op_dest = CreateOperator("lrn");

    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"1.0"}]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
}

// 场景3/4：size 值为 0 → FAILED——显式 i=0、i 键缺省（proto3 零值省略）、type 非 INT 时按 i 缺失
// 取值（无 type 校验，等价迁移前 attr.i() 返回 0）三种形态都必须判失败
TEST(OnnxLrnPluginTest, ReturnFailedWhenSizeIsZero)
{
    ge::Operator op_dest = CreateOperator("lrn");

    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":0}]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2}]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        // type 误标为 FLOAT、只有 f 值：无 type 校验，i 键缺失按 0 → size=0 → FAILED
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":1,"f":"5"}]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
}

// 场景4：偶数 size 不校验奇数——迁移前只拦 size==0，size=4 照常通过；
// depth_radius=(4-1)/2=1（整数除法），alpha=1.0/4=0.25
TEST(OnnxLrnPluginTest, ParseEvenSizeAcceptedWithoutOddCheck)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"1.0"},{"name":"size","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("lrn");

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "depth_radius", 1);
    ExpectFloatAttr(op_dest, "alpha", 0.25f);
}

// 场景4：浮点属性无 type 校验——alpha/beta/bias 的 type 与 FLOAT 不符（INT/INTS/STRING）时
// 仍按 name 命中读取：无 f 键 → 取 0.0（不是"按缺失保留默认值"），写出的 alpha=0.0/size=0.0
TEST(OnnxLrnPluginTest, ParseFloatAttributesWithoutTypeCheck)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"i":7},)"
                                               R"({"name":"beta","type":7,"ints":[1]},)"
                                               R"({"name":"bias","type":3,"s":"1.0"},)"
                                               R"({"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("lrn");

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "depth_radius", 2);
    ExpectFloatAttr(op_dest, "alpha", 0.0f);
    ExpectFloatAttr(op_dest, "beta", 0.0f);
    ExpectFloatAttr(op_dest, "bias", 0.0f);
}

// 场景4：属性存在但 f 键缺省（proto3 省略值为 0 的标量）→ 取 0.0，**不回落默认值**
// （alpha=0 而非默认 0.0001；beta=0 而非默认 0.75）
TEST(OnnxLrnPluginTest, ParseZeroFloatWhenFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1},{"name":"beta","type":1},{"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("lrn");

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.0f);
    ExpectFloatAttr(op_dest, "beta", 0.0f);
    ExpectFloatAttr(op_dest, "bias", 1.0f); // 该属性未出现，保留默认值
}

// 场景3：f 值非法（非数字字符串 / 空串）→ FAILED
TEST(OnnxLrnPluginTest, ReturnFailedWhenFFieldInvalid)
{
    ge::Operator op_dest = CreateOperator("lrn");

    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"alpha","type":1,"f":"not-float"},{"name":"size","type":2,"i":5}]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"beta","type":1,"f":""},{"name":"size","type":2,"i":5}]})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
}

// 场景4：负值边界——迁移前无范围校验，alpha 为负时原样参与 "alpha/size" 除法（-1.0/5=-0.2）
TEST(OnnxLrnPluginTest, ParseNegativeAlphaWithoutValidation)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"-1.0"},{"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("lrn");

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", -0.2f);
}

// 场景1/4：同名属性重复出现——顺序遍历、直接覆盖，后出现者生效（alpha=2.0 → 2.0/5=0.4）；
// 其它属性名（gamma 等）一律忽略
TEST(OnnxLrnPluginTest, LastDuplicateWinsAndUnknownAttributesIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},)"
                                               R"({"name":"gamma","type":1,"f":"9.0"},)"
                                               R"({"name":"alpha","type":1,"f":"2.0"},)"
                                               R"({"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("lrn");
    float gamma = 0.0f;

    EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.4f);
    EXPECT_EQ(op_dest.GetAttr("gamma", gamma), ge::GRAPH_FAILED); // 未写无关属性
}

// 场景3：非法 attribute JSON——截断 / 语法错误 → FAILED
TEST(OnnxLrnPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("lrn");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":5})");
        EXPECT_EQ(domi::ParseParamsLRN(op_src, op_dest), domi::FAILED);
    }
}
