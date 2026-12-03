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
 * 用例说明：AscendAntiQuant onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前函数名与签名
 * domi::ParseParamsAscendAntiQuant(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - scale（仅 type=FLOAT=1）：attr.f() 写出 scale(float)；首个命中属性生效（迁移前 break）；
 *   - offset（仅 type=FLOAT=1）：attr.f() * (-1) 写出 offset(float)（迁移前把 ONNX offset 取反）；
 *   - dtype（仅 type=INT=2）：attr.i() 写出 dtype(int)；默认 0（DT_FLOAT）；
 *   - sqrt_mode：迁移前无 type 校验，属性名命中且 i != 0 → 写出 sqrt_mode(bool)=true；
 *   - 属性缺失 / 无 attribute 键 / type 不符：使用默认值（scale=0.0、offset=0.0、dtype=0、
 *     sqrt_mode=false），返回 SUCCESS；
 *   - f 以 JSON 字符串承载（"f":"0.25"）：StrToFloat 解析失败（非数字 / 空串）→ FAILED；
 *     属性在但 f 键缺省（proto3 省略 0 值）→ 按 0.0 取值，不落回默认值；
 *   - 非法 attribute JSON → FAILED；
 *   - 属性值无范围校验，负数原样透传（offset 取反后符号相反）。
 * 输入覆盖说明：迁移前实现只遍历 protobuf attribute，不读取任何算子输入
 * （无 GetInputConstData/GetInputDesc 调用），全部语义均来自 attribute JSON，UT 可完整覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * quant/ascend_anti_quant/tests/ut/framework/test_ascend_anti_quant_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/ascend_anti_quant_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——四个属性齐全且均为非默认值，逐属性校验键名与类型
TEST(OnnxAscendAntiQuantPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"0.25"},{"name":"offset","type":1,"f":"0.5"},)"
        R"({"name":"dtype","type":2,"i":1},{"name":"sqrt_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = -1.0f;
    float offset = 9.0f;
    int dtype = -1;
    bool sqrt_mode = false;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.25f);
    // 迁移前 offset 取反：0.5 → -0.5（反量化公式 y = (x + offset_ge) * scale）
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, -0.5f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
}

// 场景1：负值透传——scale 负数、offset 负数（取反后变正），sqrt_mode 缺省为 false
TEST(OnnxAscendAntiQuantPluginTest, ParseNegativeFloatValues)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"-2.5"},{"name":"offset","type":1,"f":"-1.25"}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = 0.0f;
    float offset = 0.0f;
    bool sqrt_mode = true;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, -2.5f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 1.25f);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_mode);
}

// 场景4：proto3 零值缺键——属性在但 f 键缺省按 0.0 取值（scale/offset 的默认值恰为 0，
// 故此处数值上与缺失一致，重点是不因缺键抛异常 / 不返回 FAILED）
TEST(OnnxAscendAntiQuantPluginTest, ParseFloatAttrWithoutFKey)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1},{"name":"offset","type":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = -1.0f;
    float offset = 9.0f;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    // 0.0 * (-1) = -0.0，与 +0.0 数值相等（-0.0 == 0.0）
    EXPECT_FLOAT_EQ(offset, 0.0f);
}

// 场景2：无 attribute 键——全部默认值，返回 SUCCESS（不新增"缺属性即失败"分支）
TEST(OnnxAscendAntiQuantPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = 1.0f;
    float offset = 1.0f;
    int dtype = 9;
    bool sqrt_mode = true;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_mode);
}

// 场景2：attribute 为空数组——等价"无属性"，全部默认值
TEST(OnnxAscendAntiQuantPluginTest, UseDefaultsWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = 1.0f;
    int dtype = 9;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
}

// 场景2：JSON 根不是对象（attribute 不是数组）——按"无属性"处理，返回 SUCCESS + 默认值
TEST(OnnxAscendAntiQuantPluginTest, UseDefaultsWhenRootNotObject)
{
    ge::Operator op_src = CreateSourceOperator(R"([{"name":"scale","type":1,"f":"0.25"}])");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = 1.0f;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
}

// 场景4：同名属性重复时首个生效（迁移前命中即 break）
TEST(OnnxAscendAntiQuantPluginTest, FirstDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"0.25"},{"name":"scale","type":1,"f":"0.75"},)"
        R"({"name":"dtype","type":2,"i":3},{"name":"dtype","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = 0.0f;
    int dtype = 0;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.25f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 3);
}

// 场景4：type 不符按缺失处理——scale 误标为 INT、dtype 误标为 FLOAT，均不生效
TEST(OnnxAscendAntiQuantPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":2,"i":5},{"name":"offset","type":3,"s":"0.5"},)"
        R"({"name":"dtype","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    float scale = -1.0f;
    float offset = -1.0f;
    int dtype = -1;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
}

// 场景4：sqrt_mode 无 type 校验——i 键缺省（含误标为 FLOAT 只带 f）按 0 处理 → false
TEST(OnnxAscendAntiQuantPluginTest, SqrtModeIgnoresZeroOrMissingI)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"sqrt_mode","type":2,"i":0},{"name":"sqrt_mode","type":1,"f":"1.5"}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    bool sqrt_mode = true;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_mode);
}

// 场景4：sqrt_mode 只判 != 0，负值同样视为 true
TEST(OnnxAscendAntiQuantPluginTest, SqrtModeNegativeValueIsTrue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sqrt_mode","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    bool sqrt_mode = false;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
}

// 场景4：dtype 无范围校验，负值原样透传
TEST(OnnxAscendAntiQuantPluginTest, ParseNegativeDtype)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":-3}]})");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");
    int dtype = 0;

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, -3);
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED
TEST(OnnxAscendAntiQuantPluginTest, ReturnFailedWhenJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("ascend_anti_quant");

    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src, op_dest), domi::FAILED);
}

// 场景3：f 载荷不是合法数字 / 为空串 → FAILED（解耦后新增的解析失败分支）
TEST(OnnxAscendAntiQuantPluginTest, ReturnFailedWhenFloatPayloadInvalid)
{
    ge::Operator op_src_invalid = CreateSourceOperator(R"({"attribute":[{"name":"scale","type":1,"f":"abc"}]})");
    ge::Operator op_dest1 = CreateOperator("ascend_anti_quant");
    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src_invalid, op_dest1), domi::FAILED);

    ge::Operator op_src_empty = CreateSourceOperator(R"({"attribute":[{"name":"offset","type":1,"f":""}]})");
    ge::Operator op_dest2 = CreateOperator("ascend_anti_quant");
    EXPECT_EQ(domi::ParseParamsAscendAntiQuant(op_src_empty, op_dest2), domi::FAILED);
}
