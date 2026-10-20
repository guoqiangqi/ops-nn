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
 * 用例说明：ThresholdedRelu onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：activation/threshold/framework/threshold_relu_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsThresholdedRelu，迁移后保持同名；注册自定义算子名 PartitionedCall，
 * OriginOpType 覆盖 ai.onnx::10~18::ThresholdedRelu）。
 * 建议放置：activation/threshold/tests/ut/framework/test_thresholded_relu_onnx_plugin.cpp，
 * include 路径为 "../../../framework/threshold_relu_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 逐条对照迁移前源码 ParseParamsThresholdedRelu：
 *   - alpha（FLOAT，type=1）：初值（即默认值）1.0；迁移前对 alpha **没有 type 校验、也没有
 *     break**——任何 name=="alpha" 的属性都参与解析，同名重复时后出现者生效；
 *     f 以 JSON 字符串承载，StrToFloat 解析失败 → FAILED；属性存在但 f 键缺省
 *     （GE 序列化省略值为 0 的标量）→ alpha=0.0，**不得**落回默认值 1.0；
 *     alpha 取值不做范围校验（负值原样透传）；
 *   - 写出属性：name（GetOpName(op_src)）、alpha（float）、
 *     original_type（恒定 "ai.onnx::11::ThresholdedRelu"）；
 *   - DynamicInputRegister("x", 1) / DynamicOutputRegister("y", 1)；
 *   - 属性缺失 / 无 attribute 键：SUCCESS + 默认值 1.0；
 *   - 非法 attribute JSON（语法错误，或 f 字段类型非法触发 nlohmann 异常）→ FAILED。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - ParseOpToGraphFn 拆图路径（Data/Identity/Threshold/Mul）不在本次迁移范围，UT 只覆盖
 *     参数解析；name / alpha / original_type 与 DynamicInputRegister / DynamicOutputRegister
 *     均在属性处理完成后写出——成功路径断言已写出（注册 1/1），失败路径断言未写出（注册 0/0）；
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/threshold_relu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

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

void ExpectStringAttr(const ge::Operator& op_dest, const char* name, const std::string& expect)
{
    std::string value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1（三件套之一）：正常解析——alpha 以 f 字符串 "0.25" 承载，name / original_type 写出
TEST(OnnxThresholdedReluPluginTest, ParseAlphaFloatStringForm)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("thresholdedrelu");

    EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.25f);
    ExpectStringAttr(op_dest, "name", "src");
    ExpectStringAttr(op_dest, "original_type", "ai.onnx::11::ThresholdedRelu");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 属性处理完成后注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景2：alpha 缺失（空属性数组 / 无 attribute 键）→ 默认值 1.0
TEST(OnnxThresholdedReluPluginTest, UseDefaultAlphaWhenAttributeMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 1.0f);
    }
}

// 场景4（三件套之二）：属性存在但缺 f 键 → alpha=0.0，不得落回默认值 1.0
TEST(OnnxThresholdedReluPluginTest, ParseZeroAlphaWhenFFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1}]})");
    ge::Operator op_dest = CreateOperator("thresholdedrelu");

    EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.0f);
}

// 场景3/4（三件套之三）：f 字段非法——"not-float" 字符串 / JSON 数值（非字符串）→ FAILED
TEST(OnnxThresholdedReluPluginTest, ReturnFailedWhenAlphaFFieldInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"not-float"}]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":0.25}]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::FAILED);
    }
}

// 场景4：非 alpha 属性不参与解析（beta 即使是 FLOAT 也不影响 alpha，保持默认 1.0）
TEST(OnnxThresholdedReluPluginTest, IgnoreNonAlphaAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"beta","type":1,"f":"0.5"},)"
                                               R"({"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("thresholdedrelu");

    EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 1.0f);
}

// 场景4：同名 alpha 重复——迁移前无 break，后出现者覆盖前者（3.5，不是 2.5）
TEST(OnnxThresholdedReluPluginTest, LastAlphaWinsWithoutBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"2.5"},)"
                                               R"({"name":"alpha","type":1,"f":"3.5"}]})");
    ge::Operator op_dest = CreateOperator("thresholdedrelu");

    EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 3.5f);
}

// 场景4：alpha 无 type 校验——type 非 FLOAT 但名为 alpha 的属性同样参与：
// 带 f 键（字符串）时生效；只有 i 键（无 f 键）时按 0.0 覆盖，均不落回默认值 1.0
TEST(OnnxThresholdedReluPluginTest, ParseAlphaWithoutTypeCheck)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"f":"2.0"}]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 2.0f);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"i":3}]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 0.0f);
    }
}

// 场景4：alpha 为负值 / f 为字符串 "0"——原样透传，不做裁剪与范围校验
TEST(OnnxThresholdedReluPluginTest, ParseNegativeAlphaAndZeroStringForm)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"-2.5"}]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", -2.5f);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0"}]})");
        ge::Operator op_dest = CreateOperator("thresholdedrelu");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::SUCCESS);
        ExpectFloatAttr(op_dest, "alpha", 0.0f);
    }
}

// 场景3：非法 attribute JSON——截断 / 非法字面量 → FAILED
TEST(OnnxThresholdedReluPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("thresholdedrelu");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"})");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator("not json at all");
        EXPECT_EQ(domi::ParseParamsThresholdedRelu(op_src, op_dest), domi::FAILED);
    }
    // 写出与注册在属性处理之后：失败路径上均未发生
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}
