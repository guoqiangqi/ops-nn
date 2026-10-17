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
 * 用例说明：InstanceNormalization onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsInstanceNormalization(const ge::Operator&, ge::Operator&)
 * 并保持迁移前语义（REGISTER_CUSTOM_OP("InstanceNorm")，注册的 ONNX 算子为
 * ai.onnx::8..18::InstanceNormalization）：
 *   - epsilon（仅 type=FLOAT=1 生效，迁移前有 attr.type() 校验）→ op_dest 属性 epsilon（float）；
 *   - epsilon 缺失 / type 不符（如误标 INT）/ 无 attribute 键：使用默认值 1e-05，返回 SUCCESS；
 *   - epsilon 为负值：按原值透传，迁移前不做合法性校验；
 *   - 属性在但 "f" 键缺省（GE 省略值为 0 的 f 字段）：按 0.0 处理，**不回落**默认值 1e-05；
 *   - "f" 为非数字/空字符串：StrToFloat 解析失败 → FAILED（解耦后新增的失败分支）；
 *   - 同名属性重复出现：后者生效（迁移前按 attribute 顺序遍历）；
 *   - data_format 恒写 "NCHW"（string），与是否带属性无关；
 *   - 非法 attribute JSON：返回 FAILED。
 * 覆盖边界说明：迁移前 "op_src 动态转换 NodeProto 失败 → FAILED" 分支在解耦后的
 * const ge::Operator& 签名下不可达，不在本用例覆盖范围；本插件无动态输入/输出注册。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * norm/instance_norm_v3/tests/ut/framework/test_instance_norm_v3_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/instance_norm_v3_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——epsilon 以 JSON 字符串形式（"f":"0.001"）写出到 op_dest
TEST(OnnxInstanceNormalizationPluginTest, ParseEpsilonFromFloatAttr)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.001"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 0.001f);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
}

// 场景1：负值透传（迁移前不做合法性校验，float 属性唯一合法变体是负数/0）
TEST(OnnxInstanceNormalizationPluginTest, ParseNegativeEpsilon)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"-0.5"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 1.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, -0.5f);
}

// 场景4：proto3 零值缺键——属性在但 "f" 键缺省时按 0.0 取值，不回落默认值 1e-05
TEST(OnnxInstanceNormalizationPluginTest, EpsilonZeroWithoutFKey)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 1.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 0.0f);
}

// 场景2：attribute 数组为空——使用默认值 1e-05
TEST(OnnxInstanceNormalizationPluginTest, UseDefaultEpsilonWhenAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 1e-05f);
}

// 场景2：op_src 无 attribute 键——使用默认值 1e-05，data_format 仍写出
TEST(OnnxInstanceNormalizationPluginTest, UseDefaultEpsilonWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 1e-05f);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
}

// 场景4：type 不符（epsilon 误标为 INT）——迁移前 type 校验不通过按缺失处理，用默认值
TEST(OnnxInstanceNormalizationPluginTest, IgnoreEpsilonWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 1e-05f);
}

// 场景4：同名属性重复出现——后者生效（迁移前按 attribute 顺序遍历覆盖）
TEST(OnnxInstanceNormalizationPluginTest, DuplicateEpsilonLastOneWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"0.5"},)"
                                               R"({"name":"epsilon","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");
    float epsilon = 0.0f;

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("epsilon", epsilon), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(epsilon, 0.25f);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxInstanceNormalizationPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("instance_norm");

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::FAILED);
}

// 场景3：f 为非数字字符串——StrToFloat 解析失败返回 FAILED（解耦后新增失败分支）
TEST(OnnxInstanceNormalizationPluginTest, ReturnFailedWhenFloatStringInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":"abc"}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::FAILED);
}

// 场景3：f 为空字符串——StrToFloat 解析失败返回 FAILED
TEST(OnnxInstanceNormalizationPluginTest, ReturnFailedWhenFloatStringEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1,"f":""}]})");
    ge::Operator op_dest = CreateOperator("instance_norm");

    EXPECT_EQ(domi::ParseParamsInstanceNormalization(op_src, op_dest), domi::FAILED);
}
