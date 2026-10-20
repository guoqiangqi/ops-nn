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
 * 用例说明：Shrink onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前函数名与签名
 * domi::ParseParamsShrink(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - 属性 bias / lambd（仅 type=FLOAT=1 时生效）→ op_dest 同名属性（float）；
 *   - 属性缺失 / 无 attribute 键 / type 不是 FLOAT：使用默认值 bias=0.0、lambd=0.5，返回 SUCCESS；
 *   - 属性存在（type=FLOAT）但缺 f 键：按 proto3 省略零值语义取 0.0——对 lambd 而言会覆盖默认值 0.5，
 *     即"属性缺失"（0.5）与"属性在但 f 键缺省"（0.0）必须区分，bias 缺 f 键时也必须仍为 0.0；
 *   - 取值不做合法性校验（负数原样透传，迁移前无校验分支）；
 *   - 无论属性是否命中，始终写 bias/lambd 两个属性并返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED（解耦后新增的解析失败分支）。
 * 输入覆盖说明：迁移前实现只遍历 protobuf attribute，不读取任何算子输入
 * （无 GetInputConstData/GetInputDesc 调用），全部语义均来自 attribute JSON，UT 可完整覆盖，
 * 无"输入侧无法覆盖"的部分。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * activation/shrink/tests/ut/framework/test_shrink_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/shrink_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——bias/lambd 均存在时按实际值写入（均取非默认值，可区分默认值兜底）
TEST(OnnxShrinkPluginTest, ParseBiasAndLambd)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"bias","type":1,"f":"0.7"},{"name":"lambd","type":1,"f":"0.3"}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = -1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.7f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.3f);
}

// 场景1：正常解析——负值合法变体：迁移前对取值无合法性校验，负值原样透传
TEST(OnnxShrinkPluginTest, ParseNegativeBiasAndLambd)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"bias","type":1,"f":"-0.25"},{"name":"lambd","type":1,"f":"-0.1"}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = 1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, -0.25f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, -0.1f);
}

// 场景2：属性缺失（attribute 数组为空）——使用默认值 bias=0.0、lambd=0.5，返回 SUCCESS
TEST(OnnxShrinkPluginTest, UseDefaultBiasLambdWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = 1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.5f);
}

// 场景2：无 attribute 键——使用默认值 bias=0.0、lambd=0.5，返回 SUCCESS
TEST(OnnxShrinkPluginTest, UseDefaultWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = 1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.5f);
}

// 场景2：合法 JSON 但无 attribute 键——等同于属性缺失，使用默认值
TEST(OnnxShrinkPluginTest, UseDefaultWhenEmptyJsonObject)
{
    ge::Operator op_src = CreateSourceOperator(R"({})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = 1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.5f);
}

// 场景2：仅 bias 存在——bias 取实际值，lambd 取默认值 0.5
TEST(OnnxShrinkPluginTest, UseDefaultWhenOnlyBiasGiven)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"bias","type":1,"f":"0.7"}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = -1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.7f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.5f);
}

// 场景2：仅 lambd 存在——lambd 取实际值，bias 取默认值 0.0
TEST(OnnxShrinkPluginTest, UseDefaultWhenOnlyLambdGiven)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"lambd","type":1,"f":"0.3"}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.3f);
}

// 场景4：proto3 省略零值——lambd 属性存在且 type=FLOAT 但 f 键缺省：实际值 0.0，
// 必须覆盖默认值 0.5（迁移前 attr.f() 缺省即返回 0.0），不能按"属性缺失"兜底到 0.5
TEST(OnnxShrinkPluginTest, ParseZeroLambdWithoutFField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"lambd","type":1}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.0f);
}

// 场景4：proto3 省略零值——bias 属性存在且 type=FLOAT 但 f 键缺省：实际值必须为 0.0
// （与上面 lambd 场景配对，确认 bias 缺 f 键时也不会落到别的默认值/默认兜底逻辑）
TEST(OnnxShrinkPluginTest, ParseZeroBiasWithoutFField)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"bias","type":1},{"name":"lambd","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.25f);
}

// 场景4：bias 的 type 不是 FLOAT（误标为 INT）——按缺失处理，bias 取默认值 0.0，其余属性不受影响
TEST(OnnxShrinkPluginTest, IgnoreBiasWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"bias","type":2,"i":5},{"name":"lambd","type":1,"f":"0.3"}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = 1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.3f);
}

// 场景4：lambd 的 type 不是 FLOAT（误标为 INTS）——按缺失处理，lambd 取默认值 0.5
TEST(OnnxShrinkPluginTest, IgnoreLambdWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"bias","type":1,"f":"0.7"},{"name":"lambd","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("shrink");
    float bias = -1.0f;
    float lambd = -1.0f;

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("bias", bias), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(bias, 0.7f);
    EXPECT_EQ(op_dest.GetAttr("lambd", lambd), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(lambd, 0.5f);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxShrinkPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("shrink");

    EXPECT_EQ(domi::ParseParamsShrink(op_src, op_dest), domi::FAILED);
}
