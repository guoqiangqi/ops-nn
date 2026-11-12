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
 * 用例说明：CommonLSTM（onnx LSTM 插件，注册名 CommonLSTM）protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsCommonLSTM(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - hidden_size（仅 INT，type=2）：迁移前只把 hidden_size_flag 置位、**不给 hidden_size
 *     赋值**，因此无论属性是否出现，op_dest 的 hidden_size（int32_t）恒为 0——
 *     迁移必须原样保持该历史行为（不得"顺手修复"）；
 *   - direction（仅 STRING，type=3）→ op_dest 属性 direction（string）；
 *     属性缺失或 type 不符时不写该键；s 键缺省（空串被 proto3 省略）时仍写空串；
 *   - 同名属性重复出现时后者生效；
 *   - 无 attribute 键 / attribute 非数组：按全部属性缺失处理，返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED。
 * 说明：迁移前实现的 dynamic_cast 失败分支迁移后不复存在；本插件不使用
 * DynamicInputRegister/DynamicOutputRegister（本地 stub 中为空实现）。
 * include 相对路径按仓内实际 UT 目录调整
 * （建议放置：common/tests/ut/framework/test_lstm_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/lstm_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——direction 生效；hidden_size 属性出现但迁移前不赋值，仍为 0（历史行为）
TEST(OnnxLSTMPluginTest, ParseDirectionAndKeepHistoricalHiddenSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":64},)"
                                               R"({"name":"direction","type":3,"s":"bidirectional"}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = -1;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "bidirectional");
}

// 场景1：仅 direction 存在——hidden_size 默认 0
TEST(OnnxLSTMPluginTest, ParseDirectionOnly)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":"reverse"}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = 5;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "reverse");
}

// 场景2：属性数组为空——hidden_size=0，且不写 direction 键
TEST(OnnxLSTMPluginTest, UseDefaultsWhenAttributesEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = -1;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景2：op_src 上无 attribute 属性——等同全部属性缺失，返回 SUCCESS
TEST(OnnxLSTMPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = -1;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景4：hidden_size 为 INT 但缺 i 键——flag 置位与否都不影响写出值（恒 0）
TEST(OnnxLSTMPluginTest, ParseHiddenSizeWithoutIFieldKeepsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = 9;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
}

// 场景4：hidden_size 的 type 不是 INT（误标为 STRING）——按缺失处理；写出值仍是 0
TEST(OnnxLSTMPluginTest, IgnoreHiddenSizeWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":3,"s":"32"}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = 3;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
}

// 场景4：direction 的 type 不是 STRING（误标为 INT）——按缺失处理，不写 direction 键
TEST(OnnxLSTMPluginTest, IgnoreDirectionWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景4：direction 为 STRING 但缺 s 键（proto3 省略空串）——仍写空串而不是跳过该键
TEST(OnnxLSTMPluginTest, ParseEmptyDirectionWhenSFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    std::string direction = "not-empty";

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "");
}

// 场景4：同名 direction 重复出现——后出现者生效
TEST(OnnxLSTMPluginTest, LaterDuplicateDirectionWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":"forward"},)"
                                               R"({"name":"direction","type":3,"s":"bidirectional"}]})");
    ge::Operator op_dest = CreateOperator("lstm");
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "bidirectional");
}

// 场景4：attribute 键存在但不是数组——按无属性处理，返回 SUCCESS + 默认值
TEST(OnnxLSTMPluginTest, TreatNonArrayAttributeAsMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":7})");
    ge::Operator op_dest = CreateOperator("lstm");
    int32_t hidden_size = 4;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxLSTMPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("[}");
    ge::Operator op_dest = CreateOperator("lstm");

    EXPECT_EQ(domi::ParseParamsCommonLSTM(op_src, op_dest), domi::FAILED);
}
