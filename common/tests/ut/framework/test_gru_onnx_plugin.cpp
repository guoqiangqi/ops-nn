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
 * 用例说明：CommonGRU（onnx GRU 插件，注册名 CommonGRU）protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsCommonGRU(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - hidden_size（仅 INT，type=2）→ op_dest 属性 hidden_size（int32_t），默认 0；
 *     缺失 / type 不符按缺失处理返回 SUCCESS；缺 i 键（proto3 省略值为 0 的标量）按 0；
 *   - direction（仅 STRING，type=3）→ op_dest 属性 direction（string）；
 *     属性缺失或 type 不符时不写该键；s 键缺省（空串被 proto3 省略）时仍写空串；
 *   - 同名属性重复出现时后者生效（迁移前逐条覆盖）；
 *   - 无 attribute 键 / attribute 非数组：按全部属性缺失处理，返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED。
 * 说明：迁移前实现还依赖 node->input_size()，本插件未使用；DynamicInputRegister/
 * DynamicOutputRegister 亦未使用（本地 stub 中为空实现）。UT 只断言属性语义。
 * include 相对路径按仓内实际 UT 目录调整
 * （建议放置：common/tests/ut/framework/test_gru_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/gru_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——hidden_size 与 direction 同时生效
TEST(OnnxGRUPluginTest, ParseHiddenSizeAndDirection)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":32},)"
                                               R"({"name":"direction","type":3,"s":"bidirectional"}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = -1;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 32);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "bidirectional");
}

// 场景1：hidden_size 为负值/大值——迁移前不做值域校验，按原值透传（int 语义）
TEST(OnnxGRUPluginTest, ParseHiddenSizeWithoutRangeCheck)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":-2048}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 0;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, -2048);
}

// 场景4：hidden_size 为 INT 但缺 i 键（GE 省略值为 0 的标量）——按 0 取值且不失败
TEST(OnnxGRUPluginTest, ParseHiddenSizeZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 1;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
}

// 场景2：仅 direction 存在——hidden_size 保持默认 0，direction 正常写出
TEST(OnnxGRUPluginTest, ParseDirectionOnlyKeepsDefaultHiddenSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":"reverse"}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 7;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "reverse");
}

// 场景2：属性数组为空——hidden_size=0，且不写 direction 键
TEST(OnnxGRUPluginTest, UseDefaultsWhenAttributesEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = -1;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景2：op_src 上无 attribute 属性——等同全部属性缺失，返回 SUCCESS
TEST(OnnxGRUPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = -1;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景4：hidden_size 的 type 不是 INT（误标为 STRING）——按缺失处理，保持默认 0
TEST(OnnxGRUPluginTest, IgnoreHiddenSizeWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":3,"s":"16"}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 9;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
}

// 场景4：direction 的 type 不是 STRING（误标为 INT）——按缺失处理，不写 direction 键
TEST(OnnxGRUPluginTest, IgnoreDirectionWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":2,"i":1},{"name":"hidden_size","type":2,"i":8}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 0;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 8);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景4：direction 为 STRING 但缺 s 键（proto3 省略空串）——迁移前 attr.s() 得空串，
// 迁移后仍须写空串而不是跳过该键
TEST(OnnxGRUPluginTest, ParseEmptyDirectionWhenSFieldOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3}]})");
    ge::Operator op_dest = CreateOperator("gru");
    std::string direction = "not-empty";

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "");
}

// 场景4：同名属性重复出现——迁移前逐条覆盖，后出现者生效（hidden_size 与 direction 各自独立）
TEST(OnnxGRUPluginTest, LaterDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":4},)"
                                               R"({"name":"direction","type":3,"s":"forward"},)"
                                               R"({"name":"hidden_size","type":2,"i":128},)"
                                               R"({"name":"direction","type":3,"s":"bidirectional"}]})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 0;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 128);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "bidirectional");
}

// 场景4：attribute 键存在但不是数组——按无属性处理，返回 SUCCESS + 默认值
TEST(OnnxGRUPluginTest, TreatNonArrayAttributeAsMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"hidden_size","type":2,"i":8}})");
    ge::Operator op_dest = CreateOperator("gru");
    int32_t hidden_size = 3;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("hidden_size", hidden_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(hidden_size, 0);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxGRUPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("gru");

    EXPECT_EQ(domi::ParseParamsCommonGRU(op_src, op_dest), domi::FAILED);
}
