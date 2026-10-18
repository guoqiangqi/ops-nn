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
 * 用例说明：Int8Quantize onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsInt8Quantize(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 属性 Y_scale（FLOAT，type=1，标量浮点以 JSON 字符串承载 "f":"0.5"）→ op_dest 属性 scale（float）；
 *     非法值（空串 / 非数字 / 越界）→ FAILED；f 键缺省（值为 0 被 proto3 省略）→ scale=0.0，
 *     且覆盖此前已读到的值（不回落默认值）；
 *   - 属性 Y_zero_point（INT，type=2）→ op_dest 属性 offset（float，static_cast<float>(attr.i())），
 *     i 键缺省按 0；负值（-128）原样透传；
 *   - 属性名匹配但 type 不符：按缺失处理（该属性被忽略，不覆盖已有值）；
 *   - 同名属性重复出现：后出现者生效；
 *   - 无论属性是否存在，恒写出 scale / offset / sqrt_mode（恒 false）/ round_mode（恒 "Round"）；
 *   - 无 attribute 键：SUCCESS + 上述默认值/常量；
 *   - 非法 attribute JSON：FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * quant/ascend_quant/tests/ut/framework/test_int8_quantize_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/int8_quantize_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——Y_scale/Y_zero_point 写入 scale/offset，sqrt_mode/round_mode 为常量
TEST(OnnxInt8QuantizePluginTest, ParseScaleAndZeroPoint)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5"},{"name":"Y_zero_point","type":2,"i":-128}]})");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float scale = 0.0f;
    float offset = 0.0f;
    bool sqrt_mode = true;
    std::string round_mode;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.5f);
    EXPECT_FLOAT_EQ(offset, -128.0f);
    EXPECT_FALSE(sqrt_mode);
    EXPECT_EQ(round_mode, "Round");
}

// 场景4：proto3 省略零值——Y_scale 存在但 f 键缺省 → scale=0.0（不能用默认值兜底）
TEST(OnnxInt8QuantizePluginTest, MissingFKeyScaleZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"Y_scale","type":1}]})");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float scale = -1.0f;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
}

// 场景3：失败分支——Y_scale 非法值（空串 / 非数字 / 越界）→ FAILED，且不写任何属性
TEST(OnnxInt8QuantizePluginTest, InvalidScaleValueFails)
{
    const char* invalid_values[] = {"", "abc", "1e999"};
    for (const char* value : invalid_values) {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[{"name":"Y_scale","type":1,"f":")") +
                                                   value + R"("}]})");
        ge::Operator op_dest = CreateOperator("int8_quantize");
        float scale = 0.0f;

        EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_FAILED);
    }
}

// 场景2：Y_zero_point 存在但 i 键缺省 → offset=0.0
TEST(OnnxInt8QuantizePluginTest, MissingIKeyZeroPointZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"Y_zero_point","type":2}]})");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float offset = -1.0f;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 0.0f);
}

// 场景4：边界——type 不符的属性按缺失处理，不覆盖此前已读到的合法值
TEST(OnnxInt8QuantizePluginTest, TypeMismatchNotApplied)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5"},{"name":"Y_scale","type":2,"i":7},
             {"name":"Y_zero_point","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float scale = 0.0f;
    float offset = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.5f);
    EXPECT_FLOAT_EQ(offset, 3.0f);
}

// 场景4：边界——同名属性重复出现，后出现者生效
TEST(OnnxInt8QuantizePluginTest, DuplicateYScaleLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5"},{"name":"Y_scale","type":1,"f":"2.5"}]})");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 2.5f);
}

// 场景2：无 attribute 键 → SUCCESS，scale/offset 为 0，sqrt_mode=False，round_mode="Round"
TEST(OnnxInt8QuantizePluginTest, NoAttributeKeyDefaults)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float scale = -1.0f;
    float offset = -1.0f;
    bool sqrt_mode = true;
    std::string round_mode;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("round_mode", round_mode), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_FLOAT_EQ(offset, 0.0f);
    EXPECT_FALSE(sqrt_mode);
    EXPECT_EQ(round_mode, "Round");
}

// 场景3：失败分支——非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxInt8QuantizePluginTest, InvalidJsonFailsNoWrite)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5")");
    ge::Operator op_dest = CreateOperator("int8_quantize");
    float scale = -1.0f;
    float offset = -1.0f;

    EXPECT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_FAILED);
}
