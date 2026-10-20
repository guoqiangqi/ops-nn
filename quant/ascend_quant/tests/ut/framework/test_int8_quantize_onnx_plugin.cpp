/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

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

TEST(OnnxInt8QuantizePluginTest, FormatsDestinationDescriptorsDespiteNameAttributes)
{
    for (size_t name_count : {0U, 3U}) {
        SCOPED_TRACE(name_count);
        auto op_src = CreateSourceOperator(R"({"attribute":[]})");
        auto op_dest = CreateOperator("int8_quantize");
        op_dest.DynamicInputRegister("x", 2);
        op_dest.DynamicOutputRegister("y", 2);
        ge::TensorDesc desc(ge::Shape({1, 2, 3, 4}), ge::FORMAT_NHWC, ge::DT_FLOAT);
        desc.SetOriginFormat(ge::FORMAT_NHWC);
        for (uint32_t i = 0; i < 2; ++i) {
            ASSERT_EQ(op_dest.UpdateInputDesc(i, desc), ge::GRAPH_SUCCESS);
            ASSERT_EQ(op_dest.UpdateOutputDesc(i, desc), ge::GRAPH_SUCCESS);
        }
        const std::vector<ge::AscendString> names(name_count, ge::AscendString("ignored"));
        op_dest.SetAttr("input", names);
        op_dest.SetAttr("output", names);

        ASSERT_EQ(domi::ParseParamsInt8Quantize(op_src, op_dest), domi::SUCCESS);
        for (uint32_t i = 0; i < 2; ++i) {
            EXPECT_EQ(op_dest.GetInputDesc(i).GetFormat(), ge::FORMAT_NCHW);
            EXPECT_EQ(op_dest.GetInputDesc(i).GetOriginFormat(), ge::FORMAT_NCHW);
            EXPECT_EQ(op_dest.GetOutputDesc(i).GetFormat(), ge::FORMAT_NCHW);
            EXPECT_EQ(op_dest.GetOutputDesc(i).GetOriginFormat(), ge::FORMAT_NCHW);
        }
    }
}
