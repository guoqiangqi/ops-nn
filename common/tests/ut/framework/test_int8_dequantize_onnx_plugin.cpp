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

#include <string>

#include "../../../src/framework/int8_dequantize_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——scale/offset 及固定属性 original_type/name
TEST(OnnxInt8DequantizePluginTest, ParseScaleZeroPointAndFixedAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5"},{"name":"Y_zero_point","type":2,"i":-128}]})");
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float scale = 0.0f;
    float offset = 0.0f;
    std::string original_type;
    std::string name;

    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.5f);
    EXPECT_FLOAT_EQ(offset, -128.0f);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8Dequantize");
    EXPECT_EQ(name, "src");
}

// 场景1：正常解析——属性名子串匹配（不必等于 Y_scale / Y_zero_point）
TEST(OnnxInt8DequantizePluginTest, SubstringNameMatching)
{
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float scale = 0.0f;
    float offset = 0.0f;

    ge::Operator op_src_scale = CreateSourceOperator(R"({"attribute":[{"name":"x_scale_1","type":1,"f":"1.5"}]})");
    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src_scale, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 1.5f);

    ge::Operator op_src_offset = CreateSourceOperator(
        R"({"attribute":[{"name":"the_zero_point_of_x","type":2,"i":9}]})");
    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src_offset, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 9.0f);
}

// 场景4：边界——命中 "scale" 但 f 键缺省 → 覆盖为 0.0（不能保留此前读到的值）
TEST(OnnxInt8DequantizePluginTest, MissingFKeyResetsToZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5"},{"name":"x_scale","type":1}]})");
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float scale = -1.0f;

    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
}

// 场景2：命中 "zero_point" 但 i 键缺省 → offset=0.0
TEST(OnnxInt8DequantizePluginTest, MissingIKeyZeroPointZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"Y_zero_point","type":2}]})");
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float offset = -1.0f;

    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(offset, 0.0f);
}

// 场景4：边界——两处匹配为独立 if：一个名字同时含 "scale" 与 "zero_point" 时两者都更新
TEST(OnnxInt8DequantizePluginTest, IndependentIfsForBothSubstrings)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"Y_scale_zero_point","type":1,"f":"2","i":5}]})");
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float scale = 0.0f;
    float offset = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 2.0f);
    EXPECT_FLOAT_EQ(offset, 5.0f);
}

// 场景2：无 attribute 键 → scale/offset 为 0，固定属性照常写出
TEST(OnnxInt8DequantizePluginTest, NoAttributeKeyDefaults)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float scale = -1.0f;
    float offset = -1.0f;
    std::string original_type;
    std::string name;

    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("offset", offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_FLOAT_EQ(offset, 0.0f);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8Dequantize");
    EXPECT_EQ(name, "src");
}

// 场景3：失败分支——scale 字符串非法（空串/非数字/越界）→ FAILED，且不写任何属性
TEST(OnnxInt8DequantizePluginTest, InvalidScaleStringFails)
{
    const char* invalid_values[] = {"", "abc", "1e999"};
    for (const char* value : invalid_values) {
        ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[{"name":"Y_scale","type":1,"f":")") +
                                                   value + R"("}]})");
        ge::Operator op_dest = CreateOperator("int8_dequantize");
        float scale = 0.0f;

        EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_FAILED);
    }
}

// 场景3：失败分支——非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxInt8DequantizePluginTest, InvalidJsonFails)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"Y_scale","type":1,"f":"0.5")");
    ge::Operator op_dest = CreateOperator("int8_dequantize");
    float scale = -1.0f;
    std::string name;

    EXPECT_EQ(domi::ParseParamsInt8Dequantize(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}
