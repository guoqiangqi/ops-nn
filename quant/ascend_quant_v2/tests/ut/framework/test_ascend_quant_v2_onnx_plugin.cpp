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
 * 用例说明：NPUAscendQuantV2 onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNPUAscendQuantV2(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 属性 axis（INT，type=2）→ op_dest 属性 axis（int32），负值原样透传不做校验；
 *   - 属性 dtype（INT，type=2）→ op_dest 属性 dtype（int32）；
 *   - 属性名匹配但 type 不是 INT（如误标为 FLOAT/INTS）：按缺失处理（该属性被忽略）；
 *   - 属性存在但 i 键缺省（proto3 省略零值）：按 0 处理并写出属性；
 *   - 同名属性重复出现：后出现者生效；
 *   - 无 attribute 键 / attribute 非数组 / 空数组：不写任何属性，返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * quant/ascend_quant_v2/tests/ut/framework/test_ascend_quant_v2_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/ascend_quant_v2_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis 与 dtype 按原值写入
TEST(OnnxNpuAscendQuantV2PluginTest, ParseAxisAndDtype)
{
    ge::Operator op_src =
        CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"dtype","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
    EXPECT_EQ(dtype, 2);
}

// 场景2/4：proto3 省略零值——属性存在但 i 键缺省，应按 0 写出（而不是按属性缺失跳过）
TEST(OnnxNpuAscendQuantV2PluginTest, MissingIKeyDefaultsToZero)
{
    ge::Operator op_src =
        CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2},{"name":"dtype","type":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(dtype, 0);
}

// 场景4：边界——属性名匹配但 type 不是 INT，按缺失处理（不写属性）
TEST(OnnxNpuAscendQuantV2PluginTest, TypeMismatchIgnored)
{
    ge::Operator op_src =
        CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"1"},{"name":"dtype","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_FAILED);
}

// 场景2：无 attribute 键 / attribute 非数组 → 不写任何属性，SUCCESS
TEST(OnnxNpuAscendQuantV2PluginTest, MissingOrNonArrayAttributeNotWritten)
{
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;

    ge::Operator op_src_without_attr = CreateOperator("src");
    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src_without_attr, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);

    ge::Operator op_src_non_array = CreateSourceOperator(R"({"attribute":5})");
    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src_non_array, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景4：边界——空数组不写属性
TEST(OnnxNpuAscendQuantV2PluginTest, EmptyAttributeArrayNotWritten)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_FAILED);
}

// 场景4：边界——同名属性重复出现，后出现者生效
TEST(OnnxNpuAscendQuantV2PluginTest, DuplicateAttrLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":3},
             {"name":"dtype","type":2,"i":2},{"name":"dtype","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 3);
    EXPECT_EQ(dtype, 1);
}

// 场景1：正常解析——axis 负值原样透传
TEST(OnnxNpuAscendQuantV2PluginTest, NegativeAxisPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = 0;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -2);
}

// 场景4：边界——无关属性名一律忽略
TEST(OnnxNpuAscendQuantV2PluginTest, OtherAttrNamesIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sqrt_mode","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_FAILED);
}

// 场景3：失败分支——非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxNpuAscendQuantV2PluginTest, InvalidJsonFailsNotWritten)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":)");
    ge::Operator op_dest = CreateOperator("ascend_quant_v2");
    int32_t axis = -100;

    EXPECT_EQ(domi::ParseParamsNPUAscendQuantV2(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}
