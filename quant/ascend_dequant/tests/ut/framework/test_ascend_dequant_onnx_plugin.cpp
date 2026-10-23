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
 * 用例说明：AscendDequant onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前函数名与签名
 * domi::ParseParamsAscendDequant(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - dtype（仅 type=INT=2）：attr.i() 写出 dtype(int)；默认 0（DT_FLOAT）；
 *   - sqrt_mode / relu_flag：迁移前无 type 校验，属性名命中且 i != 0 → 写出 bool=true；
 *     一旦置 true 不会被后续同名 i=0 属性复位（迁移前无 break、无 else 复位）；
 *   - 迁移前是单层 if/else if 链且无 break：同名属性重复时最后一个生效（dtype 已覆盖）；
 *   - 属性缺失 / 无 attribute 键 / type 不符：默认值 dtype=0、sqrt_mode=false、relu_flag=false，
 *     返回 SUCCESS；
 *   - 非法 attribute JSON → FAILED；
 *   - 属性无范围校验（dtype 负数原样透传）。
 * 输入覆盖说明：迁移前实现会按 op_dest 的输入/输出个数把 TensorDesc 格式改为 NCHW
 * （UpdateInputDesc/UpdateOutputDesc 失败 → FAILED），这部分与 protobuf 无关、迁移前后逐字不变；
 * 用裸 ge::Operator（无输入/输出）时循环体不执行，故 UT 只校验属性契约与返回 SUCCESS。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * quant/ascend_dequant/tests/ut/framework/test_ascend_dequant_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/ascend_dequant_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——三个属性均取非默认值，逐属性校验键名与类型
TEST(OnnxAscendDequantPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":1},{"name":"sqrt_mode","type":2,"i":1},)"
        R"({"name":"relu_flag","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    int dtype = -1;
    bool sqrt_mode = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景2：无 attribute 键——三个属性均使用默认值，返回 SUCCESS
TEST(OnnxAscendDequantPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    int dtype = 9;
    bool sqrt_mode = true;
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(sqrt_mode);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景2：attribute 为空数组 / 根为不含 attribute 键的空对象——同样取默认值
TEST(OnnxAscendDequantPluginTest, UseDefaultsWhenAttributeListEmpty)
{
    ge::Operator op_src_empty = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest1 = CreateOperator("ascend_dequant");
    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src_empty, op_dest1), domi::SUCCESS);
    int dtype = 9;
    EXPECT_EQ(op_dest1.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);

    ge::Operator op_src_obj = CreateSourceOperator(R"({})");
    ge::Operator op_dest2 = CreateOperator("ascend_dequant");
    bool relu_flag = true;
    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src_obj, op_dest2), domi::SUCCESS);
    EXPECT_EQ(op_dest2.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景4：同名属性重复时最后一个生效（迁移前无 break）；i 键缺省按 0（覆盖前一个 1）
TEST(OnnxAscendDequantPluginTest, LastDuplicateDtypeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":1},{"name":"dtype","type":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    int dtype = -1;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
}

// 场景4：置位型布尔属性不会被后续 i=0 复位（迁移前只置 true、从不置 false）
TEST(OnnxAscendDequantPluginTest, TrueFlagsAreNotResetByZeroValue)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"relu_flag","type":2,"i":1},{"name":"relu_flag","type":2,"i":0},)"
        R"({"name":"sqrt_mode","type":2,"i":1},{"name":"sqrt_mode","type":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    bool sqrt_mode = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
}

// 场景4：dtype 的 type 不符（误标为 FLOAT）按缺失处理；布尔属性无 type 校验（i 才是判据）
TEST(OnnxAscendDequantPluginTest, TypeMismatchAndNoTypeCheckOnFlags)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":1,"f":"1.0"},{"name":"relu_flag","type":3,"i":1},)"
        R"({"name":"sqrt_mode","type":5,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    int dtype = -1;
    bool sqrt_mode = false;
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    // relu_flag/sqrt_mode 迁移前只按名字与 i != 0 判断，与 type 无关
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
    EXPECT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
}

// 场景4：dtype 无范围校验，负值原样透传
TEST(OnnxAscendDequantPluginTest, ParseNegativeDtype)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":-7}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    int dtype = 0;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, -7);
}

// 场景4：attribute 数组里的非对象元素不匹配任何属性，按"无属性"处理，返回 SUCCESS
TEST(OnnxAscendDequantPluginTest, IgnoreNonObjectElements)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[1,"dtype",null]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    int dtype = 9;
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED
TEST(OnnxAscendDequantPluginTest, ReturnFailedWhenJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":1},]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");

    EXPECT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::FAILED);
}

TEST(OnnxAscendDequantPluginTest, PreserveNonzeroInt64FlagsWithoutTruncation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sqrt_mode","type":2,"i":4294967296},)"
                                               R"({"name":"relu_flag","type":2,"i":4294967296}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant");
    bool sqrt_mode = false;
    bool relu_flag = false;
    ASSERT_EQ(domi::ParseParamsAscendDequant(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("sqrt_mode", sqrt_mode), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(sqrt_mode);
    EXPECT_TRUE(relu_flag);
}
