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
 * 用例说明：AscendDequantS16 onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前函数名与签名
 * domi::ParseParamsAscendDequantS16(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - relu_flag：迁移前**没有 type 校验**，只按属性名命中且 attr.i() != 0 → 写出 relu_flag(bool)=true；
 *     属性缺失 / 名字不符 / i 键缺省（proto3 省略 0 值）→ false；
 *   - 迁移前循环内命中即 break：同名属性重复时第一个生效；
 *   - 无 attribute 键 / attribute 非数组 / 空数组：默认 false + SUCCESS；
 *   - 非法 attribute JSON → FAILED；
 *   - 属性无范围校验（负值 i 视为非 0 → true）。
 * 输入覆盖说明：迁移前实现只遍历 protobuf attribute，不读取任何算子输入
 * （无 GetInputConstData/GetInputDesc 调用），也不调用 DynamicInputRegister/DynamicOutputRegister，
 * 全部语义均来自 attribute JSON，UT 可完整覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_ascend_dequant_s16_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/ascend_dequant_s16_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——relu_flag=1 写出 bool=true
TEST(OnnxAscendDequantS16PluginTest, ParseReluFlagTrue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"relu_flag","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景1：负值 i 同样视为非 0 → true（迁移前只判 != 0，无范围校验）
TEST(OnnxAscendDequantS16PluginTest, ParseReluFlagNegativeValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"relu_flag","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景2：无 attribute 键——默认 false，返回 SUCCESS（不新增"缺属性即失败"分支）
TEST(OnnxAscendDequantS16PluginTest, UseDefaultWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景2：attribute 为空数组——默认 false
TEST(OnnxAscendDequantS16PluginTest, UseDefaultWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景4：i 键缺省（proto3 省略 0 值）与显式 i=0 均为 false；名字不符的属性不生效
TEST(OnnxAscendDequantS16PluginTest, ZeroOrMissingIKeepsFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"relu_flag","type":2,"i":0},{"name":"relu_flag","type":2},)"
        R"({"name":"relu","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景4：同名属性重复——i=0 的属性不满足条件（迁移前不 break），后续 i=1 仍会置位；
// 命中（i!=0）的属性结束扫描（迁移前 break），且布尔属性只置 true、不被后续 i=0 复位
TEST(OnnxAscendDequantS16PluginTest, ZeroDuplicateDoesNotStopScan)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"relu_flag","type":2,"i":0},{"name":"relu_flag","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景4：relu_flag 无 type 校验，误标为 STRING 但带 i 字段仍生效
TEST(OnnxAscendDequantS16PluginTest, ReluFlagIgnoresAttributeType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"relu_flag","type":3,"i":2}]})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = false;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(relu_flag);
}

// 场景2：JSON 根不是数组（attribute 不是数组）——按"无属性"处理，返回 SUCCESS + 默认值
TEST(OnnxAscendDequantS16PluginTest, UseDefaultWhenRootNotObject)
{
    ge::Operator op_src = CreateSourceOperator(R"({"relu_flag":1})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");
    bool relu_flag = true;

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("relu_flag", relu_flag), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(relu_flag);
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED
TEST(OnnxAscendDequantS16PluginTest, ReturnFailedWhenJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"relu_flag","type":2,"i":1})");
    ge::Operator op_dest = CreateOperator("ascend_dequant_s16");

    EXPECT_EQ(domi::ParseParamsAscendDequantS16(op_src, op_dest), domi::FAILED);
}
