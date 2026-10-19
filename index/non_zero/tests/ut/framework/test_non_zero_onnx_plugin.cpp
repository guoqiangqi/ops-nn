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

#include "../../../framework/non_zero_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectNameAndOriginalType(const ge::Operator& op_dest)
{
    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::NonZero");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}
} // namespace

// 场景1：正常解析（无属性节点）——name 取自 op_src、original_type 恒为 "ai.onnx::11::NonZero"
TEST(OnnxNonZeroPluginTest, ParseNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：无 attribute 键（op_src 未携带属性）——同样 SUCCESS 且写出 name / original_type
TEST(OnnxNonZeroPluginTest, SucceedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：空 attribute 数组——SUCCESS（插件不读取属性，任意属性集合都不影响返回值）
TEST(OnnxNonZeroPluginTest, SucceedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：节点带有非空/未知属性（NonZero 在 ONNX 中无属性）——属性内容一律被忽略，SUCCESS
TEST(OnnxNonZeroPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":3},{"name":"sorted","type":2,"i":0},)"
        R"({"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景3/4：属性 JSON 语法非法——本插件不解析属性，返回值与属性无关，仍为 SUCCESS
// （迁移前即如此；此处显式锁定"null 属性不引入新失败分支"的契约，防止迁移时误加 FAILED 分支）
TEST(OnnxNonZeroPluginTest, SucceedEvenWhenAttributeJsonIsNotParsed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}
