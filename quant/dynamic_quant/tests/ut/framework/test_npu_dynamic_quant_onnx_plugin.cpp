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

#include "../../../framework/npu_dynamic_quant_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 断言解析函数没有写出任何可观测属性（本插件无属性解析语义）
void ExpectNoAttrsWritten(ge::Operator& op_dest)
{
    int64_t int_value = 0;
    float float_value = 0.0f;
    std::string string_value;

    EXPECT_EQ(op_dest.GetAttr("axis", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("scale", float_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("offset", float_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dtype", string_value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——带合法属性仍返回 SUCCESS，且不写任何属性
TEST(OnnxNpuDynamicQuantPluginTest, ReturnsSuccessWithValidAttributesAndWritesNothing)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":-1},{"name":"dst_type","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("dynamic_quant");

    EXPECT_EQ(domi::ParseParamsNpuDynamicQuant(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrsWritten(op_dest);
}

// 场景2：无 attribute 键 → SUCCESS，不写任何属性
TEST(OnnxNpuDynamicQuantPluginTest, ReturnsSuccessWhenAttributeKeyMissing)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("dynamic_quant");

    EXPECT_EQ(domi::ParseParamsNpuDynamicQuant(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrsWritten(op_dest);
}

// 场景3/4：非法 attribute JSON 不构成失败分支（插件不解析属性）→ 仍 SUCCESS
TEST(OnnxNpuDynamicQuantPluginTest, ReturnsSuccessForInvalidJson)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":)");
    ge::Operator op_dest = CreateOperator("dynamic_quant");

    EXPECT_EQ(domi::ParseParamsNpuDynamicQuant(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrsWritten(op_dest);
}

// 场景4：空 attribute 数组 → SUCCESS，不写任何属性
TEST(OnnxNpuDynamicQuantPluginTest, ReturnsSuccessForEmptyAttributeArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("dynamic_quant");

    EXPECT_EQ(domi::ParseParamsNpuDynamicQuant(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrsWritten(op_dest);
}

// 场景4：无关/未知属性字段（含 ints 等）→ SUCCESS，不写任何属性
TEST(OnnxNpuDynamicQuantPluginTest, ReturnsSuccessForUnknownAttributeFields)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"smooth_scales","type":7,"ints":[1,2]},{"name":"unknown","type":3,"s":"x"}]})");
    ge::Operator op_dest = CreateOperator("dynamic_quant");

    EXPECT_EQ(domi::ParseParamsNpuDynamicQuant(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrsWritten(op_dest);
}
