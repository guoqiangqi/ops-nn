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

#include "../../../framework/npu_geglu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 把一个 JSON 字符串塞进 op_src 的 "attribute" 属性（模拟 GE 传给插件的解耦后形态）
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 int32_t、数值等于 expect
void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——无条件写常量 dim=-1、approximate=1
TEST(OnnxNpuGegluPluginTest, ParseConstants)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景2：op_src 上没有 "attribute" 键——常量不受影响
TEST(OnnxNpuGegluPluginTest, ConstantsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景1：模型自带 dim/approximate 属性被忽略——迁移前插件不读属性，固定写 -1 / 1
TEST(OnnxNpuGegluPluginTest, ModelAttrsAreIgnored)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dim","type":2,"i":2},{"name":"approximate","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景3：非法 attribute JSON——迁移前没有属性解析这一步，本插件必须仍返回 SUCCESS 并写常量
// （若迁移后错误地"先解析 JSON、解析失败即 FAILED"，本用例会判错）
TEST(OnnxNpuGegluPluginTest, InvalidJsonStillSuccess)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim",)");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景4：attribute 非数组——同样被忽略
TEST(OnnxNpuGegluPluginTest, NonArrayAttributeIsIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"dim":2}})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景4：op_dest 上已有 dim/approximate 时被覆盖为常量 -1 / 1
TEST(OnnxNpuGegluPluginTest, OverwritesPreexistingAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("geglu");
    op_dest.SetAttr("dim", 5);
    op_dest.SetAttr("approximate", 0);

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}

// 场景1：重复调用幂等（同一插件多次解析结果一致）
TEST(OnnxNpuGegluPluginTest, RepeatedParseIsIdempotent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":9}]})");
    ge::Operator op_dest = CreateOperator("geglu");

    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(domi::ParseParamsNpuGeglu(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
    ExpectInt32Attr(op_dest, "approximate", 1);
}
