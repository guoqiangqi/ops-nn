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

#include "../../../framework/unique_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectSortedAttr(const ge::Operator& op_dest, bool expect)
{
    bool sorted = !expect;
    ASSERT_EQ(op_dest.GetAttr("sorted", sorted), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sorted, expect);
}
} // namespace

// 场景2：无 attribute 键——使用默认值 sorted=true（且 num_output 为 0：裸 op_src 未挂载输出）
TEST(OnnxUniquePluginTest, UseDefaultSortedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("unique");
    int32_t num_output = -1;

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
    EXPECT_EQ(op_dest.GetAttr("num_output", num_output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_output, 0);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 裸 op_src：0 输入 / 0 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景2：sorted 缺失（空 attribute 数组）——使用默认值 true
TEST(OnnxUniquePluginTest, UseDefaultSortedWhenSortedMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
}

// 场景1：正常解析——sorted=0（type=INT）置 sorted=false
TEST(OnnxUniquePluginTest, ParseSortedZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
}

// 场景1：sorted=1（type=INT）——与默认值一致，保持 true
TEST(OnnxUniquePluginTest, ParseSortedOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
}

// 场景4：sorted 属性存在但省略 i 键（proto3 省略值为 0 的标量）——按 0 处理，判定为 false
TEST(OnnxUniquePluginTest, ParseSortedZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
}

// 场景4：sorted 的 type 不是 INT（误标为 FLOAT，且误带 i=0）——按缺失处理，保持默认 true
TEST(OnnxUniquePluginTest, IgnoreSortedWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":1,"f":"0.0","i":0}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
}

// 场景4：同名 sorted 属性重复出现——单向赋值：先 sorted=0 置 false 后，后续 sorted=1 不会回置
// true（迁移前循环为单向 if 赋值），最终为 false
TEST(OnnxUniquePluginTest, SortedStaysFalseWhenZeroSeenFirst)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":0},)"
                                               R"({"name":"axis","type":2,"i":3},)"
                                               R"({"name":"sorted","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
}

// 场景1：name（取 op_src 节点名）与 original_type（恒定 "ai.onnx::11::Unique"）逐属性校验
TEST(OnnxUniquePluginTest, ParseNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unique");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Unique");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 裸 op_src：0 输入 / 0 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// num_output 取自源算子的输出个数：op_src 挂载 3 个输出 → num_output == 3 且 y 注册 3
TEST(OnnxUniquePluginTest, MountedOutputsCountDrivesNumOutput)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":0}]})");
    op_src.DynamicOutputRegister("y", 3); // 模拟迁移前 NodeProto::output_size() == 3
    ge::Operator op_dest = CreateOperator("unique");
    int32_t num_output = -1;

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
    EXPECT_EQ(op_dest.GetAttr("num_output", num_output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_output, 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 3); // 与源算子输出个数一致
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxUniquePluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::FAILED);
    // 写出与注册均在属性处理之后：失败路径上均未发生
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景3/4：JSON 语法合法但 i 字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxUniquePluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":"0"}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::FAILED);
}
