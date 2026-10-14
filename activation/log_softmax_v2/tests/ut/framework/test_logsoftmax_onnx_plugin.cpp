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
#include <vector>

#include "../../../framework/logsoftmax_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=1 写入 op_dest 属性 axes（列表），且不写单数 axis
TEST(OnnxLogSoftmaxPluginTest, ParseAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9, 9};
    int axis_singular = 9;

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{1}));
    // 迁移前写入名是复数 axes（不是 ONNX 属性名 axis），单数键不应存在
    EXPECT_EQ(op_dest.GetAttr("axis", axis_singular), ge::GRAPH_FAILED);
}

// 场景1：负 axis=-1（ONNX LogSoftmax 的缺省语义值显式出现）——按原值透传
TEST(OnnxLogSoftmaxPluginTest, ParseNegativeAxisMinusOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景1：负 axis=-2——不做 axis += rank 归一化（迁移前直接赋值），原值透传
TEST(OnnxLogSoftmaxPluginTest, ParseNegativeAxisNotNormalized)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-2}));
}

// 场景4：axis 越界（如 10，超出常规 rank）——迁移前不做范围校验，原值透传
TEST(OnnxLogSoftmaxPluginTest, ParseOutOfRangeAxisPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":10}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{10}));
}

// 场景4：axis=0 但省略 i 键（proto3 零值省略）——按 0 写入，不能落回默认 -1
TEST(OnnxLogSoftmaxPluginTest, ParseZeroAxisWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{0}));
}

// 场景2：axis 缺失（attribute 数组为空）——使用默认值 -1，返回 SUCCESS
TEST(OnnxLogSoftmaxPluginTest, UseDefaultAxisWhenAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景2：无 attribute 键（op_src 未携带属性 JSON）——使用默认值 -1，返回 SUCCESS
TEST(OnnxLogSoftmaxPluginTest, UseDefaultAxisWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景4：axis 的 type 不是 INT（误标为 FLOAT，数据在 f 里）——迁移前 type 校验不通过，
// 按缺失处理取默认 -1，返回 SUCCESS
TEST(OnnxLogSoftmaxPluginTest, IgnoreAxisWithMismatchedTypeFloat)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景4：axis 的 type 不是 INT（误标为 INTS，数据在 ints 里）——同样按缺失处理取默认 -1，
// 不能误读 ints 字段
TEST(OnnxLogSoftmaxPluginTest, IgnoreAxisWithMismatchedTypeInts)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景4：输入侧属性名为 axes（与写出名相同但 ONNX LogSoftmax 并不存在该属性）——
// 只认 axis，不认 axes，取默认 -1
TEST(OnnxLogSoftmaxPluginTest, IgnoreAttributeNamedAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{-1}));
}

// 场景1：多个同名 axis 属性——迁移前 for 循环逐次赋值，最后一个生效
TEST(OnnxLogSoftmaxPluginTest, ParseLastAxisWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes = {9};

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int>{3}));
}

// 场景3：非法 attribute JSON——返回 FAILED，且不写 axes 属性
TEST(OnnxLogSoftmaxPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("logsoftmax");
    std::vector<int> axes;

    EXPECT_EQ(domi::ParseParamsLogSoftmax(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}
