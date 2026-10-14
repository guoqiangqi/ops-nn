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

#include "../../../src/framework/deformable_conv2d_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name)
{
    ge::Operator op(name.c_str(), "TestOp");
    op.DynamicInputRegister("x", 3);
    op.DynamicOutputRegister("y", 1);
    return op;
}

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——strides/pads/dilations 二元输入按 ONNX 语义补全成 4 元
TEST(OnnxDeformableConv2dPluginTest, ParseTwoElementLists)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":7,"ints":[2,3]},)"
        R"({"name":"pads","type":7,"ints":[1,1]},)"
        R"({"name":"dilations","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    std::vector<int32_t> dilations;
    std::string data_format;
    int32_t deformable_groups = -1;
    int32_t groups = -1;
    bool modulated = false;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 3}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 2, 3}));
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NHWC");
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 1);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 0);
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(modulated);
}

// 场景1：一元列表——strides/dilations → [1,1,x,x]，pads → [x,x,x,x]
TEST(OnnxDeformableConv2dPluginTest, ParseSingleElementLists)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":7,"ints":[2]},)"
        R"({"name":"pads","type":7,"ints":[1]},)"
        R"({"name":"dilations","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    std::vector<int32_t> dilations;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 3, 3}));
}

// 场景1：标量属性同名转写——data_format（string）、deformable_groups/groups（int32）、
// modulated（bool，i=0 → false）
TEST(OnnxDeformableConv2dPluginTest, ParseScalarAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"data_format","type":3,"s":"NCHW"},)"
        R"({"name":"deformable_groups","type":2,"i":2},)"
        R"({"name":"groups","type":2,"i":3},)"
        R"({"name":"modulated","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    std::string data_format;
    int32_t deformable_groups = 0;
    int32_t groups = 0;
    bool modulated = true;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 2);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 3);
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(modulated);
}

// 场景2：strides / pads 缺失——迁移前只告警不失败，SUCCESS 且不写这两个属性
TEST(OnnxDeformableConv2dPluginTest, MissingStridesAndPadsDoNotFail)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dilations","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    std::vector<int32_t> dilations;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 2, 2}));
}

// 场景2：op_src 无 attribute 键——SUCCESS，dilations 落初值，strides/pads 不写
TEST(OnnxDeformableConv2dPluginTest, MissingAttributeKeyWritesDefaults)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;
    std::string data_format;
    int32_t deformable_groups = 0;
    int32_t groups = -1;
    bool modulated = false;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 0);
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 1);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NHWC");
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(modulated);
}

// 场景4：proto3 零值缺键——INT 属性在但无 "i" 键时按 0 写出（modulated → false）
TEST(OnnxDeformableConv2dPluginTest, ZeroValuesWithoutIKey)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"deformable_groups","type":2},)"
        R"({"name":"groups","type":2},{"name":"modulated","type":2}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    int32_t deformable_groups = -1;
    int32_t groups = -1;
    bool modulated = true;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 0);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 0);
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(modulated);
}

// 场景3：strides 元素个数既非 1 也非 2 → FAILED
TEST(OnnxDeformableConv2dPluginTest, ReturnFailedWhenStridesShapeWrong)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：pads 元素个数既非 1 也非 2 → FAILED
TEST(OnnxDeformableConv2dPluginTest, ReturnFailedWhenPadsShapeWrong)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":7,"ints":[2,2]},)"
        R"({"name":"pads","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：dilations 元素个数既非 1 也非 2 → FAILED
TEST(OnnxDeformableConv2dPluginTest, ReturnFailedWhenDilationsShapeWrong)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dilations","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景4：type 不符（strides/pads 误标 INT、data_format 误标 INT）——迁移前不进对应分支，
// 按缺失处理：strides/pads 不写、data_format 落初值，且不报错
TEST(OnnxDeformableConv2dPluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":2,"i":2},)"
        R"({"name":"pads","type":2,"i":1},)"
        R"({"name":"data_format","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NHWC");
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxDeformableConv2dPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}
