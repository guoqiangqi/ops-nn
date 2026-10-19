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

#include "../../../src/framework/conv_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

const char* kConv4DAttrs = R"({"attribute":[)"
                           R"({"name":"strides","type":7,"ints":[2,2]},)"
                           R"({"name":"dilations","type":7,"ints":[1,1]},)"
                           R"({"name":"pads","type":7,"ints":[1,2,3,4]},)"
                           R"({"name":"kernel_shape","type":7,"ints":[3,3]}]})";
} // namespace

// 场景1：正常解析（4D conv）——strides/dilations 扩充为 4 元 NCHW，pads 重排为 [h_begin, h_end, w_begin, w_end]
TEST(OnnxConvPluginTest, Parse4DListAttributes)
{
    ge::Operator op_src = CreateSourceOperator(kConv4DAttrs);
    ge::Operator op_dest = CreateOperator("conv");
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;
    std::vector<int32_t> pads;
    int32_t dim_size = 0;
    bool trans_2d = true;

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 3, 2, 4}));
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
    EXPECT_EQ(op_dest.GetAttr("trans_2d", trans_2d), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_2d);
}

// 场景1：1D conv——strides/pads 一元输入时的扩充语义保持
TEST(OnnxConvPluginTest, Parse1DListAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2]},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("conv");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    int32_t dim_size = 0;
    bool trans_2d = false;

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 1, 2}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{0, 0, 1, 2}));
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
    EXPECT_EQ(op_dest.GetAttr("trans_2d", trans_2d), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_2d); // 一元 strides/pads 输入，1D conv 走转 2D 路径
}

// 场景1：group / auto_pad / fixed_shift_value 同名转写（auto_pad 为字符串属性）
TEST(OnnxConvPluginTest, ParseGroupAutoPadFixedShiftValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"group","type":2,"i":2},)"
                                               R"({"name":"auto_pad","type":3,"s":"SAME_UPPER"},)"
                                               R"({"name":"fixed_shift_value","type":2,"i":35},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3,3]}]})");
    ge::Operator op_dest = CreateOperator("conv");
    int64_t groups = 0;
    std::string auto_pad;
    int64_t fixed_shift = 0;

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 2);
    EXPECT_EQ(op_dest.GetAttr("auto_pad", auto_pad), ge::GRAPH_SUCCESS);
    EXPECT_EQ(auto_pad, "SAME_UPPER");
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift, 35);
}

// 场景1：5D conv——kernel_shape 三元输入时 dim_size=5，strides 扩充为 5 元
TEST(OnnxConvPluginTest, Parse5DAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2,2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,1,1,1,1,1]},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3,3,3]}]})");
    ge::Operator op_dest = CreateOperator("conv");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    int32_t dim_size = 0;
    bool trans_2d = true;

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 1, 1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 5);
    EXPECT_EQ(op_dest.GetAttr("trans_2d", trans_2d), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_2d);
}

// 场景1：无 kernel_shape、仅 pads——不失败，由 pads 推导 dim_size=4
TEST(OnnxConvPluginTest, InferDimSizeWithoutKernelShape)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7,"ints":[0,1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("conv");
    std::vector<int32_t> pads;
    int32_t dim_size = 0;
    bool trans_2d = true;

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{0, 2, 1, 3}));
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
    EXPECT_EQ(op_dest.GetAttr("trans_2d", trans_2d), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_2d);
}

// 场景4：pads 奇数长度——保持迁移前语义，返回 FAILED
TEST(OnnxConvPluginTest, ReturnFailedWhenPadsOddLength)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7,"ints":[1,2,3]},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3,3]}]})");
    ge::Operator op_dest = CreateOperator("conv");

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::FAILED);
}

// 场景4：kernel_shape/pads/strides/dilations 全部缺失——保持迁移前语义，返回 FAILED
TEST(OnnxConvPluginTest, ReturnFailedWhenAllShapeAttrsMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("conv");

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::FAILED);
}

// 场景4：无 attribute 键（op_src 未携带属性）——保持迁移前语义，返回 FAILED
TEST(OnnxConvPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("conv");

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxConvPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("conv");

    EXPECT_EQ(domi::ParseParamsConv(op_src, op_dest), domi::FAILED);
}
