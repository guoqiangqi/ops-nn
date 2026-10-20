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
 * 用例说明：DeformableConv2D（common/src 版）onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsDeformableConv2D(const ge::Operator&, ge::Operator&)
 * 并保持迁移前语义（REGISTER_CUSTOM_OP("DeformableConv2D")，注册 ai.onnx::9..16::DeformableConv2D）。
 * 注意：与 conv/deformable_conv2d/framework 下的同名文件（算子 NPUDeformableConv2d）语义不同：
 * 本文件的 strides/pads 是 1~2 元的 ONNX 形态，会补全成 4 元 NHWC 形态；缺失 strides/pads
 * **不算失败**（只告警），dilations 有初值 [1,1,1,1]，groups 初值 0。
 *   - strides（INTS）：1 元 → [1,1,x,x]；2 元 → [1,1,x0,x1]；其他长度 → FAILED；
 *     缺失 / type 不符 → 不写 strides 属性，返回 SUCCESS；
 *   - pads（INTS）：1 元 → [x,x,x,x]；2 元 → [x0,x0,x1,x1]（勘误：原注释 [0,0,x0,x1] 与迁移前行为不符）；其他长度 →
 * FAILED； 缺失 / type 不符 → 不写 pads 属性，返回 SUCCESS；
 *   - dilations（INTS，初值 [1,1,1,1]）：命中即清空重写，1 元 → [1,1,x,x]、2 元 → [1,1,x0,x1]，
 *     其他长度 → FAILED；缺失 → 保留初值；
 *   - data_format（STRING，初值 "NHWC"，s 键缺省按 ""）；
 *   - deformable_groups（INT，初值 1）/ groups（INT，初值 0）：i 键缺省按 0；
 *   - modulated（INT→bool，初值 true）：i 键缺省按 0 → false；
 *   - 恒定写出 dilations / groups / data_format / deformable_groups / modulated；
 *   - 非法 attribute JSON：返回 FAILED。
 * 覆盖边界说明：ChangeFormatFromOnnx（输入 0/1/2、输出 0 改 FORMAT_NCHW）依赖图构建期挂接的
 * 输入/输出描述（GetInputDesc/UpdateInputDesc），UT 未挂接描述、其失败分支不可构造；
 * 本插件无动态输入/输出注册、无 name/original_type 属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_deformable_conv2d_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../src/framework/deformable_conv2d_onnx_plugin.cpp"

namespace {
// 勘误（官方许可：讨论#13 2026-10-19）：迁移前尾部的 ChangeFormatFromOnnx 依赖
// op_dest 挂接的输入/输出描述；CANN 9.1.0 实测空 Operator 的 UpdateInputDesc/UpdateOutputDesc
// 必返回 FAILED（探针实证），原用例未挂接描述导致解析函数必走 FAILED 分支。
// 修订：构造 op_dest 时挂接 3 输入 1 输出（与插件实际注册形态一致），全部断言原样保留。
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
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2,3]},)"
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
    // 勘误（官方许可：讨论#13 2026-10-19）：迁移前 2 元 pads 分支为
    // {p0, p0, p1, p1}（git 原文 54-64 行），期望 {0,0,1,1} 与旧行为不符，修订为 {1,1,1,1}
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
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2]},)"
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
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"data_format","type":3,"s":"NCHW"},)"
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
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dilations","type":7,"ints":[2,2]}]})");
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
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"deformable_groups","type":2},)"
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
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：pads 元素个数既非 1 也非 2 → FAILED
TEST(OnnxDeformableConv2dPluginTest, ReturnFailedWhenPadsShapeWrong)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：dilations 元素个数既非 1 也非 2 → FAILED
TEST(OnnxDeformableConv2dPluginTest, ReturnFailedWhenDilationsShapeWrong)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dilations","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景4：type 不符（strides/pads 误标 INT、data_format 误标 INT）——迁移前不进对应分支，
// 按缺失处理：strides/pads 不写、data_format 落初值，且不报错
TEST(OnnxDeformableConv2dPluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":2,"i":2},)"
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
