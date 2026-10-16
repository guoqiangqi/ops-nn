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
 * 用例说明：NPUDeformableConv2d onnx 插件（conv/deformable_conv2d/framework 版）protobuf 解耦迁移的
 * 行为契约。期望迁移后的解析函数保持签名
 * domi::ParseParamsNPUDeformableConv2D(const ge::Operator&, ge::Operator&) 并保持迁移前语义
 * （REGISTER_CUSTOM_OP("PartitionedCall")，注册 npu::1::NPUDeformableConv2d 与
 * ai.onnx::9..16::NPUDeformableConv2d）。
 * 与 common/src/framework/deformable_conv2d_onnx_plugin.cpp（算子 DeformableConv2D）的关键差异：
 *   - 属性名是 paddings（不是 pads），且 strides/paddings/dilations 的元素**原样追加**、不做补全；
 *   - strides / paddings 缺失（type 不符同样视为缺失）→ FAILED（common/src 版只告警）；
 *   - groups 初值 1（common/src 版为 0）；
 *   - 额外写 original_type（"npu::1::NPUDeformableConv2d"）与 name（后者为 op_src 算子名）。
 * 其余语义：
 *   - dilations（INTS，初值 [1,1,1,1]）：命中即清空后原样追加，缺失保留初值；
 *   - data_format（STRING，初值 "NHWC"，s 键缺省按 ""）；
 *   - deformable_groups（INT，初值 1）/ groups（INT，初值 1）：i 键缺省按 0；
 *   - modulated（INT→bool，初值 true）：i 键缺省按 0 → false；
 *   - 同名 strides 属性重复出现时**累加**（不清空），dilations 重复时后者生效（先清空）；
 *   - 非法 attribute JSON：返回 FAILED。
 * 覆盖边界说明：DynamicInputRegister("x", op_src.GetInputsSize()) / DynamicOutputRegister("y",
 * op_src.GetOutputsSize())（迁移前为 node->input_size() / node->output_size()）先于全部属性解析，
 * 成功与失败路径均生效——UT 在裸 op_src（0/0）与挂载输入输出后（3/2，见
 * RegistersCountsFromSourceOperator）两种场景下断言；
 * ParseOpToGraphDeformableConv2D 拆图函数不在本次迁移范围。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conv/deformable_conv2d/tests/ut/framework/test_deformable_conv2d_npu_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/deformable_conv2d_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——strides/paddings/dilations 原样写出，其余属性落初值，name/original_type 恒写
TEST(OnnxNpuDeformableConv2dPluginTest, ParseListAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,2,2]},)"
                                               R"({"name":"paddings","type":7,"ints":[1,1,1,1]},)"
                                               R"({"name":"dilations","type":7,"ints":[1,1,1,1]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;
    std::vector<int32_t> dilations;
    std::string data_format;
    std::string name;
    std::string original_type;
    int32_t deformable_groups = 0;
    int32_t groups = 0;
    bool modulated = false;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 1, 1}));
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NHWC");
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 1);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 1);
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(modulated);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPUDeformableConv2d");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 裸 op_src：0 输入 / 0 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景1：标量属性同名转写——data_format（string）、deformable_groups/groups（int32）、
// modulated（bool，i=0 → false）
TEST(OnnxNpuDeformableConv2dPluginTest, ParseScalarAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,1,1]},)"
                                               R"({"name":"paddings","type":7,"ints":[0,0,0,0]},)"
                                               R"({"name":"data_format","type":3,"s":"NCHW"},)"
                                               R"({"name":"deformable_groups","type":2,"i":2},)"
                                               R"({"name":"groups","type":2,"i":4},)"
                                               R"({"name":"modulated","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    std::string data_format;
    int32_t deformable_groups = 0;
    int32_t groups = 0;
    bool modulated = true;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 2);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 4);
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(modulated);
}

// 场景4：ints 键缺省（proto3 空列表）也视为"属性命中"——strides 写出空 vector，SUCCESS
TEST(OnnxNpuDeformableConv2dPluginTest, EmptyStridesListCountsAsSet)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[]},)"
                                               R"({"name":"paddings","type":7,"ints":[1,1,1,1]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> pads;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(strides.empty());
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 1, 1, 1}));
}

// 场景4：同名属性重复——strides 累加（不清空），dilations 先清空故后者生效
TEST(OnnxNpuDeformableConv2dPluginTest, DuplicateStridesAccumulateAndDilationsLastWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,1,1]},)"
                                               R"({"name":"strides","type":7,"ints":[2,2,2,2]},)"
                                               R"({"name":"paddings","type":7,"ints":[0,0,0,0]},)"
                                               R"({"name":"dilations","type":7,"ints":[1,1,1,1]},)"
                                               R"({"name":"dilations","type":7,"ints":[3,3,3,3]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 1, 1, 2, 2, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{3, 3, 3, 3}));
}

// 场景2：dilations 缺失——保留初值 [1,1,1,1]（其余属性不受影响）
TEST(OnnxNpuDeformableConv2dPluginTest, DilationsKeepsDefaultWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,2,2]},)"
                                               R"({"name":"paddings","type":7,"ints":[1,1,1,1]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    std::vector<int32_t> dilations;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 1, 1}));
}

// 场景4：proto3 零值缺键——INT 属性在但无 "i" 键时按 0 写出（modulated → false）
TEST(OnnxNpuDeformableConv2dPluginTest, ZeroValuesWithoutIKey)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,1,1]},)"
                                               R"({"name":"paddings","type":7,"ints":[1,1,1,1]},)"
                                               R"({"name":"deformable_groups","type":2},)"
                                               R"({"name":"groups","type":2},{"name":"modulated","type":2}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    int32_t deformable_groups = -1;
    int32_t groups = -1;
    bool modulated = true;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", deformable_groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(deformable_groups, 0);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 0);
    EXPECT_EQ(op_dest.GetAttr("modulated", modulated), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(modulated);
}

// 注册个数取自源算子：op_src 挂载 3 个输入 / 2 个输出 → x 注册 3、y 注册 2
// （迁移前为 node->input_size() / node->output_size()）
TEST(OnnxNpuDeformableConv2dPluginTest, RegistersCountsFromSourceOperator)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,2,2]},)"
                                               R"({"name":"paddings","type":7,"ints":[1,1,1,1]}]})");
    op_src.DynamicInputRegister("x", 3);
    op_src.DynamicOutputRegister("y", 2);
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 2);
}

// 场景3：strides 缺失 → FAILED（与 common/src 版"只告警"的语义不同）
TEST(OnnxNpuDeformableConv2dPluginTest, ReturnFailedWhenStridesMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"paddings","type":7,"ints":[1,1,1,1]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：paddings 缺失（只给 strides）→ FAILED
TEST(OnnxNpuDeformableConv2dPluginTest, ReturnFailedWhenPaddingsMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,2,2]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：属性名为 pads（common/src 版的写法）而非 paddings——本插件不识别 → FAILED
TEST(OnnxNpuDeformableConv2dPluginTest, AttrNamedPadsIsIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,1,1,1]}]})");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::FAILED);
}

// 场景3：op_src 无 attribute 键 → FAILED；original_type 在解析前已写出（迁移前同样先写）
TEST(OnnxNpuDeformableConv2dPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");
    std::vector<int32_t> strides;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPUDeformableConv2d");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 注册先于属性解析：失败路径上已生效（裸 op_src 为 0/0）
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxNpuDeformableConv2dPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("npu_deformable_conv2d");

    EXPECT_EQ(domi::ParseParamsNPUDeformableConv2D(op_src, op_dest), domi::FAILED);
}
