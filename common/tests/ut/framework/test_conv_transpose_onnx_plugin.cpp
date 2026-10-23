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
 * 用例说明：ConvTranspose onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsConvTranspose(const ge::Operator&, ge::Operator&)
 * 并保持迁移前语义（REGISTER_CUSTOM_OP("PartitionedCall")，注册 ai.onnx::8..18::ConvTranspose）：
 *   - input_num（int32_t）= 迁移前 node->input_size() / 解耦后 op_src.GetInputsSize()；
 *   - name（string）= 迁移前 node->name() / 解耦后 op_src 的算子名；original_type 恒 "ai.onnx::11::ConvTranspose"；
 *   - strides / dilations（INTS，type=7）：以 {1,1} 起底追加，一元时 strides 再补一份首元素、
 *     dilations 先补常量 1，故 4D 下为 [1,1,h,w] 形态；
 *   - pads（INTS）：奇数长度 → FAILED；二元（1D）时前补 {0,0}，随后按 [begin..., end...] 交错
 *     重排为 [h_begin, h_end, w_begin, w_end] 形态，并按 2*out_len 前补 0；
 *   - output_padding（INTS）：一元时前补 0，非空时扩成 out_len+2 长（原值自下标 2 起），
 *     源长度 < out_len → FAILED（5D + 二元 output_padding 可达）；
 *   - output_shape（INTS）：非空时长度须 >= out_len（否则 FAILED），取末尾 out_len 个元素写出；
 *   - kernel_shape（INTS）：唯一必选属性（不写属性，只决定 dim_size / trans_2d），
 *     缺失（含无 attribute 键）→ FAILED；
 *   - group（INT）→ groups（int64）、auto_pad（STRING）→ auto_pad（string）、
 *     fixed_shift_value（INT）→ fixed_shift_value（int64）；
 *   - pads 为空时写出空 vector<int32_t>；dim_size（int32_t）/ trans_2d（bool）恒写；
 *   - 文件级标志 is_set_output_shape / is_set_auto_pad 迁移前后均为**跨调用粘滞**：
 *     出现过 output_shape 且从未出现过 auto_pad 字符串属性时，覆盖写 auto_pad="SAME_LOWER"；
 *   - type 不符的 INTS 属性（如 strides 误标 INT）不生效（迁移前走 else 分支）；
 *   - 非法 attribute JSON：返回 FAILED。
 * 覆盖边界说明：DynamicInputRegister("args", n) / DynamicOutputRegister("output", 1) 的注册结果
 * 由 InputNumFollowsSourceInputsSize 用例断言（op_dest.GetDynamicInputNum/GetDynamicOutputNum）；
 * ParseOpToGraphConvTranspose / SetFormatConvTranspose（拆图）不在本次迁移范围。
 * 注意：本套件内用例顺序即文件声明顺序（含文件级粘滞标志的影响），请勿随意调整。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_conv_transpose_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../src/framework/conv_transpose_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

// 迁移前输入个数来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
ge::Operator CreateSourceOperator(const std::string& attrs, size_t inputs_size = 0)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(inputs_size));
    return op_src;
}
} // namespace

// 场景1：4D 正常解析——strides/dilations 扩成 4 元、pads 重排、kernel_shape 决定 dim_size/trans_2d
TEST(OnnxConvTransposePluginTest, Parse4DListAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2,2]},)"
                                               R"({"name":"dilations","type":7,"ints":[1,1]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3,3]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;
    std::vector<int32_t> pads;
    std::vector<int32_t> output_padding;
    int32_t dim_size = 0;
    int32_t input_num = -1;
    bool trans_2d = true;
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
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
    // 无 output_padding 属性 → 不写该属性
    EXPECT_NE(op_dest.GetAttr("output_padding", output_padding), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("input_num", input_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_num, 0);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ConvTranspose");
}

// 场景1：一元列表（1D conv）——strides 再补首元素、dilations 先补常量 1、pads 二元前补 {0,0}、
// output_padding 一元前补 0 后按 out_len 扩展；kernel_shape 一元 → trans_2d=true
TEST(OnnxConvTransposePluginTest, ParseSingleElementLists)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2]},)"
                                               R"({"name":"dilations","type":7,"ints":[2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2]},)"
                                               R"({"name":"output_padding","type":7,"ints":[1]},)"
                                               R"({"name":"kernel_shape","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;
    std::vector<int32_t> pads;
    std::vector<int32_t> output_padding;
    int32_t dim_size = 0;
    bool trans_2d = false;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 1, 2}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{0, 0, 1, 2}));
    EXPECT_EQ(op_dest.GetAttr("output_padding", output_padding), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_padding, (std::vector<int32_t>{0, 0, 0, 1}));
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
    EXPECT_EQ(op_dest.GetAttr("trans_2d", trans_2d), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(trans_2d);
}

// 场景1：5D 正常解析——kernel_shape 三元 → dim_size=5，out_len=3，output_padding 扩成 5 元
TEST(OnnxConvTransposePluginTest, Parse5DListAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3,3]},)"
                                               R"({"name":"strides","type":7,"ints":[2,2,2]},)"
                                               R"({"name":"dilations","type":7,"ints":[2,2,2]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4,5,6]},)"
                                               R"({"name":"output_padding","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> strides;
    std::vector<int32_t> dilations;
    std::vector<int32_t> pads;
    std::vector<int32_t> output_padding;
    int32_t dim_size = 0;
    bool trans_2d = true;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int32_t>{1, 1, 2, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int32_t>{1, 1, 2, 2, 2}));
    EXPECT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int32_t>{1, 4, 2, 5, 3, 6}));
    EXPECT_EQ(op_dest.GetAttr("output_padding", output_padding), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_padding, (std::vector<int32_t>{0, 0, 1, 2, 3}));
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 5);
    EXPECT_EQ(op_dest.GetAttr("trans_2d", trans_2d), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(trans_2d);
}

// 场景4：output_shape 非空且 auto_pad 字符串属性从未出现——文件级标志组合下覆盖写
// auto_pad="SAME_LOWER"（该用例必须先于任何带 auto_pad 属性的用例执行）
TEST(OnnxConvTransposePluginTest, OutputShapeWithoutAutoPadWritesSameLower)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"output_shape","type":7,"ints":[5,7]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> output_shape;
    std::string auto_pad;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("output_shape", output_shape), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_shape, (std::vector<int32_t>{5, 7}));
    EXPECT_EQ(op_dest.GetAttr("auto_pad", auto_pad), ge::GRAPH_SUCCESS);
    EXPECT_EQ(auto_pad, "SAME_LOWER");
}

// 场景4：output_shape 长于 dim_size 时取末尾 out_len 个元素（多余前缀被丢弃）
TEST(OnnxConvTransposePluginTest, OutputShapeKeepsLastOutLenElements)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"output_shape","type":7,"ints":[1,1,9,11]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> output_shape;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("output_shape", output_shape), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_shape, (std::vector<int32_t>{9, 11}));
}

// 场景1：group / auto_pad / fixed_shift_value 同名转写（INT/STRING，i、s 缺省按 0/""）
// 该用例写入 auto_pad 字符串属性，使文件级标志 is_set_auto_pad 置位（粘滞）
TEST(OnnxConvTransposePluginTest, ParseGroupAutoPadFixedShiftValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"group","type":2,"i":2},)"
                                               R"({"name":"auto_pad","type":3,"s":"SAME_UPPER"},)"
                                               R"({"name":"fixed_shift_value","type":2,"i":35}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    int64_t groups = 0;
    std::string auto_pad;
    int64_t fixed_shift_value = 0;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 2);
    EXPECT_EQ(op_dest.GetAttr("auto_pad", auto_pad), ge::GRAPH_SUCCESS);
    EXPECT_EQ(auto_pad, "SAME_UPPER");
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift_value, 35);
}

// 场景4：文件级标志跨调用粘滞——is_set_auto_pad 已被前面的用例置位后，
// 仅带 output_shape 的调用不再覆盖 auto_pad（迁移前即为该行为）
TEST(OnnxConvTransposePluginTest, OutputShapeAfterAutoPadSeenDoesNotOverride)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"output_shape","type":7,"ints":[5,7]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> output_shape;
    std::string auto_pad;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("output_shape", output_shape), ge::GRAPH_SUCCESS);
    EXPECT_EQ(output_shape, (std::vector<int32_t>{5, 7}));
    EXPECT_NE(op_dest.GetAttr("auto_pad", auto_pad), ge::GRAPH_SUCCESS);
}

// 场景3：缺 kernel_shape（题述"必须有的属性"）——即使 strides/dilations/pads 齐全也 FAILED
TEST(OnnxConvTransposePluginTest, ReturnFailedWhenKernelShapeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":[2,2]},)"
                                               R"({"name":"dilations","type":7,"ints":[1,1]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

// 场景3：op_src 无 attribute 键——kernel_shape 缺失检查仍须执行 → FAILED
// （迁移前对空 NodeProto 的 attribute 遍历同样走到该检查）
TEST(OnnxConvTransposePluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

// 场景3：pads 长度为奇数 → FAILED
TEST(OnnxConvTransposePluginTest, ReturnFailedWhenPadsLengthOdd)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

// 场景3：5D 下 output_padding 源长度小于 out_len(=3) → FAILED
TEST(OnnxConvTransposePluginTest, ReturnFailedWhenOutputPaddingTooShortFor5D)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3,3]},)"
                                               R"({"name":"output_padding","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

// 场景3：5D 下 output_shape 长度小于 out_len(=3) → FAILED
TEST(OnnxConvTransposePluginTest, ReturnFailedWhenOutputShapeTooShortFor5D)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3,3]},)"
                                               R"({"name":"output_shape","type":7,"ints":[8,9]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

// 场景4：type 不符的 INTS 属性（strides 误标 INT）——迁移前走非 INTS 分支，不写 strides 属性
TEST(OnnxConvTransposePluginTest, IgnoreStridesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"strides","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    std::vector<int32_t> strides;
    int32_t dim_size = 0;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
}

// 场景4：proto3 零值缺键——i 键缺省的 group / fixed_shift_value 按 0 写出（不落回默认）
TEST(OnnxConvTransposePluginTest, ZeroValueWithoutIKey)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"group","type":2},{"name":"fixed_shift_value","type":2}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");
    int64_t groups = -1;
    int64_t fixed_shift_value = -1;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 0);
    EXPECT_EQ(op_dest.GetAttr("fixed_shift_value", fixed_shift_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(fixed_shift_value, 0);
}

// 场景1/2：input_num 来自 op_src 挂载的输入个数（迁移前 node->input_size()）
TEST(OnnxConvTransposePluginTest, InputNumFollowsSourceInputsSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]}]})", 3);
    ge::Operator op_dest = CreateOperator("conv_transpose");
    int32_t input_num = 0;

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("input_num", input_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_num, 3);
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
}

// 场景3：非法 attribute JSON——返回 FAILED（此时与属性无关的 input_num/name/original_type 已写出）
TEST(OnnxConvTransposePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenIntsIsString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":"3,3"}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenAttributeTypeIsString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":"7","ints":[3,3]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenAttributeEntryIsNotObject)
{
    const std::string entries[] = {"null", "[]", "\"strides\""};
    for (const auto& entry : entries) {
        SCOPED_TRACE(entry);
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)" +
                                                   entry + "]}");
        ge::Operator op_dest = CreateOperator("conv_transpose");

        EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
    }
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenListElementIsString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,"3"]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenAttributeNameIsNotString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":7,"type":7,"ints":[3,3]}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenIntegerAttributeValueIsString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"group","type":2,"i":"2"}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}

TEST(OnnxConvTransposePluginTest, ReturnFailedWhenStringAttributeValueIsNumber)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"kernel_shape","type":7,"ints":[3,3]},)"
                                               R"({"name":"auto_pad","type":3,"s":1}]})");
    ge::Operator op_dest = CreateOperator("conv_transpose");

    EXPECT_EQ(domi::ParseParamsConvTranspose(op_src, op_dest), domi::FAILED);
}
