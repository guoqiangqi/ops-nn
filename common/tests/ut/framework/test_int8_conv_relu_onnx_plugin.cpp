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
 * 用例说明：Int8ConvRelu onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsInt8ConvRelu(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 先写 name（op_src 名称）、input_num（op_src.GetInputsSize()，对应迁移前 node->input_size()），
 *     再注册动态输入/输出，最后写 original_type = "ai.onnx::11::Int8ConvRelu"；
 *   - strides/dilations/kernels：仅 INTS(7)，命中即整体 SetAttr（重复出现为追加）；
 *   - pads：仅 INTS(7)，奇数长度 → FAILED（pads 不写出，此前属性保留）；
 *     偶数按 [b1..bn,e1..en] → [b1,e1,..,bn,en] 交错重排；
 *   - group：仅 INT(2) → "groups"（int64）；order：仅 STRING(3) → "data_format"（string）；
 *   - 名字含 "scale" 且 FLOAT(1) 的属性入 std::map（按名排序），排序第 1 → ascend_quant_scale，
 *     第 4 → ascend_dequant_scale（float）；缺 f 键取 0.0，f 非法 → FAILED；
 *   - 名字含 "zero_point" 且 INT(2) 的属性入 std::map（按名排序），排序第 1 → ascend_quant_offset
 *     （float，显式 cast），排序第 4 → 恒写 ascend_dequant_offset = 0（int32，非 0 仅告警）；
 *   - 恒写 dim_size = 4；非法 attribute JSON → FAILED。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_int8_conv_relu_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/int8_conv_relu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, size_t input_num = 0)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    // 迁移前 input_size 来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
    // DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

void ExpectIntList(ge::Operator& op, const std::string& key, const std::vector<int32_t>& expect)
{
    std::vector<int32_t> actual;
    ASSERT_EQ(op.GetAttr(key, actual), ge::GRAPH_SUCCESS);
    ASSERT_EQ(actual.size(), expect.size());
    for (size_t i = 0; i < expect.size(); ++i) {
        EXPECT_EQ(actual[i], expect[i]);
    }
}

// 4 个含 "scale" 的 FLOAT 属性：字典序 ascend_quant_scale < b_scale < c_scale < dequant_scale，
// 故排序第 1（ascend_quant_scale）→ ascend_quant_scale，第 4（dequant_scale）→ ascend_dequant_scale
const char* const
    kFourScales = R"({"name":"ascend_quant_scale","type":1,"f":"0.5"},{"name":"b_scale","type":1,"f":"1.0"},)"
                  R"({"name":"c_scale","type":1,"f":"2.0"},{"name":"dequant_scale","type":1,"f":"0.125"},)";
} // namespace

// 场景1：正常解析——全属性（4 scale + 1 zero_point + group/order/strides/pads/dilations/kernels）
TEST(OnnxInt8ConvReluPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        std::string(R"({"attribute":[)") + kFourScales +
            R"({"name":"y_zero_point","type":2,"i":3},{"name":"strides","type":7,"ints":[1,1]},)"
            R"({"name":"pads","type":7,"ints":[1,2,3,4]},{"name":"dilations","type":7,"ints":[2,2]},)"
            R"({"name":"kernels","type":7,"ints":[5,5]},{"name":"group","type":2,"i":2},)"
            R"({"name":"order","type":3,"s":"NCHW"}]})",
        3);
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    std::string name;
    std::string data_format;
    std::string original_type;
    int32_t input_num = 0;
    int32_t dim_size = 0;
    int64_t groups = 0;
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;
    float quant_offset = 0.0f;
    int32_t dequant_offset = 9;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("input_num", input_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_num, 3);
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8ConvRelu");
    ExpectIntList(op_dest, "strides", {1, 1});
    ExpectIntList(op_dest, "dilations", {2, 2});
    ExpectIntList(op_dest, "kernels", {5, 5});
    ExpectIntList(op_dest, "pads", {1, 3, 2, 4});
    EXPECT_EQ(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_EQ(groups, 2);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(dequant_scale, 0.125f);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_offset, 3.0f);
    // 仅 1 个 zero_point（<4 告警）：排序第 4 不存在，不写 ascend_dequant_offset
    EXPECT_NE(op_dest.GetAttr("ascend_dequant_offset", dequant_offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dequant_offset, 9);
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
}

// 场景4：scale 取用按 **名字字典序** 而非 JSON 出现顺序（std::map 语义）：
// JSON 顺序为 dequant_scale/c_scale/ascend_quant_scale/b_scale，排序后第 1 仍是
// ascend_quant_scale=0.5、第 4 仍是 dequant_scale=0.125
TEST(OnnxInt8ConvReluPluginTest, SortOrderDeterminesQuantAndDequantScale)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dequant_scale","type":1,"f":"0.125"},{"name":"c_scale","type":1,"f":"2.0"},)"
        R"({"name":"ascend_quant_scale","type":1,"f":"0.5"},{"name":"b_scale","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(dequant_scale, 0.125f);
}

// 场景1：pads 偶数长度交错重排 [1,2,3,4] → [1,3,2,4]
TEST(OnnxInt8ConvReluPluginTest, PadsReorderedToInterleavedForm)
{
    ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kFourScales +
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "pads", {1, 3, 2, 4});
}

// 场景3：pads 奇数长度 → FAILED，且 pads 不写出、此前已写属性保留
TEST(OnnxInt8ConvReluPluginTest, ReturnFailedWhenPadsLengthOdd)
{
    ge::Operator op_src = CreateSourceOperator(
        std::string(R"({"attribute":[)") + kFourScales +
        R"({"name":"strides","type":7,"ints":[1,1]},{"name":"pads","type":7,"ints":[1,2,3]}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    std::vector<int32_t> pads;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::FAILED);
    ExpectIntList(op_dest, "strides", {1, 1});
    EXPECT_NE(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8ConvRelu");
}

// 场景2：默认值——可选属性全部缺失：strides/dilations/pads/groups/data_format 均不写出，
// dim_size 恒为 4；scale 只有 3 个（<4 告警）时无 ascend_dequant_scale 属性
TEST(OnnxInt8ConvReluPluginTest, UseDefaultsWhenOptionalAttributesMissing)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"ascend_quant_scale","type":1,"f":"0.5"},{"name":"b_scale","type":1,"f":"1.0"},)"
        R"({"name":"c_scale","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    std::vector<int32_t> tmp_list;
    int64_t groups = 0;
    std::string data_format;
    int32_t dim_size = 0;
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;
    float quant_offset = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("strides", tmp_list), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("dilations", tmp_list), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("pads", tmp_list), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("kernels", tmp_list), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("groups", groups), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dim_size", dim_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dim_size, 4);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 0.5f);
    EXPECT_NE(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
}

// 场景4：4 个 zero_point（字典序 a<b<c<d）——第 1 个写 ascend_quant_offset（float），
// 第 4 个值非 0 仅告警，ascend_dequant_offset 恒为 0（int32）
TEST(OnnxInt8ConvReluPluginTest, DequantOffsetForcedZeroWhenFourthZeroPointNonZero)
{
    ge::Operator op_src = CreateSourceOperator(
        std::string(R"({"attribute":[)") + kFourScales +
        R"({"name":"a_zero_point","type":2,"i":2},{"name":"b_zero_point","type":2,"i":0},)"
        R"({"name":"c_zero_point","type":2,"i":0},{"name":"d_zero_point","type":2,"i":9}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    float quant_offset = 9.0f;
    int32_t dequant_offset = 9;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_offset, 2.0f);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_offset", dequant_offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dequant_offset, 0);
}

// 场景4：类型不符按缺失处理——INT 类型的 "a_scale"（名字含 scale 但非 FLOAT）不入 map、
// 不挤占字典序第 1 位：quant scale 仍为第 1 个 FLOAT 属性 b_scale=1.0，且总数不足 4 时
// 不写 ascend_dequant_scale
TEST(OnnxInt8ConvReluPluginTest, IgnoreScaleWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"a_scale","type":2,"i":5},{"name":"b_scale","type":1,"f":"1.0"},)"
        R"({"name":"c_scale","type":1,"f":"2.0"},{"name":"d_scale","type":1,"f":"0.125"}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 1.0f);
    EXPECT_NE(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
}

// 场景4：同名列表属性重复出现为追加（strides 两次 [1,1] + [2,2] → {1,1,2,2}）
TEST(OnnxInt8ConvReluPluginTest, DuplicateListAttributesAppend)
{
    ge::Operator op_src = CreateSourceOperator(
        std::string(R"({"attribute":[)") + kFourScales +
        R"({"name":"strides","type":7,"ints":[1,1]},{"name":"strides","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    ExpectIntList(op_dest, "strides", {1, 1, 2, 2});
}

// 场景4：label 属性缺 "i" 键（proto3 省略 0）→ quant offset 写出 0.0f
TEST(OnnxInt8ConvReluPluginTest, ParseZeroQuantOffsetWhenIKeyOmitted)
{
    ge::Operator op_src = CreateSourceOperator(std::string(R"({"attribute":[)") + kFourScales +
                                               R"({"name":"y_zero_point","type":2}]})");
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    float quant_offset = 9.0f;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_offset, 0.0f);
}

// 场景3：非法 attribute JSON → FAILED（name/input_num/original_type 已先写出，与迁移前顺序一致）
TEST(OnnxInt8ConvReluPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{", 2);
    ge::Operator op_dest = CreateOperator("int8_conv_relu");
    std::string original_type;
    int32_t input_num = 0;

    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("input_num", input_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_num, 2);
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 2); // 注册先于属性解析失败
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8ConvRelu");
}
