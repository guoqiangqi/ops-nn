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
 * 用例说明：Int8FC onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsInt8Fc(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 名字含 "scale" 且 FLOAT(1) 的属性入 std::map（按名排序，同名后者覆盖）：缺 f 键取 0.0，
 *     f 非法 → FAILED；名字含 "zero_point" 且 INT(2) 的属性入另一 std::map（缺 i 键取 0）；
 *   - 写出 original_type = "ai.onnx::11::Int8FC"、num_input（int32，op_src.GetInputsSize()）、
 *     num_output（int32，op_src.GetOutputsSize()）、name（op_src 名称）；
 *   - scale_map 排序第 1 → ascend_quant_scale（float），第 4 → ascend_dequant_scale（float）；
 *     offset_map 排序第 1 → ascend_quant_offset（float，显式 cast），第 4 → 恒写
 *     ascend_dequant_offset = 0（int32，非 0 仅告警）；不足 4 个时对应属性不写出（无告警）；
 *   - 非法 attribute JSON → FAILED，且此时不写出任何属性（解析先于所有 SetAttr）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_int8_fc_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/int8_fc_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, size_t input_num = 0,
                                 size_t output_num = 1)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    // 迁移前 input_size/output_size 来自 NodeProto::input_size()/output_size()，解耦后对应
    // op_src.GetInputsSize()/GetOutputsSize()；Dynamic*Register 注册的 num 计入对应计数，
    // 故以此构造"已挂载 n 个输入/输出"（ONNX Int8FC 模型单输出，故默认 output_num=1）
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    op_src.DynamicOutputRegister("y", static_cast<uint32_t>(output_num));
    return op_src;
}

// 4 个含 "scale" 的 FLOAT 属性：字典序 ascend_quant_scale < b_scale < c_scale < dequant_scale，
// 故排序第 1（ascend_quant_scale）→ ascend_quant_scale，第 4（dequant_scale）→ ascend_dequant_scale
const char* const kFourScales =
    R"({"name":"ascend_quant_scale","type":1,"f":"0.5"},{"name":"b_scale","type":1,"f":"1.0"},)"
    R"({"name":"c_scale","type":1,"f":"2.0"},{"name":"dequant_scale","type":1,"f":"0.125"})";
} // namespace

// 场景1：正常解析——4 scale + 1 zero_point（int64 截断为 int 后显式 cast 成 float）
// + num_input/num_output/name/original_type
TEST(OnnxInt8FCPluginTest, ParseAllAttributes)
{
    ge::Operator op_src =
        CreateSourceOperator(std::string(R"({"attribute":[)") + kFourScales +
                                 R"(,{"name":"y_zero_point","type":2,"i":3}]})",
                             3);
    ge::Operator op_dest = CreateOperator("int8_fc");
    std::string name;
    std::string original_type;
    int32_t num_input = 9;
    int32_t num_output = 9;
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;
    float quant_offset = 9.0f;
    int32_t dequant_offset = 9;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("num_input", num_input), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_input, 3);
    EXPECT_EQ(op_dest.GetAttr("num_output", num_output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_output, 1); // op_src 挂载 1 个输出（迁移前 node->output_size()）
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Int8FC");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);  // 迁移前 node->input_size()
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1); // 迁移前 node->output_size()
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(dequant_scale, 0.125f);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_offset, 3.0f);
    EXPECT_NE(op_dest.GetAttr("ascend_dequant_offset", dequant_offset), ge::GRAPH_SUCCESS);
}

// 场景4：scale 取用按 **名字字典序** 而非 JSON 出现顺序（std::map 语义）
TEST(OnnxInt8FCPluginTest, SortOrderDeterminesQuantAndDequantScale)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dequant_scale","type":1,"f":"0.125"},{"name":"c_scale","type":1,"f":"2.0"},)"
        R"({"name":"ascend_quant_scale","type":1,"f":"0.5"},{"name":"b_scale","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("int8_fc");
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(dequant_scale, 0.125f);
}

// 场景4：4 个 zero_point（字典序 a<b<c<d）——第 1 个写 ascend_quant_offset（float），
// 第 4 个值非 0 仅告警，ascend_dequant_offset 恒为 0（int32）
TEST(OnnxInt8FCPluginTest, DequantOffsetForcedZeroWhenFourthZeroPointNonZero)
{
    ge::Operator op_src =
        CreateSourceOperator(std::string(R"({"attribute":[)") + kFourScales +
                                 R"(,{"name":"a_zero_point","type":2,"i":2},)"
                                 R"({"name":"b_zero_point","type":2,"i":0},)"
                                 R"({"name":"c_zero_point","type":2,"i":0},)"
                                 R"({"name":"d_zero_point","type":2,"i":9}]})");
    ge::Operator op_dest = CreateOperator("int8_fc");
    float quant_offset = 9.0f;
    int32_t dequant_offset = 9;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_offset, 2.0f);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_offset", dequant_offset), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dequant_offset, 0);
}

// 场景2：无 "attribute" 键——SUCCESS，仍写 num_input/num_output/name/original_type，
// 不含任何 scale/zero_point 属性时不写 ascend_* 属性
TEST(OnnxInt8FCPluginTest, NoAttributeKeyKeepsDefaults)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicOutputRegister("y", 1); // ONNX Int8FC 模型单输出（迁移前 node->output_size()）
    ge::Operator op_dest = CreateOperator("int8_fc");
    int32_t num_input = 9;
    int32_t num_output = 9;
    float quant_scale = 0.0f;
    float quant_offset = 0.0f;
    std::string name;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("num_input", num_input), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_input, 0);
    EXPECT_EQ(op_dest.GetAttr("num_output", num_output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_output, 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("ascend_dequant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
}

// 场景2：空属性数组（attribute 键存在但为空）与缺失等价
TEST(OnnxInt8FCPluginTest, EmptyAttributeArrayKeepsDefaults)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("int8_fc");
    int32_t num_input = 9;
    float quant_scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("num_input", num_input), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_input, 2);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_NE(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
}

// 场景4：同名 scale 属性后者覆盖前者（std::map 赋值语义）
TEST(OnnxInt8FCPluginTest, DuplicateScaleNameLaterWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"a_scale","type":1,"f":"0.5"},{"name":"a_scale","type":1,"f":"9.0"},)"
        R"({"name":"b_scale","type":1,"f":"1.0"},{"name":"c_scale","type":1,"f":"2.0"},)"
        R"({"name":"d_scale","type":1,"f":"0.125"}]})");
    ge::Operator op_dest = CreateOperator("int8_fc");
    float quant_scale = 0.0f;
    float dequant_scale = 0.0f;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 9.0f); // a_scale 为字典序第 1
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(dequant_scale, 0.125f); // d_scale 为字典序第 4
}

// 场景4：类型不符按缺失处理——INT 类型的 "a_scale" 不入 map，字典序第 1 变为 b_scale；
// FLOAT 类型的 "zero_point" 同理不入 offset map，不写 ascend_quant_offset
TEST(OnnxInt8FCPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"a_scale","type":2,"i":5},{"name":"b_scale","type":1,"f":"1.0"},)"
        R"({"name":"c_scale","type":1,"f":"2.0"},{"name":"d_scale","type":1,"f":"0.125"},)"
        R"({"name":"y_zero_point","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("int8_fc");
    float quant_scale = 0.0f;
    float quant_offset = 9.0f;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_scale", quant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_scale, 1.0f);
    EXPECT_NE(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
}

// 场景4：负值/零值原样透传——dequant_scale 负值、zero_point 缺 i 键取 0（不写负号丢失等）
TEST(OnnxInt8FCPluginTest, ParseNegativeScalesAndZeroPointWithoutIKey)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"ascend_quant_scale","type":1,"f":"0.5"},{"name":"b_scale","type":1,"f":"1.0"},)"
        R"({"name":"c_scale","type":1,"f":"2.0"},{"name":"dequant_scale","type":1,"f":"-0.125"},)"
        R"({"name":"y_zero_point","type":2,"i":-3},{"name":"x_zero_point","type":2}]})");
    ge::Operator op_dest = CreateOperator("int8_fc");
    float dequant_scale = 0.0f;
    float quant_offset = 9.0f;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("ascend_dequant_scale", dequant_scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(dequant_scale, -0.125f);
    // offset map 字典序第 1 为 x_zero_point（缺 i 键 → 0），y_zero_point 为第 2 位不使用
    EXPECT_EQ(op_dest.GetAttr("ascend_quant_offset", quant_offset), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(quant_offset, 0.0f);
}

// 场景3：非法 attribute JSON → FAILED，且解析先于所有 SetAttr：不写出任何属性
TEST(OnnxInt8FCPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{", 2);
    ge::Operator op_dest = CreateOperator("int8_fc");
    int32_t num_input = 9;

    EXPECT_EQ(domi::ParseParamsInt8Fc(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("num_input", num_input), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_input, 9);
}
