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
 * 用例说明：NPULstmCell onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNpuLSTMCell(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 唯一的参数属性 hasBias（仅 INT，type=2）：i==0 → flag_bias=false；i!=0 / type 不符
 *     （如误标为 FLOAT）不改变默认 true；i 键缺省（proto3 省略 0）按 0 读取并命中 ==0；
 *     同名重复时"任一命中即 false，后续非零不再回置 true"；
 *   - 固定写出：direction="UNIDIRECTIONAL"、gate_order="ifco"、is_training=false、
 *     name（迁移前 node->name() → 迁移后 GetOpName(op_src)）、original_type="npu::1::NPULstmCell"；
 *   - 无 attribute 键 / attribute 非数组 / 空数组：等价迁移前"无属性"节点 → 全部默认，返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED 且不写出任何属性；
 *   - DynamicInputRegister("x", op_src.GetInputsSize())、DynamicOutputRegister("y", 8)：UT 以
 *     op_dest.GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言注册结果。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * rnn/dynamic_rnnv2/tests/ut/framework/test_npu_lstm_cell_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/npu_lstm_cell_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, const std::string& name = "npu_lstm_cell_src")
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景2：无 attribute 键（等价迁移前无属性节点）——全部走默认值，返回 SUCCESS
TEST(OnnxNpuLstmCellPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("npu_lstm_cell_src");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    std::string direction;
    std::string gate_order;
    bool is_training = true;
    bool flag_bias = false;
    std::string ori_type;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "ifco");
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(is_training);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_bias);
    EXPECT_EQ(op_dest.GetAttr("original_type", ori_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ori_type, "npu::1::NPULstmCell");
}

// 场景2：attribute 为空数组——同样全部走默认值（迁移前空属性列表）
TEST(OnnxNpuLstmCellPluginTest, UseDefaultsWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = false;
    bool is_training = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_bias);
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(is_training);
}

// 场景1：hasBias=0（INT）——flag_bias=false，其余属性仍为默认
TEST(OnnxNpuLstmCellPluginTest, ParseHasBiasZeroDisablesBias)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hasBias","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = true;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_bias);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
}

// 场景4：proto3 省略零值——hasBias 属性在但 i 键缺省，attr.i() 语义为 0 → flag_bias=false
TEST(OnnxNpuLstmCellPluginTest, ParseHasBiasZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hasBias","type":2}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_bias);
}

// 场景1：hasBias=1（INT）——不命中 i==0 分支，flag_bias 保持默认 true
TEST(OnnxNpuLstmCellPluginTest, ParseHasBiasNonZeroKeepsBias)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hasBias","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = false;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_bias);
}

// 场景4：hasBias 的 type 不是 INT（误标为 FLOAT）——type 校验不通过按缺失处理，flag_bias 保持 true
TEST(OnnxNpuLstmCellPluginTest, IgnoreHasBiasWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hasBias","type":1,"f":"0"}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = false;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_bias);
}

// 场景4：同名属性重复——先命中 i==0 置 false，后续 i=1 不会回置 true（原实现只在 ==0 时赋 false）
TEST(OnnxNpuLstmCellPluginTest, DuplicatedHasBiasOnlyEverDisablesBias)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"hasBias","type":2,"i":0},{"name":"hasBias","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_bias);
}

// 场景1：name 属性——迁移前取 node->name()，迁移后取 op_src 的算子名
TEST(OnnxNpuLstmCellPluginTest, WriteSourceOperatorName)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})", "npu_lstm_cell_0");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    std::string name;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "npu_lstm_cell_0");
}

// 场景3：非法 attribute JSON——返回 FAILED，且不写出任何属性
TEST(OnnxNpuLstmCellPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = false;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景4：属性 JSON 合法但 attribute 键不是数组——等价无属性节点，返回 SUCCESS 走默认值
TEST(OnnxNpuLstmCellPluginTest, IgnoreNonArrayAttributeKey)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"hasBias","type":2,"i":0}})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = false;

    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_bias);
}

// 场景1：op_src 已挂载 7 个输入（迁移前 node->input_size()）——注册个数与输入个数一致，
// 输出固定注册 8 个（DynamicOutputRegister("y", 8)），解析仍 SUCCESS
TEST(OnnxNpuLstmCellPluginTest, ParseWithInputsAttached)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hasBias","type":2,"i":0}]})");
    op_src.DynamicInputRegister("x", 7);
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = true;

    EXPECT_EQ(op_src.GetInputsSize(), static_cast<size_t>(7));
    EXPECT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_bias);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 7);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 8);
}

TEST(OnnxNpuLstmCellPluginTest, PreserveLargeNonzeroHasBias)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hasBias","type":2,"i":4294967296}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm_cell");
    bool flag_bias = false;
    ASSERT_EQ(domi::ParseParamsNpuLSTMCell(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("flag_bias", flag_bias), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_bias);
}
