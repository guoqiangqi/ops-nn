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
 * 用例说明：NPULstm（onnx 自定义算子插件，注册名 PartitionedCall / OriginOpType npu::1::NPULstm）
 * protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNpuLSTM(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - direction（仅 INT，type=2，且 i==1）→ "REDIRECTIONAL"；默认 "UNIDIRECTIONAL"；
 *     i != 1（含 i 键缺省读 0）不改变默认值；**只置位不复位**——同名属性重复出现时，
 *     先出现的 i==1 生效，后出现的 i!=1 不会覆盖回默认；
 *   - flagSeq / train（仅 INT 且 i==1）→ bool 属性 flag_seq / is_training，默认 false；
 *     同样是"只置位不复位"；三者互相独立；type 不符按缺失处理；
 *   - 固定属性：gate_order = "ifjo"（string）、name = op_src 算子名、
 *     original_type = "npu::1::NPULstm"（string）；
 *   - input_size（= op_src.GetInputsSize()，迁移前 node->input_size()）只用于
 *     DynamicInputRegister("x", input_size)/DynamicOutputRegister("y", 8)，不写属性
 *     （本地 stub 动态注册接口为空实现，UT 不观测该值）；
 *   - 无 attribute 键 / attribute 非数组：按全部属性缺失处理，返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED。
 * 说明：ParseOpToGraphFn 拆图函数不在本次迁移范围，本 UT 只覆盖参数解析。
 * include 相对路径按仓内实际 UT 目录调整
 * （建议放置：rnn/dynamic_rnn/tests/ut/framework/test_npu_lstm_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/npu_lstm_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——direction/flagSeq/train 全部置位 + 固定属性
TEST(OnnxNpuLstmPluginTest, ParseAllEnabledAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":2,"i":1},)"
        R"({"name":"flagSeq","type":2,"i":1},{"name":"train","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    std::string gate_order;
    std::string original_type;
    std::string name;
    bool is_training = false;
    bool flag_seq = false;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "REDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "ifjo");
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(is_training);
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_seq);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPULstm");
}

// 场景2：属性数组为空——direction="UNIDIRECTIONAL"、gate_order="ifjo"、
// is_training=false、flag_seq=false，固定属性照写
TEST(OnnxNpuLstmPluginTest, UseDefaultsWhenAttributesEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    std::string gate_order;
    std::string name;
    bool is_training = true;
    bool flag_seq = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "ifjo");
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(is_training);
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_seq);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景2：op_src 上无 attribute 属性——等同全部属性缺失，返回 SUCCESS
TEST(OnnxNpuLstmPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    bool is_training = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(is_training);
}

// 场景4：direction 为 0（显式 i=0）或 i 键缺省（proto3 省略）——均保持 UNIDIRECTIONAL
TEST(OnnxNpuLstmPluginTest, DirectionZeroOrMissingIFieldKeepsUnidirectional)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":2,"i":0},{"name":"flagSeq","type":2}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    bool flag_seq = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_seq);
}

// 场景4：direction 为 INT 但 i != 1（如 2 / -1）——迁移前判据严格 ==1，保持默认值
TEST(OnnxNpuLstmPluginTest, DirectionNonOneKeepsUnidirectional)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":2,"i":2},{"name":"direction","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
}

// 场景4：direction 的 type 不是 INT（误标为 STRING）——按缺失处理保持默认；
// 其余属性（train）不受影响
TEST(OnnxNpuLstmPluginTest, IgnoreDirectionWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":"REDIRECTIONAL"},)"
                                               R"({"name":"train","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    bool is_training = false;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(is_training);
}

// 场景4：flagSeq 的 type 不是 INT（误标为 STRING）——按缺失处理，flag_seq 保持 false
TEST(OnnxNpuLstmPluginTest, IgnoreFlagSeqWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"flagSeq","type":3,"s":"1"}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    bool flag_seq = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_seq);
}

// 场景1：train 与 flagSeq 互相独立——仅 train 置位时 is_training=true、flag_seq 保持 false
TEST(OnnxNpuLstmPluginTest, TrainAndFlagSeqAreIndependent)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"train","type":2,"i":1},{"name":"flagSeq","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    bool is_training = false;
    bool flag_seq = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(is_training);
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_seq);
}

// 场景4：同名属性重复出现——迁移前是"只置位不复位"（i==1 才赋值，i!=1 不覆盖），
// 后出现的 i=0 不会把已置位的值改回默认
TEST(OnnxNpuLstmPluginTest, LaterDuplicateDoesNotResetFlags)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":2,"i":1},{"name":"direction","type":2,"i":0},)"
        R"({"name":"train","type":2,"i":1},{"name":"train","type":2,"i":0},)"
        R"({"name":"flagSeq","type":2,"i":1},{"name":"flagSeq","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    bool is_training = false;
    bool flag_seq = false;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "REDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("is_training", is_training), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(is_training);
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(flag_seq);
}

// 场景4：写出属性的类型契约——is_training/flag_seq 为 bool（用 int32 读取应失败）
TEST(OnnxNpuLstmPluginTest, FlagsAreWrittenAsBool)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"train","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    int32_t is_training_int = 0;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("is_training", is_training_int), ge::GRAPH_SUCCESS);
}

// 场景4：attribute 键存在但不是数组——按全部属性缺失处理，返回 SUCCESS
TEST(OnnxNpuLstmPluginTest, TreatNonArrayAttributeAsMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":"none"})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    bool flag_seq = true;

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(flag_seq);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxNpuLstmPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[,]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");

    EXPECT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::FAILED);
}

TEST(OnnxNpuLstmPluginTest, CompareFlagsAsInt64BeforeNarrowing)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":2,"i":4294967297},)"
        R"({"name":"flagSeq","type":2,"i":4294967297},{"name":"train","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("npu_lstm");
    std::string direction;
    bool flag_seq = true;
    bool training = true;
    ASSERT_EQ(domi::ParseParamsNpuLSTM(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("flag_seq", flag_seq), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("is_training", training), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "UNIDIRECTIONAL");
    EXPECT_FALSE(flag_seq);
    EXPECT_FALSE(training);
}
