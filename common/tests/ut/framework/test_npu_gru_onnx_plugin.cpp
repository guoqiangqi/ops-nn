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
 * 用例说明：NPUGru（onnx 自定义算子插件，注册名 PartitionedCall / OriginOpType npu::1::NPUGru）
 * protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNpuGru(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 本插件不从 onnx 节点读取任何属性，只无条件写三个固定属性：
 *       gate_order    = "rzh"（string）
 *       name          = 节点名（迁移前 node->name()，迁移后 GetOpName(op_src)）
 *       original_type = "npu::1::NPUGru"（string）
 *   - input_size（= op_src.GetInputsSize()，迁移前 node->input_size()）只用于
 *     DynamicInputRegister("x", input_size)/DynamicOutputRegister("y", 6)，
 *     不写属性；UT 以 GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言注册结果；
 *   - 无 attribute 键 / attribute 空数组 / 属性未知：固定属性照写，返回 SUCCESS；
 *   - 非法 attribute JSON：返回 FAILED。
 * 说明：ParseOpToGraphFn 拆图函数不在本次迁移范围，本 UT 只覆盖参数解析。
 * include 相对路径按仓内实际 UT 目录调整
 * （建议放置：common/tests/ut/framework/test_npu_gru_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/npu_gru_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——三个固定属性全部写出（gate_order / original_type 为固定字符串）
TEST(OnnxNpuGruPluginTest, WriteFixedAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("npu_gru");
    std::string gate_order;
    std::string original_type;
    std::string name;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "rzh");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPUGru");
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：name 取自 op_src 的算子名（迁移前 node->name()），与 op_dest 名字无关
TEST(OnnxNpuGruPluginTest, SetNameFromSourceOperator)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"hidden_size","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("dest_name");
    std::string name;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景4：属性顺序与内容不影响固定属性（本插件不消费任何 onnx 属性）
TEST(OnnxNpuGruPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"unknown_attr","type":2,"i":3},)"
                                               R"({"name":"direction","type":3,"s":"reverse"}]})");
    ge::Operator op_dest = CreateOperator("npu_gru");
    std::string gate_order;
    std::string direction;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "rzh");
    // 不读属性的算子不得把 onnx 属性透传到 op_dest
    EXPECT_NE(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
}

// 场景2：op_src 上无 attribute 属性——固定属性照写，返回 SUCCESS
TEST(OnnxNpuGruPluginTest, WriteFixedAttributesWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_gru");
    std::string gate_order;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "rzh");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPUGru");
}

// 场景4：attribute 键存在但不是数组——不影响固定属性写出，返回 SUCCESS
TEST(OnnxNpuGruPluginTest, WriteFixedAttributesWhenAttributeNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":0})");
    ge::Operator op_dest = CreateOperator("npu_gru");
    std::string gate_order;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "rzh");
}

// 场景4：op_src 挂载输入（input_size = GetInputsSize()）时注册个数一致并返回 SUCCESS；
// input_size 只喂 DynamicInputRegister("x", input_size)，不写属性
TEST(OnnxNpuGruPluginTest, KeepSuccessWhenInputsMounted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    op_src.DynamicInputRegister("x", 7);
    ge::Operator op_dest = CreateOperator("npu_gru");
    std::string gate_order;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("gate_order", gate_order), ge::GRAPH_SUCCESS);
    EXPECT_EQ(gate_order, "rzh");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 7);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 6);
}

// 场景4：写出属性的类型契约——均为 string，用非 string 类型读取应失败
TEST(OnnxNpuGruPluginTest, FixedAttributesAreStrings)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("npu_gru");
    int32_t gate_order_int = 0;

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::SUCCESS);
    EXPECT_NE(op_dest.GetAttr("gate_order", gate_order_int), ge::GRAPH_SUCCESS);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxNpuGruPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[)");
    ge::Operator op_dest = CreateOperator("npu_gru");

    EXPECT_EQ(domi::ParseParamsNpuGru(op_src, op_dest), domi::FAILED);
}
