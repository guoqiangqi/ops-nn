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
 * 用例说明：Unique onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：index/unique_with_counts_and_sorting/framework/unique_onnx_plugin.cpp（迁移前函数名
 * ParseParamsUnique，迁移后保持同名，UT 直接调用
 * domi::ParseParamsUnique(const ge::Operator&, ge::Operator&)）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * index/unique_with_counts_and_sorting/tests/ut/framework/test_unique_onnx_plugin.cpp）。
 *
 * 迁移前语义（逐属性核对，迁移后必须一致）：
 *   - sorted（INT，type=2）：默认值 true；迁移前判定条件为
 *     `attr.name() == "sorted" && attr.type() == INT && attr.i() == 0` → sorted = false。
 *     要点：(a) 只有"名字与类型均命中且取值 0"才置 false；(b) 单向赋值——一旦置 false，
 *     后续 sorted=1 的属性不会把它改回 true（同名重复时为"任意一个为 0 即 false"）；
 *     (c) i 键缺省（proto3 省略值为 0 的标量）按 0，同样判定为 false；
 *     (d) type 非 INT（如误标 FLOAT）不参与判定、按缺失处理；
 *   - name：迁移前 node->name()，迁移后 GetOpName(op_src)，类型均为 std::string；
 *   - original_type：恒定 "ai.onnx::11::Unique"；
 *   - num_output（int32）：= 源节点的**输出个数**（迁移前 node->output_size()，解耦后等价读取
 *     op_src.GetOutputsSize()），并用于 DynamicInputRegister("x", input_size) /
 *     DynamicOutputRegister("y", num_output)（个数取自源算子，真实注册，UT 断言）；
 *   - 无 attribute 键 / 空数组：SUCCESS + 默认值 sorted=true；
 *   - 非法 attribute JSON（语法错误，或 i 字段类型非法触发 nlohmann 异常）→ FAILED。
 * 覆盖范围与限制（如实说明）：
 *   - 裸 op_src（未注册输入/输出）GetInputsSize()/GetOutputsSize() == 0，num_output == 0，
 *     与迁移前"未挂载输出的空 NodeProto::output_size() == 0"等价；op_src 挂载输出后
 *     num_output 随 GetOutputsSize() 取值（见 MountedOutputsCountDrivesNumOutput）。
 *     输入/输出**个数**驱动拆图输出个数（>=2 补 indices、>=3 补 inverse、>=4 补 counts），
 *     那属于 ParseOpToGraphUnique（不在本次迁移范围），本 UT 不覆盖；
 *   - 本插件不读取任何算子输入数据（无 GetInputConstData / GetInputDesc）；
 *   - 迁移前 node == nullptr（dynamic_cast 失败）→ FAILED 的分支在迁移后签名下不可能触发；
 *   - om/gen_model_unique.py 验证 Unique 的输出取值与 sorted 语义（Y / indices / inverse_indices /
 *     counts 四输出，sorted 缺省与显式 0 两个模型）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/unique_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectSortedAttr(const ge::Operator& op_dest, bool expect)
{
    bool sorted = !expect;
    ASSERT_EQ(op_dest.GetAttr("sorted", sorted), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sorted, expect);
}
} // namespace

// 场景2：无 attribute 键——使用默认值 sorted=true（且 num_output 为 0：裸 op_src 未挂载输出）
TEST(OnnxUniquePluginTest, UseDefaultSortedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("unique");
    int32_t num_output = -1;

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
    EXPECT_EQ(op_dest.GetAttr("num_output", num_output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_output, 0);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 裸 op_src：0 输入 / 0 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景2：sorted 缺失（空 attribute 数组）——使用默认值 true
TEST(OnnxUniquePluginTest, UseDefaultSortedWhenSortedMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
}

// 场景1：正常解析——sorted=0（type=INT）置 sorted=false
TEST(OnnxUniquePluginTest, ParseSortedZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
}

// 场景1：sorted=1（type=INT）——与默认值一致，保持 true
TEST(OnnxUniquePluginTest, ParseSortedOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
}

// 场景4：sorted 属性存在但省略 i 键（proto3 省略值为 0 的标量）——按 0 处理，判定为 false
TEST(OnnxUniquePluginTest, ParseSortedZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
}

// 场景4：sorted 的 type 不是 INT（误标为 FLOAT，且误带 i=0）——按缺失处理，保持默认 true
TEST(OnnxUniquePluginTest, IgnoreSortedWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":1,"f":"0.0","i":0}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, true);
}

// 场景4：同名 sorted 属性重复出现——单向赋值：先 sorted=0 置 false 后，后续 sorted=1 不会回置
// true（迁移前循环为单向 if 赋值），最终为 false
TEST(OnnxUniquePluginTest, SortedStaysFalseWhenZeroSeenFirst)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":0},)"
                                               R"({"name":"axis","type":2,"i":3},)"
                                               R"({"name":"sorted","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
}

// 场景1：name（取 op_src 节点名）与 original_type（恒定 "ai.onnx::11::Unique"）逐属性校验
TEST(OnnxUniquePluginTest, ParseNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unique");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Unique");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 裸 op_src：0 输入 / 0 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// num_output 取自源算子的输出个数：op_src 挂载 3 个输出 → num_output == 3 且 y 注册 3
TEST(OnnxUniquePluginTest, MountedOutputsCountDrivesNumOutput)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":0}]})");
    op_src.DynamicOutputRegister("y", 3); // 模拟迁移前 NodeProto::output_size() == 3
    ge::Operator op_dest = CreateOperator("unique");
    int32_t num_output = -1;

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::SUCCESS);
    ExpectSortedAttr(op_dest, false);
    EXPECT_EQ(op_dest.GetAttr("num_output", num_output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(num_output, 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 3); // 与源算子输出个数一致
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxUniquePluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::FAILED);
    // 写出与注册均在属性处理之后：失败路径上均未发生
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景3/4：JSON 语法合法但 i 字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxUniquePluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":2,"i":"0"}]})");
    ge::Operator op_dest = CreateOperator("unique");

    EXPECT_EQ(domi::ParseParamsUnique(op_src, op_dest), domi::FAILED);
}

// 拆图：单输出（num_output=1）——子图只挂 Unique 的第 0 个输出
TEST(OnnxUniquePluginTest, ParseOpToGraphWithSingleOutput)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("name", std::string("src"));
    op.SetAttr("sorted", true);
    op.SetAttr("num_output", 1);
    ge::Graph graph("unique_graph");

    EXPECT_EQ(domi::ParseOpToGraphUnique(op, graph), domi::SUCCESS);
}

// 拆图：两输出（num_output=2）——额外补 Shape + Empty 生成 indices
TEST(OnnxUniquePluginTest, ParseOpToGraphWithIndices)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("name", std::string("src"));
    op.SetAttr("sorted", false);
    op.SetAttr("num_output", 2);
    ge::Graph graph("unique_graph");

    EXPECT_EQ(domi::ParseOpToGraphUnique(op, graph), domi::SUCCESS);
}

// 拆图：四输出（num_output=4）——indices、inverse、counts 全部挂接
TEST(OnnxUniquePluginTest, ParseOpToGraphWithAllOutputs)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("name", std::string("src"));
    op.SetAttr("sorted", true);
    op.SetAttr("num_output", 4);
    ge::Graph graph("unique_graph");

    EXPECT_EQ(domi::ParseOpToGraphUnique(op, graph), domi::SUCCESS);
}

// 拆图：缺 name 属性——返回 FAILED
TEST(OnnxUniquePluginTest, ParseOpToGraphFailedWithoutName)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("sorted", true);
    op.SetAttr("num_output", 1);
    ge::Graph graph("unique_graph");

    EXPECT_EQ(domi::ParseOpToGraphUnique(op, graph), domi::FAILED);
}

// 拆图：缺 sorted 属性——返回 FAILED
TEST(OnnxUniquePluginTest, ParseOpToGraphFailedWithoutSorted)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("name", std::string("src"));
    op.SetAttr("num_output", 1);
    ge::Graph graph("unique_graph");

    EXPECT_EQ(domi::ParseOpToGraphUnique(op, graph), domi::FAILED);
}

// 拆图：缺 num_output 属性——返回 FAILED
TEST(OnnxUniquePluginTest, ParseOpToGraphFailedWithoutNumOutput)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("name", std::string("src"));
    op.SetAttr("sorted", true);
    ge::Graph graph("unique_graph");

    EXPECT_EQ(domi::ParseOpToGraphUnique(op, graph), domi::FAILED);
}
