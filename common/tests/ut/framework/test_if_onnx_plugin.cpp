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
 * 用例说明：If onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/if_onnx_plugin.cpp（迁移前函数名 domi::ParseParamsIf，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsIf(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_if_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/if_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsIf）：
 *   - in_size = 输入个数 - 1（第一个输入为条件 condition）：迁移前 node->input_size() - 1，
 *     解耦后等价读取 op_src.GetInputsSize() - 1（未挂载输入时为 0，与空 NodeProto 一致）；
 *   - in_size < 0（即输入个数为 0，连条件都没有）→ 记录日志并返回 FAILED；
 *   - in_size >= 0 → DynamicInputRegister("input", in_size) / DynamicOutputRegister("output", out_size)
 *     后返回 SUCCESS（本 UT 以 op_dest.GetDynamicInputNum/GetDynamicOutputNum 断言注册结果）；
 *   - If 的 then/else 子图与 onnx 属性无关：op_src 上的 "attribute" JSON 存在与否、是否合法
 *     （含非法 JSON）都不影响解析结果——本插件从不解析属性；
 *   - 不向 op_dest 写任何属性（迁移前后均无 SetAttr）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，构造"op_src 已挂载 n 个输入"；
 *   - 输出个数来自 op_src.GetOutputsSize()（迁移前 node->output_size()，语义一致）；
 *     UT 用 DynamicOutputRegister("y", m) 挂载 m 个输出；
 *   - ParseSubgraphPostFnIf 子图 IO 索引映射回调不在本次迁移范围（依赖 FrameworkRegistry /
 *     AutoMappingSubgraphIOIndexFunc），UT 不覆盖；
 *   - 迁移前 node == nullptr → FAILED 的分支在迁移后签名（const ge::Operator&）下不可能触发，
 *     不在覆盖范围。
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "../../../src/framework/if_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前输入个数来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，故以此构造
// "op_src 已挂载 num 个输入"。
ge::Operator CreateSourceOperatorWithInputs(size_t input_num)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}
} // namespace

// 场景1：正常解析——只有 1 个输入（条件 condition）时 in_size=0，返回 SUCCESS
TEST(OnnxIfPluginTest, ParseSuccessWithConditionOnlyInput)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(1);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 0); // in_size = 1 - 1
}

// 场景1：正常解析——3 个输入（条件 + 2 个分支输入）时 in_size=2，返回 SUCCESS
TEST(OnnxIfPluginTest, ParseSuccessWithMultipleInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(3);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 2); // in_size = 3 - 1
}

// 场景4：边界——较多输入个数（8）仍正常注册并返回 SUCCESS
TEST(OnnxIfPluginTest, ParseSuccessWithManyInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(8);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 7); // in_size = 8 - 1
}

// 场景3：失败分支——输入个数为 0（连条件都没有）时 in_size=-1 < 0，返回 FAILED
TEST(OnnxIfPluginTest, ReturnFailedWhenNoInput)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(0);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::FAILED);
}

// 场景3：失败分支——裸 op_src 未挂载任何输入（GetInputsSize()==0，等价迁移前空 NodeProto），
// 同样 in_size=-1，返回 FAILED
TEST(OnnxIfPluginTest, ReturnFailedWhenInputsNotMounted)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::FAILED);
}

// 场景2/4：If 不解析任何 onnx 属性——存在合法 attribute JSON 时结果与无属性一致（SUCCESS）
TEST(OnnxIfPluginTest, IgnoreValidAttributeJson)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"unused","type":2,"i":1}]})");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
}

// 场景3/4：If 不解析任何 onnx 属性——非法 attribute JSON 也不影响解析（不触发 FAILED）
TEST(OnnxIfPluginTest, IgnoreInvalidAttributeJson)
{
    ge::Operator op_src = CreateSourceOperator("{");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
}

// 场景2：不向 op_dest 写任何属性——迁移前后该函数均无 SetAttr，常见键名均取不到
TEST(OnnxIfPluginTest, WriteNoAttributes)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(2);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    std::string str_value;
    int64_t int_value = 0;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("input", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("output", int_value), ge::GRAPH_FAILED);
}

// 场景2：输出个数透传——op_src.GetOutputsSize()（迁移前 node->output_size()）注册到
// DynamicOutputRegister("output", out_size)
TEST(OnnxIfPluginTest, RegisterOutputCountFromOutputsSize)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(2);
    op_src.DynamicOutputRegister("y", 3);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 3);
}

namespace {
ge::Operator CreateSourceOperatorWithNameLists(const std::vector<ge::AscendString>& inputs,
                                               const std::vector<ge::AscendString>& outputs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("input", inputs);
    op_src.SetAttr("output", outputs);
    return op_src;
}
} // namespace

// 生产主路径：ParseParams 阶段输入输出描述通常尚未挂接，个数取自 "input" 名字列表。
// 名字列表 4 个（首个为条件 condition），注册的动态输入个数应为 3。
TEST(OnnxIfPluginTest, InputNameListDrivesDynamicInputCount)
{
    ge::Operator op_src =
        CreateSourceOperatorWithNameLists({ge::AscendString("condition"), ge::AscendString("a"), ge::AscendString("b"),
                                           ge::AscendString("c")},
                                          {});
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 3);
}

// 名字列表为空：等价于声明 0 个输入，连条件都没有 → in_size=-1 → FAILED
TEST(OnnxIfPluginTest, EmptyInputNameListReturnsFailed)
{
    ge::Operator op_src = CreateSourceOperatorWithNameLists({}, {});
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::FAILED);
}

// 属性优先于描述符：已挂载 2 个输入描述符，但名字列表声明 3 个，取名字列表。
// 输出侧同样取自 "output" 名字列表（2 个），与描述符无关。
TEST(OnnxIfPluginTest, InputNameListTakesPrecedenceOverDescriptors)
{
    const std::vector<ge::AscendString> inputs{ge::AscendString("condition"), ge::AscendString("a"),
                                               ge::AscendString("b")};
    const std::vector<ge::AscendString> outputs{ge::AscendString("out_0"), ge::AscendString("out_1")};
    ge::Operator op_src = CreateSourceOperatorWithNameLists(inputs, outputs);
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("if");

    EXPECT_EQ(domi::ParseParamsIf(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("input"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 2);
}
