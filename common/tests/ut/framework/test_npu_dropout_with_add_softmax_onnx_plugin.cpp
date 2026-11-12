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
 * 用例说明：NPUDropoutWithAddSoftmax onnx 插件 protobuf 解耦迁移的行为契约。
 *
 * 覆盖对象：common/src/framework/npu_dropout_with_add_softmax_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsNpuDropoutWithAddSoftmax，迁移后保持同名，UT 直接调用
 *   domi::ParseParamsNpuDropoutWithAddSoftmax(const ge::Operator&, ge::Operator&)；
 *   ParseOpToGraphFn 拆图函数不在本次迁移范围，UT 只覆盖参数解析）。
 * 建议放置：common/tests/ut/framework/test_npu_dropout_with_add_softmax_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/npu_dropout_with_add_softmax_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsNpuDropoutWithAddSoftmax）：
 *   - 属性 alpha（仅 type=FLOAT，即 JSON type=1）**必填且唯一**：遍历属性统计 alpha 的 FLOAT
 *     出现次数 required_attr_num，!= 1（缺失 / 类型不符 / 重复出现 ≥2 次）→ 记日志返回 FAILED；
 *     失败发生在任何 SetAttr 之前（op_dest 上不会出现 name/alpha/dim/original_type）；
 *   - alpha 取值 attr.f()：f 键缺省（proto3 省略值为 0）→ 0.0，alpha 无默认值可回落；
 *     f 以 JSON 字符串承载，非法数值字符串 → FAILED（迁移后显式失败分支）；
 *   - 属性 dim（仅 type=INT，else-if 分支）：默认 -1；i 键缺省按 0（attr.i() 语义等价）；
 *     缺失 / type 不符保持 -1；同名多次出现后者生效；
 *   - 成功时写出：name（迁移前 node->name()，解耦后对应 op_src 的算子名，string）、
 *     alpha（float）、dim（int32）、original_type（恒定 "npu::1::NPUDropoutWithAddSoftmax"）；
 *   - 无 attribute 键 / attribute 非数组 / 空数组 → alpha 计数 0 → FAILED；
 *   - 非法 attribute JSON → FAILED。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 输入/输出个数：迁移前取 node->input_size()/output_size() 后调用
 *     DynamicInputRegister("x", …) / DynamicOutputRegister("y", …)，解耦后对应
 *     op_src.GetInputsSize()/GetOutputsSize()；UT 以 op_dest.GetDynamicInputNum("x") /
 *     GetDynamicOutputNum("y") 断言注册个数（本文件最后一例）；
 *   - ParseOpToGraphFn 拆图路径（Data/Identity/OnesLike/Cast/AxpyWithSoftmaxAndDropOutDoMask）
 *     不在迁移范围，UT 不覆盖。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/npu_dropout_with_add_softmax_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 把一个 JSON 字符串塞进 op_src 的 "attribute" 属性（模拟 GE 传给插件的解耦后形态）；
// 算子名固定 "dropout_node"，用于校验 name 属性的来源
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("dropout_node");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 float、数值等于 expect
void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 int32_t、数值等于 expect
void ExpectInt32Attr(const ge::Operator& op_dest, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

// 校验 op_dest 上名为 name 的属性不存在（失败分支下不应写出任何属性）
void ExpectAttrAbsent(const ge::Operator& op_dest, const char* name)
{
    float value = 0.0f;
    EXPECT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——alpha（FLOAT）+ dim（INT）写出，name 取 op_src 算子名，original_type 恒定
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ParseAlphaAndDim)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},{"name":"dim","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");
    std::string name;

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.5f);
    ExpectInt32Attr(op_dest, "dim", 1);
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "dropout_node");
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPUDropoutWithAddSoftmax");
}

// 场景1：alpha 为负值、dim 为负值——原样写出，无范围校验
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ParseNegativeValues)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"-1.5"},{"name":"dim","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", -1.5f);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景2：dim 缺失 → 默认 -1；alpha 存在即可成功
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, DefaultDimWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.25f);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景2/4：alpha 的 f 键缺省（proto3 省略值为 0）→ 0.0，alpha 无默认值可回落
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, AlphaMissingFKeyIsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.0f);
}

// 场景4：dim 属性在但 i 键缺省 → 0（attr.i() 语义等价，非默认 -1）
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, DimMissingIFieldIsZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"1.0"},{"name":"dim","type":2}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", 0);
}

// 场景4：dim 的 type 不是 INT → 按缺失处理保留默认 -1
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, DimTypeMismatchKeepsDefault)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"1.0"},{"name":"dim","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景3：alpha 缺失（空 attribute 数组）→ FAILED，且不写出任何属性
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ReturnFailedWhenAlphaMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::FAILED);
    ExpectAttrAbsent(op_dest, "alpha");
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：op_src 上没有 "attribute" 键 → 等同 alpha 缺失 → FAILED
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("dropout_node");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::FAILED);
    ExpectAttrAbsent(op_dest, "alpha");
}

// 场景3/4：alpha 的 type 不是 FLOAT（误标为 INT）→ 计数 0 → FAILED
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ReturnFailedWhenAlphaTypeMismatch)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::FAILED);
    ExpectAttrAbsent(op_dest, "alpha");
}

// 场景4：alpha 重复出现两次（均为 FLOAT）→ required_attr_num == 2 → FAILED
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ReturnFailedWhenAlphaDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.5"},{"name":"alpha","type":1,"f":"0.6"}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::FAILED);
    ExpectAttrAbsent(op_dest, "alpha");
}

// 场景3：非法 attribute JSON → FAILED
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha",})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::FAILED);
}

// 场景3：alpha 的 f 承载非法数值字符串 → StrToFloat 失败 → FAILED
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ReturnFailedWhenAlphaStringNotNumeric)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"alpha","type":1,"f":"0.5x"}]})");
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::FAILED);
}

// 场景4：op_src 已挂载 2 个输入（迁移前 node->input_size()==2 的等价形态）——注册个数随
// 输入/输出个数透传（op_dest 上 "x" 注册 2、"y" 注册 0），解析结果不受影响
TEST(OnnxNpuDropoutWithAddSoftmaxPluginTest, ParseWithRegisteredInputs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"0.75"},{"name":"dim","type":2,"i":1}]})");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("dropout_with_add_softmax");

    EXPECT_EQ(domi::ParseParamsNpuDropoutWithAddSoftmax(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "alpha", 0.75f);
    EXPECT_EQ(op_src.GetInputsSize(), 2u);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}
