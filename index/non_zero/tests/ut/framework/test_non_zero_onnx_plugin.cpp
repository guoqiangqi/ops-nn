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
 * 用例说明：NonZero onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：index/non_zero/framework/non_zero_onnx_plugin.cpp（迁移前函数名 ParseParamsNonZero，
 * 迁移后保持同名，UT 直接调用 domi::ParseParamsNonZero(const ge::Operator&, ge::Operator&)）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * index/non_zero/tests/ut/framework/test_non_zero_onnx_plugin.cpp）。
 *
 * 迁移前语义（逐条核对，迁移后必须一致）：
 *   - 本插件**不读取任何 onnx 属性**（迁移前 ParseParamsNonZero 中没有任何 attribute 遍历），
 *     因此解析结果与节点属性无关：任何属性的 ONNX 节点都返回 SUCCESS；
 *     迁移后同样不需要解析 "attribute" JSON（仓内同类"无属性"已迁移参考实现
 *     npu_fast_gelu / mish 的做法即为直接 return SUCCESS）。
 *     **特别地：非法 JSON 不属于本插件的失败分支**——因为本插件根本不解析属性；若迁移实现
 *     额外引入 JSON 解析并对非法 JSON 返回 FAILED，反而会改变迁移前"任意属性节点均 SUCCESS"
 *     的可观测语义，故本 UT 以 SUCCESS 作为契约（见 SucceedEvenWhenAttributeJsonIsNotParsed）。
 *   - 恒定写出：name = GetOpName(op_src)（迁移前为 node->name()，类型均为 std::string）、
 *     original_type = "ai.onnx::11::NonZero"（字符串）；
 *   - 恒定调用 DynamicInputRegister("x", 1) / DynamicOutputRegister("y", 1)（固定常量注册 1/1，
 *     本插件不解析属性，任何路径均生效，UT 断言）；
 *   - 迁移前唯一的失败分支是 node == nullptr（dynamic_cast 失败）→ FAILED：解耦后入参即
 *     ge::Operator 引用，该分支消失。
 * 覆盖范围与限制（如实说明）：
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc / GetInputsSize）；
 *   - 无属性可解析，故**属性类失败分支与属性边界（type 不符 / 零值缺键 / 重复属性）均不适用**，
 *     本文件按"5~10 例"取下限，覆盖恒定写出值与属性无关性；变异条目针对 name / original_type
 *     两个恒定写出值（见 mutations.sh 中 non_zero_* 两条，附说明）；
 *   - 拆图函数 ParseOpToGraphNonZero（Data + NonZero(transpose=true) 子图）由本文件末段
 *     的两条拆图用例覆盖：name 齐备时构建子图，缺 name 时返回 FAILED；
 *   - om/gen_model_non_zero.py 以不同输入（含零值分布、1-D/FP16 变体）验证 NonZero 的输出
 *     shape/取值语义（输出 [rank, N]，索引顺序为行优先）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/non_zero_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectNameAndOriginalType(const ge::Operator& op_dest)
{
    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::NonZero");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 固定注册 1 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}
} // namespace

// 场景1：正常解析（无属性节点）——name 取自 op_src、original_type 恒为 "ai.onnx::11::NonZero"
TEST(OnnxNonZeroPluginTest, ParseNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：无 attribute 键（op_src 未携带属性）——同样 SUCCESS 且写出 name / original_type
TEST(OnnxNonZeroPluginTest, SucceedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：空 attribute 数组——SUCCESS（插件不读取属性，任意属性集合都不影响返回值）
TEST(OnnxNonZeroPluginTest, SucceedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：节点带有非空/未知属性（NonZero 在 ONNX 中无属性）——属性内容一律被忽略，SUCCESS
TEST(OnnxNonZeroPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":3},{"name":"sorted","type":2,"i":0},)"
        R"({"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 场景3/4：属性 JSON 语法非法——本插件不解析属性，返回值与属性无关，仍为 SUCCESS
// （迁移前即如此；此处显式锁定"null 属性不引入新失败分支"的契约，防止迁移时误加 FAILED 分支）
TEST(OnnxNonZeroPluginTest, SucceedEvenWhenAttributeJsonIsNotParsed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("non_zero");

    EXPECT_EQ(domi::ParseParamsNonZero(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest);
}

// 拆图：name 属性齐备——子图挂一个 Data 输入与一个 NonZero 输出，返回 SUCCESS
TEST(OnnxNonZeroPluginTest, ParseOpToGraphBuildsSubGraph)
{
    ge::Operator op = CreateOperator("src");
    op.SetAttr("name", std::string("src"));
    ge::Graph graph("non_zero_graph");

    EXPECT_EQ(domi::ParseOpToGraphNonZero(op, graph), domi::SUCCESS);
}

// 拆图：缺 name 属性——无法拼接子图节点名，返回 FAILED
TEST(OnnxNonZeroPluginTest, ParseOpToGraphFailedWithoutName)
{
    ge::Operator op = CreateOperator("src");
    ge::Graph graph("non_zero_graph");

    EXPECT_EQ(domi::ParseOpToGraphNonZero(op, graph), domi::FAILED);
}
