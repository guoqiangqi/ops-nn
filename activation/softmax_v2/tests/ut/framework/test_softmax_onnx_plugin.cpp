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
 * 用例说明：Softmax onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：activation/softmax_v2/framework/softmax_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsSoftmaxV11 / domi::ParseParamsSoftmaxV13，迁移后均保持同名；注册自定义算子名
 * SoftmaxV2：ParseParamsSoftmaxV11 挂 ai.onnx::8~12::Softmax，ParseParamsSoftmaxV13 挂
 * ai.onnx::13~18::Softmax）。
 * 建议放置：activation/softmax_v2/tests/ut/framework/test_softmax_onnx_plugin.cpp，
 * include 路径为 "../../../framework/softmax_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * opset 选择说明（两个版本语义不同，本插件同一文件同时注册两条路径，UT 对两条路径都覆盖）：
 *   - opset≤12（V11）：Softmax 语义为"沿 axis 展平后归一化"，缺省 axis=1；迁移前还会写
 *     need_fusion=1；
 *   - opset≥13（V13）：Softmax 语义为"仅沿 axis 归一化"，缺省 axis=-1；不写 need_fusion；
 *   - om 精度用例（om/gen_model_softmax.py）选择 **opset13** 路径：新导出模型默认 opset≥13，
 *     且 opset13 语义与 Ascend SoftmaxV2（单轴归一化）一致、无展平歧义；UT 侧两条路径都验证，
 *     避免迁移误把两个默认值写成同一个。
 *
 * 逐条对照迁移前源码 ParseParamsSoftmax / ParseParamsSoftmaxV11 / ParseParamsSoftmaxV13：
 *   - axis（INT，type=2）：**无 break 的 push_back 语义**——每个命中的 axis 属性都追加进列表
 *     （同名重复得到多元素列表，与 LogSoftmax 的"后者覆盖"不同）；type 不符按缺失处理；
 *     i 键缺省（proto3 零值省略）按 0；负值/越界值原值透传（无校验、无归一化）；
 *   - V11：axis 全缺 → axes=[1]；写 axes（vector<int>）+ need_fusion（int，恒 1）；
 *   - V13：axis 全缺 → axes=[-1]；只写 axes；
 *   - 两个版本都不写 name / original_type；
 *   - 属性缺失 / 无 attribute 键：SUCCESS + 各自默认 axis；
 *   - 非法 attribute JSON（语法错误，或 i 字段类型非法触发 nlohmann 异常）→ FAILED
 *     （辅助函数 ParseParamsSoftmax 内捕获后返回 FAILED，两个版本原样透传该失败）。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc），输入侧无面外语义。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/softmax_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectAxesVec(const ge::Operator& op_dest, const std::vector<int>& expect)
{
    std::vector<int> axes;
    ASSERT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, expect);
}

void ExpectIntAttr(const ge::Operator& op_dest, const char* name, int expect)
{
    int value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：V13 正常解析——显式 axis=1 → axes=[1]；V13 不写 need_fusion
TEST(OnnxSoftmaxPluginTest, ParseAxisV13)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("softmax");

    EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
    ExpectAxesVec(op_dest, (std::vector<int>{1}));
}

// 场景1：V11 正常解析——显式 axis=1 → axes=[1]，且恒定写 need_fusion=1
TEST(OnnxSoftmaxPluginTest, ParseAxisV11)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("softmax");

    EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::SUCCESS);
    ExpectAxesVec(op_dest, (std::vector<int>{1}));
    ExpectIntAttr(op_dest, "need_fusion", 1);
}

// 场景2/4：V11 默认 axis=1（opset≤12 语义：展平归一化，缺省轴 1）——空属性数组 / 无 attribute 键
TEST(OnnxSoftmaxPluginTest, UseDefaultAxisWhenAttributeMissingV11)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{1}));
        ExpectIntAttr(op_dest, "need_fusion", 1);
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{1}));
    }
}

// 场景2/4：V13 默认 axis=-1（opset≥13 语义：单轴归一化，缺省末轴）——同样的输入，
// 默认值与 V11 必须不同，避免迁移把两路默认值写成同一个
TEST(OnnxSoftmaxPluginTest, UseDefaultAxisWhenAttributeMissingV13)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{-1}));
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{-1}));
    }
}

// 场景4：proto3 零值省略——axis 属性存在但缺 i 键 → 取 0（不是默认 -1/1）
TEST(OnnxSoftmaxPluginTest, ParseZeroAxisWhenIKeyMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");

    {
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{0}));
    }
    {
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{0}));
        ExpectIntAttr(op_dest, "need_fusion", 1);
    }
}

// 场景4：负 axis / 越界 axis 原值透传（无校验、无归一化）——-2 不变成 0，5 也不报错
TEST(OnnxSoftmaxPluginTest, ParseNegativeAndOutOfRangeAxis)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-2}]})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{-2}));
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":5}]})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{5}));
    }
}

// 场景4：同名 axis 重复——迁移前为"逐个追加"（无 break），得到多元素 axes=[1,3]
TEST(OnnxSoftmaxPluginTest, DuplicateAxisAccumulatesWithoutBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"axis","type":2,"i":3}]})");

    {
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{1, 3}));
    }
    {
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{1, 3}));
        ExpectIntAttr(op_dest, "need_fusion", 1);
    }
}

// 场景4：type 与声明不符按缺失处理——FLOAT（f）/ INTS（ints）类型的 axis 均不参与解析，
// 分别落到 V13 默认 [-1] 与 V11 默认 [1]
TEST(OnnxSoftmaxPluginTest, IgnoreAxisWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"1"}]})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{-1}));
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":7,"ints":[3]}]})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::SUCCESS);
        ExpectAxesVec(op_dest, (std::vector<int>{1}));
    }
}

// 场景3：i 字段类型非法（"i":"1" 字符串）→ nlohmann 类型异常 → FAILED（V11/V13 均透传失败）
TEST(OnnxSoftmaxPluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");

    ge::Operator op_dest_v13 = CreateOperator("softmax");
    EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest_v13), domi::FAILED);
    ge::Operator op_dest_v11 = CreateOperator("softmax");
    EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest_v11), domi::FAILED);
}

// 场景3：非法 attribute JSON——截断 / 非法字面量 → FAILED（V11/V13 均透传失败）
TEST(OnnxSoftmaxPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1})");
        ge::Operator op_dest = CreateOperator("softmax");
        EXPECT_EQ(domi::ParseParamsSoftmaxV13(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(domi::ParseParamsSoftmaxV11(op_src, op_dest), domi::FAILED);
    }
}
