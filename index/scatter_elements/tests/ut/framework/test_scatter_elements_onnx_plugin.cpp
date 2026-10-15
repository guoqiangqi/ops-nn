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
 * 用例说明：ScatterElements onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：index/scatter_elements/framework/scatter_elements_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsScatterElements，迁移后保持同名；注册自定义算子名 ScatterElements，
 * OriginOpType 覆盖 ai.onnx::11~18::ScatterElements 与 ai.onnx::9/10/11::Scatter）。
 * 建议放置：index/scatter_elements/tests/ut/framework/test_scatter_elements_onnx_plugin.cpp，
 * include 路径为 "../../../framework/scatter_elements_onnx_plugin.cpp"（本文件即按此放置约定编写）。
 *
 * 逐条对照迁移前源码 ParseParamsScatterElements（迁移前是 axis 与 reduction 两个独立循环）：
 *   - axis（INT，初值/默认值 0）：迁移前**没有 type 校验、没有 break**——任何 name=="axis" 的属性
 *     都参与解析，同名重复时后出现者覆盖前者；取值等价于迁移前 attr.i()，i 键缺省
 *     （proto3 零值省略）按 0；不做范围校验与归一化（负 axis 原样透传）；
 *   - reduction（STRING，type=3，opset16+ 属性，初值/默认值 "none"）：迁移前**有** type 校验且
 *     **有** break——只有首个 name=="reduction" 且 type==STRING 的属性生效；s 键缺省
 *     （GE 序列化省略空串，含显式空串）→ reduction=""，**不得**落回默认值 "none"；
 *     type 不符按缺失处理（继续向后扫，全部不符 → 默认值 "none"）；
 *   - 只写 axis（int）与 reduction（string）两个属性，不写 name / original_type；
 *   - 属性缺失 / 无 attribute 键：SUCCESS + 默认值（axis=0、reduction="none"）；
 *   - 非法 attribute JSON（语法错误，或 i/s 字段类型非法触发 nlohmann 异常）→ FAILED。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 本插件不读取任何算子输入（无 GetInputConstData / GetInputDesc），输入侧无面外语义；
 *     axis/reduction 的数值语义（负轴、reduction 模式）由 om 用例
 *     （om/gen_model_scatter_elements.py，含 axis=1、reduction="add" 变体）端到端验证。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/scatter_elements_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectIntAttr(const ge::Operator& op_dest, const char* name, int expect)
{
    int value = 0;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectStringAttr(const ge::Operator& op_dest, const char* name, const std::string& expect)
{
    std::string value;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}
} // namespace

// 场景1：正常解析——axis（INT）与 reduction（STRING，opset16+）同时生效
TEST(OnnxScatterElementsPluginTest, ParseAxisAndReduction)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"reduction","type":3,"s":"add"}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", 1);
    ExpectStringAttr(op_dest, "reduction", "add");
}

// 场景2：属性缺失（空属性数组 / 无 attribute 键）→ axis=0、reduction="none"
TEST(OnnxScatterElementsPluginTest, UseDefaultsWhenAttributesMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 0);
        ExpectStringAttr(op_dest, "reduction", "none");
    }
    {
        ge::Operator op_src = CreateOperator("src"); // op_src 上完全没有 "attribute" 键
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 0);
        ExpectStringAttr(op_dest, "reduction", "none");
    }
}

// 场景1/4：负 axis 原样透传（不做归一化、不做范围校验）
TEST(OnnxScatterElementsPluginTest, ParseNegativeAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", -1);
}

// 场景4：reduction 属性存在但缺 s 键（proto3 省略空串，含显式 "s":""）→ ""，
// 不得落回默认值 "none"
TEST(OnnxScatterElementsPluginTest, ParseEmptyReductionWhenSKeyMissing)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":""}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "");
    }
}

// 场景4：axis 属性存在但缺 i 键（proto3 零值省略）→ 0
TEST(OnnxScatterElementsPluginTest, ParseZeroAxisWhenIKeyMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", 0);
}

// 场景4：同名 axis 重复——迁移前无 break，后出现者覆盖前者（2，不是 1）
TEST(OnnxScatterElementsPluginTest, LastAxisWinsWithoutBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectIntAttr(op_dest, "axis", 2);
}

// 场景4：同名 reduction 重复——迁移前有 break，先出现者生效（"add"，不是 "mul"）
TEST(OnnxScatterElementsPluginTest, FirstReductionStringWinsWithBreak)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"add"},)"
                                               R"({"name":"reduction","type":3,"s":"mul"}]})");
    ge::Operator op_dest = CreateOperator("scatterelements");

    EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
    ExpectStringAttr(op_dest, "reduction", "add");
}

// 场景4：reduction 的 type 与声明不符按缺失处理——首个 FLOAT 类型的 reduction 被跳过，
// 继续扫到合法的 STRING；全部不符则保留默认值 "none"
TEST(OnnxScatterElementsPluginTest, SkipReductionWithMismatchedType)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":1,"f":"0.5"},)"
                                                   R"({"name":"reduction","type":3,"s":"add"}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "add");
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":2,"i":1}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectStringAttr(op_dest, "reduction", "none");
    }
}

// 场景4：axis 无 type 校验——任何名为 axis 的属性都参与，取值只看 i 键：
// INTS 类型（无 i 键）→ 0；FLOAT 类型但带 i 键 → 原样取 i 值
TEST(OnnxScatterElementsPluginTest, ParseAxisWithoutTypeCheck)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":7,"ints":[3]}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 0);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"i":5}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::SUCCESS);
        ExpectIntAttr(op_dest, "axis", 5);
    }
}

// 场景3：字段类型非法——axis 的 "i":"1"（字符串）/ reduction 的 s 为数组 → nlohmann 类型异常
// → FAILED
TEST(OnnxScatterElementsPluginTest, ReturnFailedWhenFieldTypeInvalid)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":[1]}]})");
        ge::Operator op_dest = CreateOperator("scatterelements");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
}

// 场景3：非法 attribute JSON——截断 / 非法字面量 → FAILED
TEST(OnnxScatterElementsPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("scatterelements");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1})");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator("not json at all");
        EXPECT_EQ(domi::ParseParamsScatterElements(op_src, op_dest), domi::FAILED);
    }
}
