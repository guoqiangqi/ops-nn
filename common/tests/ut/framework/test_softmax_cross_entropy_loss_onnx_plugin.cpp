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
 * 用例说明：SoftmaxCrossEntropyLoss onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/softmax_cross_entropy_loss_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsSoftmaxCrossEntropyLoss，迁移后保持同名，UT 直接调用
 * domi::ParseParamsSoftmaxCrossEntropyLoss(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_softmax_cross_entropy_loss_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/softmax_cross_entropy_loss_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsSoftmaxCrossEntropyLoss）：
 *   - ignore_index（**仅 type=INT=2**）：迁移前 attr.i() → SetAttr("ignore_index", int64_t)；
 *     写出类型必须仍是 int64（UT 以 GetAttr<int64_t> 成功、GetAttr<int32_t> 失败锁定）；
 *   - reduction（**仅 type=STRING=3**）：迁移前 attr.s() → SetAttr("reduction", std::string)；
 *   - 两个属性分支相互独立（迁移前为逐个 if，非 else-if），且在循环体内直接写 op_dest：
 *     同名属性重复出现时后出现者生效；
 *   - **属性缺失时完全不写该属性**（无默认值兜底——迁移前同样不写，GetAttr 应失败），返回 SUCCESS；
 *   - type 不符（ignore_index 误标 FLOAT、reduction 误标 INT）按缺失处理，同样不写；
 *   - 边界：i 键缺省（proto3 省略 0）→ 0；s 键缺省（proto3 省略空串）→ ""；
 *     ignore_index 负值（ONNX 默认 -1）原样透传；
 *   - 非法 attribute JSON → FAILED（迁移前无此分支，protobuf 由框架保证；迁移后显式判失败）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 迁移前 node == nullptr → FAILED 的分支在迁移后签名（const ge::Operator&）下不可能触发，
 *     不在覆盖范围；
 *   - 本插件不读取输入数据、也不做 Dynamic*Register，UT 只覆盖属性解析语义。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../src/framework/softmax_cross_entropy_loss_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt64Attr(const ge::Operator& op_dest, const char* name, int64_t expect)
{
    int64_t value = 0;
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

// 场景1：正常解析——ignore_index=5（int64）与 reduction="mean"（std::string）均写出
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, ParseIgnoreIndexAndReduction)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ignore_index","type":2,"i":5},)"
                                               R"({"name":"reduction","type":3,"s":"mean"}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ignore_index", 5);
    ExpectStringAttr(op_dest, "reduction", "mean");
}

// 场景1/4：负值原样透传——ignore_index=-1（ONNX 默认值）与 reduction="sum"
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, ParseNegativeIgnoreIndexAndSumReduction)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ignore_index","type":2,"i":-1},)"
                                               R"({"name":"reduction","type":3,"s":"sum"}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ignore_index", -1);
    ExpectStringAttr(op_dest, "reduction", "sum");
}

// 场景1：只给 reduction（"none"），ignore_index 不写
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, ParseReductionNoneOnly)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"none"}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    ExpectStringAttr(op_dest, "reduction", "none");
    int64_t ignore_index = 0;
    EXPECT_EQ(op_dest.GetAttr("ignore_index", ignore_index), ge::GRAPH_FAILED);
}

// 场景2：属性缺失——无 attribute 键 / 空数组 / attribute 非数组：SUCCESS 且**两个属性都不写**
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, WriteNoAttrWhenAttributeMissing)
{
    const char* cases[] = {nullptr, R"({"attribute":[]})", R"({"attribute":{}})"};
    for (const char* attrs : cases) {
        ge::Operator op_dest = CreateOperator("sce_loss");
        if (attrs == nullptr) {
            ge::Operator op_src = CreateOperator("src"); // 完全没有 "attribute" 键
            EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
        } else {
            ge::Operator op_src = CreateSourceOperator(attrs);
            EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
        }
        int64_t ignore_index = 0;
        std::string reduction = "unset";
        EXPECT_EQ(op_dest.GetAttr("ignore_index", ignore_index), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetAttr("reduction", reduction), ge::GRAPH_FAILED);
    }
}

// 场景4：proto3 零值缺键——i 键缺省 → ignore_index 写 0；s 键缺省 → reduction 写 ""
// （属性存在即写出，不做默认值兜底）
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, ParseZeroWhenFieldsOmitted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"ignore_index","type":2},{"name":"reduction","type":3}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ignore_index", 0);
    ExpectStringAttr(op_dest, "reduction", "");
}

// 场景4：属性 type 与声明不符按缺失处理——ignore_index 误标 FLOAT、reduction 误标 INT，
// 均不写出（GetAttr 失败），返回 SUCCESS
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ignore_index","type":1,"i":3,"f":"3.0"},)"
                                               R"({"name":"reduction","type":2,"i":1,"s":"mean"}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    int64_t ignore_index = 0;
    std::string reduction = "unset";
    EXPECT_EQ(op_dest.GetAttr("ignore_index", ignore_index), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("reduction", reduction), ge::GRAPH_FAILED);
}

// 场景4：写出类型必须是 int64（迁移前 SetAttr("ignore_index", int64_t)）：
// 以 int64 读取成功、以 float 读取失败（GE 整型与浮点不可互读；int32/int64 之间按数值互读，
// 无法用读取失败区分位宽）
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, WriteIgnoreIndexAsInt64)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ignore_index","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    int64_t value64 = 0;
    float valuef = 0.0f;
    ASSERT_EQ(op_dest.GetAttr("ignore_index", value64), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value64, 7);
    EXPECT_EQ(op_dest.GetAttr("ignore_index", valuef), ge::GRAPH_FAILED); // 整型属性读 float 必须失败
}

// 场景1/4：同名属性重复出现——顺序遍历、直接覆盖，后出现者生效
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, LastDuplicateWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"ignore_index","type":2,"i":1},{"name":"reduction","type":3,"s":"mean"},)"
        R"({"name":"ignore_index","type":2,"i":3},{"name":"reduction","type":3,"s":"none"}]})");
    ge::Operator op_dest = CreateOperator("sce_loss");

    EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "ignore_index", 3);
    ExpectStringAttr(op_dest, "reduction", "none");
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxSoftmaxCrossEntropyLossPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest = CreateOperator("sce_loss");

    {
        ge::Operator op_src = CreateSourceOperator("{");
        EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::FAILED);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"mean"})");
        EXPECT_EQ(domi::ParseParamsSoftmaxCrossEntropyLoss(op_src, op_dest), domi::FAILED);
    }
}
