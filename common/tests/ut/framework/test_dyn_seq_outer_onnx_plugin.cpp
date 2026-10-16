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
 * 用例说明：DynSeqOuter onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/dyn_seq_outer_onnx_plugin.cpp（迁移前函数名
 * domi::ParseParamsDynSeqOuter，迁移后保持同名，UT 直接调用
 * domi::ParseParamsDynSeqOuter(const ge::Operator&, ge::Operator&)）。
 * 建议放置：common/tests/ut/framework/test_dyn_seq_outer_onnx_plugin.cpp，
 * include 路径为 "../../../src/framework/dyn_seq_outer_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsDynSeqOuter）：
 *   - 迁移前函数体只有 `return SUCCESS;`：不读取任何 onnx 属性、不读取输入、
 *     不做 Dynamic*Register、不向 op_dest 写任何属性；
 *   - 解耦后语义完全不变：无论 op_src 上是否有 "attribute" JSON、JSON 是否合法
 *     （含非法 JSON）、是否挂载输入，恒返回 SUCCESS；
 *   - 本文件无任何可解析属性，故**不存在**非法 JSON → FAILED 分支（迁移前后均无）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 该插件为"无属性可解析"类型，UT 只能断言"恒 SUCCESS + 不写任何属性"这两条可观测语义；
 *   - 迁移前入参为 protobuf Message 指针（原型为 Message*，未做类型校验、无 nullptr 分支），
 *     解耦后入参即 ge::Operator 引用，无对应失败分支；
 *   - 算子本体（自定义算子 DynSeqOuter，原型 x1/x2/seq_len1/seq_len2 → y）的输入输出挂载
 *     由框架按 op 原型完成，与本次插件迁移无关，UT 不覆盖。
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "../../../src/framework/dyn_seq_outer_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——裸 op_src（无 attribute 键）恒返回 SUCCESS
TEST(OnnxDynSeqOuterPluginTest, ReturnSuccessWithNakedOperator)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("dyn_seq_outer");

    EXPECT_EQ(domi::ParseParamsDynSeqOuter(op_src, op_dest), domi::SUCCESS);
}

// 场景2/4：op_src 带合法 attribute JSON——本插件不解析属性，结果仍为 SUCCESS
TEST(OnnxDynSeqOuterPluginTest, ReturnSuccessWithValidAttributeJson)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"unused","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("dyn_seq_outer");

    EXPECT_EQ(domi::ParseParamsDynSeqOuter(op_src, op_dest), domi::SUCCESS);
}

// 场景3/4：op_src 带非法 attribute JSON——本插件从不解析属性，不触发 FAILED，仍为 SUCCESS
TEST(OnnxDynSeqOuterPluginTest, ReturnSuccessWithInvalidAttributeJson)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("dyn_seq_outer");
        EXPECT_EQ(domi::ParseParamsDynSeqOuter(op_src, op_dest), domi::SUCCESS);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"x","type":2})");
        ge::Operator op_dest = CreateOperator("dyn_seq_outer");
        EXPECT_EQ(domi::ParseParamsDynSeqOuter(op_src, op_dest), domi::SUCCESS);
    }
}

// 场景4：输入挂载与否不影响结果（迁移前该函数完全不读输入个数）
TEST(OnnxDynSeqOuterPluginTest, ReturnSuccessWithInputsMounted)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 4); // x1/x2/seq_len1/seq_len2
    ge::Operator op_dest = CreateOperator("dyn_seq_outer");

    EXPECT_EQ(domi::ParseParamsDynSeqOuter(op_src, op_dest), domi::SUCCESS);
}

// 场景2：不向 op_dest 写任何属性——迁移前后该函数均无 SetAttr，常见键名均取不到
TEST(OnnxDynSeqOuterPluginTest, WriteNoAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"unused","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("dyn_seq_outer");

    EXPECT_EQ(domi::ParseParamsDynSeqOuter(op_src, op_dest), domi::SUCCESS);
    std::string str_value;
    int64_t int_value = 0;
    bool bool_value = false;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("input", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("output", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("validate_indices", bool_value), ge::GRAPH_FAILED);
}
