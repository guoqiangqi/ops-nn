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
 * 用例说明：NPUSoftmaxCrossEntropyWithLogits onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：activation/softmax_cross_entropy_with_logits/framework/
 *           npu_softmax_cross_entropy_with_logits_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits，迁移后保持同名，UT 直接调用
 * domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(const ge::Operator&, ge::Operator&)）。
 * 建议放置：activation/softmax_cross_entropy_with_logits/tests/ut/framework/
 *           test_npu_softmax_cross_entropy_with_logits_onnx_plugin.cpp，
 * include 路径为 "../../../framework/npu_softmax_cross_entropy_with_logits_onnx_plugin.cpp"
 * （本文件即按此放置约定编写）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsNpuSoftmaxCrossEntropyWithLogits）：
 *   - 迁移前函数体只做 node 空指针校验后 `return SUCCESS;`：不读取任何 onnx 属性、
 *     不读取输入、不做 Dynamic*Register、不向 op_dest 写任何属性（无 SetAttr）；
 *   - 解耦后语义完全不变：无论 op_src 上是否有 "attribute" JSON、JSON 是否合法
 *     （含非法 JSON）、是否挂载输入，恒返回 SUCCESS；
 *   - 本文件无任何可解析属性，故**不存在**非法 JSON → FAILED 分支（迁移前后均无）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 该插件为"无属性可解析"类型，UT 只能断言"恒 SUCCESS + 不写任何属性"这两条可观测语义；
 *   - 迁移前 node == nullptr → FAILED 的分支在迁移后签名（const ge::Operator&）下不可能触发，
 *     不在覆盖范围；
 *   - 算子本体（注册名 SoftmaxCrossEntropyWithLogits，OriginOpType 含
 *     npu::1::NPUSoftmaxCrossEntropyWithLogits）的输入 features/labels 与输出 loss/backprop
 *     由框架按算子原型挂载，与本次插件迁移无关，UT 不覆盖。
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "../../../framework/npu_softmax_cross_entropy_with_logits_onnx_plugin.cpp"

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
TEST(OnnxNpuSoftmaxCrossEntropyWithLogitsPluginTest, ReturnSuccessWithNakedOperator)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_scewl");

    EXPECT_EQ(domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(op_src, op_dest), domi::SUCCESS);
}

// 场景2/4：op_src 带合法 attribute JSON——本插件不解析属性，结果仍为 SUCCESS
TEST(OnnxNpuSoftmaxCrossEntropyWithLogitsPluginTest, ReturnSuccessWithValidAttributeJson)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"unused","type":3,"s":"mean"}]})");
    ge::Operator op_dest = CreateOperator("npu_scewl");

    EXPECT_EQ(domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(op_src, op_dest), domi::SUCCESS);
}

// 场景3/4：op_src 带非法 attribute JSON——本插件从不解析属性，不触发 FAILED，仍为 SUCCESS
TEST(OnnxNpuSoftmaxCrossEntropyWithLogitsPluginTest, ReturnSuccessWithInvalidAttributeJson)
{
    {
        ge::Operator op_src = CreateSourceOperator("{");
        ge::Operator op_dest = CreateOperator("npu_scewl");
        EXPECT_EQ(domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(op_src, op_dest), domi::SUCCESS);
    }
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"x","type":3})");
        ge::Operator op_dest = CreateOperator("npu_scewl");
        EXPECT_EQ(domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(op_src, op_dest), domi::SUCCESS);
    }
}

// 场景4：输入挂载与否不影响结果（迁移前该函数完全不读输入个数）
TEST(OnnxNpuSoftmaxCrossEntropyWithLogitsPluginTest, ReturnSuccessWithInputsMounted)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 2); // features / labels
    ge::Operator op_dest = CreateOperator("npu_scewl");

    EXPECT_EQ(domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(op_src, op_dest), domi::SUCCESS);
}

// 场景2：不向 op_dest 写任何属性——迁移前后该函数均无 SetAttr，常见键名均取不到
TEST(OnnxNpuSoftmaxCrossEntropyWithLogitsPluginTest, WriteNoAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"reduction","type":3,"s":"mean"}]})");
    ge::Operator op_dest = CreateOperator("npu_scewl");

    EXPECT_EQ(domi::ParseParamsNpuSoftmaxCrossEntropyWithLogits(op_src, op_dest), domi::SUCCESS);
    std::string str_value;
    int64_t int_value = 0;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("reduction", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("ignore_index", int_value), ge::GRAPH_FAILED);
}
