/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
