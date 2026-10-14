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

#include <cstdint>
#include <string>

#include "../../../framework/npu_scatter_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectDimensionAttr(const ge::Operator& op_dest, int32_t expect)
{
    int32_t dimension = 0;
    ASSERT_EQ(op_dest.GetAttr("dimension", dimension), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dimension, expect);
}
} // namespace

// 场景1：正常解析——dim=1（type=INT）命中，写出 dimension=1（键名由 dim 改为 dimension）
TEST(OnnxNpuScatterPluginTest, ParseDimPositive)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::SUCCESS);
    ExpectDimensionAttr(op_dest, 1);
}

// 场景1：dim 为负值——按原值透传，不做归一化
TEST(OnnxNpuScatterPluginTest, ParseNegativeDimPassThrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::SUCCESS);
    ExpectDimensionAttr(op_dest, -1);
}

// 场景4：dim 属性存在但省略 i 键（proto3 省略值为 0 的标量）——按 0 取值，且计数为 1 → SUCCESS
TEST(OnnxNpuScatterPluginTest, ParseDimZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::SUCCESS);
    ExpectDimensionAttr(op_dest, 0);
}

// 场景3：必需属性 dim 缺失（空 attribute 数组）——计数 0 → FAILED（迁移前"Node must have attr dim."）
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenDimMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3：无 attribute 键（op_src 未携带属性）——同样 FAILED（与迁移前空 NodeProto 一致）
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3/4：dim 的 type 不是 INT（误标为 FLOAT，即便带有 i 键也不算命中）——计数 0 → FAILED
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenDimTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":1,"f":"2.0","i":2}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景4：dim 出现两次——计数 2 ≠ 1 → FAILED（"必须且仅有 1 个"，不是">= 1"）；
// 同时其中混入无关属性（名不匹配）不参与计数
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenDimDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dim","type":2,"i":1},)"
        R"({"name":"axis","type":2,"i":3},)"
        R"({"name":"dim","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON（语法错误）——返回 FAILED
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}

// 场景3/4：JSON 语法合法但 i 字段类型非法（i 为字符串，触发 nlohmann 类型异常）——返回 FAILED
TEST(OnnxNpuScatterPluginTest, ReturnFailedWhenIFieldTypeInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dim","type":2,"i":"1"}]})");
    ge::Operator op_dest = CreateOperator("npu_scatter");

    EXPECT_EQ(domi::ParseParamsNPUScatter(op_src, op_dest), domi::FAILED);
}
