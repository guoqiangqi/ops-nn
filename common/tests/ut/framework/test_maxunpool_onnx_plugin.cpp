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

#include "../../../src/framework/maxunpool_onnx_plugin.cpp"

namespace {
void AddIntsAttribute(domi::NodeProto& node, const std::string& name, const std::vector<int64_t>& values)
{
    auto* attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(ge::onnx::AttributeProto::INTS);
    for (const auto value : values) {
        attr->add_ints(value);
    }
}

domi::NodeProto CreateMaxUnpoolNode(bool has_output_shape = false)
{
    domi::NodeProto node;
    node.set_name("maxunpool");
    node.set_op_type("MaxUnpool");
    node.add_input("x");
    node.add_input("indices");
    if (has_output_shape) {
        node.add_input("output_shape");
    }
    node.add_output("y");
    AddIntsAttribute(node, "kernel_shape", {2, 2});
    return node;
}
void ExpectGraphStatus(const domi::NodeProto& node, domi::Status expected_status)
{
    ge::Operator op_dest("maxunpool", "PartitionedCall");
    ge::Graph graph("maxunpool_graph");

    ASSERT_EQ(domi::ParseParamsMaxUnpool(&node, op_dest), domi::SUCCESS);
    EXPECT_EQ(domi::ParseOpToGraphMaxUnpool(op_dest, graph), expected_status);
}

class OnnxMaxUnpoolPluginTest : public testing::TestWithParam<bool> {};
} // namespace

TEST_P(OnnxMaxUnpoolPluginTest, RejectsShortPads)
{
    auto node = CreateMaxUnpoolNode(GetParam());
    AddIntsAttribute(node, "pads", {0});
    ExpectGraphStatus(node, domi::FAILED);
}

TEST_P(OnnxMaxUnpoolPluginTest, RejectsLongPads)
{
    auto node = CreateMaxUnpoolNode(GetParam());
    AddIntsAttribute(node, "pads", {0, 0, 0, 0, 0});
    ExpectGraphStatus(node, domi::FAILED);
}

TEST_P(OnnxMaxUnpoolPluginTest, RejectsShortStrides)
{
    auto node = CreateMaxUnpoolNode(GetParam());
    AddIntsAttribute(node, "strides", {1});
    ExpectGraphStatus(node, domi::FAILED);
}

TEST_P(OnnxMaxUnpoolPluginTest, RejectsLongStrides)
{
    auto node = CreateMaxUnpoolNode(GetParam());
    AddIntsAttribute(node, "strides", {1, 1, 1});
    ExpectGraphStatus(node, domi::FAILED);
}

TEST_P(OnnxMaxUnpoolPluginTest, RejectsRepeatedPadsWithInvalidTotalLength)
{
    auto node = CreateMaxUnpoolNode(GetParam());
    AddIntsAttribute(node, "pads", {0, 0, 0, 0});
    AddIntsAttribute(node, "pads", {0});
    ExpectGraphStatus(node, domi::FAILED);
}

TEST_P(OnnxMaxUnpoolPluginTest, PreservesDefaultAttributes)
{
    for (const bool has_empty_attributes : {false, true}) {
        SCOPED_TRACE(has_empty_attributes);
        auto node = CreateMaxUnpoolNode(GetParam());
        if (has_empty_attributes) {
            AddIntsAttribute(node, "pads", {});
            AddIntsAttribute(node, "strides", {});
        }
        ge::Operator op_dest("maxunpool", "PartitionedCall");
        ge::Graph graph("maxunpool_graph");
        std::vector<int> pads;
        std::vector<int> strides;

        ASSERT_EQ(domi::ParseParamsMaxUnpool(&node, op_dest), domi::SUCCESS);
        ASSERT_EQ(op_dest.GetAttr("pads", pads), ge::GRAPH_SUCCESS);
        ASSERT_EQ(op_dest.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
        EXPECT_EQ(pads, (std::vector<int>{0, 0, 0, 0}));
        EXPECT_EQ(strides, (std::vector<int>{1, 1}));
        EXPECT_EQ(domi::ParseOpToGraphMaxUnpool(op_dest, graph), domi::SUCCESS);
    }
}

TEST_P(OnnxMaxUnpoolPluginTest, AcceptsValidPadsAndStrides)
{
    auto node = CreateMaxUnpoolNode(GetParam());
    AddIntsAttribute(node, "pads", {1, 0, 1, 0});
    AddIntsAttribute(node, "strides", {2, 3});
    ExpectGraphStatus(node, domi::SUCCESS);
}

TEST_P(OnnxMaxUnpoolPluginTest, RejectsMissingAttributesAtGraphBoundary)
{
    for (const bool has_pads : {false, true}) {
        SCOPED_TRACE(has_pads);
        ge::Operator op_dest("maxunpool", "PartitionedCall");
        op_dest.SetAttr("name", std::string("maxunpool"));
        op_dest.SetAttr("kernel_shape", std::vector<int>{2, 2});
        op_dest.SetAttr("num", static_cast<int64_t>(GetParam() ? 3 : 2));
        if (has_pads) {
            op_dest.SetAttr("pads", std::vector<int>{0, 0, 0, 0});
        } else {
            op_dest.SetAttr("strides", std::vector<int>{1, 1});
        }
        ge::Graph graph("maxunpool_graph");
        EXPECT_EQ(domi::ParseOpToGraphMaxUnpool(op_dest, graph), domi::FAILED);
    }
}

INSTANTIATE_TEST_SUITE_P(InputModes, OnnxMaxUnpoolPluginTest, testing::Bool());
