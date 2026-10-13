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
#include <limits>
#include <string>
#include <vector>

#include "../../../op_graph/fused_conv2d_proto.h"
#include "../../../framework/fused_conv2d_onnx_plugin.cpp"

namespace {
void AddInts(ge::onnx::NodeProto& node, const char* name, const std::vector<int64_t>& values)
{
    auto* attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(ge::onnx::AttributeProto::INTS);
    for (int64_t value : values) {
        attr->add_ints(value);
    }
}

ge::onnx::NodeProto MakeNode()
{
    ge::onnx::NodeProto node;
    node.set_op_type("FusedConv2d");
    for (int i = 0; i < 9; ++i) {
        node.add_input("input" + std::to_string(i));
    }
    auto* dtype = node.add_attribute();
    dtype->set_name("dtype");
    dtype->set_type(ge::onnx::AttributeProto::INT);
    dtype->set_i(ge::DT_FLOAT16);
    AddInts(node, "bias_mask", {1, 1});
    return node;
}

std::vector<int64_t> GetInts(const ge::Operator& op, const char* name)
{
    std::vector<int64_t> values;
    EXPECT_EQ(op.GetAttr(name, values), ge::GRAPH_SUCCESS);
    return values;
}
} // namespace

TEST(FusedConv2dOnnxPlugin, IrDefaultsAndOmittedGeometryAgree)
{
    ge::op::FusedConv2d dst("fc2d_default");
    EXPECT_EQ(GetInts(dst, "strides"), (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(GetInts(dst, "pads"), (std::vector<int64_t>{0, 0, 0, 0}));
    const auto node = MakeNode();
    ASSERT_EQ(domi::ParseParamsFusedConv2d(&node, dst), domi::SUCCESS);
    EXPECT_EQ(GetInts(dst, "strides"), (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(GetInts(dst, "pads"), (std::vector<int64_t>{0, 0, 0, 0}));
}

TEST(FusedConv2dOnnxPlugin, ExplicitGeometryIsPreservedIncludingZeroPadding)
{
    for (const auto& pads : std::vector<std::vector<int64_t>>{{0, 2}, {0, 2, 3, 0}}) {
        auto node = MakeNode();
        AddInts(node, "strides", {2, 3});
        AddInts(node, "pads", pads);
        ge::op::FusedConv2d dst("fc2d_explicit");
        ASSERT_EQ(domi::ParseParamsFusedConv2d(&node, dst), domi::SUCCESS);
        EXPECT_EQ(GetInts(dst, "strides"), (std::vector<int64_t>{2, 3}));
        EXPECT_EQ(GetInts(dst, "pads"), pads);
    }
}

TEST(FusedConv2dOnnxPlugin, StridesAndPadsCanBeOmittedIndependently)
{
    auto onlyStrides = MakeNode();
    AddInts(onlyStrides, "strides", {2, 3});
    ge::op::FusedConv2d stridesDst("fc2d_strides_only");
    ASSERT_EQ(domi::ParseParamsFusedConv2d(&onlyStrides, stridesDst), domi::SUCCESS);
    EXPECT_EQ(GetInts(stridesDst, "strides"), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(GetInts(stridesDst, "pads"), (std::vector<int64_t>{0, 0, 0, 0}));

    auto onlyPads = MakeNode();
    AddInts(onlyPads, "pads", {0, 1, 2, 0});
    ge::op::FusedConv2d padsDst("fc2d_pads_only");
    ASSERT_EQ(domi::ParseParamsFusedConv2d(&onlyPads, padsDst), domi::SUCCESS);
    EXPECT_EQ(GetInts(padsDst, "strides"), (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(GetInts(padsDst, "pads"), (std::vector<int64_t>{0, 1, 2, 0}));
}

TEST(FusedConv2dOnnxPlugin, RejectsMalformedExplicitGeometry)
{
    const std::vector<std::pair<const char*, std::vector<int64_t>>> invalid = {
        {"strides", {}}, {"strides", {1}}, {"strides", {1, 1, 1}},
        {"strides", {0, 1}}, {"strides", {1, -1}},
        {"strides", {1, static_cast<int64_t>(std::numeric_limits<int>::max()) + 1}},
        {"pads", {}}, {"pads", {0}}, {"pads", {0, 0, 0}}, {"pads", {0, 0, 0, 0, 0}},
        {"pads", {-1, 0}},
        {"pads", {0, 0, 0, static_cast<int64_t>(std::numeric_limits<int>::max()) + 1}}};
    for (const auto& attr : invalid) {
        auto node = MakeNode();
        AddInts(node, attr.first, attr.second);
        ge::op::FusedConv2d dst("fc2d_invalid");
        EXPECT_EQ(domi::ParseParamsFusedConv2d(&node, dst), domi::FAILED)
            << attr.first << " length=" << attr.second.size();
    }
}

TEST(FusedConv2dOnnxPlugin, RequiresDtypeAndBiasMaskAndRejectsRemovedKernelSize)
{
    for (const std::string missing : {"dtype", "bias_mask"}) {
        auto node = MakeNode();
        for (int i = node.attribute_size() - 1; i >= 0; --i) {
            if (node.attribute(i).name() == missing) { node.mutable_attribute()->DeleteSubrange(i, 1); }
        }
        ge::op::FusedConv2d dst("fc2d_missing_required");
        EXPECT_EQ(domi::ParseParamsFusedConv2d(&node, dst), domi::FAILED);
    }
    auto node = MakeNode();
    AddInts(node, "kernel_size", {3, 3});
    ge::op::FusedConv2d dst("fc2d_removed_attr");
    EXPECT_EQ(domi::ParseParamsFusedConv2d(&node, dst), domi::FAILED);
}

TEST(FusedConv2dOnnxPlugin, PrivateCalibrationDefaultsAndOverridesArePreserved)
{
    auto node = MakeNode();
    ge::op::FusedConv2d defaults("fc2d_private_defaults");
    ASSERT_EQ(domi::ParseParamsFusedConv2d(&node, defaults), domi::SUCCESS);
    EXPECT_EQ(GetInts(defaults, "fixed_shift"), (std::vector<int64_t>{42, 42}));
    int64_t shift = -1;
    ASSERT_EQ(defaults.GetAttr("a16w8_shift", shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shift, 29);
    AddInts(node, "fixed_shift", {34, 37});
    auto* attr = node.add_attribute();
    attr->set_name("a16w8_shift");
    attr->set_type(ge::onnx::AttributeProto::INT);
    attr->set_i(27);
    ge::op::FusedConv2d overrides("fc2d_private_overrides");
    ASSERT_EQ(domi::ParseParamsFusedConv2d(&node, overrides), domi::SUCCESS);
    EXPECT_EQ(GetInts(overrides, "fixed_shift"), (std::vector<int64_t>{34, 37}));
    ASSERT_EQ(overrides.GetAttr("a16w8_shift", shift), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shift, 27);
}
