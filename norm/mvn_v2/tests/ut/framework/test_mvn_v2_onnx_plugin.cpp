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
#include <limits>
#include <vector>

#include "../../../../../common/src/framework/mean_variance_normalization_onnx_plugin.cpp"

namespace {
ge::onnx::NodeProto MakeNode()
{
    ge::onnx::NodeProto node;
    node.set_name("mvn");
    node.add_input("x");
    node.add_output("y");
    return node;
}

ge::Operator MakeDest() { return ge::Operator("mvn", "MVNV2"); }
} // namespace

TEST(OnnxMeanVarianceNormalizationPluginTest, AppliesAbsentAxesDefault)
{
    auto node = MakeNode();
    auto dest = MakeDest();
    std::vector<int64_t> axes;
    float eps = 0.0f;

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&node, dest), domi::SUCCESS);
    EXPECT_EQ(dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{0, 2, 3}));
    EXPECT_EQ(dest.GetAttr("eps", eps), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(eps, 1.0e-9f);
}

TEST(OnnxMeanVarianceNormalizationPluginTest, MapsExplicitEmptyAxesToAllProductAxes)
{
    auto node = MakeNode();
    auto* attr = node.add_attribute();
    attr->set_name("axes");
    attr->set_type(ge::onnx::AttributeProto::INTS);
    auto dest = MakeDest();
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&node, dest), domi::SUCCESS);
    EXPECT_EQ(dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{0, 1, 2, 3}));
}

TEST(OnnxMeanVarianceNormalizationPluginTest, PreservesInt64Axes)
{
    auto node = MakeNode();
    auto* attr = node.add_attribute();
    attr->set_name("axes");
    attr->set_type(ge::onnx::AttributeProto::INTS);
    attr->add_ints(-4);
    attr->add_ints(std::numeric_limits<int64_t>::max());
    auto dest = MakeDest();
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&node, dest), domi::SUCCESS);
    EXPECT_EQ(dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{-4, std::numeric_limits<int64_t>::max()}));
}

TEST(OnnxMeanVarianceNormalizationPluginTest, PreservesDuplicateAxesForTilingNormalization)
{
    auto node = MakeNode();
    auto* attr = node.add_attribute();
    attr->set_name("axes");
    attr->set_type(ge::onnx::AttributeProto::INTS);
    attr->add_ints(1);
    attr->add_ints(1);
    attr->add_ints(-2);
    auto dest = MakeDest();
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&node, dest), domi::SUCCESS);
    EXPECT_EQ(dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{1, 1, -2}));
}

TEST(OnnxMeanVarianceNormalizationPluginTest, RejectsWrongAxesType)
{
    auto node = MakeNode();
    auto* attr = node.add_attribute();
    attr->set_name("axes");
    attr->set_type(ge::onnx::AttributeProto::INT);
    attr->set_i(1);
    auto dest = MakeDest();

    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&node, dest), domi::FAILED);
}

TEST(OnnxMeanVarianceNormalizationPluginTest, RejectsMissingRequiredInput)
{
    auto noInput = MakeNode();
    noInput.clear_input();
    auto dest = MakeDest();
    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&noInput, dest), domi::FAILED);
}

TEST(OnnxMeanVarianceNormalizationPluginTest, RejectsOutputCountMismatch)
{
    auto twoOutputs = MakeNode();
    twoOutputs.add_output("extra");
    auto dest = MakeDest();
    EXPECT_EQ(domi::ParseParamsMeanVarianceNormalization(&twoOutputs, dest), domi::FAILED);
}
