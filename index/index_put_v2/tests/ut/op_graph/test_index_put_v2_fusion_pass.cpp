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
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "../../../op_graph/fusion_pass/index_put_v2_fusion_pass.h"

namespace {
using namespace ge;
using ge::fusion::IndexPutV2FusionPass;

GraphPtr BuildIndexPutGraph(DataType indicesDtype = DT_INT64, bool dynamic = false, DataType valueDtype = DT_FLOAT16)
{
    es::EsGraphBuilder builder("index_put_v2_fusion_test");
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    const std::vector<int64_t> xShape{27, 3, 8, 19};
    const std::vector<int64_t> valueShape{dynamic ? -1 : 64, 3, 8, 19};
    const std::vector<int64_t> indicesShape{dynamic ? -1 : 64};
    std::vector<es::EsTensorHolder> inputs{builder.CreateInput(0, "x", valueDtype, FORMAT_ND, xShape),
                                           builder.CreateInput(1, "value", valueDtype, FORMAT_ND, valueShape),
                                           builder.CreateInput(2, "indexed_sizes", DT_INT64, FORMAT_ND, {1}),
                                           builder.CreateInput(3, "indexed_strides", DT_INT64, FORMAT_ND, {1}),
                                           builder.CreateInput(4, "indices", indicesDtype, FORMAT_ND, indicesShape)};
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType("IndexPutV2")
                    .Name("index_put_v2")
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"value", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"indexed_sizes", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"indexed_strides", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"indices", es::CompliantNodeBuilder::kEsIrInputDynamic, ""}})
                    .IrDefOutputs({{"x", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs(
                        {{"accumulate", es::CompliantNodeBuilder::kEsAttrOptional, "Bool", es::CreateFrom(true)}})
                    .InstanceDynamicInputNum("indices", 1)
                    .Build();
    for (size_t i = 0; i < inputs.size(); ++i) {
        EXPECT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[i].GetProducer(), 0, node, i), GRAPH_SUCCESS);
    }
    // The pass runs after inference; supply the inferred descriptors explicitly.
    EXPECT_EQ(node.UpdateInputDesc(0, TensorDesc(Shape(xShape), FORMAT_ND, valueDtype)), GRAPH_SUCCESS);
    EXPECT_EQ(node.UpdateInputDesc(1, TensorDesc(Shape(valueShape), FORMAT_ND, valueDtype)), GRAPH_SUCCESS);
    EXPECT_EQ(node.UpdateInputDesc(2, TensorDesc(Shape({1}), FORMAT_ND, DT_INT64)), GRAPH_SUCCESS);
    EXPECT_EQ(node.UpdateInputDesc(3, TensorDesc(Shape({1}), FORMAT_ND, DT_INT64)), GRAPH_SUCCESS);
    EXPECT_EQ(node.UpdateInputDesc(4, TensorDesc(Shape(indicesShape), FORMAT_ND, indicesDtype)), GRAPH_SUCCESS);
    EXPECT_EQ(node.UpdateOutputDesc(0, TensorDesc(Shape(xShape), FORMAT_ND, valueDtype)), GRAPH_SUCCESS);
    es::EsGraphBuilder::SetOutput(inputs[0], 0);
    auto result = builder.BuildAndReset();
    result->SetOutputs({{node, 0}});
    return GraphPtr(std::move(result));
}

std::vector<GNode> NodesOfType(const Graph& graph, const char* type)
{
    std::vector<GNode> result;
    for (auto node : graph.GetAllNodes()) {
        AscendString nodeType;
        if (node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == type) {
            result.push_back(node);
        }
    }
    return result;
}

void ExpectInputDtype(const GNode& node, uint32_t index, DataType dtype)
{
    TensorDesc desc;
    ASSERT_EQ(node.GetInputDesc(index, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), dtype);
}

void ExpectOutputDtype(const GNode& node, uint32_t index, DataType dtype)
{
    TensorDesc desc;
    ASSERT_EQ(node.GetOutputDesc(index, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), dtype);
}

class IndexPutV2FusionPassTest : public testing::TestWithParam<std::string> {
protected:
    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        savedPlatforms_ = manager.platform_info_map_;
        savedOptionalInfo_ = manager.opti_compilation_info_;
        SetPlatform(GetParam());
    }

    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.platform_info_map_ = savedPlatforms_;
        manager.SetOptionalCompilationInfo(savedOptionalInfo_);
    }

    void SetPlatform(const std::string& soc)
    {
        fe::PlatformInfo platform;
        platform.str_info.short_soc_version = soc;
        fe::OptionalInfo optionalInfo;
        optionalInfo.soc_version = soc;
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.platform_info_map_[soc] = platform;
        manager.SetOptionalCompilationInfo(optionalInfo);
    }

    std::map<std::string, fe::PlatformInfo> savedPlatforms_;
    fe::OptionalInfo savedOptionalInfo_;
};

TEST_P(IndexPutV2FusionPassTest, StaticReplacementPreservesIndexDtype)
{
    IndexPutV2FusionPass pass;
    ASSERT_TRUE(pass.CheckPlatform());
    for (auto dtype : {DT_INT32, DT_INT64}) {
        auto graph = BuildIndexPutGraph(dtype);
        auto nodes = NodesOfType(*graph, "IndexPutV2");
        ASSERT_EQ(nodes.size(), 1U);
        ASSERT_TRUE(pass.CheckNode(nodes[0]));
        auto replacement = pass.CreateReplacement(nodes[0]);
        ASSERT_NE(replacement, nullptr);
        auto linear = NodesOfType(*replacement, "LinearIndexV2");
        auto sort = NodesOfType(*replacement, "Sort");
        auto cast = NodesOfType(*replacement, "Cast");
        auto put = NodesOfType(*replacement, "IndexPutWithSortV2");
        ASSERT_EQ(linear.size(), 1U);
        ASSERT_EQ(sort.size(), 1U);
        ASSERT_EQ(cast.size(), 1U);
        ASSERT_EQ(put.size(), 1U);
        ExpectInputDtype(linear[0], 0, dtype);
        ExpectOutputDtype(linear[0], 0, dtype);
        ExpectInputDtype(sort[0], 0, dtype);
        ExpectOutputDtype(sort[0], 0, dtype);
        ExpectOutputDtype(sort[0], 1, DT_INT32);
        ExpectInputDtype(cast[0], 0, DT_INT32);
        ExpectOutputDtype(cast[0], 0, DT_INT32);
        ExpectInputDtype(put[0], 1, dtype);
        ExpectInputDtype(put[0], 2, DT_INT32);
        ExpectOutputDtype(put[0], 0, DT_FLOAT16);
        std::vector<int64_t> indexedSizes;
        ASSERT_EQ(put[0].GetAttr("indexed_sizes", indexedSizes), GRAPH_SUCCESS);
        EXPECT_EQ(indexedSizes, std::vector<int64_t>({1}));
        bool accumulate = false;
        ASSERT_EQ(put[0].GetAttr("accumulate", accumulate), GRAPH_SUCCESS);
        EXPECT_TRUE(accumulate);
        bool stable = false;
        ASSERT_EQ(sort[0].GetAttr("stable", stable), GRAPH_SUCCESS);
        EXPECT_TRUE(stable);
        TensorDesc output;
        ASSERT_EQ(put[0].GetOutputDesc(0, output), GRAPH_SUCCESS);
        EXPECT_EQ(output.GetShape().GetDims(), std::vector<int64_t>({27, 3, 8, 19}));
    }
}

TEST_P(IndexPutV2FusionPassTest, DynamicReplacementUsesDeterministicIndexPutV3)
{
    IndexPutV2FusionPass pass;
    ASSERT_TRUE(pass.CheckPlatform());
    auto graph = BuildIndexPutGraph(DT_INT64, true);
    auto nodes = NodesOfType(*graph, "IndexPutV2");
    ASSERT_EQ(nodes.size(), 1U);
    ASSERT_TRUE(pass.CheckNode(nodes[0]));
    auto replacement = pass.CreateReplacement(nodes[0]);
    ASSERT_NE(replacement, nullptr);
    auto put = NodesOfType(*replacement, "IndexPutV3");
    ASSERT_EQ(put.size(), 1U);
    EXPECT_TRUE(NodesOfType(*replacement, "IndexPutWithSortV2").empty());
    bool deterministic = false;
    ASSERT_EQ(put[0].GetAttr("deterministic", deterministic), GRAPH_SUCCESS);
    EXPECT_TRUE(deterministic);
    bool accumulate = false;
    ASSERT_EQ(put[0].GetAttr("accumulate", accumulate), GRAPH_SUCCESS);
    EXPECT_TRUE(accumulate);
    ExpectInputDtype(put[0], 3, DT_INT64);
    ExpectOutputDtype(put[0], 0, DT_FLOAT16);
}

TEST_P(IndexPutV2FusionPassTest, NoDeterministicOptionSkipsFusion)
{
    IndexPutV2FusionPass pass;
    CustomPassContext context;
    context.SetPassName("IndexPutV2FusionPass");
    auto graph = BuildIndexPutGraph();
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_EQ(NodesOfType(*graph, "IndexPutV2").size(), 1U);
    EXPECT_TRUE(NodesOfType(*graph, "IndexPutWithSortV2").empty());
}

TEST_P(IndexPutV2FusionPassTest, IntegerAccumulateRemainsUnsupported)
{
    IndexPutV2FusionPass pass;
    auto graph = BuildIndexPutGraph(DT_INT64, false, DT_INT32);
    auto nodes = NodesOfType(*graph, "IndexPutV2");
    ASSERT_EQ(nodes.size(), 1U);
    EXPECT_FALSE(pass.CheckNode(nodes[0]));
}

TEST_P(IndexPutV2FusionPassTest, UnsupportedPlatformSkipsFusion)
{
    IndexPutV2FusionPass pass;
    for (const auto* soc : {"Ascend910B", "Ascend910_93", "Ascend960Unknown"}) {
        SetPlatform(soc);
        EXPECT_FALSE(pass.CheckPlatform());
        CustomPassContext context;
        auto graph = BuildIndexPutGraph();
        EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
        EXPECT_EQ(NodesOfType(*graph, "IndexPutV2").size(), 1U);
    }
}

INSTANTIATE_TEST_SUITE_P(SupportedSoc, IndexPutV2FusionPassTest,
                         testing::Values("Ascend950", "MC62", "Ascend960", "Ascend960DT", "Ascend960PR"));
} // namespace
