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

#include <memory>
#include <string>
#include <vector>

#include "../../../op_graph/fusion_pass/conv2dtd_quant_process_fusion_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "version/ge-compiler_version.h"

#if GE_COMPILER_VERSION_NUM >= 90300000U
namespace {
using namespace ge;
using namespace ge::es;

GNode AddNode(Graph* graph, const char* name, const char* type,
              const std::vector<CompliantNodeBuilder::IrInputDef>& inputs)
{
    return CompliantNodeBuilder(graph)
        .OpType(type)
        .Name(name)
        .IrDefInputs(inputs)
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

GraphPtr MakeGraph(const char* cubeType, GNodePtr& cubeNode)
{
    EsGraphBuilder builder("conv2dtd_quant_process_test");
    auto* rawGraph = builder.GetCGraphBuilder()->GetGraph();
    auto x = builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, {1, 16, 4, 4});
    auto filter = builder.CreateInput(1, "filter", DT_INT8, FORMAT_NCHW, {16, 16, 1, 1});
    auto scale = builder.CreateInput(2, "scale", DT_UINT64, FORMAT_ND, {1});
    auto quant = AddNode(rawGraph, "quant", "AscendQuant", {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    auto cube = AddNode(rawGraph, "cube", cubeType,
                        {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    auto dequant = AddNode(rawGraph, "dequant", "AscendDequant",
                           {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                            {"deq_scale", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*rawGraph, *x.GetProducer(), 0, quant, 0), GRAPH_SUCCESS);
    EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*rawGraph, quant, 0, cube, 0), GRAPH_SUCCESS);
    EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*rawGraph, *filter.GetProducer(), 0, cube, 1), GRAPH_SUCCESS);
    EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*rawGraph, *scale.GetProducer(), 0, dequant, 1), GRAPH_SUCCESS);
    EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*rawGraph, cube, 0, dequant, 0), GRAPH_SUCCESS);
    cubeNode = std::make_shared<GNode>(cube);
    auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(dequant, 0));
    return builder.BuildAndReset({output});
}

class ProbeConv2DTDQuantProcessFusionPass : public ops::Conv2DTDQuantProcessFusionPass {
public:
    bool visited = false;
    void SetReverse(const GNodePtr& node) { SetCinCoutReverse(node); }

protected:
    Status GetQuantProcessMode(const GNodePtr&, const GNodePtr&, ops::QuantProcessMode& mode) override
    {
        visited = true;
        mode = ops::QuantProcessMode::QUANT_UNDEFINED;
        return SUCCESS;
    }
};
} // namespace

TEST(Conv2DTDQuantProcessFusionPassTest, MatchesQuantCubeDequantChain)
{
    GNodePtr cube;
    auto graph = MakeGraph("Conv2DTransposeD", cube);
    ASSERT_NE(graph, nullptr);
    ProbeConv2DTDQuantProcessFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_TRUE(pass.visited);
}

TEST(Conv2DTDQuantProcessFusionPassTest, SkipsOtherCubeType)
{
    GNodePtr cube;
    auto graph = MakeGraph("Conv2D", cube);
    ASSERT_NE(graph, nullptr);
    ProbeConv2DTDQuantProcessFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(pass.visited);
}

TEST(Conv2DTDQuantProcessFusionPassTest, SetsCinCoutReverse)
{
    GNodePtr cube;
    auto graph = MakeGraph("Conv2DTransposeD", cube);
    ASSERT_NE(graph, nullptr);
    ProbeConv2DTDQuantProcessFusionPass pass;
    pass.SetReverse(cube);
    bool reverse = false;
    EXPECT_EQ(cube->GetAttr("quant_cin_cout_reverse", reverse), GRAPH_SUCCESS);
    EXPECT_TRUE(reverse);
}
#endif
