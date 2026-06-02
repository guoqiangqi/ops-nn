/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "compliant_node_builder.h"
#include "../../../op_graph/fusion_pass/dynamic_quant_update_scatter_v2_fusion_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace es;
using namespace ops;

class DynamicQuantUpdateScatterV2FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910B";
        optiCompilationInfo.soc_version = "Ascend910B";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    void SetUp() override {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910B";
        optiCompilationInfo.soc_version = "Ascend910B";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    static void SetTensorDescForNode(GNode& node, DataType dtype = DT_FLOAT16,
                                     Format format = FORMAT_ND) {
        TensorDesc outputDesc;
        node.GetOutputDesc(0, outputDesc);
        outputDesc.SetDataType(dtype);
        outputDesc.SetShape(Shape({1}));
        outputDesc.SetFormat(format);
        node.UpdateOutputDesc(0, outputDesc);
    }

    es::EsTensorHolder BuildDynamicQuantV2(es::EsGraphBuilder& graphBuilder,
        const es::EsTensorHolder& x) {
        auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto node = es::CompliantNodeBuilder(graphPtr)
            .OpType("DynamicQuantV2")
            .Name("DynamicQuantV2")
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({
                {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                {"scale", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                {"offset", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
            })
            .Build();
        SetTensorDescForNode(node, DT_INT4);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
        return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    }

    es::EsTensorHolder BuildReshape(es::EsGraphBuilder& graphBuilder,
        const es::EsTensorHolder& input, const es::EsTensorHolder& shape,
        const std::string& name) {
        auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto node = es::CompliantNodeBuilder(graphPtr)
            .OpType("Reshape")
            .Name(name.c_str())
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({
                {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
            })
            .Build();
        SetTensorDescForNode(node, DT_INT4);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *shape.GetProducer(), shape.GetProducerOutIndex(), node, 1);
        return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    }

    es::EsTensorHolder BuildBitcast(es::EsGraphBuilder& graphBuilder,
        const es::EsTensorHolder& input, const std::string& name) {
        auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto node = es::CompliantNodeBuilder(graphPtr)
            .OpType("Bitcast")
            .Name(name.c_str())
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({
                {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
            })
            .Build();
        SetTensorDescForNode(node, DT_INT32);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
        return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    }

    es::EsTensorHolder BuildScatter(es::EsGraphBuilder& graphBuilder,
        const es::EsTensorHolder& var, const es::EsTensorHolder& indices,
        const es::EsTensorHolder& updates, const std::string& name) {
        auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto node = es::CompliantNodeBuilder(graphPtr)
            .OpType("Scatter")
            .Name(name.c_str())
            .IrDefInputs({
                {"var", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"indices", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"updates", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({
                {"var", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
            })
            .Build();
        SetTensorDescForNode(node, DT_INT32);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *var.GetProducer(), var.GetProducerOutIndex(), node, 0);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *indices.GetProducer(), indices.GetProducerOutIndex(), node, 1);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *updates.GetProducer(), updates.GetProducerOutIndex(), node, 2);
        return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    }

    // Build a simplified version of the chain for pattern matching
    std::shared_ptr<Graph> BuildTestGraph(DataType xDtype, std::vector<int64_t>& xDims,
                                          std::vector<int64_t>& varDims) {
        auto graphBuilder = es::EsGraphBuilder("dq_update_scatter_v2_test");
        Shape xShape(xDims);
        Shape varShape(varDims);

        auto x = graphBuilder.CreateInput(0, "x", xDtype, FORMAT_ND, xDims);
        auto input0 = graphBuilder.CreateInput(1, "input0", DT_INT32, FORMAT_ND, varDims);
        auto indices = graphBuilder.CreateInput(2, "indices", DT_INT32, FORMAT_ND, {xDims[0]});
        auto const0 = graphBuilder.CreateInput(3, "const0", DT_INT64, FORMAT_ND, {4});
        auto const1 = graphBuilder.CreateInput(4, "const1", DT_INT64, FORMAT_ND, {4});
        auto const2 = graphBuilder.CreateInput(5, "const2", DT_INT64, FORMAT_ND, {4});
        auto const3 = graphBuilder.CreateInput(6, "const3", DT_INT64, FORMAT_ND, {4});

        auto dynamicQuantV2 = BuildDynamicQuantV2(graphBuilder, x);
        auto reshape0 = BuildReshape(graphBuilder, dynamicQuantV2, const0, "Reshape0");
        auto bitcast0 = BuildBitcast(graphBuilder, reshape0, "Bitcast0");
        auto reshape1 = BuildReshape(graphBuilder, bitcast0, const1, "Reshape1");
        auto scatter0 = BuildScatter(graphBuilder, input0, indices, reshape1, "Scatter0");
        auto reshape2 = BuildReshape(graphBuilder, scatter0, const2, "Reshape2");
        auto bitcast1 = BuildBitcast(graphBuilder, reshape2, "Bitcast1");
        auto reshape3 = BuildReshape(graphBuilder, bitcast1, const3, "Reshape3");

        // Set proper input desc for DynamicQuantV2
        TensorDesc xDesc;
        xDesc.SetDataType(xDtype);
        xDesc.SetShape(xShape);
        dynamicQuantV2.GetProducer()->UpdateInputDesc(0, xDesc);
        TensorDesc quantOutDesc;
        quantOutDesc.SetDataType(DT_INT4);
        quantOutDesc.SetShape(xShape);
        dynamicQuantV2.GetProducer()->UpdateOutputDesc(0, quantOutDesc);

        // Set proper input desc for Scatter0
        TensorDesc varDesc;
        varDesc.SetDataType(DT_INT32);
        varDesc.SetShape(varShape);
        scatter0.GetProducer()->UpdateInputDesc(0, varDesc);
        TensorDesc indicesDesc;
        indicesDesc.SetDataType(DT_INT32);
        indicesDesc.SetShape(Shape({xDims[0]}));
        scatter0.GetProducer()->UpdateInputDesc(1, indicesDesc);

        // Set reshape3 output as INT4
        TensorDesc r3OutDesc;
        r3OutDesc.SetDataType(DT_INT4);
        r3OutDesc.SetShape(varShape);
        reshape3.GetProducer()->UpdateOutputDesc(0, r3OutDesc);

        return graphBuilder.BuildAndReset({reshape3});
    }
};

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, pattern_test) {
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, pattern_structure_test) {
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_EQ(patterns.size(), 1);
}

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, basic_fusion_OK) {
    // x shape: [B, S, H] where H%8==0 and H<=14960
    std::vector<int64_t> xDims{4, 16, 128};
    // var shape: [B, S, 1, H/8]
    std::vector<int64_t> varDims{4, 16, 1, 16};

    auto graph = BuildTestGraph(DT_FLOAT16, xDims, varDims);

    CustomPassContext passContext;
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "DynamicQuantUpdateScatterV2") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, true);
}

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, bf16_fusion_OK) {
    std::vector<int64_t> xDims{4, 16, 128};
    std::vector<int64_t> varDims{4, 16, 1, 16};

    auto graph = BuildTestGraph(DT_BF16, xDims, varDims);

    CustomPassContext passContext;
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "DynamicQuantUpdateScatterV2") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, true);
}

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, shape_not_3d_no_fusion) {
    // x shape: 2D (not valid, should be 3D)
    std::vector<int64_t> xDims{4, 128};
    std::vector<int64_t> varDims{4, 16, 1, 16};

    auto graph = BuildTestGraph(DT_FLOAT16, xDims, varDims);

    CustomPassContext passContext;
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "DynamicQuantUpdateScatterV2") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, false);
}

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, h_not_aligned_no_fusion) {
    // H=127 not divisible by 8
    std::vector<int64_t> xDims{4, 16, 127};
    std::vector<int64_t> varDims{4, 16, 1, 15};

    auto graph = BuildTestGraph(DT_FLOAT16, xDims, varDims);

    CustomPassContext passContext;
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "DynamicQuantUpdateScatterV2") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, false);
}

TEST_F(DynamicQuantUpdateScatterV2FusionPassTest, h_exceeds_limit_no_fusion) {
    // H=14968 > 14960
    std::vector<int64_t> xDims{4, 16, 14968};
    std::vector<int64_t> varDims{4, 16, 1, 1871};

    auto graph = BuildTestGraph(DT_FLOAT16, xDims, varDims);

    CustomPassContext passContext;
    ops::DynamicQuantUpdateScatterV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "DynamicQuantUpdateScatterV2") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, false);
}
