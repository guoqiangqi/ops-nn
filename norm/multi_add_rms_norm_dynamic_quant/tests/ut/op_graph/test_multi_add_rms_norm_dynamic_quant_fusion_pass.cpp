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
#include "../../../op_graph/fusion_pass/multi_add_rms_norm_dynamic_quant_fusion_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace es;

class MultiAddRmsNormDynamicQuantFusionPassTest : public testing::Test {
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

    es::EsTensorHolder BuildAddRmsNorm(es::EsGraphBuilder& graphBuilder,
        const es::EsTensorHolder& x1, const es::EsTensorHolder& x2,
        const es::EsTensorHolder& gamma) {
        auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto node = es::CompliantNodeBuilder(graphPtr)
            .OpType("AddRmsNorm")
            .Name("AddRmsNorm")
            .IrDefInputs({
                {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"gamma", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({
                {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                {"rstd", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                {"x", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
            })
            .IrDefAttrs({
                {"epsilon", es::CompliantNodeBuilder::kEsAttrOptional, "Float",
                 es::CreateFrom(0.000001f)}
            })
            .Build();

        SetTensorDescForNode(node, DT_FLOAT16);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *x1.GetProducer(), x1.GetProducerOutIndex(), node, 0);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *x2.GetProducer(), x2.GetProducerOutIndex(), node, 1);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *gamma.GetProducer(), gamma.GetProducerOutIndex(), node, 2);
        return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    }

    es::EsTensorHolder BuildDynamicQuant(es::EsGraphBuilder& graphBuilder,
        const es::EsTensorHolder& input) {
        auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto node = es::CompliantNodeBuilder(graphPtr)
            .OpType("DynamicQuant")
            .Name("DynamicQuant")
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"smooth_scales", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
            })
            .IrDefOutputs({
                {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                {"scale", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
            })
            .Build();

        SetTensorDescForNode(node, DT_INT8);
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
        return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    }

    static void InferShapeForTest(DataType x1Dtype, Shape& x1Shape, Shape& gammaShape,
        es::EsTensorHolder& x1, es::EsTensorHolder& x2, es::EsTensorHolder& gamma,
        es::EsTensorHolder& addRmsNormOut, es::EsTensorHolder& dynamicQuantOut) {
        // x1 input
        TensorDesc x1Desc;
        x1.GetProducer()->GetOutputDesc(0, x1Desc);
        x1Desc.SetDataType(x1Dtype);
        x1Desc.SetShape(x1Shape);
        x1.GetProducer()->UpdateOutputDesc(0, x1Desc);

        // x2 input
        TensorDesc x2Desc;
        x2.GetProducer()->GetOutputDesc(0, x2Desc);
        x2Desc.SetDataType(x1Dtype);
        x2Desc.SetShape(x1Shape);
        x2.GetProducer()->UpdateOutputDesc(0, x2Desc);

        // gamma input
        TensorDesc gammaDesc;
        gamma.GetProducer()->GetOutputDesc(0, gammaDesc);
        gammaDesc.SetDataType(x1Dtype);
        gammaDesc.SetShape(gammaShape);
        gamma.GetProducer()->UpdateOutputDesc(0, gammaDesc);

        // AddRmsNorm node
        addRmsNormOut.GetProducer()->UpdateInputDesc(0, x1Desc);
        addRmsNormOut.GetProducer()->UpdateInputDesc(1, x2Desc);
        addRmsNormOut.GetProducer()->UpdateInputDesc(2, gammaDesc);
        TensorDesc arnOutDesc;
        arnOutDesc.SetDataType(x1Dtype);
        arnOutDesc.SetShape(x1Shape);
        addRmsNormOut.GetProducer()->UpdateOutputDesc(0, arnOutDesc);

        // DynamicQuant node
        dynamicQuantOut.GetProducer()->UpdateInputDesc(0, arnOutDesc);
        TensorDesc dqOutDesc;
        dqOutDesc.SetDataType(DT_INT8);
        dqOutDesc.SetShape(x1Shape);
        dynamicQuantOut.GetProducer()->UpdateOutputDesc(0, dqOutDesc);
    }
};

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, pattern_test) {
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, pattern_structure_test) {
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_EQ(patterns.size(), 1);
}

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, fusion_single_dynamic_quant_OK) {
    std::vector<int64_t> dims1{2, 8, 128};
    std::vector<int64_t> dimGamma{128};
    Shape shape1(dims1);
    Shape gammaShape(dimGamma);

    auto graphBuilder = es::EsGraphBuilder("multi_add_rms_norm_dq_test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape1.GetDims());
    auto gamma = graphBuilder.CreateInput(2, "gamma", DT_FLOAT16, FORMAT_ND, gammaShape.GetDims());

    auto addRmsNorm = BuildAddRmsNorm(graphBuilder, x1, x2, gamma);
    auto dynamicQuant = BuildDynamicQuant(graphBuilder, addRmsNorm);

    InferShapeForTest(DT_FLOAT16, shape1, gammaShape, x1, x2, gamma, addRmsNorm, dynamicQuant);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({dynamicQuant});

    CustomPassContext passContext;
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MultiAddRmsNormDynamicQuant") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, true);
}

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, fusion_bf16_OK) {
    std::vector<int64_t> dims1{2, 8, 128};
    std::vector<int64_t> dimGamma{128};
    Shape shape1(dims1);
    Shape gammaShape(dimGamma);

    auto graphBuilder = es::EsGraphBuilder("multi_add_rms_norm_dq_bf16_test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_BF16, FORMAT_ND, shape1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_BF16, FORMAT_ND, shape1.GetDims());
    auto gamma = graphBuilder.CreateInput(2, "gamma", DT_BF16, FORMAT_ND, gammaShape.GetDims());

    auto addRmsNorm = BuildAddRmsNorm(graphBuilder, x1, x2, gamma);
    auto dynamicQuant = BuildDynamicQuant(graphBuilder, addRmsNorm);

    InferShapeForTest(DT_BF16, shape1, gammaShape, x1, x2, gamma, addRmsNorm, dynamicQuant);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({dynamicQuant});

    CustomPassContext passContext;
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MultiAddRmsNormDynamicQuant") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, true);
}

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, unsupported_platform_no_fusion) {
    // Override platform to unsupported
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.str_info.short_soc_version = "Ascend310";
    optiCompilationInfo.soc_version = "Ascend310";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend310"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    std::vector<int64_t> dims1{2, 8, 128};
    std::vector<int64_t> dimGamma{128};
    Shape shape1(dims1);
    Shape gammaShape(dimGamma);

    auto graphBuilder = es::EsGraphBuilder("platform_test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape1.GetDims());
    auto gamma = graphBuilder.CreateInput(2, "gamma", DT_FLOAT16, FORMAT_ND, gammaShape.GetDims());

    auto addRmsNorm = BuildAddRmsNorm(graphBuilder, x1, x2, gamma);
    auto dynamicQuant = BuildDynamicQuant(graphBuilder, addRmsNorm);

    InferShapeForTest(DT_FLOAT16, shape1, gammaShape, x1, x2, gamma, addRmsNorm, dynamicQuant);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({dynamicQuant});

    CustomPassContext passContext;
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MultiAddRmsNormDynamicQuant") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, false);
}

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, unsupported_dtype_no_fusion) {
    std::vector<int64_t> dims1{2, 8, 128};
    std::vector<int64_t> dimGamma{128};
    Shape shape1(dims1);
    Shape gammaShape(dimGamma);

    auto graphBuilder = es::EsGraphBuilder("dtype_test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_ND, shape1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, shape1.GetDims());
    auto gamma = graphBuilder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, gammaShape.GetDims());

    auto addRmsNorm = BuildAddRmsNorm(graphBuilder, x1, x2, gamma);
    auto dynamicQuant = BuildDynamicQuant(graphBuilder, addRmsNorm);

    InferShapeForTest(DT_FLOAT, shape1, gammaShape, x1, x2, gamma, addRmsNorm, dynamicQuant);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({dynamicQuant});

    CustomPassContext passContext;
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MultiAddRmsNormDynamicQuant") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, false);
}

TEST_F(MultiAddRmsNormDynamicQuantFusionPassTest, gamma_not_1d_no_fusion) {
    std::vector<int64_t> dims1{2, 8, 128};
    std::vector<int64_t> dimGamma{2, 128};
    Shape shape1(dims1);
    Shape gammaShape(dimGamma);

    auto graphBuilder = es::EsGraphBuilder("gamma_shape_test");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape1.GetDims());
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape1.GetDims());
    auto gamma = graphBuilder.CreateInput(2, "gamma", DT_FLOAT16, FORMAT_ND, gammaShape.GetDims());

    auto addRmsNorm = BuildAddRmsNorm(graphBuilder, x1, x2, gamma);
    auto dynamicQuant = BuildDynamicQuant(graphBuilder, addRmsNorm);

    InferShapeForTest(DT_FLOAT16, shape1, gammaShape, x1, x2, gamma, addRmsNorm, dynamicQuant);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({dynamicQuant});

    CustomPassContext passContext;
    OPS::NN::MultiAddRmsNormDynamicQuantFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findFusedNode = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "MultiAddRmsNormDynamicQuant") {
            findFusedNode = true;
        }
    }
    EXPECT_EQ(findFusedNode, false);
}
