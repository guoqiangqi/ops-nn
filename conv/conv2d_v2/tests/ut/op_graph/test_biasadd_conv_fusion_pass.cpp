/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "compliant_node_builder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/biasadd_conv_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace {

const std::string kPassName = "BiasaddConvFusionPass";

// ============================================================================
// Helper: set TensorDesc on a node output
// ============================================================================
static void SetOutputDesc(GNode& node, int32_t outIndex, const std::vector<int64_t>& dims,
                          Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    node.UpdateOutputDesc(outIndex, desc);
}

static void SetInputDesc(GNode& node, int32_t inIndex, const std::vector<int64_t>& dims,
                         Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    node.UpdateInputDesc(inIndex, desc);
}

// ============================================================================
// Helper: build a Const node
// ============================================================================
static es::EsTensorHolder BuildConstNode(es::EsGraphBuilder& builder, const std::string& name,
                                         const std::vector<int64_t>& dims, Format format, DataType dtype)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name(name.c_str())
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    SetOutputDesc(node, 0, dims, format, dtype);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a Variable node
// ============================================================================
static es::EsTensorHolder BuildVariableNode(es::EsGraphBuilder& builder, const std::string& name,
                                            const std::vector<int64_t>& dims, Format format, DataType dtype)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Variable")
        .Name(name.c_str())
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    SetOutputDesc(node, 0, dims, format, dtype);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a Conv node
// ============================================================================
static es::EsTensorHolder BuildConvNode(es::EsGraphBuilder& builder, const std::string& name,
                                        const std::string& convType, const es::EsTensorHolder& x,
                                        const es::EsTensorHolder& filter,
                                        std::vector<int64_t> strides,
                                        std::vector<int64_t> pads,
                                        const std::string& dataFormat)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType(convType.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
            {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
            {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1);

    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    AscendString fmtStr(dataFormat.c_str());
    node.SetAttr("data_format", fmtStr);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a Conv node with bias input already connected
// ============================================================================
static es::EsTensorHolder BuildConvNodeWithBias(es::EsGraphBuilder& builder, const std::string& name,
                                                const std::string& convType, const es::EsTensorHolder& x,
                                                const es::EsTensorHolder& filter,
                                                const es::EsTensorHolder& bias,
                                                std::vector<int64_t> strides,
                                                std::vector<int64_t> pads,
                                                const std::string& dataFormat)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType(convType.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
            {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
            {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, 2);

    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    AscendString fmtStr(dataFormat.c_str());
    node.SetAttr("data_format", fmtStr);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build an Add node
// ============================================================================
static es::EsTensorHolder BuildAddNode(es::EsGraphBuilder& builder, const std::string& name,
                                       const es::EsTensorHolder& x1, const es::EsTensorHolder& x2)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), node, 1);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a BiasAdd node
// ============================================================================
static es::EsTensorHolder BuildBiasAddNode(es::EsGraphBuilder& builder, const std::string& name,
                                           const es::EsTensorHolder& x, const es::EsTensorHolder& bias)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, 1);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a Reshape node
// ============================================================================
static es::EsTensorHolder BuildReshapeNode(es::EsGraphBuilder& builder, const std::string& name,
                                           const es::EsTensorHolder& x, const es::EsTensorHolder& shape)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), node, 1);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: count nodes of a given type
// ============================================================================
static int CountNodes(const std::shared_ptr<Graph>& graph, const std::string& nodeType)
{
    int count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType.c_str()) {
            count++;
        }
    }
    return count;
}

// ============================================================================
// Helper: find first node of a given type
// ============================================================================
static bool FindFirstNodeByType(const std::shared_ptr<Graph>& graph, const std::string& nodeType, GNode& result)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType.c_str()) {
            result = node;
            return true;
        }
    }
    return false;
}

} // namespace

// ============================================================================
// Test fixture: fixpipe platform (Ascend910B with Intrinsic_fix_pipe_l0c2out)
// ============================================================================
class BiasaddConvFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "BiasaddConvFusionPassTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "BiasaddConvFusionPassTest TearDown" << std::endl;
    }

    void SetUpFixpipePlatform()
    {
        PlatformInfo platformInfo;
        OptionalInfo optiInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910B";
        platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
        optiInfo.soc_version = "Ascend910B";
        PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }

    void SetUpNonFixpipePlatform()
    {
        PlatformInfo platformInfo;
        OptionalInfo optiInfo;
        platformInfo.soc_info.ai_core_cnt = 32;
        platformInfo.str_info.short_soc_version = "Ascend910A";
        optiInfo.soc_version = "Ascend910A";
        PlatformInfoManager::Instance().platform_info_map_["Ascend910A"] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }

    void ClearPlatform()
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
    }

    void RunPass(std::shared_ptr<Graph>& graph, Status expectedStatus)
    {
        CustomPassContext passContext;
        passContext.SetPassName(kPassName.c_str());
        ops::BiasaddConvFusionPass pass;
        Status status = pass.Run(graph, passContext);
        EXPECT_EQ(status, expectedStatus);
    }
};

// ============================================================================
// Test: pattern creation
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, patternTest)
{
    ops::BiasaddConvFusionPass pass;
    // Just verify the pass can be instantiated and patterns can be created
    SUCCEED();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Const bias on fixpipe platform -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    bool hasBias = false;
    fusedConv.GetAttr("matmul_has_bias", hasBias);
    EXPECT_TRUE(hasBias);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Const bias on non-fixpipe platform -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddConstSuccessNoFixpipe)
{
    SetUpNonFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_const_nofixpipe");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + Add with Variable bias -> no fusion (Add + Variable not supported)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dAddVariableFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_add_variable_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildVariableNode(graphBuilder, "filter_var", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_var", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D (already has bias) + BiasAdd -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dWithBiasFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_with_bias_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto convBias = BuildConstNode(graphBuilder, "conv_bias", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto addBias = BuildConstNode(graphBuilder, "add_bias", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNodeWithBias(graphBuilder, "conv", "Conv2D", x, filter, convBias,
                                            {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, addBias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Data bias on non-fixpipe platform -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddDataNoFixpipeFail)
{
    SetUpNonFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_data_nofixpipe_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_ND, dimsBias);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Data bias on fixpipe platform -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddDataFixpipeSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_data_fixpipe_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_ND, dimsBias);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + Add with Const bias of wrong shape -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dAddWrongShapeFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{1};  // Wrong shape: should be 64
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_add_wrong_shape_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv3D + Add + Reshape with Data bias source -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv3dAddReshapeDataFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBiasData{4, 4, 64, 4096};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_add_reshape_data_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto biasData = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_NCHW, dimsBiasData);
    auto shape = BuildConstNode(graphBuilder, "shape", dimsShape, FORMAT_ND, DT_INT64);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", biasData, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + Add with Const bias (correct shape) -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_add_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    bool hasBias = false;
    fusedConv.GetAttr("matmul_has_bias", hasBias);
    EXPECT_TRUE(hasBias);

    ClearPlatform();
}

// ============================================================================
// Test: DepthwiseConv2D + BiasAdd with Const bias -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, depthwiseConv2dBiasAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 1};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 56, 56, 64};

    auto graphBuilder = es::EsGraphBuilder("depthwise_conv2d_biasadd_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "depthwise_conv", "DepthwiseConv2D", x, filter,
                                    {1, 1, 1, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "DepthwiseConv2D"), 1);

    ClearPlatform();
}
