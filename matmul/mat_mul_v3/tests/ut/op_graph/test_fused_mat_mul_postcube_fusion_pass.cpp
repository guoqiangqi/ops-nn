/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/graph_rewriter.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/fused_mat_mul_postcube_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

namespace {

constexpr char kOpTypeFusedMatMul[] = "FusedMatMul";
constexpr char kOpTypeMatMulV3[] = "MatMulV3";
constexpr char kOpTypeBatchMatMulV3[] = "BatchMatMulV3";
constexpr char kOpTypeRelu[] = "Relu";
constexpr char kOpTypeAscendQuant[] = "AscendQuant";
constexpr char kOpTypeLeakyRelu[] = "LeakyRelu";
constexpr char kOpTypeFixPipe[] = "FixPipe";
constexpr char kOpTypeSetQuantOffsetScale[] = "SetQuantOffsetScale";
constexpr char kFusedOpTypeRelu[] = "relu";
constexpr char kFusedOpTypeQuant[] = "quant";
constexpr char kFusedOpTypeReluQuant[] = "relu_quant";

// The post op chain appended after the matmul node.
enum class PostOp { NONE, RELU, QUANT, RELU_QUANT, LEAKY_RELU };

struct MatmulPostCubeParam {
    DataType dtype = DT_FLOAT16;
    DataType quantOutDtype = DT_INT8; // the output dtype of AscendQuant
    std::vector<int64_t> x1Dims = {256, 128};
    std::vector<int64_t> x2Dims = {128, 256};
    std::vector<int64_t> yDims = {256, 256};
    bool isBatch = false;
    bool hasBias = false;
    std::vector<int64_t> biasDims = {256};
    bool transposeX1 = false;
    PostOp postOp = PostOp::RELU;
    bool withUncache = false;
};

void SetNodeOutputDesc(GNode& node, const std::vector<int64_t>& dims, DataType dtype)
{
    TensorDesc desc(Shape(dims), FORMAT_ND, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(FORMAT_ND);
    node.UpdateOutputDesc(0, desc);
}

void SetNodeInputDesc(GNode& node, int64_t inputIdx, const std::vector<int64_t>& dims, DataType dtype)
{
    TensorDesc desc;
    node.GetInputDesc(inputIdx, desc);
    desc.SetShape(Shape(dims));
    desc.SetOriginShape(Shape(dims));
    desc.SetDataType(dtype);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    node.UpdateInputDesc(inputIdx, desc);
}

es::EsTensorHolder MakeReluNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x)
{
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto reluNode = es::CompliantNodeBuilder(graph)
                        .OpType(kOpTypeRelu)
                        .Name(kOpTypeRelu)
                        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
    if (AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), reluNode, 0) != GRAPH_SUCCESS) {
        return nullptr;
    }
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(reluNode, 0);
    return es::EsTensorHolder(yHolder);
}

es::EsTensorHolder MakeLeakyReluNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x)
{
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto leakyReluNode = es::CompliantNodeBuilder(graph)
                             .OpType(kOpTypeLeakyRelu)
                             .Name(kOpTypeLeakyRelu)
                             .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .IrDefAttrs({{"negative_slope", es::CompliantNodeBuilder::kEsAttrRequired, "Float",
                                           CreateFrom(0.1F)}})
                             .Build();
    if (AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), leakyReluNode, 0) !=
        GRAPH_SUCCESS) {
        return nullptr;
    }
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(leakyReluNode, 0);
    return es::EsTensorHolder(yHolder);
}

// AscendQuant: x(fp16) -> y(int8), scale/offset are attrs.
es::EsTensorHolder MakeAscendQuantNode(es::EsGraphBuilder& graphBuilder, const es::EsTensorHolder& x)
{
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto quantNode = es::CompliantNodeBuilder(graph)
                         .OpType(kOpTypeAscendQuant)
                         .Name(kOpTypeAscendQuant)
                         .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .IrDefAttrs({
                             {"scale", es::CompliantNodeBuilder::kEsAttrRequired, "Float", CreateFrom(1.0F)},
                             {"offset", es::CompliantNodeBuilder::kEsAttrRequired, "Float", CreateFrom(0.0F)},
                             {"sqrt_mode", es::CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
                             {"round_mode", es::CompliantNodeBuilder::kEsAttrOptional, "String",
                              CreateFrom(AscendString("Round"))},
                             {"dst_type", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                              CreateFrom(static_cast<int64_t>(DT_INT8))},
                         })
                         .Build();
    if (AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), quantNode, 0) != GRAPH_SUCCESS) {
        return nullptr;
    }
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(quantNode, 0);
    return es::EsTensorHolder(yHolder);
}

std::shared_ptr<Graph> BuildMatmulPostOpGraph(const MatmulPostCubeParam& param)
{
    auto graphBuilder = es::EsGraphBuilder("fused_mat_mul_postcube_test_graph");
    auto x1 = graphBuilder.CreateInput(0, "x1", param.dtype, FORMAT_ND, param.x1Dims);
    auto x2 = graphBuilder.CreateInput(1, "x2", param.dtype, FORMAT_ND, param.x2Dims);
    es::EsTensorHolder bias = nullptr;
    if (param.hasBias) {
        bias = graphBuilder.CreateInput(2, "bias", param.dtype, FORMAT_ND, param.biasDims);
    }

    auto matmulOut = param.isBatch ? es::BatchMatMulV3(x1, x2, bias, nullptr, param.transposeX1, false, 0, 1) :
                                     es::MatMulV3(x1, x2, bias, nullptr, param.transposeX1, false, 0, 1);

    SetNodeOutputDesc(*x1.GetProducer(), param.x1Dims, param.dtype);
    SetNodeOutputDesc(*x2.GetProducer(), param.x2Dims, param.dtype);
    if (param.hasBias) {
        SetNodeOutputDesc(*bias.GetProducer(), param.biasDims, param.dtype);
    }

    GNode matmulNode = *matmulOut.GetProducer();
    SetNodeInputDesc(matmulNode, 0, param.x1Dims, param.dtype);
    SetNodeInputDesc(matmulNode, 1, param.x2Dims, param.dtype);
    if (param.hasBias) {
        SetNodeInputDesc(matmulNode, 2, param.biasDims, param.dtype);
    }
    SetNodeOutputDesc(matmulNode, param.yDims, param.dtype);
    if (param.withUncache) {
        int64_t enableUncache = 1;
        matmulNode.SetAttr("enable_uncache", enableUncache);
    }

    // Build the post op chain.
    es::EsTensorHolder tail = matmulOut;
    DataType tailDtype = param.dtype;
    std::vector<int64_t> tailDims = param.yDims;
    if (param.postOp == PostOp::RELU || param.postOp == PostOp::RELU_QUANT) {
        tail = MakeReluNode(graphBuilder, tail);
        SetNodeInputDesc(*tail.GetProducer(), 0, tailDims, tailDtype);
        SetNodeOutputDesc(*tail.GetProducer(), tailDims, tailDtype);
    }
    if (param.postOp == PostOp::QUANT || param.postOp == PostOp::RELU_QUANT) {
        tail = MakeAscendQuantNode(graphBuilder, tail);
        SetNodeInputDesc(*tail.GetProducer(), 0, tailDims, tailDtype);
        tailDtype = param.quantOutDtype;
        SetNodeOutputDesc(*tail.GetProducer(), tailDims, tailDtype);
    }
    if (param.postOp == PostOp::LEAKY_RELU) {
        tail = MakeLeakyReluNode(graphBuilder, tail);
        SetNodeInputDesc(*tail.GetProducer(), 0, tailDims, tailDtype);
        SetNodeOutputDesc(*tail.GetProducer(), tailDims, tailDtype);
    }

    if (param.postOp == PostOp::NONE) {
        return graphBuilder.BuildAndReset({matmulOut});
    }
    return graphBuilder.BuildAndReset({tail});
}

Status RunPostCubePass(std::shared_ptr<Graph>& graph)
{
    CustomPassContext passContext;
    ops::FusedMatMulPostCubeFusionPass pass;
    return pass.Run(graph, passContext);
}

int CountNodesByType(const std::shared_ptr<Graph>& graph, const char* nodeType)
{
    int count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType) {
            count++;
        }
    }
    return count;
}

GNodePtr FindNodeByType(const std::shared_ptr<Graph>& graph, const char* nodeType)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType) {
            return std::make_shared<GNode>(node);
        }
    }
    return nullptr;
}

std::string GetFusedOpTypeAttr(const GNodePtr& node)
{
    AscendString fusedOpType;
    if (node->GetAttr("fused_op_type", fusedOpType) != GRAPH_SUCCESS) {
        return "";
    }
    return fusedOpType.GetString();
}

// Prepare the s8s4 mmad platform for the postcube pass. The real Ascend950PR_9589 platform
// config (installed under data/platform_config) already contains the fixpipe unit/func list
// and the Intrinsic_mmad s8s4 support, so loading it via InitializePlatformInfo is enough.
void SetS8s4Platform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950PR_9589";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    // Load the real platform config: fixpipe unit/func list, AIC version and Intrinsic_mmad s8s4.
    fe::PlatformInfoManager::Instance().InitializePlatformInfo();
    fe::PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion("Ascend950PR_9589");

    fe::PlatformInfo& info = fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"];
    info.str_info.short_soc_version = "Ascend950";
    info.ai_core_intrinsic_dtype_map["Intrinsic_mmad"] = {"s8s4"};
}

void SetNonS8s4Platform()
{
    SetS8s4Platform();
    fe::PlatformInfo& info = fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950PR_9589"];
    info.ai_core_intrinsic_dtype_map["Intrinsic_mmad"] = {"f16f16"};
}

} // namespace

class FusedMatMulPostCubeFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetS8s4Platform(); }

    void SetUp() override { SetS8s4Platform(); }
};

// matmul + relu fuses to FusedMatMul via the PostCube chain on the s8s4 platform.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeReluToFmmFusionSuccess)
{
    MatmulPostCubeParam param;
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeRelu), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFixPipe), 0);

    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    EXPECT_EQ(GetFusedOpTypeAttr(fusedMatMul), kFusedOpTypeRelu);
}

// matmul + ascendquant fuses to FusedMatMul, the quant scale/offset is folded to the x3 input.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeQuantToFmmFusionSuccess)
{
    MatmulPostCubeParam param;
    param.postOp = PostOp::QUANT;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeAscendQuant), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFixPipe), 0);

    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    EXPECT_EQ(GetFusedOpTypeAttr(fusedMatMul), kFusedOpTypeQuant);
    // The x3 input must be connected (the SetQuantOffsetScale scalar generated by the postcube utils).
    auto x3Node = fusedMatMul->GetInDataNodesAndPortIndexs(3).first;
    EXPECT_NE(x3Node, nullptr);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeSetQuantOffsetScale), 1);
}

// matmul + relu + ascendquant: on the current Ascend950PR_9589 platform config the postcube
// unit order (Relu in pre_act, AscendQuant in pre_conv) does not allow the Relu->AscendQuant
// sequence, so only the Relu part is folded (fused_op_type=relu) and the AscendQuant node is
// kept. The pass logic itself supports the full [Relu, AscendQuant] chain (see the white list
// and GetFusedOpTypeFromChain): once the target platform config allows the sequence, the full
// relu_quant fusion takes effect automatically.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeReluQuantChainPartialFusion)
{
    MatmulPostCubeParam param;
    param.postOp = PostOp::RELU_QUANT;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeRelu), 0);

    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    EXPECT_EQ(GetFusedOpTypeAttr(fusedMatMul), kFusedOpTypeRelu);
}

// batchmatmul + relu fuses to FusedMatMul.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeBmmv3ReluFusionSuccess)
{
    MatmulPostCubeParam param;
    param.isBatch = true;
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeBatchMatMulV3), 0);
}

// matmul + bias + relu fuses to FusedMatMul.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeReluWithBiasFusionSuccess)
{
    MatmulPostCubeParam param;
    param.hasBias = true;
    param.biasDims = {256};
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    TensorDesc biasDesc;
    EXPECT_EQ(fusedMatMul->GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetShape().GetDims(), param.biasDims);
}

// transpose attrs are transferred from the matmul node to FusedMatMul.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeReluTransposeAttrTransfer)
{
    MatmulPostCubeParam param;
    param.transposeX1 = true;
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    bool transX1 = false;
    if (fusedMatMul->GetAttr("transpose_x1", transX1) != GRAPH_SUCCESS) {
        transX1 = false; // attr absent means the IR default value false
    }
    EXPECT_TRUE(transX1);
}

// the quant output dtype (int8) is kept by FusedMatMul.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeQuantOutputDtypeInt8)
{
    MatmulPostCubeParam param;
    param.postOp = PostOp::QUANT;
    param.quantOutDtype = DT_INT8;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    TensorDesc outputDesc;
    EXPECT_EQ(fusedMatMul->GetOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    EXPECT_EQ(outputDesc.GetDataType(), DT_INT8);
}

// the enable_uncache attr is transferred by CopyOtherAttrs.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeUncacheAttrTransfer)
{
    MatmulPostCubeParam param;
    param.withUncache = true;
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, SUCCESS);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    int64_t enableUncache = 0;
    EXPECT_EQ(fusedMatMul->GetAttr("enable_uncache", enableUncache), GRAPH_SUCCESS);
    EXPECT_EQ(enableUncache, 1);
}

// platform without s8s4 mmad does not fuse.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeNoS8s4MmadNotFused)
{
    SetNonS8s4Platform();
    MatmulPostCubeParam param;
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// bf16 is not supported on the s8s4 path (fp16 only).
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeDtypeBf16NotFused)
{
    MatmulPostCubeParam param;
    param.dtype = DT_BF16;
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 1);
}

// bias [1, N] is not supported on the s8s4 path (DAV_5102: [N] or empty only).
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeBiasOneNNotFused)
{
    MatmulPostCubeParam param;
    param.hasBias = true;
    param.biasDims = {1, 256};
    param.postOp = PostOp::RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// a post cube chain out of the FusedMatMul white list (LeakyRelu) does not fuse.
TEST_F(FusedMatMulPostCubeFusionPassTest, postcubeChainNotMatchedNotFused)
{
    MatmulPostCubeParam param;
    param.postOp = PostOp::LEAKY_RELU;
    std::shared_ptr<Graph> graph = BuildMatmulPostOpGraph(param);

    Status status = RunPostCubePass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeLeakyRelu), 1);
}
