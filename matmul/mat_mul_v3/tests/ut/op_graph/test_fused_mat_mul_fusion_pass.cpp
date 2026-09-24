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
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "runtime/runtime/base.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/fused_mat_mul_fusion_pass.h"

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
constexpr char kFusedOpTypeRelu[] = "relu";
constexpr int64_t kHf32OpImplMode = 0x40;
constexpr int64_t kDefaultOpImplMode = 0x1;
constexpr uint32_t kNpuArch3510 = 3510;

struct MatmulReluGraphParam {
    DataType dtype = DT_FLOAT16;
    std::vector<int64_t> x1Dims = {256, 128};
    std::vector<int64_t> x2Dims = {128, 256};
    std::vector<int64_t> yDims = {256, 256};
    bool isBatch = false;
    bool hasBias = false;
    std::vector<int64_t> biasDims = {256};
    bool enableHf32 = false;
    bool transposeX1 = false;
    bool transposeX2 = false;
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

// Create a Relu node with CompliantNodeBuilder because Relu has no generated ES API in this repo.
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

// Create an AscendQuant node with CompliantNodeBuilder.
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
                              CreateFrom(static_cast<int64_t>(2))},
                         })
                         .Build();
    if (AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), quantNode, 0) != GRAPH_SUCCESS) {
        return nullptr;
    }
    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(quantNode, 0);
    return es::EsTensorHolder(yHolder);
}

es::EsTensorHolder MakeMatmulNode(es::EsGraphBuilder& graphBuilder, const MatmulReluGraphParam& param,
                                  const es::EsTensorHolder& x1, const es::EsTensorHolder& x2,
                                  const es::EsTensorHolder& bias)
{
    if (param.isBatch) {
        return es::BatchMatMulV3(x1, x2, bias, nullptr, param.transposeX1, param.transposeX2, 0, param.enableHf32);
    }
    const int64_t opImplMode = param.enableHf32 ? kHf32OpImplMode : kDefaultOpImplMode;
    return es::MatMulV3(x1, x2, bias, nullptr, param.transposeX1, param.transposeX2, 0, opImplMode);
}

void SetMatmulNodeDescs(GNode& matmulNode, const MatmulReluGraphParam& param)
{
    SetNodeInputDesc(matmulNode, 0, param.x1Dims, param.dtype);
    SetNodeInputDesc(matmulNode, 1, param.x2Dims, param.dtype);
    if (param.hasBias) {
        SetNodeInputDesc(matmulNode, 2, param.biasDims, param.dtype);
    }
    SetNodeOutputDesc(matmulNode, param.yDims, param.dtype);
}

// Build graph: x1/x2(/bias) -> MatMulV3/BatchMatMulV3 -> Relu, all descs are set.
std::shared_ptr<Graph> BuildMatmulReluGraph(const MatmulReluGraphParam& param)
{
    auto graphBuilder = es::EsGraphBuilder("fused_mat_mul_fusion_test_graph");
    auto x1 = graphBuilder.CreateInput(0, "x1", param.dtype, FORMAT_ND, param.x1Dims);
    auto x2 = graphBuilder.CreateInput(1, "x2", param.dtype, FORMAT_ND, param.x2Dims);
    es::EsTensorHolder bias = nullptr;
    if (param.hasBias) {
        bias = graphBuilder.CreateInput(2, "bias", param.dtype, FORMAT_ND, param.biasDims);
    }

    auto matmulOut = MakeMatmulNode(graphBuilder, param, x1, x2, bias);
    auto reluOut = MakeReluNode(graphBuilder, matmulOut);

    SetNodeOutputDesc(*x1.GetProducer(), param.x1Dims, param.dtype);
    SetNodeOutputDesc(*x2.GetProducer(), param.x2Dims, param.dtype);
    if (param.hasBias) {
        SetNodeOutputDesc(*bias.GetProducer(), param.biasDims, param.dtype);
    }

    GNode matmulNode = *matmulOut.GetProducer();
    SetMatmulNodeDescs(matmulNode, param);

    GNode reluNode = *reluOut.GetProducer();
    SetNodeInputDesc(reluNode, 0, param.yDims, param.dtype);
    SetNodeOutputDesc(reluNode, param.yDims, param.dtype);

    return graphBuilder.BuildAndReset({reluOut});
}

// Build graph: x1/x2 -> MatMulV3 -> Relu -> AscendQuant, only relu part should be fused.
std::shared_ptr<Graph> BuildMatmulReluQuantGraph(const MatmulReluGraphParam& param)
{
    auto graphBuilder = es::EsGraphBuilder("fused_mat_mul_relu_quant_test_graph");
    auto x1 = graphBuilder.CreateInput(0, "x1", param.dtype, FORMAT_ND, param.x1Dims);
    auto x2 = graphBuilder.CreateInput(1, "x2", param.dtype, FORMAT_ND, param.x2Dims);

    auto matmulOut = MakeMatmulNode(graphBuilder, param, x1, x2, nullptr);
    auto reluOut = MakeReluNode(graphBuilder, matmulOut);
    auto quantOut = MakeAscendQuantNode(graphBuilder, reluOut);

    SetNodeOutputDesc(*x1.GetProducer(), param.x1Dims, param.dtype);
    SetNodeOutputDesc(*x2.GetProducer(), param.x2Dims, param.dtype);

    GNode matmulNode = *matmulOut.GetProducer();
    SetMatmulNodeDescs(matmulNode, param);

    GNode reluNode = *reluOut.GetProducer();
    SetNodeInputDesc(reluNode, 0, param.yDims, param.dtype);
    SetNodeOutputDesc(reluNode, param.yDims, param.dtype);

    GNode quantNode = *quantOut.GetProducer();
    SetNodeInputDesc(quantNode, 0, param.yDims, param.dtype);
    SetNodeOutputDesc(quantNode, param.yDims, DT_INT8);

    return graphBuilder.BuildAndReset({quantOut});
}

// Build graph: x1/x2 -> MatMulV3 -> AscendQuant, no pattern matches.
std::shared_ptr<Graph> BuildMatmulQuantGraph(const MatmulReluGraphParam& param)
{
    auto graphBuilder = es::EsGraphBuilder("fused_mat_mul_quant_test_graph");
    auto x1 = graphBuilder.CreateInput(0, "x1", param.dtype, FORMAT_ND, param.x1Dims);
    auto x2 = graphBuilder.CreateInput(1, "x2", param.dtype, FORMAT_ND, param.x2Dims);

    auto matmulOut = MakeMatmulNode(graphBuilder, param, x1, x2, nullptr);
    auto quantOut = MakeAscendQuantNode(graphBuilder, matmulOut);

    SetNodeOutputDesc(*x1.GetProducer(), param.x1Dims, param.dtype);
    SetNodeOutputDesc(*x2.GetProducer(), param.x2Dims, param.dtype);

    GNode matmulNode = *matmulOut.GetProducer();
    SetMatmulNodeDescs(matmulNode, param);

    GNode quantNode = *quantOut.GetProducer();
    SetNodeInputDesc(quantNode, 0, param.yDims, param.dtype);
    SetNodeOutputDesc(quantNode, param.yDims, DT_INT8);

    return graphBuilder.BuildAndReset({quantOut});
}

// Build graph: x1/x2 -> MatMulV3 -> {Relu1, Relu2}, matmul has two data outputs.
std::shared_ptr<Graph> BuildMatmulMultiOutputGraph(const MatmulReluGraphParam& param)
{
    auto graphBuilder = es::EsGraphBuilder("fused_mat_mul_multi_output_test_graph");
    auto x1 = graphBuilder.CreateInput(0, "x1", param.dtype, FORMAT_ND, param.x1Dims);
    auto x2 = graphBuilder.CreateInput(1, "x2", param.dtype, FORMAT_ND, param.x2Dims);

    auto matmulOut = MakeMatmulNode(graphBuilder, param, x1, x2, nullptr);
    auto reluOut1 = MakeReluNode(graphBuilder, matmulOut);
    auto reluOut2 = MakeReluNode(graphBuilder, matmulOut);

    SetNodeOutputDesc(*x1.GetProducer(), param.x1Dims, param.dtype);
    SetNodeOutputDesc(*x2.GetProducer(), param.x2Dims, param.dtype);

    GNode matmulNode = *matmulOut.GetProducer();
    SetMatmulNodeDescs(matmulNode, param);

    GNode reluNode1 = *reluOut1.GetProducer();
    SetNodeInputDesc(reluNode1, 0, param.yDims, param.dtype);
    SetNodeOutputDesc(reluNode1, param.yDims, param.dtype);
    GNode reluNode2 = *reluOut2.GetProducer();
    SetNodeInputDesc(reluNode2, 0, param.yDims, param.dtype);
    SetNodeOutputDesc(reluNode2, param.yDims, param.dtype);

    return graphBuilder.BuildAndReset({reluOut1, reluOut2});
}

Status RunFusedMatMulFusionPass(std::shared_ptr<Graph>& graph)
{
    CustomPassContext passContext;
    ops::FusedMatMulFusionPass pass;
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

void SetDav3510Platform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.soc_info.arch_type = static_cast<int32_t>(kNpuArch3510);
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

void SetNonDav3510Platform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.soc_info.arch_type = 2201;
    platformInfo.str_info.short_soc_version = "Ascend910_93";
    optiCompilationInfo.soc_version = "Ascend910_93";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

// The pass checks the runtime soc spec (rtGetSocSpec) first, which succeeds on a machine
// with a real driver installed. In that case the NpuArch reported by the runtime takes
// precedence over the PlatformInfo set in UT and a non-DAV_3510 platform cannot be simulated.
bool RuntimeReportsDav3510()
{
    constexpr uint32_t kNpuArchStrMaxLen = 32;
    char npuArchStr[kNpuArchStrMaxLen] = {0};
    if (rtGetSocSpec("version", "NpuArch", npuArchStr, kNpuArchStrMaxLen) != 0) {
        return false;
    }
    return std::string(npuArchStr) == "3510";
}

} // namespace

class FusedMatMulFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetDav3510Platform(); }

    void SetUp() override { SetDav3510Platform(); }
};

// Verify that all patterns can be created correctly.
TEST_F(FusedMatMulFusionPassTest, patternTest)
{
    ops::FusedMatMulFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_EQ(patterns.size(), 4);
}

// DAV_3510 fp16 matmul + relu fuses to FusedMatMul directly.
TEST_F(FusedMatMulFusionPassTest, matmulFp16ReluToFmmFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    // Non-default transpose attrs verify the attr transfer from matmul to FusedMatMul.
    // Note: the ES builder skips setting an attr equal to the IR default, so a failed
    // GetAttr after fusion means the default value (false) applies.
    param.transposeX1 = true;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeRelu), 0);

    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    EXPECT_EQ(GetFusedOpTypeAttr(fusedMatMul), kFusedOpTypeRelu);
    bool transX1 = false;
    bool transX2 = false;
    if (fusedMatMul->GetAttr("transpose_x1", transX1) != GRAPH_SUCCESS) {
        transX1 = false; // attr absent means the IR default value false
    }
    if (fusedMatMul->GetAttr("transpose_x2", transX2) != GRAPH_SUCCESS) {
        transX2 = false;
    }
    EXPECT_TRUE(transX1);
    EXPECT_FALSE(transX2);

    TensorDesc outputDesc;
    EXPECT_EQ(fusedMatMul->GetOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    EXPECT_EQ(outputDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(outputDesc.GetShape().GetDims(), param.yDims);
}

// DAV_3510 bf16 matmul + relu fuses to FusedMatMul directly.
TEST_F(FusedMatMulFusionPassTest, matmulBf16ReluToFmmFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_BF16;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeRelu), 0);
}

// DAV_3510 fp32 matmul with HF32 mode (opImplMode & 0x40) fuses to FusedMatMul.
TEST_F(FusedMatMulFusionPassTest, matmulFp32Hf32ReluToFmmFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT;
    param.enableHf32 = true;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    bool enableHf32 = false;
    EXPECT_EQ(fusedMatMul->GetAttr("enable_hf32", enableHf32), GRAPH_SUCCESS);
    EXPECT_TRUE(enableHf32);
}

// DAV_3510 fp32 batchmatmul with enable_hf32 fuses to FusedMatMul.
TEST_F(FusedMatMulFusionPassTest, batchMatmulFp32Hf32ReluToFmmFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT;
    param.isBatch = true;
    param.enableHf32 = true;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeBatchMatMulV3), 0);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    bool enableHf32 = false;
    EXPECT_EQ(fusedMatMul->GetAttr("enable_hf32", enableHf32), GRAPH_SUCCESS);
    EXPECT_TRUE(enableHf32);
}

// fp32 without HF32 mode does not fuse.
TEST_F(FusedMatMulFusionPassTest, matmulFp32WithoutHf32NotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT;
    param.enableHf32 = false;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// matmul + quant does not fuse: DAV_3510 only supports the Relu fusion mode.
TEST_F(FusedMatMulFusionPassTest, matmulQuantNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    std::shared_ptr<Graph> graph = BuildMatmulQuantGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeAscendQuant), 1);
}

// matmul + relu + quant fuses relu only, quant node is kept.
TEST_F(FusedMatMulFusionPassTest, matmulReluQuantFusesReluOnly)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    std::shared_ptr<Graph> graph = BuildMatmulReluQuantGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeAscendQuant), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeRelu), 0);

    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    EXPECT_EQ(GetFusedOpTypeAttr(fusedMatMul), kFusedOpTypeRelu);
}

// matmul with multiple outputs does not fuse.
TEST_F(FusedMatMulFusionPassTest, matmulMultipleOutputsNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    std::shared_ptr<Graph> graph = BuildMatmulMultiOutputGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeMatMulV3), 1);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeRelu), 2);
}

// matmul with 1D bias [N] fuses to FusedMatMul.
TEST_F(FusedMatMulFusionPassTest, matmulWithBiasReluFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.hasBias = true;
    param.biasDims = {256};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    GNodePtr fusedMatMul = FindNodeByType(graph, kOpTypeFusedMatMul);
    ASSERT_NE(fusedMatMul, nullptr);
    TensorDesc biasDesc;
    EXPECT_EQ(fusedMatMul->GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetShape().GetDims(), param.biasDims);
    EXPECT_EQ(biasDesc.GetDataType(), DT_FLOAT16);
}

// matmul with 2D bias [1, N] fuses to FusedMatMul.
TEST_F(FusedMatMulFusionPassTest, matmulWithBiasOneNReluFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.hasBias = true;
    param.biasDims = {1, 256};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
}

// matmul with bias [2, N] does not fuse: DAV_3510 bias only supports [N], [1, N] or empty.
TEST_F(FusedMatMulFusionPassTest, matmulWithBiasTwoNNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.hasBias = true;
    param.biasDims = {2, 256};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// matmul with bias dim mismatch does not fuse.
TEST_F(FusedMatMulFusionPassTest, matmulWithBiasDimMismatchNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.hasBias = true;
    param.biasDims = {128};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// unsupported platform (not DAV_3510) does not fuse.
TEST_F(FusedMatMulFusionPassTest, unsupportedPlatformNotFused)
{
    if (RuntimeReportsDav3510()) {
        GTEST_SKIP() << "Runtime reports real NpuArch 3510, non-DAV_3510 platform cannot be simulated.";
    }
    SetNonDav3510Platform();
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// unsupported dtype does not fuse.
TEST_F(FusedMatMulFusionPassTest, unsupportedDtypeNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_INT8;
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// BatchMatMulV3 3D x1 with 2D x2 (total batch of x2 is 1) fuses via MergeBatchAndMAxis.
TEST_F(FusedMatMulFusionPassTest, batchMatmul3d2dReluFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT;
    param.enableHf32 = true;
    param.isBatch = true;
    param.x1Dims = {50, 1, 448};
    param.x2Dims = {448, 896};
    param.yDims = {50, 1, 896};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
}

// BatchMatMulV3 dynamic 3D x1 with 2D x2 fuses: dynamic dims are checked during runtime tiling.
TEST_F(FusedMatMulFusionPassTest, batchMatmulDynamic3d2dReluFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT;
    param.enableHf32 = true;
    param.isBatch = true;
    param.x1Dims = {-1, 1, 448};
    param.x2Dims = {448, 896};
    param.yDims = {-1, 1, 896};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
}

// BatchMatMulV3 with the same batch dims (6D) fuses.
TEST_F(FusedMatMulFusionPassTest, batchMatmul6dSameBatchReluFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.isBatch = true;
    param.x1Dims = {2, 3, 4, 5, 8, 16};
    param.x2Dims = {2, 3, 4, 5, 16, 32};
    param.yDims = {2, 3, 4, 5, 8, 32};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
}

// BatchMatMulV3 with broadcast batch dims (x2 batch is neither 1 nor equal to x1) does not fuse.
// Note: when the total batch of x2 is 1 (e.g. x2 = {1, 8, 16}), the fusion is allowed via
// MergeBatchAndMAxis, so a real broadcast case here requires a non-1 and unequal x2 batch dim.
TEST_F(FusedMatMulFusionPassTest, batchMatmulBroadcastReluNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.isBatch = true;
    param.x1Dims = {2, 4, 8};
    param.x2Dims = {3, 8, 16};
    param.yDims = {2, 4, 16};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// BatchMatMulV3 with 3D x1 and 3D x2 whose total batch is 1 fuses via MergeBatchAndMAxis.
TEST_F(FusedMatMulFusionPassTest, batchMatmul3dX2BatchOneReluFusionSuccess)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.isBatch = true;
    param.x1Dims = {2, 4, 8};
    param.x2Dims = {1, 8, 16};
    param.yDims = {2, 4, 16};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 1);
}

// BatchMatMulV3 with different dim nums (2D x1, 3D x2) does not fuse.
TEST_F(FusedMatMulFusionPassTest, batchMatmul2d3dReluNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.isBatch = true;
    param.x1Dims = {4, 8};
    param.x2Dims = {2, 8, 16};
    param.yDims = {2, 4, 16};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}

// BatchMatMulV3 with transposed x1 and broadcast batch dims does not fuse.
TEST_F(FusedMatMulFusionPassTest, batchMatmulTransposedX13d2dReluNotFused)
{
    MatmulReluGraphParam param;
    param.dtype = DT_FLOAT16;
    param.isBatch = true;
    param.transposeX1 = true;
    param.x1Dims = {50, 448, 1};
    param.x2Dims = {448, 896};
    param.yDims = {50, 1, 896};
    std::shared_ptr<Graph> graph = BuildMatmulReluGraph(param);

    Status status = RunFusedMatMulFusionPass(graph);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesByType(graph, kOpTypeFusedMatMul), 0);
}
