/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/matmul_unsqueeze_squeeze_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

namespace {

constexpr char kPassName[] = "MatMulUnsqueezeSqueezeFusionPass";

void SetPlatformInfo(const std::string& socVersion, const std::string& shortSocVersion)
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = socVersion;
    platformInfo.str_info.short_soc_version = shortSocVersion;
    PlatformInfoManager::Instance().platform_info_map_[socVersion] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfoWithL0c2out(const std::string& socVersion, const std::string& shortSocVersion)
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = socVersion;
    platformInfo.str_info.short_soc_version = shortSocVersion;
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    PlatformInfoManager::Instance().platform_info_map_[socVersion] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

TensorDesc MakeTensorDesc(const std::vector<int64_t>& dims, DataType dtype, Format format = FORMAT_ND)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginFormat(format);
    desc.SetOriginShape(Shape(dims));
    return desc;
}

int CountNodes(const std::shared_ptr<Graph>& graph, const char* nodeType)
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

std::shared_ptr<Graph> BuildMatMulGraph(const std::string& name, const std::vector<int64_t>& aDims,
                                        const std::vector<int64_t>& bDims, const std::vector<int64_t>& outDims,
                                        DataType dtype, bool transX1 = false, bool transX2 = false)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(aDims, dtype);
    auto x2Desc = MakeTensorDesc(bDims, dtype);
    auto outDesc = MakeTensorDesc(outDims, dtype);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", dtype, FORMAT_ND, bDims);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto matMulNode = CompliantNodeBuilder(graph)
                          .OpType("MatMul")
                          .Name("matmul")
                          .IrDefInputs({
                              {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          })
                          .IrDefOutputs({
                              {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                          })
                          .IrDefAttrs({
                              {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                              {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                          })
                          .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulNode, 1);
    matMulNode.UpdateInputDesc(0, x1Desc);
    matMulNode.UpdateInputDesc(1, x2Desc);
    matMulNode.UpdateOutputDesc(0, outDesc);
    matMulNode.SetAttr("transpose_x1", transX1);
    matMulNode.SetAttr("transpose_x2", transX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulNode, 0));
    std::vector<EsTensorHolder> outputs = {output};
    return graphBuilder.BuildAndReset(outputs);
}

std::shared_ptr<Graph> BuildBatchMatMulGraph(const std::string& name, const std::vector<int64_t>& aDims,
                                             const std::vector<int64_t>& bDims, const std::vector<int64_t>& outDims,
                                             DataType dtype, bool adjX1 = false, bool adjX2 = false)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(aDims, dtype);
    auto x2Desc = MakeTensorDesc(bDims, dtype);
    auto outDesc = MakeTensorDesc(outDims, dtype);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", dtype, FORMAT_ND, bDims);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto bmmNode = CompliantNodeBuilder(graph)
                       .OpType("BatchMatMul")
                       .Name("batch_matmul")
                       .IrDefInputs({
                           {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                           {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                       })
                       .IrDefOutputs({
                           {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                       })
                       .IrDefAttrs({
                           {"adj_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                           {"adj_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                       })
                       .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), bmmNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), bmmNode, 1);
    bmmNode.UpdateInputDesc(0, x1Desc);
    bmmNode.UpdateInputDesc(1, x2Desc);
    bmmNode.UpdateOutputDesc(0, outDesc);
    bmmNode.SetAttr("adj_x1", adjX1);
    bmmNode.SetAttr("adj_x2", adjX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    std::vector<EsTensorHolder> outputs = {output};
    return graphBuilder.BuildAndReset(outputs);
}

std::shared_ptr<Graph> BuildMatMulWithDequantGraph(const std::string& name, const std::vector<int64_t>& aDims,
                                                   const std::vector<int64_t>& bDims,
                                                   const std::vector<int64_t>& outDims, DataType dtype)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(aDims, dtype);
    auto x2Desc = MakeTensorDesc(bDims, dtype);
    auto outDesc = MakeTensorDesc(outDims, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", dtype, FORMAT_ND, bDims);
    auto deqScale = graphBuilder.CreateInput(2, "deqScale", DT_FLOAT16, FORMAT_ND, {1});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);
    auto deqScaleDesc = MakeTensorDesc({1}, DT_FLOAT16);
    deqScale.GetProducer()->UpdateOutputDesc(0, deqScaleDesc);

    auto matmulOutDesc = MakeTensorDesc(outDims, dtype);
    auto matMulNode = CompliantNodeBuilder(graph)
                          .OpType("BatchMatMul")
                          .Name("batch_matmul")
                          .IrDefInputs({
                              {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          })
                          .IrDefOutputs({
                              {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                          })
                          .IrDefAttrs({
                              {"adj_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                              {"adj_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                          })
                          .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulNode, 1);
    matMulNode.UpdateInputDesc(0, x1Desc);
    matMulNode.UpdateInputDesc(1, x2Desc);
    matMulNode.UpdateOutputDesc(0, matmulOutDesc);
    bool adjX1 = false;
    bool adjX2 = false;
    matMulNode.SetAttr("adj_x1", adjX1);
    matMulNode.SetAttr("adj_x2", adjX2);

    auto deqNode = CompliantNodeBuilder(graph)
                       .OpType("AscendDequant")
                       .Name("dequant")
                       .IrDefInputs({
                           {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                           {"deq_scale", CompliantNodeBuilder::kEsIrInputRequired, ""},
                       })
                       .IrDefOutputs({
                           {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                       })
                       .IrDefAttrs({
                           {"sqrt_mode", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
                           {"relu_flag", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
                           {"dtype", CompliantNodeBuilder::kEsAttrOptional, "Int",
                            CreateFrom(static_cast<int64_t>(DT_FLOAT16))},
                       })
                       .Build();
    AddEdgeAndUpdatePeerDesc(*graph, matMulNode, 0, deqNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *deqScale.GetProducer(), deqScale.GetProducerOutIndex(), deqNode, 1);
    deqNode.UpdateOutputDesc(0, outDesc);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(deqNode, 0));
    std::vector<EsTensorHolder> outputs = {output};
    return graphBuilder.BuildAndReset(outputs);
}

std::shared_ptr<Graph> BuildMatMulV2WithDequantGraph(const std::string& name, const std::vector<int64_t>& aDims,
                                                     const std::vector<int64_t>& bDims,
                                                     const std::vector<int64_t>& outDims, DataType dtype,
                                                     bool hasBias, bool hasOffsetW)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(aDims, dtype);
    auto x2Desc = MakeTensorDesc(bDims, dtype);
    auto outDesc = MakeTensorDesc(outDims, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", dtype, FORMAT_ND, bDims);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    int64_t inputIdx = 2;
    EsTensorHolder biasInput;
    EsTensorHolder offsetWInput;
    if (hasBias) {
        auto biasDims = std::vector<int64_t>{outDims.back()};
        biasInput = graphBuilder.CreateInput(inputIdx, "bias", dtype, FORMAT_ND, biasDims);
        auto biasDesc = MakeTensorDesc(biasDims, dtype);
        biasInput.GetProducer()->UpdateOutputDesc(0, biasDesc);
        inputIdx++;
    }
    if (hasOffsetW) {
        auto offsetWDims = std::vector<int64_t>{1};
        offsetWInput = graphBuilder.CreateInput(inputIdx, "offset_w", DT_INT8, FORMAT_ND, offsetWDims);
        auto offsetWDesc = MakeTensorDesc(offsetWDims, DT_INT8);
        offsetWInput.GetProducer()->UpdateOutputDesc(0, offsetWDesc);
        inputIdx++;
    }
    auto deqScale = graphBuilder.CreateInput(inputIdx, "deqScale", DT_FLOAT16, FORMAT_ND, {1});
    auto deqScaleDesc = MakeTensorDesc({1}, DT_FLOAT16);
    deqScale.GetProducer()->UpdateOutputDesc(0, deqScaleDesc);

    auto matmulOutDesc = MakeTensorDesc(outDims, dtype);
    auto matMulV2Node = CompliantNodeBuilder(graph)
                            .OpType("MatMulV2")
                            .Name("matmulv2")
                            .IrDefInputs({
                                {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
                                {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""},
                            })
                            .IrDefOutputs({
                                {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                            })
                            .IrDefAttrs({
                                {"transpose_x1", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                                {"transpose_x2", CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                                {"offset_x", CompliantNodeBuilder::kEsAttrOptional, "Int", CreateFrom(int64_t(0))},
                            })
                            .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulV2Node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulV2Node, 1);
    matMulV2Node.UpdateInputDesc(0, x1Desc);
    matMulV2Node.UpdateInputDesc(1, x2Desc);
    if (hasBias) {
        AddEdgeAndUpdatePeerDesc(*graph, *biasInput.GetProducer(), biasInput.GetProducerOutIndex(), matMulV2Node, 2);
        auto biasDesc = MakeTensorDesc({outDims.back()}, dtype);
        matMulV2Node.UpdateInputDesc(2, biasDesc);
    }
    if (hasOffsetW) {
        AddEdgeAndUpdatePeerDesc(*graph, *offsetWInput.GetProducer(), offsetWInput.GetProducerOutIndex(), matMulV2Node,
                                 3);
        auto offsetWDesc = MakeTensorDesc({1}, DT_INT8);
        matMulV2Node.UpdateInputDesc(3, offsetWDesc);
    }
    matMulV2Node.UpdateOutputDesc(0, matmulOutDesc);
    bool transX1 = false;
    bool transX2 = false;
    matMulV2Node.SetAttr("transpose_x1", transX1);
    matMulV2Node.SetAttr("transpose_x2", transX2);

    auto deqNode = CompliantNodeBuilder(graph)
                       .OpType("AscendDequant")
                       .Name("dequant")
                       .IrDefInputs({
                           {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                           {"deq_scale", CompliantNodeBuilder::kEsIrInputRequired, ""},
                       })
                       .IrDefOutputs({
                           {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
                       })
                       .IrDefAttrs({
                           {"sqrt_mode", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
                           {"relu_flag", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
                           {"dtype", CompliantNodeBuilder::kEsAttrOptional, "Int",
                            CreateFrom(static_cast<int64_t>(DT_FLOAT16))},
                       })
                       .Build();
    AddEdgeAndUpdatePeerDesc(*graph, matMulV2Node, 0, deqNode, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *deqScale.GetProducer(), deqScale.GetProducerOutIndex(), deqNode, 1);
    deqNode.UpdateOutputDesc(0, outDesc);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(deqNode, 0));
    std::vector<EsTensorHolder> outputs = {output};
    return graphBuilder.BuildAndReset(outputs);
}

} // namespace

class MatMulUnsqueezeSqueezeFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        SetPlatformInfo("Ascend910B1", "Ascend910B");
    }

    static void TearDownTestCase() {}

    void SetUp() override
    {
        SetPlatformInfo("Ascend910B1", "Ascend910B");
    }

    void TearDown() override {}
};

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, patternTest)
{
    MatMulUnsqueezeSqueezeFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMul1dX1Fp16FusionSuccess)
{
    auto graph = BuildMatMulGraph("matMul1dX1Fp16", {-1}, {-1, -1}, {-1}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMul1dX2Fp16FusionSuccess)
{
    auto graph = BuildMatMulGraph("matMul1dX2Fp16", {-1, -1}, {-1}, {-1}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, batchMatMul1dX1Fp16FusionSuccess)
{
    auto graph = BuildBatchMatMulGraph("batchMatMul1dX1Fp16", {-1}, {-1, -1, -1}, {-1, -1}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulBoth1dFp16FusionSuccess)
{
    auto graph = BuildMatMulGraph("matMulBoth1dFp16", {16}, {16}, {16}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_GE(CountNodes(graph, "Unsqueeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMul2dBothFp16NotChangedFail)
{
    auto graph = BuildMatMulGraph("matMul2dBothFp16", {-1, -1}, {-1, -1}, {-1, -1}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMul1dX1StaticShapeFusionSuccess)
{
    auto graph = BuildMatMulGraph("matMul1dX1Static", {16}, {16, 16}, {16}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, batchMatMul1dX1StaticShapeFusionSuccess)
{
    auto graph = BuildBatchMatMulGraph("batchMatMul1dX1Static", {16}, {8, 16, 16}, {8, 16}, DT_FLOAT16);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulWithDequantFusionSuccess)
{
    auto graph = BuildMatMulWithDequantGraph("matMulWithDequant", {1536}, {1536, 1000}, {1000}, DT_INT8);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulWithDequantNoL0c2outKeepDequantSuccess)
{
    auto graph = BuildMatMulWithDequantGraph("matMulWithDequantNoL0c2out", {1536}, {1536, 1000}, {1000}, DT_INT8);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
    EXPECT_EQ(CountNodes(graph, "AscendDequant"), 1);
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulWithDequantL0c2outFusionSuccess)
{
    SetPlatformInfoWithL0c2out("Ascend950", "Ascend950");

    auto graph = BuildMatMulWithDequantGraph("matMulWithDequantL0c2out", {1536}, {1536, 1000}, {1000}, DT_INT8);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
    EXPECT_EQ(CountNodes(graph, "AscendDequant"), 1);

    SetPlatformInfo("Ascend910B1", "Ascend910B");
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulBoth1dWithDequantL0c2outFusionSuccess)
{
    SetPlatformInfoWithL0c2out("Ascend950", "Ascend950");

    auto graph = BuildMatMulWithDequantGraph("matMulBoth1dDequantL0c2out", {16}, {16}, {16}, DT_INT8);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 2);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 0);
    EXPECT_EQ(CountNodes(graph, "AscendDequant"), 1);

    SetPlatformInfo("Ascend910B1", "Ascend910B");
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulV2WithBiasDequantFusionSuccess)
{
    SetPlatformInfoWithL0c2out("Ascend950", "Ascend950");

    auto graph = BuildMatMulV2WithDequantGraph("matMulV2BiasDequant", {1536}, {1536, 1000}, {1000}, DT_INT8,
                                               true, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
    EXPECT_EQ(CountNodes(graph, "AscendDequant"), 1);

    SetPlatformInfo("Ascend910B1", "Ascend910B");
}

TEST_F(MatMulUnsqueezeSqueezeFusionPassTest, matMulV2WithOffsetWDequantFusionSuccess)
{
    SetPlatformInfoWithL0c2out("Ascend950", "Ascend950");

    auto graph = BuildMatMulV2WithDequantGraph("matMulV2OffsetWDequant", {1536}, {1536, 1000}, {1000}, DT_INT8,
                                               false, true);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulUnsqueezeSqueezeFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Unsqueeze"), 1);
    EXPECT_EQ(CountNodes(graph, "Squeeze"), 1);
    EXPECT_EQ(CountNodes(graph, "AscendDequant"), 1);

    SetPlatformInfo("Ascend910B1", "Ascend910B");
}
