/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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
#include "es_nn_ops.h"
#define private public
#include "platform/platform_info.h"
#undef private
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/z_z_matmul_t_qbmmv3_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

namespace {

constexpr char kPassName[] = "ZZMatMulTOQBMMV3FusionPass";
constexpr int64_t kV3ScaleIdx = 2;
constexpr int64_t kV3BiasIdx = 4;

void SetPlatformInfo950()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.ai_core_spec.l1_size = 512 * 1024;
    platformInfo.soc_info.l2_size = 192 * 1024 * 1024;
    optionalInfo.soc_version = "Ascend950";
    platformInfo.str_info.short_soc_version = "Ascend950";
    PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfo910B()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = "Ascend910B1";
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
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

bool FindFirstNodeByOpType(const std::shared_ptr<Graph>& graph, const char* opType, GNode& outNode)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == opType) {
            outNode = node;
            return true;
        }
    }
    return false;
}

bool IsBatchOp(const char* opType)
{
    return strcmp(opType, "BatchMatMul") == 0 || strcmp(opType, "BatchMatMulV2") == 0 ||
           strcmp(opType, "BatchMatMulV3") == 0;
}

bool IsV2OrV3Op(const char* opType)
{
    return strcmp(opType, "MatMulV2") == 0 || strcmp(opType, "BatchMatMulV2") == 0 ||
           strcmp(opType, "MatMulV3") == 0 || strcmp(opType, "BatchMatMulV3") == 0;
}

std::shared_ptr<Graph> BuildMatMulLikeGraph(const std::string& name, const char* opType,
                                             const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims,
                                             const std::vector<int64_t>& outDims, DataType x1Dtype, DataType x2Dtype,
                                             DataType outDtype, bool transX1, bool transX2,
                                             const std::vector<int64_t>& biasDims = {})
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(aDims, x1Dtype);
    auto x2Desc = MakeTensorDesc(bDims, x2Dtype);
    auto outDesc = MakeTensorDesc(outDims, outDtype);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", x1Dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", x2Dtype, FORMAT_ND, bDims);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    bool hasBias = !biasDims.empty();
    EsTensorHolder dataBias = nullptr;
    if (hasBias) {
        auto biasDesc = MakeTensorDesc(biasDims, outDtype);
        dataBias = graphBuilder.CreateInput(2, "dataBias", outDtype, FORMAT_ND, biasDims);
        dataBias.GetProducer()->UpdateOutputDesc(0, biasDesc);
    }

    bool isBatch = IsBatchOp(opType);
    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";

    std::vector<CompliantNodeBuilder::IrInputDef> irInputs = {
        {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
    };
    if (hasBias) {
        irInputs.push_back({"bias", CompliantNodeBuilder::kEsIrInputOptional, ""});
    }
    if (IsV2OrV3Op(opType) && !hasBias) {
        irInputs.push_back({"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""});
    }

    auto node = CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(name.c_str())
                    .IrDefInputs(irInputs)
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({
                        {transAttr1, CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                        {transAttr2, CompliantNodeBuilder::kEsAttrRequired, "Bool", CreateFrom(false)},
                    })
                    .Build();

    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), node, 1);
    node.UpdateInputDesc(0, x1Desc);
    node.UpdateInputDesc(1, x2Desc);
    if (hasBias) {
        AddEdgeAndUpdatePeerDesc(*graph, *dataBias.GetProducer(), dataBias.GetProducerOutIndex(), node, 2);
        TensorDesc biasDesc = MakeTensorDesc(biasDims, outDtype);
        node.UpdateInputDesc(2, biasDesc);
    }
    node.UpdateOutputDesc(0, outDesc);
    node.SetAttr(transAttr1, transX1);
    node.SetAttr(transAttr2, transX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    return graphBuilder.BuildAndReset({output});
}

struct QbmmV3AttrExpect {
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t dtype = 0;
    int64_t groupSize = 0;
};

void CheckFusedQbmmV3Node(const QbmmV3AttrExpect& expect, const std::shared_ptr<Graph>& graph)
{
    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));

    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t dtype = 0;
    int64_t groupSize = 0;
    qbmmV3Node.GetAttr("transpose_x1", transposeX1);
    qbmmV3Node.GetAttr("transpose_x2", transposeX2);
    qbmmV3Node.GetAttr("dtype", dtype);
    qbmmV3Node.GetAttr("group_size", groupSize);
    EXPECT_EQ(transposeX1, expect.transposeX1);
    EXPECT_EQ(transposeX2, expect.transposeX2);
    EXPECT_EQ(dtype, expect.dtype);
    EXPECT_EQ(groupSize, expect.groupSize);
}

void CheckInputDtype(const std::shared_ptr<Graph>& graph, size_t inputIdx, DataType expectedDtype)
{
    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));
    TensorDesc desc;
    ASSERT_EQ(qbmmV3Node.GetInputDesc(inputIdx, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), expectedDtype);
}

void CheckOutputDtype(const std::shared_ptr<Graph>& graph, DataType expectedDtype)
{
    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));
    TensorDesc desc;
    ASSERT_EQ(qbmmV3Node.GetOutputDesc(0, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), expectedDtype);
}

void CheckInputShape(const std::shared_ptr<Graph>& graph, size_t inputIdx, const std::vector<int64_t>& expectedDims)
{
    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));
    TensorDesc desc;
    ASSERT_EQ(qbmmV3Node.GetInputDesc(inputIdx, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetShape().GetDims(), expectedDims);
}

void CheckOutputShape(const std::shared_ptr<Graph>& graph, const std::vector<int64_t>& expectedDims)
{
    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));
    TensorDesc desc;
    ASSERT_EQ(qbmmV3Node.GetOutputDesc(0, desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetShape().GetDims(), expectedDims);
}

} // namespace

class ZZMatMulTOQBMMV3FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    { SetPlatformInfo950(); }

    static void TearDownTestCase() {}

    void SetUp() override
    { SetPlatformInfo950(); }

    void TearDown() override {}
};

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, patternTest)
{
    ZZMatMulTOQBMMV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, matMulHif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulHif8FusionSuccess", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_HIFLOAT8,
                                      DT_HIFLOAT8, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckInputDtype(graph, 0, DT_HIFLOAT8);
    CheckInputDtype(graph, 1, DT_HIFLOAT8);
    CheckOutputDtype(graph, DT_FLOAT);
    CheckInputShape(graph, 0, {16, 16});
    CheckInputShape(graph, 1, {16, 16});
    CheckOutputShape(graph, {16, 16});
    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, matMulTransposeHif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulTransposeHif8FusionSuccess", "MatMul", {16, 32}, {16, 16}, {16, 16},
                                      DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, true, true);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({true, true, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, matMulV2Hif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulV2Hif8FusionSuccess", "MatMulV2", {16, 16}, {16, 16}, {16, 16},
                                      DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, matMulV2Hif8WithBiasFusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulV2Hif8WithBiasFusionSuccess", "MatMulV2", {16, 16}, {16, 16}, {16, 16},
                                      DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, false, {16});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));
    TensorDesc biasDesc;
    ASSERT_EQ(qbmmV3Node.GetInputDesc(kV3BiasIdx, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_FLOAT);
    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, matMulV3Hif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("matMulV3Hif8FusionSuccess", "MatMulV3", {16, 16}, {16, 16}, {16, 16},
                                      DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, batchMatMulHif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulHif8FusionSuccess", "BatchMatMul", {2, 16, 16}, {2, 16, 16},
                                      {2, 16, 16}, DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, true);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({false, true, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, batchMatMulV2Hif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV2Hif8FusionSuccess", "BatchMatMulV2", {2, 16, 16}, {2, 16, 16},
                                      {2, 16, 16}, DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, true, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({true, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, batchMatMulV3Hif8FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV3Hif8FusionSuccess", "BatchMatMulV3", {2, 16, 16}, {2, 16, 16},
                                      {2, 16, 16}, DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, batchMatMulV3Hif8WithBiasFusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("batchMatMulV3Hif8WithBiasFusionSuccess", "BatchMatMulV3", {2, 16, 16},
                                      {2, 16, 16}, {2, 16, 16}, DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, false, {16});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    GNode qbmmV3Node;
    ASSERT_TRUE(FindFirstNodeByOpType(graph, "QuantBatchMatmulV3", qbmmV3Node));
    TensorDesc biasDesc;
    ASSERT_EQ(qbmmV3Node.GetInputDesc(kV3BiasIdx, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_FLOAT);
    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, ascend950Int8ToInt32FusionSuccess)
{
    auto graph = BuildMatMulLikeGraph("ascend950Int8ToInt32FusionSuccess", "MatMul", {16, 16}, {16, 16}, {16, 16},
                                      DT_INT8, DT_INT8, DT_INT32, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckInputDtype(graph, 0, DT_INT8);
    CheckInputDtype(graph, 1, DT_INT8);
    CheckOutputDtype(graph, DT_INT32);
    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_INT32), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, ascend950Fp16NotHif8Fail)
{
    auto graph = BuildMatMulLikeGraph("ascend950Fp16NotHif8Fail", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_FLOAT16,
                                      DT_FLOAT16, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, non950PlatformFp16Fail)
{
    SetPlatformInfo910B();

    auto graph = BuildMatMulLikeGraph("non950PlatformFp16Fail", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_FLOAT16,
                                      DT_FLOAT16, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, non950PlatformHif8FusionSuccess)
{
    SetPlatformInfo910B();

    auto graph = BuildMatMulLikeGraph("non950PlatformHif8FusionSuccess", "MatMul", {16, 16}, {16, 16}, {16, 16},
                                      DT_HIFLOAT8, DT_HIFLOAT8, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "QuantBatchMatmulV3"), 1);

    CheckFusedQbmmV3Node({false, false, static_cast<int64_t>(DT_FLOAT), 0}, graph);
}

TEST_F(ZZMatMulTOQBMMV3FusionPassTest, non950PlatformInt8Fail)
{
    SetPlatformInfo910B();

    auto graph = BuildMatMulLikeGraph("non950PlatformInt8Fail", "MatMul", {16, 16}, {16, 16}, {16, 16}, DT_INT8,
                                      DT_INT8, DT_INT32, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    ZZMatMulTOQBMMV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}
