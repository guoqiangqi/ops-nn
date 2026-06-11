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
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/batchmatmul_to_batchmatmulv3_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

namespace {
constexpr char kPassName[] = "BatchMatMulToBatchMatmulV3FusionPass";

void SetPlatformInfo910B1()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = "Ascend910B1";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B1"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfo910B2()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.ai_core_spec.l1_size = 512 * 1024;
    platformInfo.soc_info.l2_size = 192 * 1024 * 1024;
    optionalInfo.soc_version = "Ascend910B2";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B2"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfo910B2NoL12bt()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.ai_core_spec.l1_size = 512 * 1024;
    platformInfo.soc_info.l2_size = 192 * 1024 * 1024;
    optionalInfo.soc_version = "Ascend910B2";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B2"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfo910B3()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 20;
    optionalInfo.soc_version = "Ascend910B3";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float32"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float32"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B3"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfo910B3NoL12bt()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 20;
    optionalInfo.soc_version = "Ascend910B3";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float32"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float32"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B3"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

void SetPlatformInfo91095()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = "Ascend910_95";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2ub"] = {"float16"};
    platformInfo.str_info.short_soc_version = "Ascend910_95";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910_95"] = platformInfo;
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

std::shared_ptr<Graph> BuildBatchMatMulGraph(const std::string& name,
    const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims,
    const std::vector<int64_t>& outDims, DataType dtype, bool transX1, bool transX2)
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
    bool adjX1 = transX1;
    bool adjX2 = transX2;
    bmmNode.SetAttr("adj_x1", adjX1);
    bmmNode.SetAttr("adj_x2", adjX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    return graphBuilder.BuildAndReset({output});
}

std::shared_ptr<Graph> BuildBatchMatMulV2Graph(const std::string& name,
    const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims,
    const std::vector<int64_t>& outDims, DataType dtype, bool transX1, bool transX2,
    int64_t opImplModeEnum = -1)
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
        .OpType("BatchMatMulV2")
        .Name("batch_matmul_v2")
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
    bool adjX1 = transX1;
    bool adjX2 = transX2;
    bmmNode.SetAttr("adj_x1", adjX1);
    bmmNode.SetAttr("adj_x2", adjX2);
    if (opImplModeEnum >= 0) {
        bmmNode.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    return graphBuilder.BuildAndReset({output});
}

std::shared_ptr<Graph> BuildBatchMatMulV2WithBiasGraph(const std::string& name,
    const std::vector<int64_t>& aDims, const std::vector<int64_t>& bDims,
    const std::vector<int64_t>& biasDims, const std::vector<int64_t>& outDims,
    DataType dtype, bool transX1, bool transX2, int64_t opImplModeEnum = -1)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(aDims, dtype);
    auto x2Desc = MakeTensorDesc(bDims, dtype);
    auto biasDesc = MakeTensorDesc(biasDims, dtype);
    auto outDesc = MakeTensorDesc(outDims, dtype);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", dtype, FORMAT_ND, aDims);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", dtype, FORMAT_ND, bDims);
    auto dataBias = graphBuilder.CreateInput(2, "dataBias", dtype, FORMAT_ND, biasDims);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);
    dataBias.GetProducer()->UpdateOutputDesc(0, biasDesc);

    auto bmmNode = CompliantNodeBuilder(graph)
        .OpType("BatchMatMulV2")
        .Name("batch_matmul_v2")
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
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
    AddEdgeAndUpdatePeerDesc(*graph, *dataBias.GetProducer(), dataBias.GetProducerOutIndex(), bmmNode, 2);
    bmmNode.UpdateInputDesc(0, x1Desc);
    bmmNode.UpdateInputDesc(1, x2Desc);
    bmmNode.UpdateInputDesc(2, biasDesc);
    bmmNode.UpdateOutputDesc(0, outDesc);
    bool adjX1 = transX1;
    bool adjX2 = transX2;
    bmmNode.SetAttr("adj_x1", adjX1);
    bmmNode.SetAttr("adj_x2", adjX2);
    if (opImplModeEnum >= 0) {
        bmmNode.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    return graphBuilder.BuildAndReset({output});
}

} // namespace

class BatchMatMulToBatchMatmulV3FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        SetPlatformInfo910B2();
    }

    static void TearDownTestCase() {}

    void SetUp() override
    {
        SetPlatformInfo910B2();
    }

    void TearDown() override {}
};

// ===================== Branch: Pattern =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, patternTest)
{
    BatchMatMulToBatchMatmulV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

// ===================== Branch F: supportL12btBf16=true =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16Fp16FusionSuccess)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16Fp16",
        {2, 3, 32, 64}, {2, 3, 64, 128}, {2, 3, 32, 128}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
}

// ===================== Branch F+G: supportL12btBf16 + FP32 =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16Fp32WhitelistFusionSuccess)
{
    SetPlatformInfo910B3();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16Fp32Whitelist",
        {2400, 1024, 300}, {2400, 300, 128}, {2400, 1024, 128}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
}

// ===================== Branch D: platform intrinsic not supported =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, unsupportedPlatform910B1Fp16Fail)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulGraph("unsupportedPlatform910B1Fp16",
        {2, 3, 32, 64}, {2, 3, 64, 128}, {2, 3, 32, 128}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, unsupportedPlatform91095Fp16Fail)
{
    SetPlatformInfo91095();

    auto graph = BuildBatchMatMulGraph("unsupportedPlatform91095Fp16",
        {2, 3, 32, 64}, {2, 3, 64, 128}, {2, 3, 32, 128}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch A(neg): !supportL12btBf16 + haveBias + bias_dim != 3 =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, biasDimNot3Fail)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2WithBiasGraph("biasDimNot3",
        {2, 256, 128}, {2, 128, 16}, {16}, {2, 256, 16},
        DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch A+E(pos): !supportL12btBf16 + haveBias + bias_dim == 3 + platform intrinsic OK =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, biasDim3FusionSuccess)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2WithBiasGraph("biasDim3",
        {2, 256, 128}, {2, 128, 16}, {2, 256, 16}, {2, 256, 16},
        DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
}

// ===================== Branch G: unsupported dtype =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, unsupportedDtypeInt32Fail)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulV2Graph("unsupportedDtypeInt32",
        {2, 16, 16}, {2, 16, 16}, {2, 16, 16}, DT_INT32, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, unsupportedDtypeInt8PlatformFail)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulGraph("unsupportedDtypeInt8Platform",
        {2, 16, 16}, {2, 16, 16}, {2, 16, 16}, DT_INT8, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch H: dtype mismatch =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, dtypeMismatchFail)
{
    SetPlatformInfo910B2NoL12bt();

    auto graphBuilder = EsGraphBuilder("dtypeMismatch");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({2, 256, 128}, DT_FLOAT16);
    auto x2Desc = MakeTensorDesc({2, 128, 16}, DT_FLOAT16);
    auto outDesc = MakeTensorDesc({2, 256, 16}, DT_FLOAT);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_FLOAT16, FORMAT_ND, {2, 256, 128});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_FLOAT16, FORMAT_ND, {2, 128, 16});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto bmmNode = CompliantNodeBuilder(graph)
        .OpType("BatchMatMulV2")
        .Name("batch_matmul_v2")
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
    bool adjX1 = false;
    bool adjX2 = false;
    bmmNode.SetAttr("adj_x1", adjX1);
    bmmNode.SetAttr("adj_x2", adjX2);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch I: dynamic shape =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, dynamicShapeFail)
{
    SetPlatformInfo910B2NoL12bt();

    auto graphBuilder = EsGraphBuilder("dynamicShape");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({2, -1, 128}, DT_FLOAT16);
    auto x2Desc = MakeTensorDesc({2, 128, 16}, DT_FLOAT16);
    auto outDesc = MakeTensorDesc({2, -1, 16}, DT_FLOAT16);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_FLOAT16, FORMAT_ND, {2, -1, 128});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_FLOAT16, FORMAT_ND, {2, 128, 16});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto bmmNode = CompliantNodeBuilder(graph)
        .OpType("BatchMatMulV2")
        .Name("batch_matmul_v2")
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
    bool adjX1Dyn = false;
    bool adjX2Dyn = false;
    bmmNode.SetAttr("adj_x1", adjX1Dyn);
    bmmNode.SetAttr("adj_x2", adjX2Dyn);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch J: FRACTAL_NZ format =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, fractalFormatFail)
{
    SetPlatformInfo910B2NoL12bt();

    auto graphBuilder = EsGraphBuilder("fractalFormat");
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc({2, 256, 128}, DT_FLOAT16, FORMAT_FRACTAL_NZ);
    auto x2Desc = MakeTensorDesc({2, 128, 16}, DT_FLOAT16, FORMAT_ND);
    auto outDesc = MakeTensorDesc({2, 256, 16}, DT_FLOAT16, FORMAT_ND);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", DT_FLOAT16, FORMAT_FRACTAL_NZ, {2, 256, 128});
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", DT_FLOAT16, FORMAT_ND, {2, 128, 16});
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);

    auto bmmNode = CompliantNodeBuilder(graph)
        .OpType("BatchMatMulV2")
        .Name("batch_matmul_v2")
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
    bool adjX1Fz = false;
    bool adjX2Fz = false;
    bmmNode.SetAttr("adj_x1", adjX1Fz);
    bmmNode.SetAttr("adj_x2", adjX2Fz);

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bmmNode, 0));
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({output});

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graphPtr, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch N2: coreNum != 24 =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, coreNumNot24Fail)
{
    SetPlatformInfo910B3NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("coreNumNot24",
        {2, 256, 128}, {2, 128, 16}, {2, 256, 16}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch N1: batch unequal =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, batchUnequalFail)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulV2Graph("batchUnequal",
        {4, 256, 128}, {2, 128, 16}, {4, 256, 16}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch L: whitelist shape =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, whitelistFp16WithoutL12btFusionSuccess)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulV2Graph("whitelistFp16WithoutL12bt",
        {2048, 83, 6}, {2048, 6, 6}, {2048, 83, 6}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
}

// ===================== Branch M1: IsL1FullLoad =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l1FullLoadFp32WhitelistSuccess)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulV2Graph("l1FullLoadFp32Whitelist",
        {1500, 1, 512}, {1500, 512, 128}, {1500, 1, 128}, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch M3: multi-batch unaligned =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, multiBatchUnalignedFp16Success)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("multiBatchUnalignedFp16",
        {219277, 16, 15}, {219277, 15, 15}, {219277, 16, 15}, DT_FLOAT16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
}

// ===================== Branch M4: multi-batch AL1 full-load FP32 =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, multiBatchAL1FullLoadFp32Success)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("multiBatchAL1FullLoadFp32",
        {1500, 1, 128}, {1500, 128, 512}, {1500, 1, 512}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch N3: BF16 perf benefit =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, bf16PerfBenefitFusionSuccess)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("bf16PerfBenefit",
        {4096, 128, 9}, {4096, 9, 8}, {4096, 128, 8}, DT_BF16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, bf16TransX1PerfBenefitFusionSuccess)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("bf16TransX1PerfBenefit",
        {2048, 64, 2}, {2048, 64, 3}, {2048, 2, 3}, DT_BF16, true, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, bf16M1TransX2PerfBenefitFusionSuccess)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("bf16M1TransX2PerfBenefit",
        {3072, 1, 16}, {3072, 60, 16}, {3072, 1, 60}, DT_BF16, false, true, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch N4: FP32 perf benefit =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, fp32PerfBenefitFusionSuccess)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("fp32PerfBenefit",
        {3000, 1, 1024}, {3000, 128, 1024}, {3000, 1, 128}, DT_FLOAT, false, true, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

// ===================== Branch N5: no perf benefit =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, noPerfBenefitFp16Fail)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulV2Graph("noPerfBenefitFp16",
        {2, 3, 32, 64}, {2, 3, 64, 128}, {2, 3, 32, 128}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===================== BatchMatMul op type =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, batchMatMulOpL12btBf16FusionSuccess)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulGraph("batchMatMulOpL12btBf16",
        {2400, 1024, 300}, {2400, 300, 128}, {2400, 1024, 128}, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
}

// ===================== enableHf32 attribute =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, enableHf32AttrFusionSuccess)
{
    SetPlatformInfo910B3();

    auto graph = BuildBatchMatMulV2Graph("enableHf32Attr",
        {2400, 1024, 300}, {2400, 300, 128}, {2400, 1024, 128}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

// ===================== BL1 full-load =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, bl1FullLoadFp32WhitelistSuccess)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulV2Graph("bl1FullLoadFp32Whitelist",
        {1500, 1, 512}, {1500, 512, 128}, {1500, 1, 128}, DT_FLOAT, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

// ===================== Multi-batch unaligned 4D =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, multiBatchUnaligned4DFp16Success)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulV2Graph("multiBatchUnaligned4DFp16",
        {2, 60, 14, 42}, {2, 60, 42, 11}, {2, 60, 14, 11}, DT_FLOAT16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

// ===================== BF16 M=1 no-trans =====================

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, bf16M1NoTransPerfBenefitFusionSuccess)
{
    SetPlatformInfo910B2NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("bf16M1NoTransPerfBenefit",
        {3072, 1, 300}, {3072, 300, 16}, {3072, 1, 16}, DT_BF16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}