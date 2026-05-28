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

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, patternTest)
{
    BatchMatMulToBatchMatmulV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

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

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, unsupportedPlatform910B3Fp32Fail)
{
    SetPlatformInfo910B3NoL12bt();

    auto graph = BuildBatchMatMulV2Graph("unsupportedPlatform910B3Fp32",
        {2, 256, 128}, {2, 16, 256}, {2, 128, 16}, DT_FLOAT, true, true, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16Fp32FusionSuccess)
{
    SetPlatformInfo910B3();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16Fp32FusionSuccess",
        {2400, 1024, 300}, {2400, 300, 128}, {2400, 1024, 128}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BatchMatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "BatchMatMulV3"), 1);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16MultiBatchUnalignedFp16Success)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16MultiBatchUnalignedFp16",
        {219277, 16, 15}, {219277, 15, 15}, {219277, 16, 15}, DT_FLOAT16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16Bf16FusionSuccess)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16Bf16FusionSuccess",
        {4096, 128, 9}, {4096, 9, 8}, {4096, 128, 8}, DT_BF16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16Fp32M1FusionSuccess)
{
    SetPlatformInfo910B2();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16Fp32M1FusionSuccess",
        {1500, 1, 128}, {1500, 128, 512}, {1500, 1, 512}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, unsupportedDtypeInt8Fail)
{
    SetPlatformInfo910B1();

    auto graph = BuildBatchMatMulGraph("unsupportedDtypeInt8Fail",
        {2, 16, 16}, {2, 16, 16}, {2, 16, 16}, DT_INT8, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(BatchMatMulToBatchMatmulV3FusionPassTest, l12btBf16UserLabelFusionSuccess)
{
    SetPlatformInfo910B3();

    auto graph = BuildBatchMatMulV2Graph("l12btBf16UserLabelFusionSuccess",
        {2400, 1024, 300}, {2400, 300, 128}, {2400, 1024, 128}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    BatchMatMulToBatchMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}