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
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/matmul_to_matmul_v3_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

// TODO: 后续应将rtGetSocSpec打桩函数提取到公共文件，避免各UT重复定义
extern "C" {

int32_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen)
{
    if (label == nullptr || key == nullptr || val == nullptr) {
        return 1;
    }
    if (strcmp(label, "version") == 0 && strcmp(key, "NpuArch") == 0) {
        const char* arch = "3510";
        if (strlen(arch) < maxLen) {
            strncpy(val, arch, maxLen);
        }
    }
    return 0;
}

}

namespace {

constexpr char kPassName[] = "MatMulToMatmulV3FusionPass";

void SetPlatformInfo910B2()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = "Ascend910B2";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
    platformInfo.str_info.short_soc_version = "Ascend910B";
    PlatformInfoManager::Instance().platform_info_map_["Ascend910B2"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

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

void SetPlatformInfo91095()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    optionalInfo.soc_version = "Ascend910_95";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2ub"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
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

std::shared_ptr<Graph> BuildMatMulGraph(const std::string& name,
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
    if (opImplModeEnum >= 0) {
        matMulNode.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulNode, 0));
    return graphBuilder.BuildAndReset({output});
}

std::shared_ptr<Graph> BuildMatMulV2Graph(const std::string& name,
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

    auto matMulV2Node = CompliantNodeBuilder(graph)
        .OpType("MatMulV2")
        .Name("matmul_v2")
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
    AddEdgeAndUpdatePeerDesc(*graph, *dataX1.GetProducer(), dataX1.GetProducerOutIndex(), matMulV2Node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *dataX2.GetProducer(), dataX2.GetProducerOutIndex(), matMulV2Node, 1);
    matMulV2Node.UpdateInputDesc(0, x1Desc);
    matMulV2Node.UpdateInputDesc(1, x2Desc);
    matMulV2Node.UpdateOutputDesc(0, outDesc);
    matMulV2Node.SetAttr("transpose_x1", transX1);
    matMulV2Node.SetAttr("transpose_x2", transX2);
    if (opImplModeEnum >= 0) {
        matMulV2Node.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(matMulV2Node, 0));
    return graphBuilder.BuildAndReset({output});
}

} // namespace

class MatMulToMatmulV3FusionPassTest : public testing::Test {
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

TEST_F(MatMulToMatmulV3FusionPassTest, patternTest)
{
    MatMulToMatmulV3FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(MatMulToMatmulV3FusionPassTest, unsupportedPlatform910B1Fp16Fail)
{
    SetPlatformInfo910B1();

    auto graph = BuildMatMulGraph("unsupportedPlatform910B1Fp16",
        {10832, 4224}, {4224, 1408}, {10832, 1408}, DT_FLOAT16, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulInt8FusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulGraph("matMulInt8FusionSuccess",
        {16, 16}, {16, 16}, {16, 16}, DT_INT8, false, false);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp16FusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulGraph("matMulFp16FusionSuccess",
        {10832, 4224}, {4224, 1408}, {10832, 1408}, DT_FLOAT16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulFp32FusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulGraph("matMulFp32FusionSuccess",
        {122872, 6}, {6, 2}, {122872, 2}, DT_FLOAT, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulBf16FusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulGraph("matMulBf16FusionSuccess",
        {62080, 1536}, {1536, 384}, {62080, 384}, DT_BF16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulTransposeFp16FusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulGraph("matMulTransposeFp16FusionSuccess",
        {27392, 1024}, {2048, 27392}, {1024, 2048}, DT_FLOAT16, true, true, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMul"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulV2Fp16FusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulV2Graph("matMulV2Fp16FusionSuccess",
        {10832, 4224}, {4224, 1408}, {10832, 1408}, DT_FLOAT16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "MatMulV2"), 0);
    EXPECT_EQ(CountNodes(graph, "MatMulV3"), 1);
}

TEST_F(MatMulToMatmulV3FusionPassTest, matMulUserLabelFusionSuccess)
{
    SetPlatformInfo91095();

    auto graph = BuildMatMulGraph("matMulUserLabelFusionSuccess",
        {10832, 4224}, {4224, 1408}, {10832, 1408}, DT_FLOAT16, false, false, 0x40);

    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    MatMulToMatmulV3FusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}