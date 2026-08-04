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
#include "../../../op_graph/fusion_pass/einsum_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;
using namespace ops;

namespace {

constexpr char kPassName[] = "EinsumPass";

void SetPlatformInfo950()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 24;
    platformInfo.ai_core_spec.l1_size = 512 * 1024;
    platformInfo.soc_info.l2_size = 192 * 1024 * 1024;
    optionalInfo.soc_version = "Ascend950";
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_nd2nz"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
    platformInfo.str_info.short_soc_version = "Ascend950";
    PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

TensorDesc MakeTensorDesc(const std::vector<int64_t>& dims, DataType dtype, Format format = FORMAT_ND)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginFormat(format);
    desc.SetOriginShape(Shape(dims));
    return desc;
}

int CountNodes(const std::shared_ptr<Graph>& graph, const std::string& nodeType)
{
    int count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type.GetString() == nodeType) {
            count++;
        }
    }
    return count;
}

std::shared_ptr<Graph> BuildEinsumGraph(const std::string& name, const std::string& equation, size_t inputNum,
                                        const std::vector<std::vector<int64_t>>& inputDims,
                                        const std::vector<int64_t>& outDims, DataType dtype)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    std::vector<EsTensorHolder> inputs;
    for (size_t i = 0; i < inputNum; ++i) {
        auto desc = MakeTensorDesc(inputDims[i], dtype);
        auto input = graphBuilder.CreateInput(static_cast<int64_t>(i), ("x" + std::to_string(i)).c_str(), dtype,
                                              FORMAT_ND, inputDims[i]);
        input.GetProducer()->UpdateOutputDesc(0, desc);
        inputs.push_back(input);
    }

    CompliantNodeBuilder builder(graph);
    builder.OpType("Einsum").Name(name.c_str());
    if (inputNum == 1) {
        builder.IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    } else if (inputNum == 2) {
        builder.IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    } else {
        builder.IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x3", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    }
    builder.IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"equation", CompliantNodeBuilder::kEsAttrRequired, "String", CreateFrom(AscendString(equation.c_str()))},
            {"N", CompliantNodeBuilder::kEsAttrRequired, "Int", CreateFrom(static_cast<int64_t>(inputNum))},
        });
    auto einsumNode = builder.Build();

    for (size_t i = 0; i < inputNum; ++i) {
        AddEdgeAndUpdatePeerDesc(*graph, *inputs[i].GetProducer(), 0, einsumNode, static_cast<int32_t>(i));
        einsumNode.UpdateInputDesc(static_cast<int32_t>(i), MakeTensorDesc(inputDims[i], dtype));
    }
    einsumNode.UpdateOutputDesc(0, MakeTensorDesc(outDims, dtype));

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(einsumNode, 0));
    return graphBuilder.BuildAndReset({output});
}

std::shared_ptr<Graph> BuildEinsumGraphDynamic(const std::string& name, const std::string& equation, size_t inputNum,
                                               const std::vector<std::vector<int64_t>>& inputDims,
                                               const std::vector<std::vector<std::pair<int64_t, int64_t>>>& inputRanges,
                                               const std::vector<int64_t>& outDims, DataType dtype)
{
    auto graphBuilder = EsGraphBuilder(name.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    std::vector<EsTensorHolder> inputs;
    for (size_t i = 0; i < inputNum; ++i) {
        auto desc = MakeTensorDesc(inputDims[i], dtype);
        desc.SetShapeRange(inputRanges[i]);
        auto input = graphBuilder.CreateInput(static_cast<int64_t>(i), ("x" + std::to_string(i)).c_str(), dtype,
                                              FORMAT_ND, inputDims[i]);
        input.GetProducer()->UpdateOutputDesc(0, desc);
        inputs.push_back(input);
    }

    CompliantNodeBuilder builder(graph);
    builder.OpType("Einsum").Name(name.c_str());
    if (inputNum == 1) {
        builder.IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    } else if (inputNum == 2) {
        builder.IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    } else {
        builder.IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
                             {"x3", CompliantNodeBuilder::kEsIrInputRequired, ""}});
    }
    builder.IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"equation", CompliantNodeBuilder::kEsAttrRequired, "String", CreateFrom(AscendString(equation.c_str()))},
            {"N", CompliantNodeBuilder::kEsAttrRequired, "Int", CreateFrom(static_cast<int64_t>(inputNum))},
        });
    auto einsumNode = builder.Build();

    for (size_t i = 0; i < inputNum; ++i) {
        AddEdgeAndUpdatePeerDesc(*graph, *inputs[i].GetProducer(), 0, einsumNode, static_cast<int32_t>(i));
        auto desc = MakeTensorDesc(inputDims[i], dtype);
        desc.SetShapeRange(inputRanges[i]);
        einsumNode.UpdateInputDesc(static_cast<int32_t>(i), desc);
    }
    einsumNode.UpdateOutputDesc(0, MakeTensorDesc(outDims, dtype));

    auto output = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(einsumNode, 0));
    return graphBuilder.BuildAndReset({output});
}

} // namespace

class EinsumPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetPlatformInfo950(); }
    static void TearDownTestCase() {}
    void SetUp() override { SetPlatformInfo950(); }
    void TearDown() override {}
};

TEST_F(EinsumPassTest, patternTest)
{
    EinsumPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcCde2AbdeSuccess)
{
    auto graph = BuildEinsumGraph("abc_cde_abde", "abc,cde->abde", 2, {{10, 20, 30}, {30, 40, 50}}, {10, 20, 40, 50},
                                  DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
    EXPECT_GE(CountNodes(graph, "MatMulV2") + CountNodes(graph, "BatchMatMulV2") + CountNodes(graph, "BatchMatMul") +
                  CountNodes(graph, "MatMul"),
              1);
}

TEST_F(EinsumPassTest, staticShapeAbcdCde2AbeSuccess)
{
    auto graph = BuildEinsumGraph("abcd_cde_abe", "abcd,cde->abe", 2, {{10, 20, 30, 40}, {30, 40, 50}}, {10, 20, 50},
                                  DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcCd2AbdSuccess)
{
    auto graph = BuildEinsumGraph("abc_cd_abd", "abc,cd->abd", 2, {{10, 20, 30}, {30, 40}}, {10, 20, 40}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcDc2AbdSuccess)
{
    auto graph = BuildEinsumGraph("abc_dc_abd", "abc,dc->abd", 2, {{10, 20, 40}, {30, 40}}, {10, 20, 30}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcAbd2DcSuccess)
{
    auto graph = BuildEinsumGraph("abc_abd_dc", "abc,abd->dc", 2, {{10, 20, 40}, {10, 20, 30}}, {30, 40}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAxB2ABSuccess)
{
    auto graph = BuildEinsumGraph("a_b_ab", "a,b->ab", 2, {{10}, {20}}, {10, 20}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
    EXPECT_GE(CountNodes(graph, "MatMulV2") + CountNodes(graph, "BatchMatMul") + CountNodes(graph, "MatMul"), 1);
}

TEST_F(EinsumPassTest, staticShapeBTNHBFNH2BNFTSuccess)
{
    auto graph = BuildEinsumGraph("BTNH_BFNH_BNFT", "BTNH,BFNH->BNFT", 2, {{10, 20, 30, 40}, {10, 50, 30, 40}},
                                  {10, 30, 50, 20}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcdAecd2AcebSuccess)
{
    auto graph = BuildEinsumGraph("abcd_aecd_aceb", "abcd,aecd->aceb", 2, {{10, 20, 30, 40}, {10, 50, 30, 40}},
                                  {10, 30, 50, 20}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcdAebd2AebcSuccess)
{
    auto graph = BuildEinsumGraph("abcd_aebd_aebc", "abcd,aebd->aebc", 2, {{10, 20, 30, 40}, {10, 50, 20, 40}},
                                  {10, 50, 20, 30}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeAbcdAecd2EbSuccess)
{
    auto graph = BuildEinsumGraph("abcd_aecd_eb", "abcd,aecd->eb", 2, {{10, 20, 30, 40}, {10, 50, 30, 40}}, {50, 20},
                                  DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, dynamicShapeAbcCde2AbdeSuccess)
{
    auto graph = BuildEinsumGraphDynamic("dyn_abc_cde_abde", "abc,cde->abde", 2, {{10, -1, 30}, {30, -1, 50}},
                                         {{{10, 10}, {20, 40}, {30, 30}}, {{30, 30}, {40, 60}, {50, 50}}},
                                         {10, -1, 40, 50}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, dynamicShapeBTNHBFNH2BNFTSuccess)
{
    auto graph = BuildEinsumGraphDynamic(
        "dyn_BTNH_BFNH_BNFT", "BTNH,BFNH->BNFT", 2, {{10, -1, 30, 40}, {10, 50, 30, 40}},
        {{{10, 10}, {20, 40}, {30, 30}, {40, 40}}, {{10, 10}, {50, 50}, {30, 30}, {40, 40}}}, {10, 30, 50, -1},
        DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, staticShapeFuzzGenericSuccess)
{
    auto graph = BuildEinsumGraph("fuzz_nq_n_n", "nq,n->n", 2, {{2, 49}, {2}}, {2}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
    EXPECT_GE(CountNodes(graph, "ReduceSumD") + CountNodes(graph, "ReduceSum"), 1);
    EXPECT_GE(CountNodes(graph, "MatMulV2") + CountNodes(graph, "BatchMatMulV2") + CountNodes(graph, "BatchMatMul"), 1);
}

TEST_F(EinsumPassTest, staticShapeFuzzSingleInputSuccess)
{
    auto graph = BuildEinsumGraph("fuzz_sl_ls", "sl->ls", 1, {{42, 45}}, {45, 42}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
    EXPECT_GE(CountNodes(graph, "TransposeD") + CountNodes(graph, "Transpose"), 1);
}

TEST_F(EinsumPassTest, staticShapeFuzzSingleInputReduceSuccess)
{
    auto graph = BuildEinsumGraph("fuzz_nxgb_xb", "nxgb->xb", 1, {{18, 62, 55, 4}}, {62, 4}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
    EXPECT_GE(CountNodes(graph, "TransposeD") + CountNodes(graph, "Transpose"), 1);
    EXPECT_GE(CountNodes(graph, "ReduceSumD") + CountNodes(graph, "ReduceSum"), 1);
}

TEST_F(EinsumPassTest, staticShapeFuzzBroadcastSuccess)
{
    auto graph = BuildEinsumGraph("fuzz_broadcast", "nl,q...ciwd->wq", 2, {{30, 41}, {17, 60, 13, 8, 6}}, {8, 17},
                                  DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
    EXPECT_GE(CountNodes(graph, "ReduceSumD") + CountNodes(graph, "ReduceSum"), 1);
    EXPECT_GE(CountNodes(graph, "MatMulV2") + CountNodes(graph, "BatchMatMulV2") + CountNodes(graph, "BatchMatMul"), 1);
}

TEST_F(EinsumPassTest, staticShapeStrideInputFail)
{
    auto graph = BuildEinsumGraph("stride_aacd_cde_aae", "aacd,cde->aae", 2, {{10, 10, 30, 40}, {30, 40, 50}},
                                  {10, 10, 50}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(EinsumPassTest, unsupportedEquationNotMatch)
{
    auto graph = BuildEinsumGraph("not_match", "ab,cd->abc", 2, {{10, 20}, {30, 40}}, {10, 20, 30}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_NE(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Einsum"), 0);
}

TEST_F(EinsumPassTest, unsupported3InputsFail)
{
    auto graph = BuildEinsumGraph("three_inputs", "abc,cde,abe->abcd", 3, {{10, 20, 30}, {30, 40, 50}, {10, 20, 50}},
                                  {10, 20, 30, 40}, DT_FLOAT16);
    CustomPassContext passContext;
    passContext.SetPassName(kPassName);
    EinsumPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}
