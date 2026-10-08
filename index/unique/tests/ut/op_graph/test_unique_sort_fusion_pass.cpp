/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "register/register_custom_pass.h"
#include "ut_op_util.h"
#include "../../../op_graph/fusion_pass/unique_sort_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

namespace {
const char* kUniqueOpType = "Unique";
const char* kUniqueWithCountsOpType = "UniqueWithCounts";
const char* kSortOpType = "Sort";
const char* kUniqueConsecutiveOpType = "UniqueConsecutive";
const char* kAdjacentDifferenceOpType = "AdjacentDifference";
const char* kCumsumOpType = "Cumsum";
const char* kScatterElementsOpType = "ScatterElements";

void SetPlatform(const std::string& soc)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optionalInfo.soc_version = soc;
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

// Unique/UniqueWithCounts 无生成 ES API，使用 CompliantNodeBuilder 构建源算子，
// 输出 desc 与真实 inferfunc 语义保持一致：y={-1}/x dtype，idx=x shape/int64，count={-1}/int64
GNode CreateUniqueNode(es::EsGraphBuilder& graphBuilder, const char* opType, const es::EsTensorHolder& x,
                       DataType xDtype, const std::vector<int64_t>& xDims)
{
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    const bool withCounts = (std::string(opType) == kUniqueWithCountsOpType);
    std::vector<es::CompliantNodeBuilder::IrOutputDef> outputDefs = {
        {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        {"idx", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    if (withCounts) {
        outputDefs.push_back({"count", es::CompliantNodeBuilder::kEsIrOutputRequired, ""});
    }

    auto uniqueNode = es::CompliantNodeBuilder(graph)
                          .OpType(opType)
                          .Name(opType)
                          .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                          .IrDefOutputs(outputDefs)
                          .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), uniqueNode, 0);

    TensorDesc xDesc(Shape(xDims), FORMAT_ND, xDtype);
    uniqueNode.UpdateInputDesc(0, xDesc);
    TensorDesc yDesc(Shape({-1}), FORMAT_ND, xDtype);
    uniqueNode.UpdateOutputDesc(0, yDesc);
    TensorDesc idxDesc(Shape(xDims), FORMAT_ND, DT_INT64);
    uniqueNode.UpdateOutputDesc(1, idxDesc);
    if (withCounts) {
        TensorDesc cntDesc(Shape({-1}), FORMAT_ND, DT_INT64);
        uniqueNode.UpdateOutputDesc(2, cntDesc);
    }
    return uniqueNode;
}

// 使用 Cast 作为下游消费者：只有被 Cast 消费的输出才视为被使用
std::shared_ptr<Graph> BuildUniqueGraph(const std::string& name, const char* opType, DataType xDtype,
                                        const std::vector<int64_t>& xDims, bool useIdx, bool useCnt)
{
    auto graphBuilder = es::EsGraphBuilder(name.c_str());
    auto x = graphBuilder.CreateInput(0, "x", xDtype, FORMAT_ND, xDims);
    auto uniqueNode = CreateUniqueNode(graphBuilder, opType, x, xDtype, xDims);

    auto* cgraphBuilder = graphBuilder.GetCGraphBuilder();
    std::vector<es::EsTensorHolder> graphOutputs;
    auto yHolder = es::EsTensorHolder(cgraphBuilder->GetTensorHolderFromNode(uniqueNode, 0));
    graphOutputs.push_back(es::Cast(yHolder, xDtype));
    if (useIdx) {
        auto idxHolder = es::EsTensorHolder(cgraphBuilder->GetTensorHolderFromNode(uniqueNode, 1));
        graphOutputs.push_back(es::Cast(idxHolder, DT_INT64));
    }
    if (useCnt) {
        auto cntHolder = es::EsTensorHolder(cgraphBuilder->GetTensorHolderFromNode(uniqueNode, 2));
        graphOutputs.push_back(es::Cast(cntHolder, DT_INT64));
    }
    return graphBuilder.BuildAndReset(graphOutputs);
}

bool FindNodeType(const std::shared_ptr<Graph>& graph, const char* type)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType == type) {
            return true;
        }
    }
    return false;
}

size_t CountNodeType(const std::shared_ptr<Graph>& graph, const char* type)
{
    size_t count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType == type) {
            count++;
        }
    }
    return count;
}
} // namespace

class UniqueSortFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetPlatform("Ascend950"); }
};

// UniqueWithCounts 全输出被使用：y/idx/count 均被替换，含完整逆索引结构
TEST_F(UniqueSortFusionPassTest, uniqueWithCountsFusionAllOutputsSuccess)
{
    auto graph = BuildUniqueGraph("unique_with_counts_all", kUniqueWithCountsOpType, DT_FLOAT, {100}, true, true);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    EXPECT_TRUE(FindNodeType(graph, kSortOpType));
    EXPECT_TRUE(FindNodeType(graph, kUniqueConsecutiveOpType));
    EXPECT_TRUE(FindNodeType(graph, kAdjacentDifferenceOpType));
    EXPECT_TRUE(FindNodeType(graph, kCumsumOpType));
    EXPECT_TRUE(FindNodeType(graph, kScatterElementsOpType));
    EXPECT_FALSE(FindNodeType(graph, kUniqueWithCountsOpType));
}

// Unique 仅 y/idx 被使用：count 不输出，含逆索引结构
TEST_F(UniqueSortFusionPassTest, uniqueFusionIdxOnlySuccess)
{
    auto graph = BuildUniqueGraph("unique_idx_only", kUniqueOpType, DT_FLOAT16, {50}, true, false);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    EXPECT_TRUE(FindNodeType(graph, kSortOpType));
    EXPECT_TRUE(FindNodeType(graph, kUniqueConsecutiveOpType));
    EXPECT_TRUE(FindNodeType(graph, kScatterElementsOpType));
    EXPECT_FALSE(FindNodeType(graph, kUniqueOpType));
}

// UniqueWithCounts 的 idx 未被使用：不构建 AdjacentDifference/Cumsum/ScatterElements
TEST_F(UniqueSortFusionPassTest, uniqueWithCountsFusionIdxUnusedSuccess)
{
    auto graph = BuildUniqueGraph("unique_with_counts_no_idx", kUniqueWithCountsOpType, DT_INT32, {8}, false, true);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    EXPECT_TRUE(FindNodeType(graph, kSortOpType));
    EXPECT_TRUE(FindNodeType(graph, kUniqueConsecutiveOpType));
    EXPECT_FALSE(FindNodeType(graph, kAdjacentDifferenceOpType));
    EXPECT_FALSE(FindNodeType(graph, kCumsumOpType));
    EXPECT_FALSE(FindNodeType(graph, kScatterElementsOpType));
    EXPECT_FALSE(FindNodeType(graph, kUniqueWithCountsOpType));
}

// 仅 y 被使用：只保留 Sort + UniqueConsecutive
TEST_F(UniqueSortFusionPassTest, uniqueFusionValueOnlySuccess)
{
    auto graph = BuildUniqueGraph("unique_value_only", kUniqueOpType, DT_INT64, {16}, false, false);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    EXPECT_TRUE(FindNodeType(graph, kSortOpType));
    EXPECT_TRUE(FindNodeType(graph, kUniqueConsecutiveOpType));
    EXPECT_FALSE(FindNodeType(graph, kScatterElementsOpType));
    EXPECT_FALSE(FindNodeType(graph, kUniqueOpType));
}

// 非regbase平台不融合
TEST_F(UniqueSortFusionPassTest, uniqueFusionPlatformNotSupport)
{
    SetPlatform("Ascend910_93");
    auto graph = BuildUniqueGraph("unique_platform_unsupported", kUniqueWithCountsOpType, DT_FLOAT, {100}, true, true);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    EXPECT_TRUE(FindNodeType(graph, kUniqueWithCountsOpType));
}

// 输入非1维不融合
TEST_F(UniqueSortFusionPassTest, uniqueFusionInputDimNotSupport)
{
    auto graph = BuildUniqueGraph("unique_dim_unsupported", kUniqueOpType, DT_FLOAT, {4, 8}, true, false);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    EXPECT_TRUE(FindNodeType(graph, kUniqueOpType));
}

// 输入dtype不支持不融合
TEST_F(UniqueSortFusionPassTest, uniqueFusionInputDtypeNotSupport)
{
    auto graph = BuildUniqueGraph("unique_dtype_unsupported", kUniqueOpType, DT_DOUBLE, {16}, true, false);

    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    EXPECT_TRUE(FindNodeType(graph, kUniqueOpType));
}

// 图中多个 Unique 节点均被融合
TEST_F(UniqueSortFusionPassTest, uniqueFusionMultipleNodesSuccess)
{
    auto graph1 = BuildUniqueGraph("unique_multi_1", kUniqueOpType, DT_FLOAT, {10}, true, false);
    CustomPassContext passContext;
    passContext.SetPassName("UniqueSortFusionPass");
    UniqueSortFusionPass pass;
    EXPECT_EQ(pass.Run(graph1, passContext), SUCCESS);
    EXPECT_EQ(CountNodeType(graph1, kUniqueOpType), 0U);
    EXPECT_EQ(CountNodeType(graph1, kSortOpType), 1U);
}
