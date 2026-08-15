/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/indexbytensor_static_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

// Index 只在 Ascend950 注册 AICore 实现，该改写也只在 Ascend950 生效
static void SetPlatform(const std::string& shortSocVersion)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = shortSocVersion;
    optiCompilationInfo.soc_version = shortSocVersion;
    fe::PlatformInfoManager::Instance().platform_info_map_[shortSocVersion] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

class IndexByTensorStaticFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetPlatform("Ascend950"); }

    void SetUp() override { SetPlatform("Ascend950"); }
};

// 读取 Index 节点某个常量输入的实际内容
static bool GetConstInt64Values(const GNode& node, int32_t inputIdx, std::vector<int64_t>& values)
{
    auto peer = node.GetInDataNodesAndPortIndexs(inputIdx);
    if (peer.first == nullptr) {
        return false;
    }
    Tensor constTensor;
    if (peer.first->GetAttr(AscendString("value"), constTensor) != GRAPH_SUCCESS) {
        return false;
    }
    const uint8_t* data = constTensor.GetData();
    if (data == nullptr) {
        return false;
    }
    size_t count = constTensor.GetSize() / sizeof(int64_t);
    const int64_t* int64Data = reinterpret_cast<const int64_t*>(data);
    values.assign(int64Data, int64Data + count);
    return true;
}

// 取图中唯一的 Index 节点
static bool FindIndexNode(const GraphPtr& graph, GNode& indexNode)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Index") {
            indexNode = node;
            return true;
        }
    }
    return false;
}

static GraphPtr BuildIndexByTensorGraph(const std::string& graphName, const std::vector<int64_t>& xDims,
                                        DataType xDtype, Format xFormat,
                                        const std::vector<std::vector<int64_t>>& indicesDims,
                                        const std::vector<int64_t>& indicesMask, const std::vector<int64_t>& yDims)
{
    es::EsGraphBuilder graphBuilder(graphName.c_str());
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x = graphBuilder.CreateInput(0, "x", xDtype, xFormat, xDims);

    std::vector<es::EsTensorHolder> rIndices;
    for (size_t i = 0; i < indicesDims.size(); i++) {
        std::string idxName = "indices" + std::to_string(i);
        auto rIdx = graphBuilder.CreateInput(static_cast<int64_t>(i + 1), idxName.c_str(), DT_INT64, FORMAT_ND,
                                             indicesDims[i]);
        rIndices.push_back(rIdx);
    }

    auto ibtBuilder = es::CompliantNodeBuilder(graphPtr);
    ibtBuilder.OpType("IndexByTensor")
        .Name("IndexByTensor")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                      {"indices", es::CompliantNodeBuilder::kEsIrInputDynamic, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs(
            {{"indices_mask", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", es::CreateFrom(indicesMask)}})
        .InstanceDynamicInputNum("indices", static_cast<int32_t>(indicesDims.size()));

    auto ibtNode = ibtBuilder.Build();

    auto xDataNode = x.GetProducer();
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *xDataNode, 0, ibtNode, 0);

    for (size_t i = 0; i < rIndices.size(); i++) {
        auto idxDataNode = rIndices[i].GetProducer();
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *idxDataNode, 0, ibtNode, static_cast<int32_t>(1 + i));
    }

    TensorDesc xDesc(Shape(xDims), xFormat, xDtype);
    ibtNode.UpdateInputDesc(0, xDesc);

    for (size_t i = 0; i < indicesDims.size(); i++) {
        TensorDesc idxDesc(Shape(indicesDims[i]), FORMAT_ND, DT_INT64);
        ibtNode.UpdateInputDesc(static_cast<uint32_t>(1 + i), idxDesc);
    }

    TensorDesc yDesc(Shape(yDims), xFormat, xDtype);
    ibtNode.UpdateOutputDesc(0, yDesc);

    es::EsGraphBuilder::SetOutput(x, 0);
    std::unique_ptr<Graph> graphUnique = graphBuilder.BuildAndReset();

    std::vector<std::pair<GNode, int32_t>> graphOutputs;
    graphOutputs.push_back(std::make_pair(ibtNode, 0));
    graphUnique->SetOutputs(graphOutputs);

    return GraphPtr(std::move(graphUnique));
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionTwoIndicesSuccess)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}, {3, 2}};
    std::vector<int64_t> indicesMask{0, 1, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("indexbytensor_fusion_test1", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findIndex = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Index") {
            findIndex = true;
        }
    }
    EXPECT_EQ(findIndex, true);
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionOneIndexSuccess)
{
    std::vector<int64_t> dimsX{2048, 128};
    std::vector<std::vector<int64_t>> indicesDims{{8, 1024}};
    std::vector<int64_t> indicesMask{1};
    std::vector<int64_t> dimsY{8, 1024, 128};

    GraphPtr graph = BuildIndexByTensorGraph("indexbytensor_fusion_test2", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findIndex = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Index") {
            findIndex = true;
        }
    }
    EXPECT_EQ(findIndex, true);
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionDynamicShapeFail)
{
    std::vector<int64_t> dimsX{2, -1, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}};
    std::vector<int64_t> indicesMask{0, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("indexbytensor_dynamic_test", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionUnknownRankSkip)
{
    GraphPtr graph = BuildIndexByTensorGraph("unknown_rank_skip", {-2}, DT_FLOAT, FORMAT_ND, {{3}}, {1}, {-2});

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

// IndexByTensor supports broadcasting between index tensors, while the reused
// Index kernel requires identical shapes.  Keep broadcast cases on aclnnIndex.
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionBroadcastIndicesShapeSkip)
{
    std::vector<int64_t> dimsX{4, 5, 6};
    std::vector<std::vector<int64_t>> indicesDims{{1, 4}, {3, 1}};
    std::vector<int64_t> indicesMask{1, 1, 0};
    std::vector<int64_t> dimsY{3, 4, 6};

    GraphPtr graph = BuildIndexByTensorGraph("broadcast_indices_shape_skip", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

// The reused Index only registers ND in its ops-info, while aclnnIndex merely
// rejects private formats.  A non-ND graph must therefore stay on the existing
// fallback instead of being lowered to Index.
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionNonNdFormatSkip)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{2, 3}, {2, 3}};
    std::vector<int64_t> indicesMask{0, 1, 1, 0};
    std::vector<int64_t> dimsY{2, 2, 3, 5};

    GraphPtr graph = BuildIndexByTensorGraph("non_nd_format_skip", dimsX, DT_FLOAT, FORMAT_NCHW, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

// The pass is static-only.  A dynamic index shape must not be rewritten even
// if x and the inferred output descriptors happen to be static.
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionDynamicIndicesShapeSkip)
{
    std::vector<int64_t> dimsX{4, 5, 6};
    std::vector<std::vector<int64_t>> indicesDims{{-1, 2}};
    std::vector<int64_t> indicesMask{1, 0, 0};
    std::vector<int64_t> dimsY{3, 2, 5, 6};

    GraphPtr graph = BuildIndexByTensorGraph("dynamic_indices_shape_skip", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionEmptyInputSkip)
{
    GraphPtr graph = BuildIndexByTensorGraph("empty_input_skip", {4, 0}, DT_FLOAT, FORMAT_ND, {{2}}, {1, 0}, {2, 0});

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionEmptyIndicesSkip)
{
    GraphPtr graph = BuildIndexByTensorGraph("empty_indices_skip", {4, 5}, DT_FLOAT, FORMAT_ND, {{0}}, {1, 0}, {0, 5});

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionUnitFormerStrideSkip)
{
    GraphPtr graph = BuildIndexByTensorGraph("unit_former_stride_skip", {2, 1}, DT_FLOAT, FORMAT_ND, {{5}}, {0, 1},
                                             {2, 5});

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionOverlengthInputSkip)
{
    GraphPtr graph = BuildIndexByTensorGraph("overlength_input_skip", {65536, 65536}, DT_FLOAT, FORMAT_ND, {{1}},
                                             {1, 0}, {1, 65536});

    CustomPassContext passContext;
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionFloat16Success)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}, {3, 2}};
    std::vector<int64_t> indicesMask{0, 1, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("indexbytensor_fp16_test", dimsX, DT_FLOAT16, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findIndex = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Index") {
            findIndex = true;
        }
    }
    EXPECT_EQ(findIndex, true);
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionZeroIndicesFail)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims;
    std::vector<int64_t> indicesMask{0, 1};
    std::vector<int64_t> dimsY{2, 3, 4, 5};

    GraphPtr graph = BuildIndexByTensorGraph("zero_indices_test", dimsX, DT_FLOAT, FORMAT_ND, indicesDims, indicesMask,
                                             dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionOutputShapeAndParamsVerify)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}, {3, 2}};
    std::vector<int64_t> indicesMask{0, 1, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("shape_and_params_verify", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findIndex = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Index") {
            findIndex = true;

            // Verify Index node output desc exists
            TensorDesc outputDesc;
            EXPECT_EQ(node.GetOutputDesc(0, outputDesc), GRAPH_SUCCESS);
            auto outputShape = outputDesc.GetShape().GetDims();
            if (!outputShape.empty()) {
                EXPECT_EQ(outputShape.size(), dimsY.size());
                for (size_t i = 0; i < dimsY.size(); i++) {
                    EXPECT_EQ(outputShape[i], dimsY[i]);
                }
            }

            // Verify Index node input count: x + indexed_sizes + indexed_strides + N indices
            size_t expectedInputCount = 3 + indicesDims.size();
            EXPECT_EQ(node.GetInputsSize(), expectedInputCount);

            // Verify indexed_sizes input (input 1) dtype
            TensorDesc indexedSizesDesc;
            if (node.GetInputDesc(1, indexedSizesDesc) == GRAPH_SUCCESS) {
                EXPECT_EQ(indexedSizesDesc.GetDataType(), DT_INT64);
            }

            // Verify indexed_strides input (input 2) dtype
            TensorDesc indexedStridesDesc;
            if (node.GetInputDesc(2, indexedStridesDesc) == GRAPH_SUCCESS) {
                EXPECT_EQ(indexedStridesDesc.GetDataType(), DT_INT64);
            }
        }
    }
    EXPECT_TRUE(findIndex);
}

TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionOneIndexOutputShapeVerify)
{
    std::vector<int64_t> dimsX{2048, 128};
    std::vector<std::vector<int64_t>> indicesDims{{8, 1024}};
    std::vector<int64_t> indicesMask{1};
    std::vector<int64_t> dimsY{8, 1024, 128};

    GraphPtr graph = BuildIndexByTensorGraph("one_index_shape_verify", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    Status status = pass.Run(graph, passContext);
    EXPECT_EQ(status, SUCCESS);

    bool findIndex = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Index") {
            findIndex = true;

            // Verify output desc exists
            TensorDesc outputDesc;
            EXPECT_EQ(node.GetOutputDesc(0, outputDesc), GRAPH_SUCCESS);
            auto outputShape = outputDesc.GetShape().GetDims();
            if (!outputShape.empty()) {
                EXPECT_EQ(outputShape.size(), dimsY.size());
                for (size_t i = 0; i < dimsY.size(); i++) {
                    EXPECT_EQ(outputShape[i], dimsY[i]);
                }
            }

            // Verify input count: x + indexed_sizes + indexed_strides + 1 index = 4
            size_t expectedInputCount = 3 + indicesDims.size();
            EXPECT_EQ(node.GetInputsSize(), expectedInputCount);

            // Verify indexed_sizes input dtype
            TensorDesc indexedSizesDesc;
            if (node.GetInputDesc(1, indexedSizesDesc) == GRAPH_SUCCESS) {
                EXPECT_EQ(indexedSizesDesc.GetDataType(), DT_INT64);
            }
        }
    }
    EXPECT_TRUE(findIndex);
}

// indexed_sizes 与 indices_mask 一致，indexed_strides 与输出 y 的 shape 一致
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionContiguousConstValueVerify)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}, {3, 2}};
    std::vector<int64_t> indicesMask{0, 1, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("contiguous_const_value_verify", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    GNode indexNode;
    ASSERT_TRUE(FindIndexNode(graph, indexNode));

    std::vector<int64_t> indexedSizes;
    ASSERT_TRUE(GetConstInt64Values(indexNode, 1, indexedSizes));
    EXPECT_EQ(indexedSizes, indicesMask);

    std::vector<int64_t> indexedStrides;
    ASSERT_TRUE(GetConstInt64Values(indexNode, 2, indexedStrides));
    EXPECT_EQ(indexedStrides, dimsY);
}

// 非连续被索引轴：x[2,3,4,5] + mask[1,0,1,0] + indices广播[3,2] => y[3,2,3,5]
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionNonContiguousConstValueVerify)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}, {3, 2}};
    std::vector<int64_t> indicesMask{1, 0, 1, 0};
    std::vector<int64_t> dimsY{3, 2, 3, 5};

    GraphPtr graph = BuildIndexByTensorGraph("non_contiguous_const_value_verify", dimsX, DT_FLOAT, FORMAT_ND,
                                             indicesDims, indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);

    GNode indexNode;
    ASSERT_TRUE(FindIndexNode(graph, indexNode));

    std::vector<int64_t> indexedSizes;
    ASSERT_TRUE(GetConstInt64Values(indexNode, 1, indexedSizes));
    EXPECT_EQ(indexedSizes, indicesMask);

    std::vector<int64_t> indexedStrides;
    ASSERT_TRUE(GetConstInt64Values(indexNode, 2, indexedStrides));
    EXPECT_EQ(indexedStrides, dimsY);
}

// 平台隔离：非 Ascend950 保持 IndexByTensor 不变，由既有 ACLNN fallback 处理
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionSkipOnAscend910_93)
{
    SetPlatform("Ascend910_93");

    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}, {3, 2}};
    std::vector<int64_t> indicesMask{0, 1, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("skip_on_ascend910_93", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);

    GNode indexNode;
    EXPECT_FALSE(FindIndexNode(graph, indexNode));
}

// indices_mask 长度超过 x 的维度数时跳过，避免把非法 mask 透传给 Index
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionMaskLongerThanXRankSkip)
{
    std::vector<int64_t> dimsX{2, 3};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}};
    std::vector<int64_t> indicesMask{0, 0, 1};
    std::vector<int64_t> dimsY{2, 3, 2};

    GraphPtr graph = BuildIndexByTensorGraph("mask_longer_than_x_rank_skip", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

// indices_mask 含 0/1 之外的取值时跳过
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionInvalidMaskValueSkip)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}};
    std::vector<int64_t> indicesMask{0, 2, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("invalid_mask_value_skip", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

// indices_mask 中 1 的数量与 indices 个数不一致时跳过
TEST_F(IndexByTensorStaticFusionPassTest, indexbytensorFusionMaskOneNumMismatchSkip)
{
    std::vector<int64_t> dimsX{2, 3, 4, 5};
    std::vector<std::vector<int64_t>> indicesDims{{3, 2}};
    std::vector<int64_t> indicesMask{0, 1, 1};
    std::vector<int64_t> dimsY{2, 3, 2, 5};

    GraphPtr graph = BuildIndexByTensorGraph("mask_one_num_mismatch_skip", dimsX, DT_FLOAT, FORMAT_ND, indicesDims,
                                             indicesMask, dimsY);

    CustomPassContext passContext;
    passContext.SetPassName("IndexByTensorStaticFusionPass");
    ops::IndexByTensorStaticFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}
