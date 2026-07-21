/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use it in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/split_conv2d_concat_fusion_pass.h"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90000000U

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace SplitConv2dConcatFusion;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

class SplitConv2dConcatFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SplitConv2dConcatFusionPassTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SplitConv2dConcatFusionPassTest TearDown" << std::endl; }

    GNode CreateConstNode(Graph* graph, const std::string& name, int32_t axisVal)
    {
        auto node = CompliantNodeBuilder(graph)
                        .OpType("Const")
                        .Name(name.c_str())
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
        Tensor axisTensor(TensorDesc(Shape({1}), FORMAT_ND, DT_INT32));
        axisTensor.SetData(reinterpret_cast<const uint8_t*>(&axisVal), sizeof(int32_t));
        node.SetAttr(AscendString("value"), axisTensor);
        node.UpdateOutputDesc(0, TensorDesc(Shape({1}), FORMAT_ND, DT_INT32));
        return node;
    }

    GNode CreateFilterConst(Graph* graph, const std::string& name, DataType dtype, Format fmt,
                            const std::vector<int64_t>& shape)
    {
        auto node = CompliantNodeBuilder(graph)
                        .OpType("Const")
                        .Name(name.c_str())
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
        size_t elemCount = 1;
        for (auto d : shape) {
            elemCount *= static_cast<size_t>(d);
        }
        std::vector<uint8_t> data(elemCount * (dtype == DT_FLOAT16 ? 2 : 4), 0);
        Tensor filterTensor(TensorDesc(Shape(shape), fmt, dtype));
        filterTensor.SetData(data.data(), data.size());
        node.SetAttr(AscendString("value"), filterTensor);
        node.UpdateOutputDesc(0, TensorDesc(Shape(shape), fmt, dtype));
        return node;
    }

    GNode CreateConv2DNode(Graph* graph, const std::string& name, DataType dtype, Format fmt,
                           const std::vector<int64_t>& inShape, const std::vector<int64_t>& filterShape)
    {
        auto node = CompliantNodeBuilder(graph)
                        .OpType("Conv2D")
                        .Name(name.c_str())
                        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                      {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                      {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
                                      {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}})
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
        std::vector<int64_t> strides = {1, 1, 1, 1};
        std::vector<int64_t> pads = {0, 0, 0, 0};
        std::vector<int64_t> dilations = {1, 1, 1, 1};
        int64_t groups = 1;
        int64_t offsetX = 0;
        AscendString dataFormat(fmt == FORMAT_NHWC ? "NHWC" : "NCHW");
        node.SetAttr(AscendString("strides"), strides);
        node.SetAttr(AscendString("pads"), pads);
        node.SetAttr(AscendString("dilations"), dilations);
        node.SetAttr(AscendString("groups"), groups);
        node.SetAttr(AscendString("data_format"), dataFormat);
        node.SetAttr(AscendString("offset_x"), offsetX);

        Format filterFmt = (fmt == FORMAT_NHWC) ? FORMAT_HWCN : FORMAT_NCHW;
        TensorDesc fmapDesc(Shape(inShape), fmt, dtype);
        fmapDesc.SetOriginFormat(fmt);
        node.UpdateInputDesc(0, fmapDesc);
        TensorDesc filterDesc(Shape(filterShape), filterFmt, dtype);
        filterDesc.SetOriginFormat(filterFmt);
        node.UpdateInputDesc(1, filterDesc);
        TensorDesc outDesc(Shape(inShape), fmt, dtype);
        outDesc.SetOriginFormat(fmt);
        node.UpdateOutputDesc(0, outDesc);
        return node;
    }

    GraphPtr BuildSplitConvConcatGraph(int32_t axis, DataType dtype, Format fmt, int32_t numSplit,
                                       const std::vector<int64_t>& inputShape, const std::vector<int64_t>& filterShape)
    {
        EsGraphBuilder graphBuilder("test_split_conv_concat");
        auto input = graphBuilder.CreateInput(0, "input", dtype, fmt, inputShape);

        std::vector<int32_t> axisData = {axis};
        auto splitDim = graphBuilder.CreateConst(axisData, {1}, DT_INT32);

        auto splitNode = CompliantNodeBuilder(graphBuilder.GetCGraphBuilder()->GetGraph())
                             .OpType("Split")
                             .Name("split")
                             .IrDefInputs({{"split_dim", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                           {"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputDynamic, ""}})
                             .InstanceDynamicOutputNum("y", numSplit)
                             .Build();
        int64_t numSplitAttr = numSplit;
        splitNode.SetAttr(AscendString("num_split"), numSplitAttr);
        graphBuilder.GetCGraphBuilder()->GetGraph()->AddDataEdge(*splitDim.GetProducer(),
                                                                 splitDim.GetProducerOutIndex(), splitNode, 0);
        graphBuilder.GetCGraphBuilder()->GetGraph()->AddDataEdge(*input.GetProducer(), input.GetProducerOutIndex(),
                                                                 splitNode, 1);

        TensorDesc inputDesc(Shape(inputShape), fmt, dtype);
        inputDesc.SetOriginFormat(fmt);
        splitNode.UpdateInputDesc(1, inputDesc);
        std::vector<int64_t> splitOutShape = inputShape;
        size_t cPos = (fmt == FORMAT_NHWC) ? 3 : 1;
        splitOutShape[cPos] = inputShape[cPos] / numSplit;
        for (int32_t i = 0; i < numSplit; ++i) {
            TensorDesc outDesc(Shape(splitOutShape), fmt, dtype);
            outDesc.SetOriginFormat(fmt);
            splitNode.UpdateOutputDesc(i, outDesc);
        }

        std::vector<GNode> convNodes;
        for (int32_t i = 0; i < numSplit; ++i) {
            auto convNode = CreateConv2DNode(graphBuilder.GetCGraphBuilder()->GetGraph(), "conv2d_" + std::to_string(i),
                                             dtype, fmt, splitOutShape, filterShape);
            graphBuilder.GetCGraphBuilder()->GetGraph()->AddDataEdge(splitNode, i, convNode, 0);
            auto filter = CreateFilterConst(graphBuilder.GetCGraphBuilder()->GetGraph(), "filter_" + std::to_string(i),
                                            dtype, (fmt == FORMAT_NHWC) ? FORMAT_HWCN : FORMAT_NCHW, filterShape);
            graphBuilder.GetCGraphBuilder()->GetGraph()->AddDataEdge(filter, 0, convNode, 1);
            convNodes.push_back(convNode);
        }

        auto concatDim = graphBuilder.CreateConst(axisData, {1}, DT_INT32);
        std::vector<CompliantNodeBuilder::IrInputDef> concatInputs;
        concatInputs.push_back({"concat_dim", CompliantNodeBuilder::kEsIrInputRequired, ""});
        for (int32_t i = 0; i < numSplit; ++i) {
            concatInputs.push_back({"x", CompliantNodeBuilder::kEsIrInputDynamic, ""});
        }
        auto concatNode = CompliantNodeBuilder(graphBuilder.GetCGraphBuilder()->GetGraph())
                              .OpType("Concat")
                              .Name("concat")
                              .IrDefInputs(concatInputs)
                              .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .InstanceDynamicInputNum("x", numSplit)
                              .Build();
        int64_t nAttr = numSplit;
        concatNode.SetAttr(AscendString("N"), nAttr);
        graphBuilder.GetCGraphBuilder()->GetGraph()->AddDataEdge(*concatDim.GetProducer(),
                                                                 concatDim.GetProducerOutIndex(), concatNode, 0);
        for (int32_t i = 0; i < numSplit; ++i) {
            graphBuilder.GetCGraphBuilder()->GetGraph()->AddDataEdge(convNodes[i], 0, concatNode, i + 1);
            concatNode.UpdateInputDesc(i + 1, TensorDesc(Shape(splitOutShape), fmt, dtype));
        }
        concatNode.UpdateOutputDesc(0, TensorDesc(Shape(inputShape), fmt, dtype));

        auto concatHolder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(concatNode, 0));
        std::vector<EsTensorHolder> outputs = {concatHolder};
        return graphBuilder.BuildAndReset(outputs);
    }

    void TestTotalPass(const std::string& passName, GraphPtr& graph, Status expectRes)
    {
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        SplitConv2dConcatFusionPass pass;
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectRes);
    }
};

// ==========================================================================================
// Success: NHWC + Split + 2xConv2D + Concat, axis=3(C)
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_nhwc_axis3_success)
{
    auto graph = BuildSplitConvConcatGraph(3, DT_FLOAT16, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Split"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 2);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Concat"), 1);
    TestTotalPass("nhwc_axis3_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Split"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 1);
    GNode groupConv;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", groupConv));
    int64_t groupsAttr = 0;
    EXPECT_EQ(groupConv.GetAttr(AscendString("groups"), groupsAttr), GRAPH_SUCCESS);
    EXPECT_EQ(groupsAttr, 2);
}

// ==========================================================================================
// Success: NHWC + Split + 2xConv2D + Concat, axis=-1 (NHWC C=3)
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_nhwc_axis_neg1_success)
{
    auto graph = BuildSplitConvConcatGraph(-1, DT_FLOAT16, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("nhwc_axis_neg1_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Split"));
}

// ==========================================================================================
// Reject: NCHW + Split + 2xConv2D + Concat, axis=-1 (NCHW C=1 != 3)
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_nchw_axis_neg1_reject)
{
    auto graph = BuildSplitConvConcatGraph(-1, DT_FLOAT16, FORMAT_NCHW, 2, {1, 32, 7, 7}, {16, 16, 3, 3});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("nchw_axis_neg1_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Concat"));
}

// ==========================================================================================
// Reject: split axis != concat axis
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_axis_mismatch_reject)
{
    auto graph = BuildSplitConvConcatGraph(2, DT_FLOAT16, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("axis_mismatch_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
}

// ==========================================================================================
// Success: NHWC + Split + 3xConv2D + Concat, groups=3
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_3groups_success)
{
    auto graph = BuildSplitConvConcatGraph(3, DT_FLOAT16, FORMAT_NHWC, 3, {1, 7, 7, 48}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("3groups_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Split"));

    GNode groupConv;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", groupConv));
    int64_t groupsAttr = 0;
    EXPECT_EQ(groupConv.GetAttr(AscendString("groups"), groupsAttr), GRAPH_SUCCESS);
    EXPECT_EQ(groupsAttr, 3);
}

// ==========================================================================================
// Success: NCHW + Split + 2xConv2D + Concat, axis=1(C)
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_nchw_axis1_success)
{
    auto graph = BuildSplitConvConcatGraph(1, DT_FLOAT16, FORMAT_NCHW, 2, {1, 32, 7, 7}, {16, 16, 3, 3});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("nchw_axis1_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Split"));

    GNode groupConv;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", groupConv));
    int64_t groupsAttr = 0;
    EXPECT_EQ(groupConv.GetAttr(AscendString("groups"), groupsAttr), GRAPH_SUCCESS);
    EXPECT_EQ(groupsAttr, 2);
}

// ==========================================================================================
// Reject: dtype not supported (DT_DOUBLE)
// ==========================================================================================
TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_unsupported_dtype_reject)
{
    auto graph = BuildSplitConvConcatGraph(3, DT_DOUBLE, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("unsupported_dtype_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
}

#endif // GE_COMPILER_VERSION_NUM
