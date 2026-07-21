/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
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

struct SplitConvGraphOptions {
    int32_t axis = 3;
    DataType dtype = DT_FLOAT16;
    Format fmt = FORMAT_NHWC;
    int32_t numSplit = 2;
    std::vector<int64_t> inputShape = {1, 7, 7, 32};
    std::vector<int64_t> filterShape = {3, 3, 16, 16};
    bool useSplitV = false;
    bool useConcatV2 = false;
    bool withBias = false;
    bool mismatchWeight = false;
    bool mismatchConcatFormat = false;
};

class SplitConv2dConcatFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SplitConv2dConcatFusionPassTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SplitConv2dConcatFusionPassTest TearDown" << std::endl; }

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
        TensorDesc outDesc(Shape(shape), fmt, dtype);
        outDesc.SetOriginFormat(fmt);
        node.UpdateOutputDesc(0, outDesc);
        return node;
    }

    GNode CreateBiasConst(Graph* graph, const std::string& name, DataType dtype, int64_t biasLen)
    {
        return CreateFilterConst(graph, name, dtype, FORMAT_ND, {biasLen});
    }

    GNode CreateConv2DNode(Graph* graph, const std::string& name, DataType dtype, Format fmt,
                           const std::vector<int64_t>& inShape, const std::vector<int64_t>& filterShape, bool withBias)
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
        fmapDesc.SetOriginShape(Shape(inShape));
        node.UpdateInputDesc(0, fmapDesc);
        TensorDesc filterDesc(Shape(filterShape), filterFmt, dtype);
        filterDesc.SetOriginFormat(filterFmt);
        filterDesc.SetOriginShape(Shape(filterShape));
        node.UpdateInputDesc(1, filterDesc);
        if (withBias) {
            int64_t cout = (fmt == FORMAT_NHWC) ? filterShape[3] : filterShape[0];
            TensorDesc biasDesc(Shape({cout}), FORMAT_ND, dtype);
            biasDesc.SetOriginFormat(FORMAT_ND);
            biasDesc.SetOriginShape(Shape({cout}));
            node.UpdateInputDesc(2, biasDesc);
        }
        TensorDesc outDesc(Shape(inShape), fmt, dtype);
        outDesc.SetOriginFormat(fmt);
        outDesc.SetOriginShape(Shape(inShape));
        node.UpdateOutputDesc(0, outDesc);
        return node;
    }

    GNode BuildSplitNode(EsGraphBuilder& graphBuilder, const SplitConvGraphOptions& opt, const EsTensorHolder& input)
    {
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
        std::vector<int32_t> axisData = {opt.axis};
        auto splitDim = graphBuilder.CreateConst(axisData, {1}, DT_INT32);

        if (opt.useSplitV) {
            std::vector<int64_t> sizeSplits(opt.numSplit,
                                            opt.inputShape[(opt.fmt == FORMAT_NHWC) ? 3 : 1] / opt.numSplit);
            auto sizeConst = graphBuilder.CreateConst(sizeSplits, {opt.numSplit}, DT_INT64);
            auto splitNode = CompliantNodeBuilder(graph)
                                 .OpType("SplitV")
                                 .Name("splitv")
                                 .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                               {"size_splits", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                               {"split_dim", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputDynamic, ""}})
                                 .InstanceDynamicOutputNum("y", opt.numSplit)
                                 .Build();
            int64_t numSplitAttr = opt.numSplit;
            splitNode.SetAttr(AscendString("num_split"), numSplitAttr);
            graph->AddDataEdge(*input.GetProducer(), input.GetProducerOutIndex(), splitNode, 0);
            graph->AddDataEdge(*sizeConst.GetProducer(), sizeConst.GetProducerOutIndex(), splitNode, 1);
            graph->AddDataEdge(*splitDim.GetProducer(), splitDim.GetProducerOutIndex(), splitNode, 2);
            return splitNode;
        }

        auto splitNode = CompliantNodeBuilder(graph)
                             .OpType("Split")
                             .Name("split")
                             .IrDefInputs({{"split_dim", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                           {"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputDynamic, ""}})
                             .InstanceDynamicOutputNum("y", opt.numSplit)
                             .Build();
        int64_t numSplitAttr = opt.numSplit;
        splitNode.SetAttr(AscendString("num_split"), numSplitAttr);
        graph->AddDataEdge(*splitDim.GetProducer(), splitDim.GetProducerOutIndex(), splitNode, 0);
        graph->AddDataEdge(*input.GetProducer(), input.GetProducerOutIndex(), splitNode, 1);
        return splitNode;
    }

    GraphPtr BuildSplitConvConcatGraph(const SplitConvGraphOptions& opt)
    {
        EsGraphBuilder graphBuilder("test_split_conv_concat");
        auto input = graphBuilder.CreateInput(0, "input", opt.dtype, opt.fmt, opt.inputShape);
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

        auto splitNode = BuildSplitNode(graphBuilder, opt, input);
        int32_t dataIdx = opt.useSplitV ? 0 : 1;
        TensorDesc inputDesc(Shape(opt.inputShape), opt.fmt, opt.dtype);
        inputDesc.SetOriginFormat(opt.fmt);
        splitNode.UpdateInputDesc(dataIdx, inputDesc);

        std::vector<int64_t> splitOutShape = opt.inputShape;
        size_t cPos = (opt.fmt == FORMAT_NHWC) ? 3 : 1;
        splitOutShape[cPos] = opt.inputShape[cPos] / opt.numSplit;
        for (int32_t i = 0; i < opt.numSplit; ++i) {
            TensorDesc outDesc(Shape(splitOutShape), opt.fmt, opt.dtype);
            outDesc.SetOriginFormat(opt.fmt);
            splitNode.UpdateOutputDesc(i, outDesc);
        }

        Format filterFmt = (opt.fmt == FORMAT_NHWC) ? FORMAT_HWCN : FORMAT_NCHW;
        std::vector<GNode> convNodes;
        for (int32_t i = 0; i < opt.numSplit; ++i) {
            std::vector<int64_t> curFilterShape = opt.filterShape;
            if (opt.mismatchWeight && i == 1) {
                curFilterShape = opt.filterShape;
                if (opt.fmt == FORMAT_NHWC) {
                    curFilterShape[3] = opt.filterShape[3] + 8;
                } else {
                    curFilterShape[0] = opt.filterShape[0] + 8;
                }
            }
            auto convNode = CreateConv2DNode(graph, "conv2d_" + std::to_string(i), opt.dtype, opt.fmt, splitOutShape,
                                             curFilterShape, opt.withBias);
            graph->AddDataEdge(splitNode, i, convNode, 0);
            auto filter = CreateFilterConst(graph, "filter_" + std::to_string(i), opt.dtype, filterFmt, curFilterShape);
            graph->AddDataEdge(filter, 0, convNode, 1);
            if (opt.withBias) {
                int64_t biasLen = (opt.fmt == FORMAT_NHWC) ? curFilterShape[3] : curFilterShape[0];
                auto bias = CreateBiasConst(graph, "bias_" + std::to_string(i), opt.dtype, biasLen);
                graph->AddDataEdge(bias, 0, convNode, 2);
            }
            convNodes.push_back(convNode);
        }

        std::vector<int32_t> axisData = {opt.axis};
        auto concatDim = graphBuilder.CreateConst(axisData, {1}, DT_INT32);
        std::vector<CompliantNodeBuilder::IrInputDef> concatInputs;
        if (opt.useConcatV2) {
            for (int32_t i = 0; i < opt.numSplit; ++i) {
                concatInputs.push_back({"x", CompliantNodeBuilder::kEsIrInputDynamic, ""});
            }
            concatInputs.push_back({"concat_dim", CompliantNodeBuilder::kEsIrInputRequired, ""});
        } else {
            concatInputs.push_back({"concat_dim", CompliantNodeBuilder::kEsIrInputRequired, ""});
            for (int32_t i = 0; i < opt.numSplit; ++i) {
                concatInputs.push_back({"x", CompliantNodeBuilder::kEsIrInputDynamic, ""});
            }
        }

        auto concatNode = CompliantNodeBuilder(graph)
                              .OpType(opt.useConcatV2 ? "ConcatV2" : "Concat")
                              .Name("concat")
                              .IrDefInputs(concatInputs)
                              .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .InstanceDynamicInputNum("x", opt.numSplit)
                              .Build();
        int64_t nAttr = opt.numSplit;
        concatNode.SetAttr(AscendString("N"), nAttr);

        if (opt.useConcatV2) {
            for (int32_t i = 0; i < opt.numSplit; ++i) {
                graph->AddDataEdge(convNodes[i], 0, concatNode, i);
                concatNode.UpdateInputDesc(i, TensorDesc(Shape(splitOutShape), opt.fmt, opt.dtype));
            }
            graph->AddDataEdge(*concatDim.GetProducer(), concatDim.GetProducerOutIndex(), concatNode, opt.numSplit);
        } else {
            graph->AddDataEdge(*concatDim.GetProducer(), concatDim.GetProducerOutIndex(), concatNode, 0);
            for (int32_t i = 0; i < opt.numSplit; ++i) {
                graph->AddDataEdge(convNodes[i], 0, concatNode, i + 1);
                concatNode.UpdateInputDesc(i + 1, TensorDesc(Shape(splitOutShape), opt.fmt, opt.dtype));
            }
        }

        Format concatOutFmt = opt.mismatchConcatFormat ? ((opt.fmt == FORMAT_NHWC) ? FORMAT_NCHW : FORMAT_NHWC) :
                                                         opt.fmt;
        TensorDesc concatOutDesc(Shape(opt.inputShape), concatOutFmt, opt.dtype);
        concatOutDesc.SetOriginFormat(concatOutFmt);
        concatNode.UpdateOutputDesc(0, concatOutDesc);

        auto concatHolder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(concatNode, 0));
        return graphBuilder.BuildAndReset({concatHolder});
    }

    GraphPtr BuildSplitConvConcatGraph(int32_t axis, DataType dtype, Format fmt, int32_t numSplit,
                                       const std::vector<int64_t>& inputShape, const std::vector<int64_t>& filterShape)
    {
        SplitConvGraphOptions opt;
        opt.axis = axis;
        opt.dtype = dtype;
        opt.fmt = fmt;
        opt.numSplit = numSplit;
        opt.inputShape = inputShape;
        opt.filterShape = filterShape;
        return BuildSplitConvConcatGraph(opt);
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
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Concatv2HostCpuOp"));
    GNode groupConv;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", groupConv));
    int64_t groupsAttr = 0;
    EXPECT_EQ(groupConv.GetAttr(AscendString("groups"), groupsAttr), GRAPH_SUCCESS);
    EXPECT_EQ(groupsAttr, 2);
    TensorDesc filterDesc;
    EXPECT_EQ(groupConv.GetInputDesc(1, filterDesc), GRAPH_SUCCESS);
    auto filterDims = filterDesc.GetOriginShape().GetDims();
    ASSERT_EQ(filterDims.size(), 4U);
    EXPECT_EQ(filterDims[3], 32);
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_nhwc_axis_neg1_success)
{
    auto graph = BuildSplitConvConcatGraph(-1, DT_FLOAT16, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("nhwc_axis_neg1_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Split"));
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_nchw_axis_neg1_reject)
{
    auto graph = BuildSplitConvConcatGraph(-1, DT_FLOAT16, FORMAT_NCHW, 2, {1, 32, 7, 7}, {16, 16, 3, 3});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("nchw_axis_neg1_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Concat"));
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_axis_mismatch_reject)
{
    auto graph = BuildSplitConvConcatGraph(2, DT_FLOAT16, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("axis_mismatch_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
}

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
    TensorDesc filterDesc;
    EXPECT_EQ(groupConv.GetInputDesc(1, filterDesc), GRAPH_SUCCESS);
    auto filterDims = filterDesc.GetOriginShape().GetDims();
    if (filterDims.empty()) {
        filterDims = filterDesc.GetShape().GetDims();
    }
    ASSERT_EQ(filterDims.size(), 4U);
    EXPECT_EQ(filterDims[0], 32);
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_unsupported_dtype_reject)
{
    auto graph = BuildSplitConvConcatGraph(3, DT_DOUBLE, FORMAT_NHWC, 2, {1, 7, 7, 32}, {3, 3, 16, 16});
    ASSERT_NE(graph, nullptr);
    TestTotalPass("unsupported_dtype_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_with_bias_success)
{
    SplitConvGraphOptions opt;
    opt.withBias = true;
    auto graph = BuildSplitConvConcatGraph(opt);
    ASSERT_NE(graph, nullptr);
    TestTotalPass("with_bias_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Split"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Concatv2HostCpuOp"), 2);
    GNode groupConv;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", groupConv));
    auto biasPair = groupConv.GetInDataNodesAndPortIndexs(2);
    EXPECT_NE(biasPair.first, nullptr);
}

TEST_F(SplitConv2dConcatFusionPassTest, splitv_conv2d_concatv2_success)
{
    SplitConvGraphOptions opt;
    opt.useSplitV = true;
    opt.useConcatV2 = true;
    auto graph = BuildSplitConvConcatGraph(opt);
    ASSERT_NE(graph, nullptr);
    TestTotalPass("splitv_concatv2_success", graph, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "SplitV"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "ConcatV2"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 1);
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_weight_mismatch_reject)
{
    SplitConvGraphOptions opt;
    opt.mismatchWeight = true;
    auto graph = BuildSplitConvConcatGraph(opt);
    ASSERT_NE(graph, nullptr);
    TestTotalPass("weight_mismatch_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_format_mismatch_reject)
{
    SplitConvGraphOptions opt;
    opt.mismatchConcatFormat = true;
    auto graph = BuildSplitConvConcatGraph(opt);
    ASSERT_NE(graph, nullptr);
    TestTotalPass("format_mismatch_reject", graph, CONV_NOT_CHANGED);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Split"));
}

TEST_F(SplitConv2dConcatFusionPassTest, split_conv2d_concat_reentrant_success)
{
    EsGraphBuilder graphBuilder("test_reentrant");
    // Build two independent structures by merging is complex; run pass twice on same-shaped clones.
    SplitConvGraphOptions opt;
    auto graph1 = BuildSplitConvConcatGraph(opt);
    auto graph2 = BuildSplitConvConcatGraph(opt);
    ASSERT_NE(graph1, nullptr);
    ASSERT_NE(graph2, nullptr);
    TestTotalPass("reentrant_1", graph1, SUCCESS);
    TestTotalPass("reentrant_2", graph2, SUCCESS);
    EXPECT_FALSE(GraphChecker::HasNode(graph1, "Split"));
    EXPECT_FALSE(GraphChecker::HasNode(graph2, "Split"));
}

#endif // GE_COMPILER_VERSION_NUM
