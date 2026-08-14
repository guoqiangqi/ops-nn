/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/a_conv2d_mul_fusion_pass.h"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90000000U

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace Ops::NN::Conv;
using namespace ConvFusionUtils;
using namespace AConv2dMulFusion;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

namespace {
constexpr int64_t CONV2D_C = 64;
constexpr int64_t CONV3D_C = 64;
const std::vector<int64_t> CONV2D_FMAP_NHWC = {1, 28, 28, CONV2D_C};
const std::vector<int64_t> CONV2D_FILTER_HWCN = {1, 1, CONV2D_C, CONV2D_C};
const std::vector<int64_t> CONV3D_FMAP_NDHWC = {1, 16, 28, 28, CONV3D_C};
const std::vector<int64_t> CONV3D_FILTER_DHWCN = {1, 1, 1, CONV3D_C, CONV3D_C};

struct MulFusionOptions {
    bool isConv3D = false;
    DataType dtype = DT_FLOAT;
    bool withBias = true;
    std::vector<int64_t> scaleShape = {1};
    bool scaleIsConst = true;
    bool filterIsConst = true;
    bool convMultiConsumer = false;
    bool mulMultiConsumer = false;
    bool mulSingleInput = false;
};
} // namespace

class AConv2dMulFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AConv2dMulFusionPassTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AConv2dMulFusionPassTest TearDown" << std::endl; }

    GNode CreateConst(Graph* graph, const std::string& name, DataType dtype, Format fmt,
                      const std::vector<int64_t>& shape)
    {
        auto node = CompliantNodeBuilder(graph)
                        .OpType("Const")
                        .Name(name.c_str())
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
        size_t elemCount = 1;
        for (auto d : shape) {
            if (d > 0) {
                elemCount *= static_cast<size_t>(d);
            }
        }
        size_t bytes = (dtype == DT_FLOAT16) ? 2 : 4;
        std::vector<uint8_t> data(elemCount * bytes, 0);
        Tensor tensor(TensorDesc(Shape(shape), fmt, dtype));
        tensor.SetData(data.data(), data.size());
        node.SetAttr(AscendString("value"), tensor);
        TensorDesc outDesc(Shape(shape), fmt, dtype);
        outDesc.SetOriginFormat(fmt);
        outDesc.SetOriginShape(Shape(shape));
        node.UpdateOutputDesc(0, outDesc);
        return node;
    }

    GNode CreateConv2D(Graph* graph, const std::string& name, DataType dtype, Format fmt, bool withBias)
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
        TensorDesc fmapDesc(Shape(CONV2D_FMAP_NHWC), fmt, dtype);
        fmapDesc.SetOriginFormat(fmt);
        fmapDesc.SetOriginShape(Shape(CONV2D_FMAP_NHWC));
        node.UpdateInputDesc(0, fmapDesc);
        TensorDesc filterDesc(Shape(CONV2D_FILTER_HWCN), filterFmt, dtype);
        filterDesc.SetOriginFormat(filterFmt);
        filterDesc.SetOriginShape(Shape(CONV2D_FILTER_HWCN));
        node.UpdateInputDesc(1, filterDesc);
        if (withBias) {
            TensorDesc biasDesc(Shape({CONV2D_C}), FORMAT_ND, dtype);
            biasDesc.SetOriginFormat(FORMAT_ND);
            biasDesc.SetOriginShape(Shape({CONV2D_C}));
            node.UpdateInputDesc(2, biasDesc);
        }
        TensorDesc outDesc(Shape(CONV2D_FMAP_NHWC), fmt, dtype);
        outDesc.SetOriginFormat(fmt);
        outDesc.SetOriginShape(Shape(CONV2D_FMAP_NHWC));
        node.UpdateOutputDesc(0, outDesc);
        return node;
    }

    GNode CreateConv3D(Graph* graph, const std::string& name, DataType dtype, bool withBias)
    {
        auto node = CompliantNodeBuilder(graph)
                        .OpType("Conv3D")
                        .Name(name.c_str())
                        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                      {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                      {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
                                      {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}})
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
        std::vector<int64_t> strides = {1, 1, 1, 1, 1};
        std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
        std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
        int64_t groups = 1;
        int64_t offsetX = 0;
        AscendString dataFormat("NDHWC");
        node.SetAttr(AscendString("strides"), strides);
        node.SetAttr(AscendString("pads"), pads);
        node.SetAttr(AscendString("dilations"), dilations);
        node.SetAttr(AscendString("groups"), groups);
        node.SetAttr(AscendString("data_format"), dataFormat);
        node.SetAttr(AscendString("offset_x"), offsetX);

        Format filterFmt = FORMAT_DHWCN;
        TensorDesc fmapDesc(Shape(CONV3D_FMAP_NDHWC), FORMAT_NDHWC, dtype);
        fmapDesc.SetOriginFormat(FORMAT_NDHWC);
        fmapDesc.SetOriginShape(Shape(CONV3D_FMAP_NDHWC));
        node.UpdateInputDesc(0, fmapDesc);
        TensorDesc filterDesc(Shape(CONV3D_FILTER_DHWCN), filterFmt, dtype);
        filterDesc.SetOriginFormat(filterFmt);
        filterDesc.SetOriginShape(Shape(CONV3D_FILTER_DHWCN));
        node.UpdateInputDesc(1, filterDesc);
        if (withBias) {
            TensorDesc biasDesc(Shape({CONV3D_C}), FORMAT_ND, dtype);
            biasDesc.SetOriginFormat(FORMAT_ND);
            biasDesc.SetOriginShape(Shape({CONV3D_C}));
            node.UpdateInputDesc(2, biasDesc);
        }
        TensorDesc outDesc(Shape(CONV3D_FMAP_NDHWC), FORMAT_NDHWC, dtype);
        outDesc.SetOriginFormat(FORMAT_NDHWC);
        outDesc.SetOriginShape(Shape(CONV3D_FMAP_NDHWC));
        node.UpdateOutputDesc(0, outDesc);
        return node;
    }

    GNode CreateMul(Graph* graph, const std::string& name)
    {
        return CompliantNodeBuilder(graph)
            .OpType("Mul")
            .Name(name.c_str())
            .IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .Build();
    }

    GNode CreateRelu(Graph* graph, const std::string& name, DataType dtype, Format fmt,
                     const std::vector<int64_t>& shape)
    {
        auto node = CompliantNodeBuilder(graph)
                        .OpType("Relu")
                        .Name(name.c_str())
                        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
        TensorDesc inDesc(Shape(shape), fmt, dtype);
        inDesc.SetOriginFormat(fmt);
        inDesc.SetOriginShape(Shape(shape));
        node.UpdateInputDesc(0, inDesc);
        node.UpdateOutputDesc(0, inDesc);
        return node;
    }

    GraphPtr BuildMulFusionGraph(const std::string& tag, const MulFusionOptions& opt)
    {
        EsGraphBuilder graphBuilder(tag.c_str());
        DataType dtype = opt.dtype;
        Format fmt = opt.isConv3D ? FORMAT_NDHWC : FORMAT_NHWC;
        const auto& fmapShape = opt.isConv3D ? CONV3D_FMAP_NDHWC : CONV2D_FMAP_NHWC;

        int32_t inputIdx = 0;
        auto fmap = graphBuilder.CreateInput(inputIdx++, "fmap", dtype, fmt, fmapShape);
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

        GNode conv = opt.isConv3D ? CreateConv3D(graph, "conv", dtype, opt.withBias) :
                                     CreateConv2D(graph, "conv", dtype, fmt, opt.withBias);
        graph->AddDataEdge(*fmap.GetProducer(), fmap.GetProducerOutIndex(), conv, 0);

        if (opt.filterIsConst) {
            Format filterFmt = opt.isConv3D ? FORMAT_DHWCN : ((fmt == FORMAT_NHWC) ? FORMAT_HWCN : FORMAT_NCHW);
            const auto& filterShape = opt.isConv3D ? CONV3D_FILTER_DHWCN : CONV2D_FILTER_HWCN;
            GNode filter = CreateConst(graph, "filter", dtype, filterFmt, filterShape);
            graph->AddDataEdge(filter, 0, conv, 1);
        } else {
            auto filterInput = graphBuilder.CreateInput(inputIdx++, "filter_data", dtype, FORMAT_ND, CONV2D_FILTER_HWCN);
            graph->AddDataEdge(*filterInput.GetProducer(), filterInput.GetProducerOutIndex(), conv, 1);
        }

        if (opt.withBias) {
            GNode bias = CreateConst(graph, "bias", dtype, FORMAT_ND, {CONV2D_C});
            graph->AddDataEdge(bias, 0, conv, 2);
        }

        GNode mul = CreateMul(graph, "mul");
        graph->AddDataEdge(conv, 0, mul, 0);
        if (!opt.mulSingleInput) {
            if (opt.scaleIsConst) {
                GNode scale = CreateConst(graph, "scale", dtype, FORMAT_ND, opt.scaleShape);
                graph->AddDataEdge(scale, 0, mul, 1);
            } else {
                auto scaleInput = graphBuilder.CreateInput(inputIdx++, "scale_data", dtype, FORMAT_ND, opt.scaleShape);
                graph->AddDataEdge(*scaleInput.GetProducer(), scaleInput.GetProducerOutIndex(), mul, 1);
            }
        }

        GNode relu = CreateRelu(graph, "relu", dtype, fmt, fmapShape);
        graph->AddDataEdge(mul, 0, relu, 0);

        std::vector<EsTensorHolder> outputs;
        auto reluHolder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(relu, 0));
        outputs.push_back(reluHolder);

        if (opt.convMultiConsumer) {
            GNode extra = CreateRelu(graph, "extra_conv_consumer", dtype, fmt, fmapShape);
            graph->AddDataEdge(conv, 0, extra, 0);
            auto extraHolder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(extra, 0));
            outputs.push_back(extraHolder);
        }
        if (opt.mulMultiConsumer) {
            GNode extra = CreateRelu(graph, "extra_mul_consumer", dtype, fmt, fmapShape);
            graph->AddDataEdge(mul, 0, extra, 0);
            auto extraHolder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(extra, 0));
            outputs.push_back(extraHolder);
        }

        return graphBuilder.BuildAndReset(outputs);
    }

    void TestTotalPass(const std::string& passName, GraphPtr& graph, Status expectRes)
    {
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        CustomPassContext passContext;
        passContext.SetPassName(FUSION_NAME.c_str());
        AConv2dMulFusionPass pass;
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectRes);
    }

    bool VerifyProducerType(GraphPtr& graph, const std::string& nodeType, int32_t inputIdx,
                             const std::string& expectProducerType)
    {
        GNode node;
        if (!GraphChecker::FindFirstNodeByOpType(graph, nodeType, node)) {
            return false;
        }
        std::string producerType;
        return GraphChecker::GetInputProducerType(node, inputIdx, producerType) && producerType == expectProducerType;
    }
};

// ==========================================================================================
// Success: Conv2D with bias, scale[1] (legacy UT semantics)
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv2d_bias_scale1_success)
{
    MulFusionOptions opt;
    opt.isConv3D = false;
    opt.withBias = true;
    opt.scaleShape = {1};
    auto graph = BuildMulFusionGraph("conv2d_bias_scale1", opt);
    TestTotalPass("conv2d_bias_scale1", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 2);
    EXPECT_TRUE(VerifyProducerType(graph, "Conv2D", 1, "Mul"));
    EXPECT_TRUE(VerifyProducerType(graph, "Conv2D", 2, "Mul"));
    EXPECT_TRUE(VerifyProducerType(graph, "Relu", 0, "Conv2D"));
}

// ==========================================================================================
// Success: Conv2D without bias, scale scalar
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv2d_nobias_scalar_success)
{
    MulFusionOptions opt;
    opt.withBias = false;
    opt.scaleShape = {};
    auto graph = BuildMulFusionGraph("conv2d_nobias_scalar", opt);
    TestTotalPass("conv2d_nobias_scalar", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
    EXPECT_TRUE(VerifyProducerType(graph, "Conv2D", 1, "Mul"));
}

// ==========================================================================================
// Success: Conv2D channel-wise scale[C]
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv2d_channelwise_success)
{
    MulFusionOptions opt;
    opt.scaleShape = {CONV2D_C};
    auto graph = BuildMulFusionGraph("conv2d_channelwise", opt);
    TestTotalPass("conv2d_channelwise", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 2);
    EXPECT_TRUE(VerifyProducerType(graph, "Conv2D", 1, "Mul"));
}

// ==========================================================================================
// Success: Conv3D with bias, scale[C]
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv3d_bias_scaleC_success)
{
    MulFusionOptions opt;
    opt.isConv3D = true;
    opt.scaleShape = {CONV3D_C};
    auto graph = BuildMulFusionGraph("conv3d_bias_scaleC", opt);
    TestTotalPass("conv3d_bias_scaleC", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv3D"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 2);
    EXPECT_TRUE(VerifyProducerType(graph, "Conv3D", 1, "Mul"));
    EXPECT_TRUE(VerifyProducerType(graph, "Conv3D", 2, "Mul"));
}

// ==========================================================================================
// Success: Conv3D scale[1,1,1,1,C]
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv3d_scale5d_success)
{
    MulFusionOptions opt;
    opt.isConv3D = true;
    opt.scaleShape = {1, 1, 1, 1, CONV3D_C};
    auto graph = BuildMulFusionGraph("conv3d_scale5d", opt);
    TestTotalPass("conv3d_scale5d", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 2);
    EXPECT_TRUE(VerifyProducerType(graph, "Conv3D", 1, "Mul"));
}

// ==========================================================================================
// No fusion: conv multi-consumer
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv_multi_consumer_reject)
{
    MulFusionOptions opt;
    opt.convMultiConsumer = true;
    auto graph = BuildMulFusionGraph("conv_multi_consumer", opt);
    TestTotalPass("conv_multi_consumer", graph, CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
}

// ==========================================================================================
// No fusion: scale not Const
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, scale_not_const_reject)
{
    MulFusionOptions opt;
    opt.scaleIsConst = false;
    opt.scaleShape = {1};
    auto graph = BuildMulFusionGraph("scale_not_const", opt);
    TestTotalPass("scale_not_const", graph, CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
}

// ==========================================================================================
// No fusion: filter not Const
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, filter_not_const_reject)
{
    MulFusionOptions opt;
    opt.filterIsConst = false;
    auto graph = BuildMulFusionGraph("filter_not_const", opt);
    TestTotalPass("filter_not_const", graph, CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
}

// ==========================================================================================
// No fusion: scale shape mismatch
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, scale_shape_mismatch_reject)
{
    MulFusionOptions opt;
    opt.scaleShape = {2};
    auto graph = BuildMulFusionGraph("scale_shape_mismatch", opt);
    TestTotalPass("scale_shape_mismatch", graph, CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
}

// ==========================================================================================
// No fusion: Conv3D mul multi-consumer
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, conv3d_mul_multi_consumer_reject)
{
    MulFusionOptions opt;
    opt.isConv3D = true;
    opt.mulMultiConsumer = true;
    auto graph = BuildMulFusionGraph("conv3d_mul_multi_consumer", opt);
    TestTotalPass("conv3d_mul_multi_consumer", graph, CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
}

// ==========================================================================================
// No fusion: mul single connected input
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, mul_single_input_reject)
{
    MulFusionOptions opt;
    opt.mulSingleInput = true;
    auto graph = BuildMulFusionGraph("mul_single_input", opt);
    TestTotalPass("mul_single_input", graph, CONV_NOT_CHANGED);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 1);
}

// ==========================================================================================
// Reentrant: two independent conv->mul chains, InitMember clears state
// ==========================================================================================
TEST_F(AConv2dMulFusionPassTest, reentrant_two_chains)
{
    EsGraphBuilder graphBuilder("reentrant_two_chains");
    DataType dtype = DT_FLOAT;
    Graph* geGraph = graphBuilder.GetCGraphBuilder()->GetGraph();

    std::vector<EsTensorHolder> outputs;
    int32_t inputIdx = 0;
    for (int32_t i = 0; i < 2; ++i) {
        std::string suffix = std::to_string(i);
        auto fmap = graphBuilder.CreateInput(inputIdx++, ("fmap" + suffix).c_str(), dtype, FORMAT_NHWC, CONV2D_FMAP_NHWC);
        GNode conv = CreateConv2D(geGraph, "conv" + suffix, dtype, FORMAT_NHWC, true);
        geGraph->AddDataEdge(*fmap.GetProducer(), fmap.GetProducerOutIndex(), conv, 0);
        GNode filter = CreateConst(geGraph, "filter" + suffix, dtype, FORMAT_HWCN, CONV2D_FILTER_HWCN);
        geGraph->AddDataEdge(filter, 0, conv, 1);
        GNode bias = CreateConst(geGraph, "bias" + suffix, dtype, FORMAT_ND, {CONV2D_C});
        geGraph->AddDataEdge(bias, 0, conv, 2);
        GNode mul = CreateMul(geGraph, "mul" + suffix);
        geGraph->AddDataEdge(conv, 0, mul, 0);
        GNode scale = CreateConst(geGraph, "scale" + suffix, dtype, FORMAT_ND, {1});
        geGraph->AddDataEdge(scale, 0, mul, 1);
        GNode relu = CreateRelu(geGraph, "relu" + suffix, dtype, FORMAT_NHWC, CONV2D_FMAP_NHWC);
        geGraph->AddDataEdge(mul, 0, relu, 0);
        auto holder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(relu, 0));
        outputs.push_back(holder);
    }

    GraphPtr graph(graphBuilder.BuildAndReset(outputs));
    TestTotalPass("reentrant_two_chains", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 2);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Mul"), 4);
}

#endif
