/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <functional>
#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/pad_conv2d_fusion_pass.h"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90000000U

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace PadConv2dFusion;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

namespace {
const std::string PAD_TYPE = "Pad";
const std::string PADV3_TYPE = "PadV3";
const std::string SOC_ASCEND950 = "Ascend950";
const std::string SOC_MC62 = "MC62";
const std::vector<int64_t> PADDINGS_CONST_DIMS = {4, 2};
const std::vector<int64_t> UNKNOWN_PAD_OUT_SHAPE = {-1, 230, 230, 3};

struct PadConvOptions {
    std::string graphName = "test_pad_conv2d";
    std::string padType = PADV3_TYPE;
    std::string padMode = "constant";
    DataType dtype = DT_FLOAT;
    Format fmt = FORMAT_NHWC;
    Format padInputFormat = FORMAT_NHWC;
    Format filterFmt = FORMAT_HWCN;
    std::vector<int64_t> dataShape = {1, 224, 224, 3};
    std::vector<int64_t> padOutShape = {1, 230, 230, 3};
    std::vector<int64_t> convOutShape = {1, 112, 112, 64};
    std::vector<int64_t> filterShape = {7, 7, 3, 64};
    // [batch_before, batch_after, h_before, h_after, w_before, w_after, c_before, c_after] for NHWC
    std::vector<int32_t> paddings = {0, 0, 3, 3, 3, 3, 0, 0};
    std::vector<int64_t> convPads = {0, 0, 0, 0};
    bool paddingsContiguous = true;
    bool paddingsInt64 = false;
    bool withConstantValues = false;
    float constantValue = 0.0f;
    bool twoConv = false;
    bool extraConsumer = false;
    bool withBackward = false;
    bool ctrlEdgeToConv = false;
    bool ctrlEdgeToOther = false;
    bool unknownPadShape = false;
};
} // namespace

class PadConv2dFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "PadConv2dFusionPassTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "PadConv2dFusionPassTest TearDown" << std::endl; }

    void SetupSoc(const std::string& shortSoc, bool supportDn2Nz = false)
    {
        PlatformInfo platformInfo;
        OptionalInfo optiInfo;
        optiInfo.soc_version = shortSoc;
        platformInfo.str_info.short_soc_version = shortSoc;
        if (supportDn2Nz) {
            platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_dn2nz"] = {"f16,f32"};
        }
        PlatformInfoManager::Instance().platform_info_map_[shortSoc] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }

    GNode CreateConstNode(Graph* graph, const std::string& name, DataType dtype, Format fmt,
                          const std::vector<int64_t>& shape)
    {
        GNode node = CompliantNodeBuilder(graph)
                         .OpType("Const")
                         .Name(name.c_str())
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
        node.UpdateOutputDesc(0, BuildTensorDesc(dtype, fmt, shape));
        return node;
    }

    GNode CreateSingleIoNode(Graph* graph, const std::string& opType, const std::string& name, const TensorDesc& desc)
    {
        GNode node = CompliantNodeBuilder(graph)
                         .OpType(opType.c_str())
                         .Name(name.c_str())
                         .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
        node.UpdateInputDesc(0, desc);
        node.UpdateOutputDesc(0, desc);
        return node;
    }

    GNode CreateConv2DNode(Graph* graph, const std::string& name, const PadConvOptions& opt)
    {
        GNode node = CompliantNodeBuilder(graph)
                         .OpType("Conv2D")
                         .Name(name.c_str())
                         .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
                                       {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}})
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
        std::vector<int64_t> strides = {1, 2, 2, 1};
        std::vector<int64_t> dilations = {1, 1, 1, 1};
        std::vector<int64_t> pads = opt.convPads;
        int64_t groups = 1;
        AscendString dataFormat(opt.fmt == FORMAT_NHWC ? "NHWC" : "NCHW");
        node.SetAttr(AscendString("strides"), strides);
        node.SetAttr(AscendString("dilations"), dilations);
        node.SetAttr(AscendString("pads"), pads);
        node.SetAttr(AscendString("groups"), groups);
        node.SetAttr(AscendString("data_format"), dataFormat);
        node.UpdateInputDesc(0, BuildTensorDesc(opt.dtype, opt.fmt, opt.padOutShape));
        node.UpdateInputDesc(1, BuildTensorDesc(opt.dtype, opt.filterFmt, opt.filterShape));
        node.UpdateOutputDesc(0, BuildTensorDesc(opt.dtype, opt.fmt, opt.convOutShape));
        return node;
    }

    GNode CreatePadNode(EsGraphBuilder& graphBuilder, const PadConvOptions& opt, const EsTensorHolder& input)
    {
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
        std::vector<CompliantNodeBuilder::IrInputDef> padInputs = {
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"paddings", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        if (opt.padType == PADV3_TYPE) {
            padInputs.push_back({"constant_values", CompliantNodeBuilder::kEsIrInputOptional, ""});
        }
        GNode padNode = CompliantNodeBuilder(graph)
                            .OpType(opt.padType.c_str())
                            .Name("pad")
                            .IrDefInputs(padInputs)
                            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                            .Build();
        if (opt.padType == PADV3_TYPE) {
            AscendString padMode(opt.padMode.c_str());
            bool paddingsContiguous = opt.paddingsContiguous;
            padNode.SetAttr(AscendString("mode"), padMode);
            padNode.SetAttr(AscendString("paddings_contiguous"), paddingsContiguous);
        }

        DataType paddingsDtype = opt.paddingsInt64 ? DT_INT64 : DT_INT32;
        padNode.UpdateInputDesc(0, BuildTensorDesc(opt.dtype, opt.padInputFormat, opt.dataShape));
        padNode.UpdateInputDesc(1, BuildTensorDesc(paddingsDtype, FORMAT_ND, PADDINGS_CONST_DIMS));
        padNode.UpdateOutputDesc(
            0, BuildTensorDesc(opt.dtype, opt.fmt, opt.unknownPadShape ? UNKNOWN_PAD_OUT_SHAPE : opt.padOutShape));
        graph->AddDataEdge(*input.GetProducer(), input.GetProducerOutIndex(), padNode, 0);

        if (opt.paddingsInt64) {
            std::vector<int64_t> paddingsData(opt.paddings.begin(), opt.paddings.end());
            auto paddingsConst = graphBuilder.CreateConst(paddingsData, PADDINGS_CONST_DIMS);
            graph->AddDataEdge(*paddingsConst.GetProducer(), paddingsConst.GetProducerOutIndex(), padNode, 1);
        } else {
            auto paddingsConst = graphBuilder.CreateConst(opt.paddings, PADDINGS_CONST_DIMS);
            graph->AddDataEdge(*paddingsConst.GetProducer(), paddingsConst.GetProducerOutIndex(), padNode, 1);
        }

        if (opt.withConstantValues) {
            std::vector<float> constantValues = {opt.constantValue};
            auto constantConst = graphBuilder.CreateConst(constantValues, {1});
            padNode.UpdateInputDesc(2, BuildTensorDesc(DT_FLOAT, FORMAT_ND, {1}));
            graph->AddDataEdge(*constantConst.GetProducer(), constantConst.GetProducerOutIndex(), padNode, 2);
        }
        return padNode;
    }

    // pad -> dw, grads -> dbn -> dw/dx, dx -> slice -> relu
    void AddBackwardPath(EsGraphBuilder& graphBuilder, const PadConvOptions& opt, GNode& padNode, GNode& filterConst,
                         std::vector<EsTensorHolder>& outputs)
    {
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
        auto gradInput = graphBuilder.CreateInput(1, "grads", opt.dtype, opt.fmt, opt.convOutShape);
        TensorDesc gradDesc = BuildTensorDesc(opt.dtype, opt.fmt, opt.convOutShape);
        TensorDesc padOutDesc = BuildTensorDesc(opt.dtype, opt.fmt, opt.padOutShape);
        TensorDesc dataDesc = BuildTensorDesc(opt.dtype, opt.fmt, opt.dataShape);

        GNode dbnNode = CreateSingleIoNode(graph, "BNTrainingReduceGrad", "dbn", gradDesc);
        graph->AddDataEdge(*gradInput.GetProducer(), gradInput.GetProducerOutIndex(), dbnNode, 0);

        GNode dwNode = CompliantNodeBuilder(graph)
                           .OpType("Conv2DBackpropFilterD")
                           .Name("dw")
                           .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                           .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .Build();
        std::vector<int64_t> dwPads = opt.convPads;
        dwNode.SetAttr(AscendString("pads"), dwPads);
        dwNode.UpdateInputDesc(0, padOutDesc);
        dwNode.UpdateInputDesc(1, gradDesc);
        dwNode.UpdateOutputDesc(0, BuildTensorDesc(opt.dtype, opt.filterFmt, opt.filterShape));
        graph->AddDataEdge(padNode, 0, dwNode, 0);
        graph->AddDataEdge(dbnNode, 0, dwNode, 1);

        GNode dxNode = CompliantNodeBuilder(graph)
                           .OpType("Conv2DBackpropInputD")
                           .Name("dx")
                           .IrDefInputs({{"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                           .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .Build();
        std::vector<int64_t> dxPads = opt.convPads;
        dxNode.SetAttr(AscendString("pads"), dxPads);
        dxNode.UpdateInputDesc(0, BuildTensorDesc(opt.dtype, opt.filterFmt, opt.filterShape));
        dxNode.UpdateInputDesc(1, gradDesc);
        dxNode.UpdateOutputDesc(0, padOutDesc);
        graph->AddDataEdge(filterConst, 0, dxNode, 0);
        graph->AddDataEdge(dbnNode, 0, dxNode, 1);

        GNode sliceNode = CreateSingleIoNode(graph, "Slice", "slice", padOutDesc);
        sliceNode.UpdateOutputDesc(0, dataDesc);
        graph->AddDataEdge(dxNode, 0, sliceNode, 0);

        GNode sliceConsumer = CreateSingleIoNode(graph, "Relu", "slice_relu", dataDesc);
        graph->AddDataEdge(sliceNode, 0, sliceConsumer, 0);

        outputs.emplace_back(EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(dwNode, 0)));
        outputs.emplace_back(
            EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(sliceConsumer, 0)));
    }

    GraphPtr BuildPadConvGraph(const PadConvOptions& opt)
    {
        EsGraphBuilder graphBuilder(opt.graphName.c_str());
        auto input = graphBuilder.CreateInput(0, "data", opt.dtype, opt.fmt, opt.dataShape);
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

        GNode padNode = CreatePadNode(graphBuilder, opt, input);
        GNode filterConst = CreateConstNode(graph, "filter", opt.dtype, opt.filterFmt, opt.filterShape);
        GNode convNode = CreateConv2DNode(graph, "conv2d", opt);
        graph->AddDataEdge(padNode, 0, convNode, 0);
        graph->AddDataEdge(filterConst, 0, convNode, 1);

        std::vector<EsTensorHolder> outputs;
        outputs.emplace_back(EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(convNode, 0)));

        if (opt.twoConv) {
            GNode secondConv = CreateConv2DNode(graph, "conv2d_1", opt);
            graph->AddDataEdge(padNode, 0, secondConv, 0);
            graph->AddDataEdge(filterConst, 0, secondConv, 1);
            outputs.emplace_back(
                EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(secondConv, 0)));
        }
        if (opt.extraConsumer) {
            GNode padConsumer = CreateSingleIoNode(graph, "Relu", "pad_relu",
                                                   BuildTensorDesc(opt.dtype, opt.fmt, opt.padOutShape));
            graph->AddDataEdge(padNode, 0, padConsumer, 0);
            outputs.emplace_back(
                EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(padConsumer, 0)));
        }
        if (opt.withBackward) {
            AddBackwardPath(graphBuilder, opt, padNode, filterConst, outputs);
        }
        if (opt.ctrlEdgeToConv) {
            graph->AddControlEdge(padNode, convNode);
        }
        if (opt.ctrlEdgeToOther) {
            GNode convConsumer = CreateSingleIoNode(graph, "Relu", "conv_relu",
                                                    BuildTensorDesc(opt.dtype, opt.fmt, opt.convOutShape));
            graph->AddDataEdge(convNode, 0, convConsumer, 0);
            graph->AddControlEdge(padNode, convConsumer);
            outputs.emplace_back(
                EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(convConsumer, 0)));
        }
        return graphBuilder.BuildAndReset(outputs);
    }

    GraphPtr BuildTwoPadConvGraph()
    {
        PadConvOptions opt;
        opt.graphName = "test_two_pad_conv2d";
        EsGraphBuilder graphBuilder(opt.graphName.c_str());
        Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

        std::vector<EsTensorHolder> outputs;
        for (int32_t idx = 0; idx < 2; ++idx) {
            std::string suffix = "_" + std::to_string(idx);
            auto input = graphBuilder.CreateInput(idx, ("data" + suffix).c_str(), opt.dtype, opt.fmt, opt.dataShape);
            std::vector<CompliantNodeBuilder::IrInputDef> padInputs = {
                {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"paddings", CompliantNodeBuilder::kEsIrInputRequired, ""}};
            GNode padNode = CompliantNodeBuilder(graph)
                                .OpType(PAD_TYPE.c_str())
                                .Name(("pad" + suffix).c_str())
                                .IrDefInputs(padInputs)
                                .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                .Build();
            padNode.UpdateInputDesc(0, BuildTensorDesc(opt.dtype, opt.fmt, opt.dataShape));
            padNode.UpdateInputDesc(1, BuildTensorDesc(DT_INT32, FORMAT_ND, PADDINGS_CONST_DIMS));
            padNode.UpdateOutputDesc(0, BuildTensorDesc(opt.dtype, opt.fmt, opt.padOutShape));
            auto paddingsConst = graphBuilder.CreateConst(opt.paddings, PADDINGS_CONST_DIMS);
            graph->AddDataEdge(*input.GetProducer(), input.GetProducerOutIndex(), padNode, 0);
            graph->AddDataEdge(*paddingsConst.GetProducer(), paddingsConst.GetProducerOutIndex(), padNode, 1);

            GNode filterConst = CreateConstNode(graph, "filter" + suffix, opt.dtype, opt.filterFmt, opt.filterShape);
            GNode convNode = CreateConv2DNode(graph, "conv2d" + suffix, opt);
            graph->AddDataEdge(padNode, 0, convNode, 0);
            graph->AddDataEdge(filterConst, 0, convNode, 1);
            outputs.emplace_back(EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(convNode, 0)));
        }
        return graphBuilder.BuildAndReset(outputs);
    }

    void TestTotalPass(const std::string& passName, GraphPtr& graph, Status expectRes)
    {
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        PadConv2dFusionPass pass;
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectRes);
    }

    void ExpectConvPads(GraphPtr& graph, const std::string& convName, const std::vector<int64_t>& expectPads)
    {
        GNode convNode;
        ASSERT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, convName, convNode));
        std::vector<int64_t> pads;
        ASSERT_TRUE(GraphChecker::GetListIntAttr(convNode, "pads", pads));
        EXPECT_EQ(pads, expectPads);
    }
};

// ==========================================================================================
// Fusion success: Pad / PadV3, NCHW / NHWC, contiguous / non-contiguous, int32 / int64
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, fusion_success)
{
    struct Point {
        const char* pointName;
        std::function<PadConvOptions()> makeOptions;
    } const points[] = {
        {"pad_nhwc",
         []() {
             PadConvOptions opt;
             opt.padType = PAD_TYPE;
             return opt;
         }},
        {"pad_nchw",
         []() {
             PadConvOptions opt;
             opt.padType = PAD_TYPE;
             opt.fmt = FORMAT_NCHW;
             opt.padInputFormat = FORMAT_NCHW;
             opt.filterFmt = FORMAT_NCHW;
             opt.dataShape = {1, 3, 224, 224};
             opt.padOutShape = {1, 3, 230, 230};
             opt.convOutShape = {1, 64, 112, 112};
             opt.filterShape = {64, 3, 7, 7};
             opt.paddings = {0, 0, 0, 0, 3, 3, 3, 3};
             return opt;
         }},
        {"padv3_contiguous",
         []() {
             PadConvOptions opt;
             return opt;
         }},
        {"padv3_non_contiguous",
         []() {
             PadConvOptions opt;
             opt.paddingsContiguous = false;
             opt.paddings = {0, 3, 3, 0, 0, 3, 3, 0};
             return opt;
         }},
        {"padv3_int64_paddings",
         []() {
             PadConvOptions opt;
             opt.paddingsInt64 = true;
             return opt;
         }},
        {"padv3_constant_value_zero",
         []() {
             PadConvOptions opt;
             opt.withConstantValues = true;
             opt.constantValue = 0.0f;
             return opt;
         }},
        {"pad_with_control_edge_to_conv",
         []() {
             PadConvOptions opt;
             opt.padType = PAD_TYPE;
             opt.ctrlEdgeToConv = true;
             return opt;
         }},
    };

    for (const auto& point : points) {
        SCOPED_TRACE(point.pointName);
        SetupSoc(SOC_ASCEND950);
        PadConvOptions opt = point.makeOptions();
        opt.graphName = std::string("fusion_success_") + point.pointName;
        auto graph = BuildPadConvGraph(opt);
        TestTotalPass(opt.graphName, graph, SUCCESS);

        EXPECT_FALSE(GraphChecker::HasNode(graph, opt.padType));
        ExpectConvPads(graph, "conv2d", {3, 3, 3, 3});
        std::string producerType;
        GNode convNode;
        ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", convNode));
        EXPECT_TRUE(GraphChecker::GetInputProducerType(convNode, 0, producerType));
        EXPECT_EQ(producerType, "Data");
    }
}

// ==========================================================================================
// Fusion success: conv pads are accumulated with pad paddings
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, conv_pads_accumulated)
{
    SetupSoc(SOC_ASCEND950);
    PadConvOptions opt;
    opt.graphName = "conv_pads_accumulated";
    opt.convPads = {1, 2, 3, 4};
    auto graph = BuildPadConvGraph(opt);
    TestTotalPass(opt.graphName, graph, SUCCESS);

    ExpectConvPads(graph, "conv2d", {4, 5, 6, 7});
}

// ==========================================================================================
// Attr verification: padding / auto_pad depend on the dn2nz capability
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, padding_attr_without_dn2nz)
{
    SetupSoc(SOC_ASCEND950);
    PadConvOptions opt;
    opt.graphName = "padding_attr_without_dn2nz";
    auto graph = BuildPadConvGraph(opt);
    TestTotalPass(opt.graphName, graph, SUCCESS);

    GNode convNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", convNode));
    std::string padding;
    EXPECT_TRUE(GraphChecker::GetNodeStringAttr(convNode, "padding", padding));
    EXPECT_EQ(padding, "SAME");
    std::string autoPad;
    EXPECT_FALSE(GraphChecker::GetNodeStringAttr(convNode, "auto_pad", autoPad));
}

TEST_F(PadConv2dFusionPassTest, padding_attr_with_dn2nz)
{
    SetupSoc(SOC_ASCEND950, true);
    PadConvOptions opt;
    opt.graphName = "padding_attr_with_dn2nz";
    auto graph = BuildPadConvGraph(opt);
    TestTotalPass(opt.graphName, graph, SUCCESS);

    GNode convNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2D", convNode));
    std::string padding;
    EXPECT_TRUE(GraphChecker::GetNodeStringAttr(convNode, "padding", padding));
    EXPECT_EQ(padding, "EXPLICIT");
    std::string autoPad;
    EXPECT_TRUE(GraphChecker::GetNodeStringAttr(convNode, "auto_pad", autoPad));
    EXPECT_EQ(autoPad, "NOTSET");
}

// ==========================================================================================
// No fusion: topology, pad value, format and PadV3 attr restrictions
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, no_fusion)
{
    struct Point {
        const char* pointName;
        std::function<PadConvOptions()> makeOptions;
    } const points[] = {
        {"two_conv2d_consumers",
         []() {
             PadConvOptions opt;
             opt.twoConv = true;
             return opt;
         }},
        {"consumer_is_not_cube",
         []() {
             PadConvOptions opt;
             opt.extraConsumer = true;
             return opt;
         }},
        {"control_edge_to_other_node",
         []() {
             PadConvOptions opt;
             opt.ctrlEdgeToOther = true;
             return opt;
         }},
        {"batch_channel_pad_not_zero",
         []() {
             PadConvOptions opt;
             opt.paddings = {1, 1, 3, 3, 3, 3, 0, 0};
             return opt;
         }},
        {"pad_value_negative",
         []() {
             PadConvOptions opt;
             opt.paddings = {0, 0, -1, 3, 3, 3, 0, 0};
             return opt;
         }},
        {"combined_pad_out_of_range",
         []() {
             PadConvOptions opt;
             opt.paddings = {0, 0, 255, 3, 3, 3, 0, 0};
             opt.convPads = {1, 0, 0, 0};
             return opt;
         }},
        {"conv_pads_negative",
         []() {
             PadConvOptions opt;
             opt.convPads = {-1, 0, 0, 0};
             return opt;
         }},
        {"pad_input_format_unsupported",
         []() {
             PadConvOptions opt;
             opt.padInputFormat = FORMAT_ND;
             return opt;
         }},
        {"padv3_mode_not_constant",
         []() {
             PadConvOptions opt;
             opt.padMode = "reflect";
             return opt;
         }},
        {"padv3_constant_value_not_zero",
         []() {
             PadConvOptions opt;
             opt.withConstantValues = true;
             opt.constantValue = 1.0f;
             return opt;
         }},
        {"pad_unknown_shape",
         []() {
             PadConvOptions opt;
             opt.unknownPadShape = true;
             return opt;
         }},
    };

    for (const auto& point : points) {
        SCOPED_TRACE(point.pointName);
        SetupSoc(SOC_ASCEND950);
        PadConvOptions opt = point.makeOptions();
        opt.graphName = std::string("no_fusion_") + point.pointName;
        auto graph = BuildPadConvGraph(opt);
        TestTotalPass(opt.graphName, graph, CONV_NOT_CHANGED);

        EXPECT_TRUE(GraphChecker::HasNode(graph, opt.padType));
    }
}

// ==========================================================================================
// Soc branch: filter H less than pad H is rejected on non 3510 soc only
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, filter_h_less_than_pad_reject_on_mc62)
{
    struct Point {
        const char* pointName;
        Format fmt;
        Format filterFmt;
        std::vector<int64_t> filterShape;
        std::vector<int32_t> paddings;
    } const points[] = {
        {"hwcn", FORMAT_NHWC, FORMAT_HWCN, {3, 3, 3, 64}, {0, 0, 3, 3, 3, 3, 0, 0}},
        {"nchw", FORMAT_NCHW, FORMAT_NCHW, {64, 3, 3, 3}, {0, 0, 0, 0, 3, 3, 3, 3}},
    };

    for (const auto& point : points) {
        SCOPED_TRACE(point.pointName);
        PadConvOptions opt;
        opt.graphName = std::string("filter_h_less_than_pad_") + point.pointName;
        opt.fmt = point.fmt;
        opt.padInputFormat = point.fmt;
        opt.filterFmt = point.filterFmt;
        opt.filterShape = point.filterShape;
        opt.paddings = point.paddings;
        if (point.fmt == FORMAT_NCHW) {
            opt.dataShape = {1, 3, 224, 224};
            opt.padOutShape = {1, 3, 230, 230};
            opt.convOutShape = {1, 64, 112, 112};
        }

        SetupSoc(SOC_MC62);
        auto rejectGraph = BuildPadConvGraph(opt);
        TestTotalPass(opt.graphName + "_mc62", rejectGraph, CONV_NOT_CHANGED);
        EXPECT_TRUE(GraphChecker::HasNode(rejectGraph, opt.padType));

        SetupSoc(SOC_ASCEND950);
        auto successGraph = BuildPadConvGraph(opt);
        TestTotalPass(opt.graphName + "_ascend950", successGraph, SUCCESS);
        EXPECT_FALSE(GraphChecker::HasNode(successGraph, opt.padType));
    }
}

// ==========================================================================================
// Backward path: slice removed and dx attrs updated on non 3510 soc, rejected on 3510
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, backward_path_slice_removed_on_mc62)
{
    SetupSoc(SOC_MC62);
    PadConvOptions opt;
    opt.graphName = "backward_path_slice_removed";
    opt.withBackward = true;
    auto graph = BuildPadConvGraph(opt);
    TestTotalPass(opt.graphName, graph, SUCCESS);

    EXPECT_FALSE(GraphChecker::HasNode(graph, "PadV3"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Slice"));
    ExpectConvPads(graph, "conv2d", {3, 3, 3, 3});
    ExpectConvPads(graph, "dw", {3, 3, 3, 3});
    ExpectConvPads(graph, "dx", {3, 3, 3, 3});

    GNode dxNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2DBackpropInputD", dxNode));
    std::string dxPadding;
    EXPECT_TRUE(GraphChecker::GetNodeStringAttr(dxNode, "padding", dxPadding));
    EXPECT_EQ(dxPadding, "SAME");
    std::vector<int64_t> inputSize;
    EXPECT_TRUE(GraphChecker::GetListIntAttr(dxNode, "input_size", inputSize));
    EXPECT_EQ(inputSize, opt.dataShape);
    std::vector<int64_t> dxOutShape;
    EXPECT_TRUE(GraphChecker::GetOriginShape(dxNode, 0, true, dxOutShape));
    EXPECT_EQ(dxOutShape, opt.dataShape);

    GNode reluNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Relu", reluNode));
    std::string producerType;
    EXPECT_TRUE(GraphChecker::GetInputProducerType(reluNode, 0, producerType));
    EXPECT_EQ(producerType, "Conv2DBackpropInputD");

    GNode dwNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Conv2DBackpropFilterD", dwNode));
    EXPECT_TRUE(GraphChecker::GetInputProducerType(dwNode, 0, producerType));
    EXPECT_EQ(producerType, "Data");
}

TEST_F(PadConv2dFusionPassTest, backward_path_reject_on_ascend950)
{
    SetupSoc(SOC_ASCEND950);
    PadConvOptions opt;
    opt.graphName = "backward_path_reject";
    opt.withBackward = true;
    auto graph = BuildPadConvGraph(opt);
    TestTotalPass(opt.graphName, graph, CONV_NOT_CHANGED);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "PadV3"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Slice"));
}

// ==========================================================================================
// Reentrant: two independent Pad -> Conv2D structures in one graph
// ==========================================================================================
TEST_F(PadConv2dFusionPassTest, reentrant_two_structures)
{
    SetupSoc(SOC_ASCEND950);
    auto graph = BuildTwoPadConvGraph();
    TestTotalPass("reentrant_two_structures", graph, SUCCESS);

    EXPECT_FALSE(GraphChecker::HasNode(graph, "Pad"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 2);
    ExpectConvPads(graph, "conv2d_0", {3, 3, 3, 3});
    ExpectConvPads(graph, "conv2d_1", {3, 3, 3, 3});
}

#endif
