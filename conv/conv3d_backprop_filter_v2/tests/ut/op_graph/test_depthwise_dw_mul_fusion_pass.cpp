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

#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "../../../op_graph/fusion_pass/depthwise_dw_mul_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace {

void SetPlatform(const std::string& soc)
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optionalInfo.soc_version = soc;
    if (soc == "Ascend950" || soc == "MC62CM12A") {
        platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_dn2nz"] = {"float16", "float", "bfloat16"};
    }
    PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

es::EsTensorHolder CreateDepthwiseDwNodeD(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& input,
    const es::EsTensorHolder& outBackprop, std::vector<int64_t> filterSize,
    std::vector<int64_t> strides, std::vector<int64_t> pads,
    std::vector<int64_t> dilations, const std::string& dataFormat,
    DataType outDtype, const std::vector<int64_t>& outShape, Format outFormat)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType("DepthwiseConv2DBackpropFilterD")
                    .Name("DepthwiseConv2DBackpropFilterD")
                    .IrDefInputs(
                        {{"input", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"filter_grad", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .InstanceOutputDataType("filter_grad", outDtype)
                    .InstanceOutputShape("filter_grad", outShape)
                    .InstanceOutputFormat("filter_grad", outFormat)
                    .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *outBackprop.GetProducer(), outBackprop.GetProducerOutIndex(), node, 1);

    TensorDesc inputDesc, outBackpropDesc;
    input.GetProducer()->GetOutputDesc(input.GetProducerOutIndex(), inputDesc);
    outBackprop.GetProducer()->GetOutputDesc(outBackprop.GetProducerOutIndex(), outBackpropDesc);
    node.UpdateInputDesc(0, inputDesc);
    node.UpdateInputDesc(1, outBackpropDesc);

    node.SetAttr("filter_size", filterSize);
    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    node.SetAttr("dilations", dilations);
    AscendString fmt = dataFormat.c_str();
    node.SetAttr("data_format", fmt);
    int64_t groups = 1;
    node.SetAttr("groups", groups);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

es::EsTensorHolder CreateDepthwiseDwNodeDyn(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& input,
    const es::EsTensorHolder& filterSize, const es::EsTensorHolder& outBackprop,
    std::vector<int64_t> strides, std::vector<int64_t> pads,
    std::vector<int64_t> dilations, const std::string& dataFormat,
    DataType outDtype, const std::vector<int64_t>& outShape, Format outFormat)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType("DepthwiseConv2DBackpropFilter")
                    .Name("DepthwiseConv2DBackpropFilter")
                    .IrDefInputs(
                        {{"input", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter_size", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"filter_grad", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .InstanceOutputDataType("filter_grad", outDtype)
                    .InstanceOutputShape("filter_grad", outShape)
                    .InstanceOutputFormat("filter_grad", outFormat)
                    .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filterSize.GetProducer(), filterSize.GetProducerOutIndex(), node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph, *outBackprop.GetProducer(), outBackprop.GetProducerOutIndex(), node, 2);

    TensorDesc inputDesc, filterSizeDesc, outBackpropDesc;
    input.GetProducer()->GetOutputDesc(input.GetProducerOutIndex(), inputDesc);
    filterSize.GetProducer()->GetOutputDesc(filterSize.GetProducerOutIndex(), filterSizeDesc);
    outBackprop.GetProducer()->GetOutputDesc(outBackprop.GetProducerOutIndex(), outBackpropDesc);
    node.UpdateInputDesc(0, inputDesc);
    node.UpdateInputDesc(1, filterSizeDesc);
    node.UpdateInputDesc(2, outBackpropDesc);

    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    node.SetAttr("dilations", dilations);
    AscendString fmt = dataFormat.c_str();
    node.SetAttr("data_format", fmt);
    int64_t groups = 1;
    node.SetAttr("groups", groups);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

bool CheckNodeExists(GraphPtr& graph, const std::string& type)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType.GetString() == type)
            return true;
    }
    return false;
}

} // namespace

class DepthwiseDwMulFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetPlatform("Ascend950"); }
};

TEST_F(DepthwiseDwMulFusionPassTest, dVersionHwcnFusionSuccess)
{
    auto builder = es::EsGraphBuilder("dVersionHwcnFusionSuccess");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {1, 32, 28, 28});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDwNodeD(
        builder, input, outBackprop, {3, 3, 32, 64}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT, {3, 3, 32, 64}, FORMAT_HWCN);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropFilterD"));
    EXPECT_TRUE(CheckNodeExists(graph, "Reshape"));
}

TEST_F(DepthwiseDwMulFusionPassTest, dVersionNchwWithTranspose)
{
    auto builder = es::EsGraphBuilder("dVersionNchwWithTranspose");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {1, 32, 28, 28});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDwNodeD(
        builder, input, outBackprop, {64, 32, 3, 3}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT, {64, 32, 3, 3}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropFilterD"));
    EXPECT_TRUE(CheckNodeExists(graph, "Reshape"));
    EXPECT_TRUE(CheckNodeExists(graph, "Transpose"));
}

TEST_F(DepthwiseDwMulFusionPassTest, dynVersionFusionSuccess)
{
    auto builder = es::EsGraphBuilder("dynVersionFusionSuccess");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {1, 32, 28, 28});
    auto filterSize = builder.CreateInput(1, "filter_size", DT_INT32, FORMAT_ND, {4});
    auto outBackprop = builder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDwNodeDyn(
        builder, input, filterSize, outBackprop, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT, {3, 3, 32, 64}, FORMAT_HWCN);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropFilter"));
    EXPECT_TRUE(CheckNodeExists(graph, "Reshape"));
}

TEST_F(DepthwiseDwMulFusionPassTest, dynVersionNchwWithTranspose)
{
    auto builder = es::EsGraphBuilder("dynVersionNchwWithTranspose");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {1, 32, 28, 28});
    auto filterSize = builder.CreateInput(1, "filter_size", DT_INT32, FORMAT_ND, {4});
    auto outBackprop = builder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDwNodeDyn(
        builder, input, filterSize, outBackprop, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT, {64, 32, 3, 3}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropFilter"));
    EXPECT_TRUE(CheckNodeExists(graph, "Reshape"));
    EXPECT_TRUE(CheckNodeExists(graph, "Transpose"));
}

TEST_F(DepthwiseDwMulFusionPassTest, unsupportedFormatFail)
{
    auto builder = es::EsGraphBuilder("unsupportedFormatFail");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {1, 32, 28, 28});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDwNodeD(
        builder, input, outBackprop, {1, 3, 3, 32}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT, {1, 3, 3, 32}, FORMAT_NHWC);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(CheckNodeExists(graph, "Conv2DBackpropFilterD"));
}

TEST_F(DepthwiseDwMulFusionPassTest, invalidGroupsFail)
{
    auto builder = es::EsGraphBuilder("invalidGroupsFail");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {1, 32, 28, 28});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto* graph2 = builder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph2)
                    .OpType("DepthwiseConv2DBackpropFilterD")
                    .Name("DepthwiseConv2DBackpropFilterD")
                    .IrDefInputs(
                        {{"input", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"filter_grad", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .InstanceOutputDataType("filter_grad", DT_FLOAT)
                    .InstanceOutputShape("filter_grad", {3, 3, 32, 64})
                    .InstanceOutputFormat("filter_grad", FORMAT_HWCN)
                    .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph2, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph2, *outBackprop.GetProducer(), outBackprop.GetProducerOutIndex(), node, 1);

    TensorDesc inputDesc, outBackpropDesc;
    input.GetProducer()->GetOutputDesc(input.GetProducerOutIndex(), inputDesc);
    outBackprop.GetProducer()->GetOutputDesc(outBackprop.GetProducerOutIndex(), outBackpropDesc);
    node.UpdateInputDesc(0, inputDesc);
    node.UpdateInputDesc(1, outBackpropDesc);

    std::vector<int64_t> filterSizeAttr = {3, 3, 32, 64};
    std::vector<int64_t> stridesAttr = {1, 1, 1, 1};
    std::vector<int64_t> padsAttr = {0, 0, 0, 0};
    std::vector<int64_t> dilationsAttr = {1, 1, 1, 1};
    node.SetAttr("filter_size", filterSizeAttr);
    node.SetAttr("strides", stridesAttr);
    node.SetAttr("pads", padsAttr);
    node.SetAttr("dilations", dilationsAttr);
    AscendString fmt = "NCHW";
    node.SetAttr("data_format", fmt);
    int64_t groups = 0;
    node.SetAttr("groups", groups);

    auto y = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(CheckNodeExists(graph, "Conv2DBackpropFilterD"));
}

TEST_F(DepthwiseDwMulFusionPassTest, differentShapeSuccess)
{
    auto builder = es::EsGraphBuilder("differentShapeSuccess");
    auto input = builder.CreateInput(0, "input", DT_FLOAT16, FORMAT_NCHW, {2, 16, 56, 56});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {2, 128, 56, 56});

    auto y = CreateDepthwiseDwNodeD(
        builder, input, outBackprop, {5, 5, 16, 128}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT, {5, 5, 16, 128}, FORMAT_HWCN);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDwMulFusionPass pass({AscendString("DepthwiseConv2DBackpropFilterD"), AscendString("DepthwiseConv2DBackpropFilter")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropFilterD"));
}
