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
#include "../../../op_graph/fusion_pass/depthwise_df_fusion_pass.h"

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

es::EsTensorHolder CreateDepthwiseDfNodeD(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& filter,
    const es::EsTensorHolder& outBackprop, std::vector<int64_t> inputSize,
    std::vector<int64_t> strides, std::vector<int64_t> pads,
    std::vector<int64_t> dilations, const std::string& dataFormat,
    DataType outDtype, const std::vector<int64_t>& outShape, Format outFormat)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType("DepthwiseConv2DBackpropInputD")
                    .Name("DepthwiseConv2DBackpropInputD")
                    .IrDefInputs(
                        {{"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"input_grad", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .InstanceOutputDataType("input_grad", outDtype)
                    .InstanceOutputShape("input_grad", outShape)
                    .InstanceOutputFormat("input_grad", outFormat)
                    .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *outBackprop.GetProducer(), outBackprop.GetProducerOutIndex(), node, 1);

    TensorDesc filterDesc, outBackpropDesc;
    filter.GetProducer()->GetOutputDesc(filter.GetProducerOutIndex(), filterDesc);
    outBackprop.GetProducer()->GetOutputDesc(outBackprop.GetProducerOutIndex(), outBackpropDesc);
    node.UpdateInputDesc(0, filterDesc);
    node.UpdateInputDesc(1, outBackpropDesc);

    node.SetAttr("input_size", inputSize);
    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    node.SetAttr("dilations", dilations);
    AscendString fmt = dataFormat.c_str();
    node.SetAttr("data_format", fmt);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

es::EsTensorHolder CreateDepthwiseDfNodeDyn(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& inputSize,
    const es::EsTensorHolder& filter, const es::EsTensorHolder& outBackprop,
    std::vector<int64_t> strides, std::vector<int64_t> pads,
    std::vector<int64_t> dilations, const std::string& dataFormat,
    DataType outDtype, const std::vector<int64_t>& outShape, Format outFormat)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType("DepthwiseConv2DBackpropInput")
                    .Name("DepthwiseConv2DBackpropInput")
                    .IrDefInputs(
                        {{"input_size", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"input_grad", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .InstanceOutputDataType("input_grad", outDtype)
                    .InstanceOutputShape("input_grad", outShape)
                    .InstanceOutputFormat("input_grad", outFormat)
                    .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *inputSize.GetProducer(), inputSize.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph, *outBackprop.GetProducer(), outBackprop.GetProducerOutIndex(), node, 2);

    TensorDesc inputSizeDesc, filterDesc, outBackpropDesc;
    inputSize.GetProducer()->GetOutputDesc(inputSize.GetProducerOutIndex(), inputSizeDesc);
    filter.GetProducer()->GetOutputDesc(filter.GetProducerOutIndex(), filterDesc);
    outBackprop.GetProducer()->GetOutputDesc(outBackprop.GetProducerOutIndex(), outBackpropDesc);
    node.UpdateInputDesc(0, inputSizeDesc);
    node.UpdateInputDesc(1, filterDesc);
    node.UpdateInputDesc(2, outBackpropDesc);

    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    node.SetAttr("dilations", dilations);
    AscendString fmt = dataFormat.c_str();
    node.SetAttr("data_format", fmt);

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

class DepthwiseDfFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetPlatform("Ascend950"); }
};

TEST_F(DepthwiseDfFusionPassTest, dVersionHwcnFusionSuccess)
{
    auto builder = es::EsGraphBuilder("dVersionHwcnFusionSuccess");
    auto filter = builder.CreateInput(0, "filter", DT_FLOAT16, FORMAT_HWCN, {3, 3, 32, 64});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeD(
        builder, filter, outBackprop, {1, 32, 28, 28}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropInputD"));
}

TEST_F(DepthwiseDfFusionPassTest, dVersionNchwWithTranspose)
{
    auto builder = es::EsGraphBuilder("dVersionNchwWithTranspose");
    auto filter = builder.CreateInput(0, "filter", DT_FLOAT16, FORMAT_NCHW, {64, 32, 3, 3});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeD(
        builder, filter, outBackprop, {1, 32, 28, 28}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropInputD"));
    EXPECT_TRUE(CheckNodeExists(graph, "Transpose"));
}

TEST_F(DepthwiseDfFusionPassTest, dynVersionFusionSuccess)
{
    auto builder = es::EsGraphBuilder("dynVersionFusionSuccess");
    auto inputSize = builder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {4});
    auto filter = builder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_HWCN, {3, 3, 32, 64});
    auto outBackprop = builder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeDyn(
        builder, inputSize, filter, outBackprop, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropInput"));
}

TEST_F(DepthwiseDfFusionPassTest, dynVersionNchwWithTranspose)
{
    auto builder = es::EsGraphBuilder("dynVersionNchwWithTranspose");
    auto inputSize = builder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {4});
    auto filter = builder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_NCHW, {64, 32, 3, 3});
    auto outBackprop = builder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeDyn(
        builder, inputSize, filter, outBackprop, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropInput"));
    EXPECT_TRUE(CheckNodeExists(graph, "Transpose"));
}

TEST_F(DepthwiseDfFusionPassTest, nonArch35KeepsDepthwiseType)
{
    SetPlatform("Ascend910_93");
    auto builder = es::EsGraphBuilder("nonArch35KeepsDepthwiseType");
    auto filter = builder.CreateInput(0, "filter", DT_FLOAT16, FORMAT_HWCN, {3, 3, 32, 64});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeD(
        builder, filter, outBackprop, {1, 32, 28, 28}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "DepthwiseConv2DBackpropInputD"));
    EXPECT_FALSE(CheckNodeExists(graph, "Conv2DBackpropInputD"));
}

TEST_F(DepthwiseDfFusionPassTest, unsupportedFormatFail)
{
    auto builder = es::EsGraphBuilder("unsupportedFormatFail");
    auto filter = builder.CreateInput(0, "filter", DT_FLOAT16, FORMAT_NHWC, {1, 3, 3, 32});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeD(
        builder, filter, outBackprop, {1, 32, 28, 28}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(CheckNodeExists(graph, "Conv2DBackpropInputD"));
}

TEST_F(DepthwiseDfFusionPassTest, invalidFilterDimFail)
{
    auto builder = es::EsGraphBuilder("invalidFilterDimFail");
    auto filter = builder.CreateInput(0, "filter", DT_FLOAT16, FORMAT_HWCN, {3, 3, 32});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {1, 64, 28, 28});

    auto y = CreateDepthwiseDfNodeD(
        builder, filter, outBackprop, {1, 32, 28, 28}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {1, 32, 28, 28}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(CheckNodeExists(graph, "Conv2DBackpropInputD"));
}

TEST_F(DepthwiseDfFusionPassTest, differentShapeSuccess)
{
    auto builder = es::EsGraphBuilder("differentShapeSuccess");
    auto filter = builder.CreateInput(0, "filter", DT_FLOAT16, FORMAT_HWCN, {5, 5, 16, 128});
    auto outBackprop = builder.CreateInput(1, "out_backprop", DT_FLOAT16, FORMAT_NCHW, {2, 128, 56, 56});

    auto y = CreateDepthwiseDfNodeD(
        builder, filter, outBackprop, {2, 16, 56, 56}, {1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1},
        "NCHW", DT_FLOAT16, {2, 16, 56, 56}, FORMAT_NCHW);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({y});
    CustomPassContext ctx;
    ops::DepthwiseDfFusionPass pass({AscendString("DepthwiseConv2DBackpropInputD"), AscendString("DepthwiseConv2DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, ctx), SUCCESS);
    EXPECT_TRUE(CheckNodeExists(graph, "Conv2DBackpropInputD"));
}
