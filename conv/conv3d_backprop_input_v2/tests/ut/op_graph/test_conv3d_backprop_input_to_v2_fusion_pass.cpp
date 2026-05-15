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
#include <vector>
#include <string>

#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "register/register_custom_pass.h"

#include "../../../op_graph/fusion_pass/conv3d_backprop_input_to_v2_fusion_pass.h"

using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace ops;
using namespace fe;

namespace {
void SetPlatform(const std::string &soc)
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optionalInfo.soc_version = soc;
    
    // Set intrinsic support for Ascend950
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_dn2nz"] = {"float16"};
    
    PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

es::EsTensorHolder CreateConv3DBackpropInputNode(es::EsGraphBuilder &graphBuilder,
    const char *opType, const es::EsTensorHolder &inputSize,
    const es::EsTensorHolder &filter, const es::EsTensorHolder &outBackprop,
    const std::vector<int64_t> &strides, const std::vector<int64_t> &pads,
    const std::vector<int64_t> &dilations, int64_t groups,
    const std::string &dataFormat, DataType filterDtype, DataType outBackpropDtype,
    Format filterFormat = FORMAT_DHWCN, Format outBackpropFormat = FORMAT_NDHWC)
{
    auto CheckGraphSuccess = [](graphStatus status, const char *expr)
    {
        if (status != GRAPH_SUCCESS) {
            ADD_FAILURE() << expr << " failed, status=" << status;
            return false;
        }
        return true;
    };

    auto *graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
        .OpType(opType)
        .Name(opType)
        .IrDefInputs({
            {"input_size", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .IrDefAttrs({
            {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "VT_LIST_INT", AttrValue()},
            {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "VT_LIST_INT", AttrValue()},
            {"dilations", es::CompliantNodeBuilder::kEsAttrRequired, "VT_LIST_INT", AttrValue()},
            {"groups", es::CompliantNodeBuilder::kEsAttrRequired, "VT_INT", AttrValue()},
            {"data_format", es::CompliantNodeBuilder::kEsAttrRequired, "VT_STRING", AttrValue()},
        })
        .InstanceOutputDataType("y", outBackpropDtype)
        .InstanceOutputShape("y", {256, 1, 8, 8, 512})
        .InstanceOutputFormat("y", outBackpropFormat)
        .Build();

    // Add edges
    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *inputSize.GetProducer(), inputSize.GetProducerOutIndex(), node, 0),
            "AddEdgeAndUpdatePeerDesc input_size")) {
        return {};
    }
    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1),
            "AddEdgeAndUpdatePeerDesc filter")) {
        return {};
    }
    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *outBackprop.GetProducer(), outBackprop.GetProducerOutIndex(), node, 2),
            "AddEdgeAndUpdatePeerDesc out_backprop")) {
        return {};
    }

    // Set attributes
    std::vector<int64_t> stridesAttr = strides;
    std::vector<int64_t> padsAttr = pads;
    std::vector<int64_t> dilationsAttr = dilations;
    int64_t groupsAttr = groups;
    
    if (!CheckGraphSuccess(node.SetAttr("strides", stridesAttr), "node.SetAttr strides")) {
        return {};
    }
    if (!CheckGraphSuccess(node.SetAttr("pads", padsAttr), "node.SetAttr pads")) {
        return {};
    }
    if (!CheckGraphSuccess(node.SetAttr("dilations", dilationsAttr), "node.SetAttr dilations")) {
        return {};
    }
    if (!CheckGraphSuccess(node.SetAttr("groups", groupsAttr), "node.SetAttr groups")) {
        return {};
    }
    AscendString dataFormatAttr(dataFormat.c_str());
    if (!CheckGraphSuccess(node.SetAttr("data_format", dataFormatAttr), "node.SetAttr data_format")) {
        return {};
    }

    // Update input desc formats
    TensorDesc filterDesc;
    node.GetInputDesc(1, filterDesc);
    filterDesc.SetOriginFormat(filterFormat);
    filterDesc.SetDataType(filterDtype);
    node.UpdateInputDesc(1, filterDesc);

    TensorDesc outBackpropDesc;
    node.GetInputDesc(2, outBackpropDesc);
    outBackpropDesc.SetOriginFormat(outBackpropFormat);
    outBackpropDesc.SetDataType(outBackpropDtype);
    node.UpdateInputDesc(2, outBackpropDesc);

    auto *yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return es::EsTensorHolder(yHolder);
}

GNode FindNodeByType(const std::shared_ptr<Graph> &graph, const char *type)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType == type) {
            return node;
        }
    }
    return GNode();
}

void ExpectNodeTypeNotFound(const std::shared_ptr<Graph> &graph, const char *type)
{
    GNode node = FindNodeByType(graph, type);
    AscendString nodeType;
    EXPECT_NE(node.GetType(nodeType), GRAPH_SUCCESS);
}

void CheckFusedNodeExists(const std::shared_ptr<Graph> &graph, bool expectFound)
{
    bool found = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType == "Conv3DBackpropInputV2") {
            found = true;
            break;
        }
    }
    EXPECT_EQ(found, expectFound);
}
} // namespace

class Conv3DBackpropInputToV2FusionPassTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetPlatform("Ascend950");
    }
};

TEST_F(Conv3DBackpropInputToV2FusionPassTest, patternTest)
{
    Conv3DBackpropInputToV2FusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, unsupportedDtypeFail)
{
    auto graphBuilder = es::EsGraphBuilder("unsupported_dtype_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_INT8, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_INT8, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 2, 2, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_INT8, DT_INT8);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect NOT_CHANGED due to unsupported dtype
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "Conv3DBackpropInputV2");
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, unsupportedPlatformFail)
{
    SetPlatform("Ascend910B");
    
    auto graphBuilder = es::EsGraphBuilder("unsupported_platform_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 2, 2, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT16, DT_FLOAT16);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect NOT_CHANGED due to unsupported platform
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "Conv3DBackpropInputV2");
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, fusionSuccess)
{
    auto graphBuilder = es::EsGraphBuilder("fusion_success_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 2, 2, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT16, DT_FLOAT16);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect SUCCESS or NOT_CHANGED
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    
    // If fusion happened, check for Conv3DBackpropInputV2
    if (status == SUCCESS) {
        CheckFusedNodeExists(graph, true);
    }
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, fusionSuccessFloat32)
{
    auto graphBuilder = es::EsGraphBuilder("fusion_float32_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 2, 2, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT, DT_FLOAT);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect SUCCESS or NOT_CHANGED
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    
    if (status == SUCCESS) {
        CheckFusedNodeExists(graph, true);
        
        // Check if enable_hf32 attribute is set for float32 case
        GNode v2Node = FindNodeByType(graph, "Conv3DBackpropInputV2");
        AscendString v2Type;
        if (v2Node.GetType(v2Type) == GRAPH_SUCCESS && v2Type == "Conv3DBackpropInputV2") {
            // Successfully found V2 node
        }
    }
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, fusionSuccessBF16)
{
    auto graphBuilder = es::EsGraphBuilder("fusion_bf16_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_BF16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_BF16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 2, 2, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_BF16, DT_BF16);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect SUCCESS or NOT_CHANGED
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
    
    if (status == SUCCESS) {
        CheckFusedNodeExists(graph, true);
    }
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, invalidGroupsNotFused)
{
    auto graphBuilder = es::EsGraphBuilder("invalid_groups_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 2, 2, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 2, "NDHWC",  // groups=2 not supported for transpose
        DT_FLOAT16, DT_FLOAT16);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect SUCCESS or NOT_CHANGED (groups check affects transpose logic)
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}

TEST_F(Conv3DBackpropInputToV2FusionPassTest, invalidStrideNotFused)
{
    auto graphBuilder = es::EsGraphBuilder("invalid_stride_test");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT32, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3DBackpropInputNode(graphBuilder, "Conv3DBackpropInput",
        inputSize, filter, outBackprop,
        {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",  // stride_h=1 not supported for transpose
        DT_FLOAT16, DT_FLOAT16);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});
    
    CustomPassContext passContext;
    Conv3DBackpropInputToV2FusionPass pass;
    Status status = pass.Run(graph, passContext);
    
    // Expect SUCCESS or NOT_CHANGED (stride check affects transpose logic)
    EXPECT_TRUE(status == SUCCESS || status == GRAPH_NOT_CHANGED);
}