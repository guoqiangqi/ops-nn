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
#include "../../../op_graph/fusion_pass/conv3d_backprop_input_to_v2_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace {
void SetPlatform(const std::string &soc)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optionalInfo.soc_version = soc;
    // Add intrinsic support for Ascend950 and MC62CM12A
    if (soc == "Ascend950" || soc == "MC62CM12A") {
        platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_out2l1_dn2nz"] = {"float16", "float", "bfloat16"};
    }
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

es::EsTensorHolder CreateConv3dBackpropInputNode(es::EsGraphBuilder &graphBuilder, const char *opType,
    const es::EsTensorHolder &inputSize, const es::EsTensorHolder &filter, 
    const es::EsTensorHolder &outBackprop,
    const std::vector<int64_t> &strides, const std::vector<int64_t> &pads,
    const std::vector<int64_t> &dilations, int64_t groups,
    const std::string &dataFormat, DataType outputDtype,
    const std::vector<int64_t> &outputShape, Format outputFormat)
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
                        {"out_backprop", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
                    })
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({
                        {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", AttrValue()},
                        {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
                        {"_op_impl_mode_enum", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", AttrValue()}
                    })
                    .InstanceOutputDataType("y", outputDtype)
                    .InstanceOutputShape("y", outputShape)
                    .InstanceOutputFormat("y", outputFormat)
                    .Build();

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
    
    // Update input desc to match input tensor dtype
    TensorDesc inputSizeDesc;
    inputSize.GetProducer()->GetOutputDesc(inputSize.GetProducerOutIndex(), inputSizeDesc);
    node.UpdateInputDesc(0, inputSizeDesc);
    
    TensorDesc filterDesc;
    filter.GetProducer()->GetOutputDesc(filter.GetProducerOutIndex(), filterDesc);
    node.UpdateInputDesc(1, filterDesc);
    
    TensorDesc outBackpropDesc;
    outBackprop.GetProducer()->GetOutputDesc(outBackprop.GetProducerOutIndex(), outBackpropDesc);
    node.UpdateInputDesc(2, outBackpropDesc);

    if (!strides.empty()) {
        std::vector<int64_t> stridesAttr = strides;
        if (!CheckGraphSuccess(node.SetAttr("strides", stridesAttr), "node.SetAttr(\"strides\", stridesAttr)")) {
            return {};
        }
    }
    if (!pads.empty()) {
        std::vector<int64_t> padsAttr = pads;
        if (!CheckGraphSuccess(node.SetAttr("pads", padsAttr), "node.SetAttr(\"pads\", padsAttr)")) {
            return {};
        }
    }
    if (!dilations.empty()) {
        std::vector<int64_t> dilationsAttr = dilations;
        if (!CheckGraphSuccess(node.SetAttr("dilations", dilationsAttr), "node.SetAttr(\"dilations\", dilationsAttr)")) {
            return {};
        }
    }
    if (groups > 0) {
        if (!CheckGraphSuccess(node.SetAttr("groups", groups), "node.SetAttr(\"groups\", groups)")) {
            return {};
        }
    }
    if (!dataFormat.empty()) {
        AscendString dataFormatAttr = dataFormat.c_str();
        if (!CheckGraphSuccess(node.SetAttr("data_format", dataFormatAttr), "node.SetAttr(\"data_format\", dataFormatAttr)")) {
            return {};
        }
    }
    int64_t opImplModeEnum = 0x1;
    if (!CheckGraphSuccess(node.SetAttr("_op_impl_mode_enum", opImplModeEnum), "node.SetAttr(\"_op_impl_mode_enum\", opImplModeEnum)")) {
        return {};
    }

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

class Conv3dBackpropInputToV2FusionPassTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetPlatform("Ascend950");
    }
};

// Test 1: pattern test - basic fusion success
TEST_F(Conv3dBackpropInputToV2FusionPassTest, patternTest)
{
    auto graphBuilder = es::EsGraphBuilder("patternTest");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 2, 2, 2, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT16, {256, 1, 8, 8, 512}, FORMAT_NDHWC);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// Test 2: unsupported dtype - DT_INT8 should fail on Ascend950
TEST_F(Conv3dBackpropInputToV2FusionPassTest, unsupportedDtypeFail)
{
    SetPlatform("Ascend950"); // Ensure Ascend950 platform is set
    
    auto graphBuilder = es::EsGraphBuilder("unsupportedDtypeFail");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_INT8, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_INT8, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 2, 2, 2, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_INT8, {256, 1, 8, 8, 512}, FORMAT_NDHWC);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// Test 3: unsupported platform - Ascend910_93 should fail
TEST_F(Conv3dBackpropInputToV2FusionPassTest, unsupportedPlatformFail)
{
    SetPlatform("Ascend910_93");
    
    auto graphBuilder = es::EsGraphBuilder("unsupportedPlatformFail");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 2, 2, 2, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT16, {256, 1, 8, 8, 512}, FORMAT_NDHWC);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// Test 4: BF16 fusion success
TEST_F(Conv3dBackpropInputToV2FusionPassTest, bf16FusionSuccess)
{
    auto graphBuilder = es::EsGraphBuilder("bf16FusionSuccess");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_BF16, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_BF16, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 2, 2, 2, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_BF16, {256, 1, 8, 8, 512}, FORMAT_NDHWC);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// Test 5: FP32 fusion success
TEST_F(Conv3dBackpropInputToV2FusionPassTest, fp32FusionSuccess)
{
    auto graphBuilder = es::EsGraphBuilder("fp32FusionSuccess");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT, FORMAT_DHWCN, {1, 4, 4, 512, 1037});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT, FORMAT_NDHWC, {256, 1, 4, 4, 1037});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 2, 2, 2, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT, {256, 1, 8, 8, 512}, FORMAT_NDHWC);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// Test 6: MC62CM12A platform success
TEST_F(Conv3dBackpropInputToV2FusionPassTest, mc62cm12APlatformSuccess)
{
    SetPlatform("MC62CM12A");
    
    auto graphBuilder = es::EsGraphBuilder("mc62cm12APlatformSuccess");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_NCDHW, {32, 3, 3, 3, 16});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NCDHW, {16, 16, 16, 16, 32});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NCDHW",
        DT_FLOAT16, {16, 32, 32, 32, 16}, FORMAT_NCDHW);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// Test 7: different shape - smaller batch
TEST_F(Conv3dBackpropInputToV2FusionPassTest, differentShapeSmallBatch)
{
    auto graphBuilder = es::EsGraphBuilder("differentShapeSmallBatch");
    auto inputSize = graphBuilder.CreateInput(0, "input_size", DT_INT64, FORMAT_ND, {5});
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT16, FORMAT_DHWCN, {1, 5, 5, 128, 256});
    auto outBackprop = graphBuilder.CreateInput(2, "out_backprop", DT_FLOAT16, FORMAT_NDHWC, {64, 1, 16, 16, 256});
    
    auto y = CreateConv3dBackpropInputNode(graphBuilder, "Conv3DBackpropInput", inputSize, filter, outBackprop,
        {1, 2, 2, 2, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1, "NDHWC",
        DT_FLOAT16, {64, 1, 32, 32, 128}, FORMAT_NDHWC);
    
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    ops::Conv3DBackpropInputToV2FusionPass pass({AscendString("Conv3DBackpropInput")});
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
}