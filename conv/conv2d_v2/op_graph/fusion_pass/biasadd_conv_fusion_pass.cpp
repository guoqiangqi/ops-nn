/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file biasadd_conv_fusion_pass.cpp
 * \brief conv-biasadd fusion pass (conv + biasadd/add --> conv with bias)
 *
 * Fusion pattern:
 *   Category A (6 patterns): Conv + Add/BiasAdd + bias
 *     Input0(x) -> Conv -> Add/BiasAdd -> Output
 *     Input1(filter) -> Conv
 *     Input2(bias) -> Add/BiasAdd
 *
 *   Category B (1 pattern): Conv3D + Add + Reshape + bias
 *     Input0(x) -> Conv3D -> Add -> Output
 *     Input1(filter) -> Conv3D
 *     Input2(biasData) -> Reshape -> Add
 *     Input3(shape) -> Reshape
 */

#include "biasadd_conv_fusion_pass.h"

#include <map>
#include <string>
#include <vector>

#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "compliant_node_builder.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "common/inc/error_util.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

static const std::string kPassName = "BiasaddConvFusionPass";
static const int64_t kCaptureIdxConvNode = 0L;
static const int64_t kCaptureIdxAddNode = 1L;
static const std::string kMatmulHasBiasAttr = "matmul_has_bias";

static const std::vector<std::string> kConvTypes = {"Conv2D", "Conv3D", "DepthwiseConv2D"};
static const std::vector<std::string> kAddTypes = {"Add", "BiasAdd"};

static const std::map<ge::Format, std::string> kFormat2Str = {
    {ge::FORMAT_NCHW, "NCHW"}, {ge::FORMAT_NHWC, "NHWC"}, {ge::FORMAT_HWCN, "HWCN"}};

// ============================================================================
// Helper: build a Conv node with CompliantNodeBuilder in a pattern graph
// ============================================================================
static es::EsTensorHolder BuildPatternConvNode(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& x, const es::EsTensorHolder& filter,
    const std::string& convType)
{
    static int counter = 0;
    std::string name = convType + "_pattern_" + std::to_string(counter++);
    auto graph = builder.GetCGraphBuilder()->GetGraph();

    GNode node = es::CompliantNodeBuilder(graph)
        .OpType(convType.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
            {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
            {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build an Add node with CompliantNodeBuilder
// ============================================================================
static es::EsTensorHolder BuildPatternAddNode(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& x1, const es::EsTensorHolder& x2)
{
    static int counter = 0;
    std::string name = "Add_pattern_" + std::to_string(counter++);
    auto graph = builder.GetCGraphBuilder()->GetGraph();

    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), node, 1);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a BiasAdd node with CompliantNodeBuilder
// ============================================================================
static es::EsTensorHolder BuildPatternBiasAddNode(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& x, const es::EsTensorHolder& bias)
{
    static int counter = 0;
    std::string name = "BiasAdd_pattern_" + std::to_string(counter++);
    auto graph = builder.GetCGraphBuilder()->GetGraph();

    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, 1);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Helper: build a Reshape node with CompliantNodeBuilder
// ============================================================================
static es::EsTensorHolder BuildPatternReshapeNode(
    es::EsGraphBuilder& builder, const es::EsTensorHolder& x, const es::EsTensorHolder& shape)
{
    static int counter = 0;
    std::string name = "Reshape_pattern_" + std::to_string(counter++);
    auto graph = builder.GetCGraphBuilder()->GetGraph();

    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"axis", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"num_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), node, 1);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

// ============================================================================
// Pattern A: Conv + Add/BiasAdd
// ============================================================================
static PatternUniqPtr MakePatternA(const std::string& convType, const std::string& addType)
{
    std::string patternName = kPassName + "_" + convType + "_" + addType;
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());

    auto x = graphBuilder.CreateInput(0);
    auto filter = graphBuilder.CreateInput(1);
    auto bias = graphBuilder.CreateInput(2);

    auto convOutput = BuildPatternConvNode(graphBuilder, x, filter, convType);

    es::EsTensorHolder addOutput;
    if (addType == "Add") {
        addOutput = BuildPatternAddNode(graphBuilder, convOutput, bias);
    } else {
        addOutput = BuildPatternBiasAddNode(graphBuilder, convOutput, bias);
    }

    auto graph = graphBuilder.BuildAndReset({addOutput});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({*addOutput.GetProducer(), 0});
    return pattern;
}

// ============================================================================
// Pattern B: Conv3D + Add + Reshape
// ============================================================================
static PatternUniqPtr MakePatternB()
{
    std::string patternName = kPassName + "_Conv3D_Add_Reshape";
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());

    auto x = graphBuilder.CreateInput(0);
    auto filter = graphBuilder.CreateInput(1);
    auto biasData = graphBuilder.CreateInput(2);
    auto shape = graphBuilder.CreateInput(3);

    auto convOutput = BuildPatternConvNode(graphBuilder, x, filter, "Conv3D");
    auto reshapeOutput = BuildPatternReshapeNode(graphBuilder, biasData, shape);
    auto addOutput = BuildPatternAddNode(graphBuilder, convOutput, reshapeOutput);

    auto graph = graphBuilder.BuildAndReset({addOutput});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({*addOutput.GetProducer(), 0});
    return pattern;
}

// ============================================================================
// Utility functions
// ============================================================================
static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs,
    std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes,
    std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

static Status InferShape(
    const GraphUniqPtr& replaceGraph,
    const std::vector<SubgraphInput>& subgraphInputs)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacement.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

static bool IsFixpipePlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    return platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
           platformInfo.ai_core_intrinsic_dtype_map.end();
}

// Get the source node of a specific input of a node
static GNodePtr GetInputSourceNode(const GNode& node, int32_t inputIndex)
{
    auto srcInfo = node.GetInDataNodesAndPortIndexs(inputIndex);
    return srcInfo.first;
}

// Check if the bias source node is valid (Const, Variable, or Data with Const parent)
// Returns the effective bias source node and whether it's a Variable
static bool CheckBiasSource(
    const GNode& addNode, const GNode& convNode, bool isFixpipe,
    bool isPatternB, bool& isVariable)
{
    isVariable = false;
    GNodePtr biasSourceNode;

    if (isPatternB) {
        // Pattern B: Add input[1] is Reshape, need to get Reshape input[0] source
        auto reshapeNode = GetInputSourceNode(addNode, 1);
        if (reshapeNode == nullptr) {
            OPS_LOG_D(kPassName.c_str(), "Reshape node is null in Pattern B.");
            return false;
        }
        biasSourceNode = GetInputSourceNode(*reshapeNode, 0);
        if (biasSourceNode == nullptr) {
            OPS_LOG_D(kPassName.c_str(), "Bias data source is null in Pattern B.");
            return false;
        }
        // Check dtype is fp16 or fp32
        TensorDesc biasDesc;
        biasSourceNode->GetOutputDesc(0, biasDesc);
        DataType biasDtype = biasDesc.GetDataType();
        if (biasDtype != DT_FLOAT16 && biasDtype != DT_FLOAT) {
            OPS_LOG_D(kPassName.c_str(), "Bias dtype %d not supported, only fp16/fp32.", biasDtype);
            return false;
        }
        // Check Reshape input[0] shape is 1-dim
        TensorDesc reshapeInput0Desc;
        reshapeNode->GetInputDesc(0, reshapeInput0Desc);
        if (reshapeInput0Desc.GetShape().GetDimNum() != 1) {
            OPS_LOG_D(kPassName.c_str(), "Reshape input[0] shape is not 1-dim.");
            return false;
        }
        return true;
    }

    // Pattern A: Add/BiasAdd input[1] source is the bias
    biasSourceNode = GetInputSourceNode(addNode, 1);
    if (biasSourceNode == nullptr) {
        OPS_LOG_D(kPassName.c_str(), "Bias source node is null.");
        return false;
    }

    AscendString biasType;
    biasSourceNode->GetType(biasType);
    std::string biasTypeStr = biasType.GetString();

    AscendString addType;
    addNode.GetType(addType);
    std::string addTypeStr = addType.GetString();

    AscendString convType;
    convNode.GetType(convType);
    std::string convTypeStr = convType.GetString();

    if (biasTypeStr == "Variable") {
        // Variable (training mode): only BiasAdd supported
        if (addTypeStr != "BiasAdd") {
            OPS_LOG_D(kPassName.c_str(), "Conv + Add with Variable bias is not supported.");
            return false;
        }
        isVariable = true;
        return true;
    }

    if (biasTypeStr == "Data") {
        // Data (placeholder): only supported on fixpipe platforms for non-Conv3D
        if (!isFixpipe) {
            OPS_LOG_D(kPassName.c_str(), "Data bias is not supported without fixpipe.");
            return false;
        }
        if (convTypeStr == "Conv3D") {
            OPS_LOG_D(kPassName.c_str(), "Data bias is not supported for Conv3D.");
            return false;
        }
        // Check Data node shape is 1-dim
        TensorDesc dataDesc;
        biasSourceNode->GetOutputDesc(0, dataDesc);
        if (dataDesc.GetShape().GetDimNum() != 1) {
            OPS_LOG_D(kPassName.c_str(), "Data bias shape is not 1-dim.");
            return false;
        }
        return true;
    }

    if (biasTypeStr == "Const") {
        // Const bias: validate shape
        TensorDesc biasDesc;
        biasSourceNode->GetOutputDesc(0, biasDesc);
        auto biasDims = biasDesc.GetShape().GetDims();

        if (biasDims.size() != 1) {
            // Multi-dim bias: need at least 4 dims with value 1
            int64_t dim1Count = 0;
            int64_t newDim = 1;
            for (int64_t dim : biasDims) {
                if (dim == 1) {
                    dim1Count++;
                } else {
                    newDim = dim;
                }
            }
            if (dim1Count < 4) {
                OPS_LOG_D(kPassName.c_str(), "Multi-dim bias has insufficient 1-dims: %ld.", dim1Count);
                return false;
            }
            return true;
        }

        // 1-dim bias: for Conv2D/DepthwiseConv2D, check shape matches conv output C
        if (convTypeStr == "Conv2D" || convTypeStr == "DepthwiseConv2D") {
            TensorDesc convOutDesc;
            convNode.GetOutputDesc(0, convOutDesc);
            auto convOutDims = convOutDesc.GetOriginShape().GetDims();
            ge::Format convOutFormat = convOutDesc.GetOriginFormat();

            auto formatIt = kFormat2Str.find(convOutFormat);
            if (formatIt == kFormat2Str.end()) {
                OPS_LOG_D(kPassName.c_str(), "Conv output format %d not in map.", convOutFormat);
                return false;
            }
            std::string formatStr = formatIt->second;
            size_t cPos = formatStr.find("C");
            if (cPos == std::string::npos || cPos >= convOutDims.size()) {
                OPS_LOG_D(kPassName.c_str(), "Cannot find C dimension in conv output.");
                return false;
            }
            int64_t coutLen = convOutDims[cPos];
            if (biasDims[0] != coutLen) {
                OPS_LOG_D(kPassName.c_str(), "Bias dim %ld != conv output C %ld.", biasDims[0], coutLen);
                return false;
            }
        }
        return true;
    }

    OPS_LOG_D(kPassName.c_str(), "Bias source type %s is not supported.", biasTypeStr.c_str());
    return false;
}

// ============================================================================
// Patterns
// ============================================================================
std::vector<PatternUniqPtr> BiasaddConvFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for BiasaddConvFusionPass");
    std::vector<PatternUniqPtr> patterns;

    // Category A: Conv + Add/BiasAdd (6 patterns)
    for (const auto& convType : kConvTypes) {
        for (const auto& addType : kAddTypes) {
            patterns.emplace_back(MakePatternA(convType, addType));
        }
    }

    // Category B: Conv3D + Add + Reshape (1 pattern)
    patterns.emplace_back(MakePatternB());

    return patterns;
}

// ============================================================================
// MeetRequirements
// ============================================================================
bool BiasaddConvFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for BiasaddConvFusionPass");

    // 1. Get captured Conv node
    NodeIo convNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxConvNode, convNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured Conv node.");
        return false;
    }
    GNode convNode = convNodeIo.node;

    // 2. Get captured Add/BiasAdd node
    NodeIo addNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxAddNode, addNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured Add/BiasAdd node.");
        return false;
    }
    GNode addNode = addNodeIo.node;

    // 3. Check Conv output consumers (should be 1 - only Add/BiasAdd)
    auto outDataNodes = convNode.GetOutDataNodesAndPortIndexs(0);
    if (outDataNodes.size() > 1) {
        OPS_LOG_D(kPassName.c_str(), "Conv output has %zu consumers, expect 1.", outDataNodes.size());
        return false;
    }

    // 4. Check Conv input[2] (bias) is not already set
    auto biasInputNode = GetInputSourceNode(convNode, 2);
    if (biasInputNode != nullptr) {
        OPS_LOG_D(kPassName.c_str(), "Conv already has bias input, skip fusion.");
        return false;
    }

    // 5. Check platform fixpipe support
    bool isFixpipe = IsFixpipePlatform();

    // 6. Determine if Pattern B (Conv3D + Add + Reshape)
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    bool isPatternB = (subgraphInputs.size() == 4);

    // 7. Check bias source validity
    bool isVariable = false;
    if (!CheckBiasSource(addNode, convNode, isFixpipe, isPatternB, isVariable)) {
        OPS_LOG_D(kPassName.c_str(), "Bias source check failed.");
        return false;
    }

    return true;
}

// ============================================================================
// Replacement
// ============================================================================
GraphUniqPtr BiasaddConvFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for BiasaddConvFusionPass");

    // 1. Get subgraph inputs
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    // 2. Get captured Conv node (for attrs and type)
    NodeIo convNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxConvNode, convNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured Conv node in Replacement.");
        return nullptr;
    }
    GNode sourceConvNode = convNodeIo.node;

    // 3. Get captured Add/BiasAdd node (for bias input desc)
    NodeIo addNodeIo;
    if (matchResult->GetCapturedTensor(kCaptureIdxAddNode, addNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured Add/BiasAdd node in Replacement.");
        return nullptr;
    }
    GNode addNode = addNodeIo.node;

    // 4. Determine Conv type
    AscendString convTypeStr;
    sourceConvNode.GetType(convTypeStr);
    std::string convType = convTypeStr.GetString();

    // 5. Determine if Pattern B
    bool isPatternB = (subgraphInputs.size() == 4);

    // 6. Build replacement graph
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto graphPtr = replaceGraphBuilder.GetCGraphBuilder()->GetGraph();

    // Create boundary inputs: x(0), filter(1), bias(2), [shape(3) for Pattern B]
    auto rX = replaceGraphBuilder.CreateInput(0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto rFilter = replaceGraphBuilder.CreateInput(1, "filter", inputDtypes[1], inputFormats[1], inputShapes[1].GetDims());
    auto rBias = replaceGraphBuilder.CreateInput(2, "bias", inputDtypes[2], inputFormats[2], inputShapes[2].GetDims());
    if (isPatternB) {
        // Create shape input (index 3) but don't connect it to Conv
        replaceGraphBuilder.CreateInput(3, "shape", inputDtypes[3], inputFormats[3], inputShapes[3].GetDims());
    }

    // 7. Create new Conv node with CompliantNodeBuilder
    AscendString sourceConvName;
    sourceConvNode.GetName(sourceConvName);
    std::string newNodeName = std::string(sourceConvName.GetString()) + "_fused";

    GNode newConvNode = es::CompliantNodeBuilder(graphPtr)
        .OpType(convType.c_str())
        .Name(newNodeName.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
            {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
            {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();

    // 8. Connect inputs to new Conv node
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *rX.GetProducer(), rX.GetProducerOutIndex(), newConvNode, 0);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *rFilter.GetProducer(), rFilter.GetProducerOutIndex(), newConvNode, 1);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *rBias.GetProducer(), rBias.GetProducerOutIndex(), newConvNode, 2);

    // 9. Copy attrs from source Conv node
    std::vector<int64_t> strides;
    if (sourceConvNode.GetAttr("strides", strides) == GRAPH_SUCCESS) {
        newConvNode.SetAttr("strides", strides);
    }
    std::vector<int64_t> pads;
    if (sourceConvNode.GetAttr("pads", pads) == GRAPH_SUCCESS) {
        newConvNode.SetAttr("pads", pads);
    }
    std::vector<int64_t> dilations;
    if (sourceConvNode.GetAttr("dilations", dilations) == GRAPH_SUCCESS) {
        newConvNode.SetAttr("dilations", dilations);
    }
    int64_t groups = 1;
    if (sourceConvNode.GetAttr("groups", groups) == GRAPH_SUCCESS) {
        newConvNode.SetAttr("groups", groups);
    }
    AscendString dataFormat;
    if (sourceConvNode.GetAttr("data_format", dataFormat) == GRAPH_SUCCESS) {
        newConvNode.SetAttr("data_format", dataFormat);
    }
    int64_t offsetX = 0;
    if (sourceConvNode.GetAttr("offset_x", offsetX) == GRAPH_SUCCESS) {
        newConvNode.SetAttr("offset_x", offsetX);
    }

    // 10. Set MATMUL_HAS_BIAS = true
    bool hasBias = true;
    newConvNode.SetAttr(AscendString(kMatmulHasBiasAttr.c_str()), hasBias);

    // 11. Update input descs from source Conv
    TensorDesc xDesc;
    if (sourceConvNode.GetInputDesc(0, xDesc) == GRAPH_SUCCESS) {
        newConvNode.UpdateInputDesc(0, xDesc);
    }
    TensorDesc filterDesc;
    if (sourceConvNode.GetInputDesc(1, filterDesc) == GRAPH_SUCCESS) {
        newConvNode.UpdateInputDesc(1, filterDesc);
    }

    // 12. Update bias input desc: align format with Add/BiasAdd input[0] (Conv output)
    TensorDesc biasDesc;
    if (addNode.GetInputDesc(1, biasDesc) == GRAPH_SUCCESS) {
        TensorDesc addInput0Desc;
        addNode.GetInputDesc(0, addInput0Desc);
        ge::Format biasFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(addInput0Desc.GetFormat()));
        biasDesc.SetFormat(biasFormat);
        biasDesc.SetOriginFormat(addInput0Desc.GetOriginFormat());
        newConvNode.UpdateInputDesc(2, biasDesc);
    }

    // 13. Update output desc from source Conv
    TensorDesc outputDesc;
    if (sourceConvNode.GetOutputDesc(0, outputDesc) == GRAPH_SUCCESS) {
        newConvNode.UpdateOutputDesc(0, outputDesc);
    }

    // 14. Build replacement graph
    auto convOutputHolder = es::EsTensorHolder(
        replaceGraphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(newConvNode, 0));

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({convOutputHolder});

    // 15. InferShape
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    OPS_LOG_D(kPassName.c_str(), "BiasaddConvFusionPass replacement success.");
    return replaceGraph;
}

REG_FUSION_PASS(BiasaddConvFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
