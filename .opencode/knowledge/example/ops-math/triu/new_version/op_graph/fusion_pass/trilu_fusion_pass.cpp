/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file trilu_fusion_pass.cpp
 * \brief Trilu fusion pass (Trilu --> Tril/Triu)
 *
 *                                    upper?
 *        x, k(input), upper(attr)    0  /          \ 1
 *              |                        /            \
 *            Trilu           ==>   x, diagonal(attr)   x, diagonal(attr)
 *              |                        |                    |
 *              y                      Tril                 Triu
 *                                       |                    |
 *                                       y                    y
 *
 * The key transformation:
 * - Trilu has optional input k (diagonal offset) and attribute upper
 * - Tril/Triu have attribute diagonal instead of input k
 * - upper=0 -> Tril, upper=1 -> Triu
 * - k input value is extracted and converted to diagonal attribute
 */

#include <vector>
#include <string>
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/compliant_node_builder.h"
#include "log/log.h"
#include "trilu_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

static const std::string kPassName = "TriluFusionPass";
static const int64_t kCaptureIdxTriluNode = 0L;

// Supported SoC list from original pass
static const std::set<std::string> kTriluSupportSocList = {"Ascend310B", "Ascend310P", "Ascend910"};

// Helper function to check if platform supports bf16
static bool IsSupportBf16()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    return soc == "Ascend910_93" || soc == "Ascend910B" || soc == "Ascend950";
}

// Helper function to check if current platform is supported
static bool IsSupportSoc()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Platform info not available, will process as not regbase arch.");
        return true;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (kTriluSupportSocList.count(soc) == 0 && !IsSupportBf16()) {
        OP_LOGD(kPassName.c_str(), "SoC %s is not supported by this fusion pass.", soc.c_str());
        return false;
    }
    return true;
}

// Helper function to get diagonal value from k input of Trilu node
static bool GetDiagonalValue(const GNode& triluNode, int32_t& diagonalValue)
{
    // Check if k input exists (index 1)
    if (triluNode.GetInputsSize() < 2) {
        diagonalValue = 0;
        OP_LOGD(kPassName.c_str(), "No k input, set diagonal to default value 0.");
        return true;
    }

    // In new GNode API, use GetInDataNodesAndPortIndexs to get the source node of input 1
    auto srcInfo = triluNode.GetInDataNodesAndPortIndexs(1);
    auto srcNodePtr = srcInfo.first;
    if (srcNodePtr == nullptr) {
        diagonalValue = 0;
        OP_LOGD(kPassName.c_str(), "k input source node is null, set diagonal to default value 0.");
        return true;
    }

    GNode srcNode = *srcNodePtr;
    AscendString nodeType;
    srcNode.GetType(nodeType);
    std::string typeStr = nodeType.GetString();

    if (typeStr != "Const" && typeStr != "Constant") {
        OP_LOGD(kPassName.c_str(), "k input is not a constant, cannot extract diagonal value.");
        return false;
    }

    // Get tensor data from Const node
    Tensor tensor;
    if (srcNode.GetAttr("value", tensor) != GRAPH_SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get value attr from Const node.");
        return false;
    }

    auto tensorDesc = tensor.GetTensorDesc();
    auto shape = tensorDesc.GetShape();
    auto dims = shape.GetDims();

    // Validate shape: should be scalar or 1D with size 1
    if (dims.size() > 1 || (dims.size() == 1 && dims[0] != 1)) {
        OP_LOGD(kPassName.c_str(), "Invalid k shape, expected scalar or 1D with size 1.");
        return false;
    }

    DataType dtype = tensorDesc.GetDataType();
    const uint8_t* dataPtr = tensor.GetData();
    if (dataPtr == nullptr) {
        OP_LOGD(kPassName.c_str(), "k tensor data is null.");
        return false;
    }

    if (dtype == DT_INT32) {
        diagonalValue = *reinterpret_cast<const int32_t*>(dataPtr);
    } else if (dtype == DT_INT64) {
        diagonalValue = static_cast<int32_t>(*reinterpret_cast<const int64_t*>(dataPtr));
    } else {
        OP_LOGD(kPassName.c_str(), "k tensor dtype %d not supported, only int32/int64.", dtype);
        return false;
    }

    OP_LOGD(kPassName.c_str(), "Extracted diagonal value: %d", diagonalValue);
    return true;
}

// Helper function to get inputs info
static void GetInputsInfo(const std::vector<SubgraphInput>& subgraphInputs,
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

// Helper function to infer shape
static Status InferShape(const std::unique_ptr<Graph>& replaceGraph,
                         const std::vector<SubgraphInput>& subgraphInputs)
{
    OP_LOGD(kPassName.c_str(), "Begin infershape for replacement.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

std::vector<PatternUniqPtr> TriluFusionPass::Patterns()
{
    OP_LOGD(kPassName.c_str(), "Enter Patterns for TriluFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());

    // Trilu has inputs: x (required), k (optional) and attribute: upper
    // Pattern only matches x -> Trilu, k is optional and handled in MeetRequirements
    auto x = graphBuilder.CreateInput(0);
    auto output = es::Trilu(x);  // Use default k=nullptr, upper=0
    auto graph = graphBuilder.BuildAndReset(std::vector<es::EsTensorHolder>{output});

    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.GetProducer(), 0});  // Capture the Trilu node

    patternGraphs.emplace_back(std::move(pattern));
    return patternGraphs;
}

bool TriluFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OP_LOGD(kPassName.c_str(), "Enter MeetRequirements for TriluFusionPass");

    // 1. Platform check
    if (!IsSupportSoc()) {
        OP_LOGD(kPassName.c_str(), "Platform not supported.");
        return false;
    }

    // 2. Get matched Trilu node
    NodeIo triluNodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxTriluNode, triluNodeIo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to get captured tensor.");
        return false;
    }

    AscendString nodeType;
    triluNodeIo.node.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != "Trilu") {
        OP_LOGD(kPassName.c_str(), "Node type %s is not Trilu, skip.", typeStr.c_str());
        return false;
    }

    // 3. Check upper attribute (must be 0 or 1)
    // Note: upper=0 is the default value and may not be set as an attribute by ES API
    int32_t upper = 0;
    if (triluNodeIo.node.GetAttr("upper", upper) != GRAPH_SUCCESS) {
        // Attribute not set, use default value 0
        upper = 0;
        OP_LOGD(kPassName.c_str(), "upper attribute not set, use default value 0.");
    }
    if (upper != 0 && upper != 1) {
        OP_LOGD(kPassName.c_str(), "upper value %d is not 0 or 1, skip.", upper);
        return false;
    }

    // 4. Check and extract diagonal value from k input
    int32_t diagonal = 0;
    if (!GetDiagonalValue(triluNodeIo.node, diagonal)) {
        OP_LOGD(kPassName.c_str(), "Failed to get diagonal value from k input, skip.");
        return false;
    }

    return true;
}

std::unique_ptr<Graph> TriluFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OP_LOGD(kPassName.c_str(), "Enter Replacement for TriluFusionPass");

    // 1. Get inputs info from matched subgraph
    std::vector<SubgraphInput> subgraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    // 2. Get Trilu node and extract attributes
    NodeIo triluNodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxTriluNode, triluNodeIo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to get captured tensor in Replacement.");
        return nullptr;
    }

    int32_t upper = 0;
    triluNodeIo.node.GetAttr("upper", upper);

    int32_t diagonal = 0;
    GetDiagonalValue(triluNodeIo.node, diagonal);

    // 3. Determine target op type
    std::string targetOpType = (upper == 0) ? "Tril" : "Triu";
    OP_LOGD(kPassName.c_str(), "Will replace Trilu with %s, diagonal=%d", targetOpType.c_str(), diagonal);

    // 4. Build replacement graph
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    // Create input for the replacement graph (only x, k is converted to diagonal attr)
    std::vector<int64_t> xDims;
    for (size_t i = 0; i < inputShapes[0].GetDimNum(); i++) {
        xDims.push_back(inputShapes[0].GetDim(i));
    }

    auto rX = replaceGraphBuilder.CreateInput(0, "x", inputDtypes[0], inputFormats[0], xDims);

    // Build Tril/Triu node using CompliantNodeBuilder (no ES API for Tril/Triu)
    AscendString triluNodeName;
    triluNodeIo.node.GetName(triluNodeName);
    std::string newNodeName = std::string(triluNodeName.GetString()) + "_" + targetOpType;

    // Get the Graph* from builder for CompliantNodeBuilder
    auto graphPtr = replaceGraphBuilder.GetCGraphBuilder()->GetGraph();

    TensorDesc inputDesc(inputShapes[0], inputFormats[0], inputDtypes[0]);

    auto targetBuilder = es::CompliantNodeBuilder(graphPtr);
    targetBuilder.OpType(targetOpType.c_str())
                  .Name(newNodeName.c_str())
                  .IrDefInputs({
                      {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
                  })
                  .IrDefOutputs({
                      {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
                  })
                  .IrDefAttrs({
                      {"diagonal", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                       es::CreateFrom(static_cast<int64_t>(diagonal))}
                  });
    GNode targetNode = targetBuilder.Build();

    // Set tensor descs
    targetNode.UpdateInputDesc(0, inputDesc);
    TensorDesc outputDesc = inputDesc;
    targetNode.UpdateOutputDesc(0, outputDesc);

    // Connect: Data node output -> Tril/Triu node input
    auto dataNode = rX.GetProducer();
    if (dataNode != nullptr) {
        es::AddEdgeAndUpdatePeerDesc(*graphPtr, *dataNode, 0, targetNode, 0);
    }

    // Set rX as intermediate output (will be replaced by targetNode output)
    es::EsGraphBuilder::SetOutput(rX, 0);

    auto replaceGraph = replaceGraphBuilder.BuildAndReset();

    // Now set the target node as the actual graph output
    std::vector<std::pair<GNode, int32_t>> outputs = {{targetNode, 0}};
    replaceGraph->SetOutputs(outputs);

    // Infer shape
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    return replaceGraph;
}

REG_FUSION_PASS(TriluFusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
