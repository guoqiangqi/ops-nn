/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cpp
 * \brief QuantBatchMatmulV4 Transpose Fusion Pass
 *
 * Fusion pattern: bypass Transpose/Reshape nodes before QuantBatchMatmulV4's x2 and x2_scale inputs
 * by flipping the transpose_x2 attribute.
 */

#include <algorithm>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/ge_utils.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"

using namespace ge;
using namespace fusion;

namespace ops {

constexpr int64_t kX1Index = 0;
constexpr int64_t kX2Index = 1;
constexpr int64_t kX2ScaleIndex = 4;
constexpr int64_t kYScaleIndex = 5;
constexpr int64_t kShapeLen = 2;

// Supported data types
static const std::vector<DataType> kLegalX1Dtypes = {DT_FLOAT8_E4M3FN};
static const std::vector<DataType> kLegalX2Dtypes = {DT_FLOAT4_E2M1, DT_FLOAT};
static const std::vector<DataType> kLegalOutDtypes = {DT_BF16, DT_FLOAT16};

// Helper: check if node type is Transpose or TransposeD
static bool IsTransposeType(const AscendString& nodeType)
{
    return nodeType == "Transpose" || nodeType == "TransposeD";
}

// Helper: check if dtype is in legal list
static bool IsDtypeLegal(DataType dtype, const std::vector<DataType>& legalDtypes)
{
    return std::find(legalDtypes.begin(), legalDtypes.end(), dtype) != legalDtypes.end();
}

// Helper: get TensorDesc from upstream node
static bool GetUpstreamTensorDesc(const GNode& node, int64_t inputIndex, TensorDesc& desc)
{
    auto pair = node.GetInDataNodesAndPortIndexs(inputIndex);
    if (pair.first == nullptr) {
        return false;
    }
    return pair.first->GetOutputDesc(pair.second, desc) == GRAPH_SUCCESS;
}

// Check dtype validity
static bool CheckNodeDtype(const GNode& quantBmmv4Node)
{
    // Check output dtype from attribute
    int64_t dtypeAttr = DT_BF16;
    if (quantBmmv4Node.GetAttr("dtype", dtypeAttr) != GRAPH_SUCCESS) {
        return false;
    }
    if (!IsDtypeLegal(static_cast<DataType>(dtypeAttr), kLegalOutDtypes)) {
        return false;
    }

    // Check x1 dtype if available
    TensorDesc x1Desc;
    if (GetUpstreamTensorDesc(quantBmmv4Node, kX1Index, x1Desc)) {
        DataType x1Dtype = x1Desc.GetDataType();
        if (x1Dtype != DT_UNDEFINED && !IsDtypeLegal(x1Dtype, kLegalX1Dtypes)) {
            return false;
        }
    }

    // Check x2 dtype if available (from Transpose's upstream)
    auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
    if (x2Pair.first != nullptr) {
        TensorDesc x2Desc;
        if (GetUpstreamTensorDesc(*x2Pair.first, 0, x2Desc)) {
            DataType x2Dtype = x2Desc.GetDataType();
            if (x2Dtype != DT_UNDEFINED && !IsDtypeLegal(x2Dtype, kLegalX2Dtypes)) {
                return false;
            }
        }
    }

    return true;
}

// Check shape validity (both x1 and x2 should be 2D if shape is known)
static bool CheckNodeShape(const GNode& quantBmmv4Node)
{
    TensorDesc x1Desc;
    if (GetUpstreamTensorDesc(quantBmmv4Node, kX1Index, x1Desc)) {
        Shape x1Shape = x1Desc.GetOriginShape();
        if (x1Shape.GetDimNum() > 0 && x1Shape.GetDimNum() != kShapeLen) {
            return false;
        }
    }

    // Check x2 shape from Transpose's upstream
    auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
    if (x2Pair.first != nullptr) {
        TensorDesc x2Desc;
        if (GetUpstreamTensorDesc(*x2Pair.first, 0, x2Desc)) {
            Shape x2Shape = x2Desc.GetOriginShape();
            if (x2Shape.GetDimNum() > 0 && x2Shape.GetDimNum() != kShapeLen) {
                return false;
            }
        }
    }

    return true;
}

// Check if Reshape comes from Pack->Gather->Shape chain (dynamic shape case)
static bool IsReshapeFromPackGatherShape(const GNode& reshapeNode)
{
    if (reshapeNode.GetInputsSize() < 2) {
        return false;
    }

    auto packPair = reshapeNode.GetInDataNodesAndPortIndexs(1);
    if (packPair.first == nullptr) {
        return false;
    }

    AscendString packType;
    if (packPair.first->GetType(packType) != GRAPH_SUCCESS || packType != "Pack") {
        return false;
    }

    // Find Gather node from Pack inputs
    GNodePtr gatherNode = nullptr;
    for (size_t i = 0; i < packPair.first->GetInputsSize(); ++i) {
        auto inputPair = packPair.first->GetInDataNodesAndPortIndexs(i);
        if (inputPair.first == nullptr) {
            continue;
        }
        AscendString inputType;
        if (inputPair.first->GetType(inputType) == GRAPH_SUCCESS && inputType == "Gather") {
            gatherNode = inputPair.first;
            break;
        }
    }

    if (gatherNode == nullptr || gatherNode->GetInputsSize() < 1) {
        return false;
    }

    auto shapePair = gatherNode->GetInDataNodesAndPortIndexs(0);
    if (shapePair.first == nullptr) {
        return false;
    }

    AscendString shapeType;
    return shapePair.first->GetType(shapeType) == GRAPH_SUCCESS && shapeType == "Shape";
}

// Check if Reshape is simple (2D with one dim = 1, equivalent to Transpose)
static bool IsSimpleReshape(const GNode& reshapeNode)
{
    TensorDesc inputDesc;
    if (!GetUpstreamTensorDesc(reshapeNode, 0, inputDesc)) {
        return false;
    }

    Shape inputShape = inputDesc.GetShape();
    return inputShape.GetDimNum() == 2 && (inputShape.GetDim(0) == 1 || inputShape.GetDim(1) == 1);
}

// Check if x2_scale pattern is valid
static bool IsX2ScalePatternValid(const GNode& x2ScaleNode)
{
    AscendString x2ScaleType;
    if (x2ScaleNode.GetType(x2ScaleType) != GRAPH_SUCCESS) {
        return false;
    }

    if (IsTransposeType(x2ScaleType)) {
        return true;
    }

    if (x2ScaleType == "Reshape") {
        return IsSimpleReshape(x2ScaleNode) || IsReshapeFromPackGatherShape(x2ScaleNode);
    }

    return false;
}

// Find QuantBatchMatmulV4 nodes that meet fusion requirements
static bool FindQuantBmmv4TargetNodes(const GraphPtr& graph, std::vector<GNode>& targetNodes)
{
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS || nodeType != "QuantBatchMatmulV4") {
            continue;
        }

        if (!CheckNodeDtype(node) || !CheckNodeShape(node)) {
            continue;
        }

        // Check transpose_x2 is false
        bool transposeX2 = false;
        if (node.GetAttr("transpose_x2", transposeX2) != GRAPH_SUCCESS) {
            transposeX2 = false;
        }
        if (transposeX2) {
            continue;
        }

        // Check x2 comes from Transpose/TransposeD
        auto x2Pair = node.GetInDataNodesAndPortIndexs(kX2Index);
        if (x2Pair.first == nullptr) {
            continue;
        }
        AscendString x2Type;
        if (x2Pair.first->GetType(x2Type) != GRAPH_SUCCESS || !IsTransposeType(x2Type)) {
            continue;
        }

        // Check x2_scale pattern
        auto x2ScalePair = node.GetInDataNodesAndPortIndexs(kX2ScaleIndex);
        if (x2ScalePair.first == nullptr || !IsX2ScalePatternValid(*x2ScalePair.first)) {
            continue;
        }

        targetNodes.emplace_back(node);
    }
    return true;
}

// Construct SubgraphBoundary for replacement
static std::unique_ptr<SubgraphBoundary> ConstructQuantBmmv4Boundary(const GNode& quantBmmv4Node)
{
    auto boundary = std::make_unique<SubgraphBoundary>();

    // Input 0: x1
    SubgraphInput input0;
    input0.AddInput(NodeIo{quantBmmv4Node, kX1Index});
    boundary->AddInput(0, std::move(input0));

    // Input 1: x2 from Transpose's input
    auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
    if (x2Pair.first == nullptr) {
        return nullptr;
    }
    SubgraphInput input1;
    input1.AddInput(NodeIo{*x2Pair.first, 0});
    boundary->AddInput(1, std::move(input1));

    size_t inputIdx = 2;

    // Input 2 (optional): y_scale
    auto yScalePair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kYScaleIndex);
    if (yScalePair.first != nullptr) {
        SubgraphInput input2;
        input2.AddInput(NodeIo{quantBmmv4Node, kYScaleIndex});
        boundary->AddInput(inputIdx++, std::move(input2));
    }

    // Input 3: x2_scale from Transpose/Reshape's input
    auto x2ScalePair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2ScaleIndex);
    if (x2ScalePair.first == nullptr) {
        return nullptr;
    }
    SubgraphInput input3;
    input3.AddInput(NodeIo{*x2ScalePair.first, 0});
    boundary->AddInput(inputIdx++, std::move(input3));

    // Output
    SubgraphOutput output(NodeIo{quantBmmv4Node, 0});
    boundary->AddOutput(0, std::move(output));

    return boundary;
}

// Build replacement graph with flipped transpose_x2 attribute
static GraphUniqPtr BuildQuantBmmv4Replacement(const std::vector<SubgraphInput>& inputs, const GNode& quantBmmv4Node)
{
    if (inputs.empty()) {
        return nullptr;
    }
    // Get input TensorDesc info
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;

    for (const auto& subgraphInput : inputs) {
        auto allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto nodeIo = allInputs.at(0);
        TensorDesc desc;
        nodeIo.node.GetInputDesc(nodeIo.index, desc);
        inputShapes.emplace_back(desc.GetShape());
        inputDtypes.emplace_back(desc.GetDataType());
        inputFormats.emplace_back(desc.GetFormat());
    }

    auto builder = es::EsGraphBuilder("replacement");

    // Create input tensors
    std::vector<es::EsTensorHolder> inputTensors;
    for (size_t i = 0; i < inputs.size(); ++i) {
        std::string inputName = "input_" + std::to_string(i);
        DataType dtype = (i < inputDtypes.size()) ? inputDtypes[i] : DT_FLOAT;
        Format format = (i < inputFormats.size()) ? inputFormats[i] : FORMAT_ND;
        auto dims = (i < inputShapes.size()) ? inputShapes[i].GetDims() : std::vector<int64_t>{};
        inputTensors.emplace_back(builder.CreateInput(static_cast<int64_t>(i), inputName.c_str(), dtype, format, dims));
    }

    // Get original attributes
    bool transposeX1 = false;
    quantBmmv4Node.GetAttr("transpose_x1", transposeX1);

    int64_t dtypeAttr = DT_BF16;
    quantBmmv4Node.GetAttr("dtype", dtypeAttr);

    int64_t computeType = -1;
    quantBmmv4Node.GetAttr("compute_type", computeType);

    int64_t groupSize = 32;
    quantBmmv4Node.GetAttr("group_size", groupSize);

    // Flip transpose_x2
    bool newTransposeX2 = true;

    // Map inputs: boundary order is [x1, x2, y_scale(optional), x2_scale]
    auto& x1 = inputTensors[0];
    auto& x2 = inputTensors[1];
    auto& x2Scale = inputTensors[inputs.size() - 1]; // Always last input
    auto yScale = (inputs.size() > 3) ? inputTensors[2] : es::EsTensorHolder();

    auto newQuantBmmv4 = es::QuantBatchMatmulV4(
        x1, x2, es::EsTensorHolder(), es::EsTensorHolder(), x2Scale, yScale, es::EsTensorHolder(), es::EsTensorHolder(),
        es::EsTensorHolder(), es::EsTensorHolder(), dtypeAttr, computeType, transposeX1, newTransposeX2, groupSize);

    auto graph = builder.BuildAndReset({newQuantBmmv4});

    if (GeUtils::InferShape(*graph, inputShapes) != SUCCESS) {
        return nullptr;
    }

    return graph;
}

// Fuse single QuantBatchMatmulV4 node
static bool FuseQuantBmmv4Node(const GNode& quantBmmv4Node)
{
    auto boundary = ConstructQuantBmmv4Boundary(quantBmmv4Node);
    if (boundary == nullptr) {
        return false;
    }

    std::vector<SubgraphInput> inputs;
    if (boundary->GetAllInputs(inputs) != SUCCESS) {
        return false;
    }

    auto replacement = BuildQuantBmmv4Replacement(inputs, quantBmmv4Node);
    if (replacement == nullptr) {
        return false;
    }

    return SubgraphRewriter::Replace(*boundary, *replacement) == SUCCESS;
}

class QuantBatchMatmulV4TransposeFusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& passContext) override
    {
        Graph originGraph = *graph;

        std::vector<GNode> targetNodes;
        if (!FindQuantBmmv4TargetNodes(graph, targetNodes)) {
            *graph = originGraph;
            return FAILED;
        }

        if (targetNodes.empty()) {
            return SUCCESS;
        }

        for (auto& node : targetNodes) {
            if (!FuseQuantBmmv4Node(node)) {
                *graph = originGraph;
                return FAILED;
            }
        }

        return SUCCESS;
    }
};

REG_FUSION_PASS(QuantBatchMatmulV4TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops