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
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cpp
 * \brief QuantBatchMatmulV4 Transpose Fusion Pass
 *
 * This pass handles multiple scenarios:
 *
 * Scenario 1: x2 from Transpose, x2_scale from Transpose
 * Scenario 2: x2 from Transpose, x2_scale from simple Reshape (2D with one dim = 1)
 * Scenario 3: x2 from Transpose, x2_scale from Pack+Gather+Shape+Reshape (dynamic shape)
 */

#include <algorithm>
#include <iostream>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/ge_utils.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"

using namespace ge;
using namespace fusion;

namespace ops {

const std::string kPassName = "QuantBatchMatmulV4TransposeFusionPass";

constexpr int64_t kX1Index = 0;
constexpr int64_t kX2Index = 1;
constexpr int64_t kX2ScaleIndex = 4;
constexpr int64_t kYScaleIndex = 5;
constexpr int64_t kShapeLen = 2;

// Supported data types (from original implementation)
const std::vector<DataType> kLegalX1InputDtypes = {DT_FLOAT8_E4M3FN};
const std::vector<DataType> kLegalX2InputDtypes = {DT_FLOAT4_E2M1, DT_FLOAT};
const std::vector<DataType> kLegalOutDtypes = {DT_BF16, DT_FLOAT16};

// Check if dtype is supported (same logic as original implementation)
// In new framework, dtype may not be set until InferShape runs, so we check if available
static bool CheckNodeDtype(const GNode& quantBmmv4Node)
{
    // Get output dtype from the dtype attribute (always set by op)
    int64_t dtypeAttr = DT_BF16;
    if (quantBmmv4Node.GetAttr("dtype", dtypeAttr) != GRAPH_SUCCESS) {
        return false;
    }
    DataType outputDtype = static_cast<DataType>(dtypeAttr);
    bool outputDtypeValid =
        std::find(kLegalOutDtypes.begin(), kLegalOutDtypes.end(), outputDtype) != kLegalOutDtypes.end();
    if (!outputDtypeValid) {
        return false;
    }

    // Try to get x1 dtype from input node
    auto x1Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX1Index);
    if (x1Pair.first != nullptr) {
        TensorDesc x1InputDesc;
        if (x1Pair.first->GetOutputDesc(x1Pair.second, x1InputDesc) == GRAPH_SUCCESS) {
            DataType x1Dtype = x1InputDesc.GetDataType();
            // Only check if dtype is set (not UNDEFINED)
            if (x1Dtype != DT_UNDEFINED) {
                bool x1DtypeValid = std::find(kLegalX1InputDtypes.begin(), kLegalX1InputDtypes.end(), x1Dtype) !=
                                    kLegalX1InputDtypes.end();
                if (!x1DtypeValid) {
                    return false;
                }
            }
        }
    }

    // Try to get x2 dtype from Transpose's input node (the original data node)
    auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
    if (x2Pair.first != nullptr) {
        auto x2TransposeInputPair = x2Pair.first->GetInDataNodesAndPortIndexs(0);
        if (x2TransposeInputPair.first != nullptr) {
            TensorDesc x2DataDesc;
            if (x2TransposeInputPair.first->GetOutputDesc(x2TransposeInputPair.second, x2DataDesc) == GRAPH_SUCCESS) {
                DataType x2Dtype = x2DataDesc.GetDataType();
                // Only check if dtype is set (not UNDEFINED)
                if (x2Dtype != DT_UNDEFINED) {
                    bool x2DtypeValid = std::find(kLegalX2InputDtypes.begin(), kLegalX2InputDtypes.end(), x2Dtype) !=
                                        kLegalX2InputDtypes.end();
                    if (!x2DtypeValid) {
                        return false;
                    }
                }
            }
        }
    }

    return true;
}

// Check if x1 and x2 are 2D shapes (same logic as original implementation)
// In new framework, shape may not be set until InferShape runs, so we check if available
static bool CheckNodeShape(const GNode& quantBmmv4Node)
{
    // Try to get x1 shape from input node
    auto x1Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX1Index);
    if (x1Pair.first != nullptr) {
        TensorDesc x1InputDesc;
        if (x1Pair.first->GetOutputDesc(x1Pair.second, x1InputDesc) == GRAPH_SUCCESS) {
            Shape x1Shape = x1InputDesc.GetOriginShape();
            // Only check if shape has dimensions (dimNum > 0)
            if (x1Shape.GetDimNum() > 0 && x1Shape.GetDimNum() != kShapeLen) {
                return false;
            }
        }
    }

    // Try to get x2 shape from Transpose's input node
    auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
    if (x2Pair.first != nullptr) {
        auto x2TransposeInputPair = x2Pair.first->GetInDataNodesAndPortIndexs(0);
        if (x2TransposeInputPair.first != nullptr) {
            TensorDesc x2DataDesc;
            if (x2TransposeInputPair.first->GetOutputDesc(x2TransposeInputPair.second, x2DataDesc) == GRAPH_SUCCESS) {
                Shape x2Shape = x2DataDesc.GetOriginShape();
                // Only check if shape has dimensions (dimNum > 0)
                if (x2Shape.GetDimNum() > 0 && x2Shape.GetDimNum() != kShapeLen) {
                    return false;
                }
            }
        }
    }

    return true;
}

// Check if shape is dynamic (contains -1)
static bool IsDynamicShape(const Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) == -1) {
            return true;
        }
    }
    return false;
}

static bool IsReshapeFromPackGatherShape(const GNode& reshapeNode)
{
    if (reshapeNode.GetInputsSize() < 2) {
        return false;
    }

    auto packPair = reshapeNode.GetInDataNodesAndPortIndexs(1);
    auto packNode = packPair.first;
    if (packNode == nullptr) {
        return false;
    }

    AscendString packType;
    if (packNode->GetType(packType) != GRAPH_SUCCESS) {
        return false;
    }

    if (packType != "Pack") {
        return false;
    }

    if (packNode->GetInputsSize() < 1) {
        return false;
    }

    // Iterate through all Pack inputs to find Gather node
    GNodePtr gatherNode = nullptr;
    for (size_t i = 0; i < packNode->GetInputsSize(); ++i) {
        auto inputPair = packNode->GetInDataNodesAndPortIndexs(i);
        auto inputNode = inputPair.first;
        if (inputNode == nullptr) {
            continue;
        }
        AscendString inputType;
        if (inputNode->GetType(inputType) != GRAPH_SUCCESS) {
            continue;
        }
        if (inputType == "Gather") {
            gatherNode = inputNode;
            break;
        }
    }

    if (gatherNode == nullptr) {
        return false;
    }

    if (gatherNode->GetInputsSize() < 1) {
        return false;
    }

    auto shapePair = gatherNode->GetInDataNodesAndPortIndexs(0);
    auto shapeNode = shapePair.first;
    if (shapeNode == nullptr) {
        return false;
    }

    AscendString shapeType;
    if (shapeNode->GetType(shapeType) != GRAPH_SUCCESS) {
        return false;
    }

    if (shapeType != "Shape") {
        return false;
    }

    return true;
}

static bool IsSimpleReshape(const GNode& reshapeNode)
{
    // Get the input node that feeds the Reshape
    auto inputPair = reshapeNode.GetInDataNodesAndPortIndexs(0);
    auto inputNode = inputPair.first;
    if (inputNode == nullptr) {
        return false;
    }

    // Get the output descriptor of the input node (this is what feeds into Reshape)
    TensorDesc inputDesc;
    if (inputNode->GetOutputDesc(inputPair.second, inputDesc) != GRAPH_SUCCESS) {
        return false;
    }

    Shape inputShape = inputDesc.GetShape();

    // Simple reshape: 2D shape with one dimension = 1
    if (inputShape.GetDimNum() == 2 && (inputShape.GetDim(0) == 1 || inputShape.GetDim(1) == 1)) {
        return true;
    }

    return false;
}

// Get TensorDesc info from boundary inputs
static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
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

static bool IsTransposeOrTransposeD(const AscendString& nodeType)
{
    return (nodeType == "Transpose" || nodeType == "TransposeD");
}

static bool FindQuantBmmv4NodesMeetRequirements(const GraphPtr& graph, std::vector<GNode>& targetNodes)
{
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS) {
            continue;
        }

        if (nodeType != "QuantBatchMatmulV4") {
            continue;
        }

        // Check dtype validity (same as original implementation)
        if (!CheckNodeDtype(node)) {
            continue;
        }

        // Check shape validity (x1 and x2 must be 2D, same as original implementation)
        if (!CheckNodeShape(node)) {
            continue;
        }

        bool transposeX2 = false;
        if (node.GetAttr("transpose_x2", transposeX2) != GRAPH_SUCCESS) {
            transposeX2 = false;
        }

        // Only process when transpose_x2 is false (we will flip it to true)
        if (transposeX2) {
            continue;
        }

        // Check x2 input - must come from Transpose or TransposeD
        auto x2Pair = node.GetInDataNodesAndPortIndexs(kX2Index);
        auto x2Node = x2Pair.first;
        if (x2Node == nullptr) {
            continue;
        }

        AscendString x2Type;
        if (x2Node->GetType(x2Type) != GRAPH_SUCCESS) {
            continue;
        }

        if (!IsTransposeOrTransposeD(x2Type)) {
            continue;
        }

        // Check x2_scale input - must come from Transpose, TransposeD, simple Reshape, or Pack+Gather+Shape Reshape
        auto x2ScalePair = node.GetInDataNodesAndPortIndexs(kX2ScaleIndex);
        auto x2ScaleNode = x2ScalePair.first;
        if (x2ScaleNode == nullptr) {
            // x2_scale is optional, if not present, we can still fuse (but need to check other requirements)
            // For this pass, we require x2_scale to be present and have specific pattern
            continue;
        }

        AscendString x2ScaleType;
        if (x2ScaleNode->GetType(x2ScaleType) != GRAPH_SUCCESS) {
            continue;
        }

        bool x2ScaleValid = false;
        if (IsTransposeOrTransposeD(x2ScaleType)) {
            x2ScaleValid = true;
        } else if (x2ScaleType == "Reshape") {
            if (IsSimpleReshape(*x2ScaleNode)) {
                x2ScaleValid = true;
            } else if (IsReshapeFromPackGatherShape(*x2ScaleNode)) {
                x2ScaleValid = true;
            }
        }

        if (x2ScaleValid) {
            targetNodes.emplace_back(node);
        }
    }
    return true;
}

static std::unique_ptr<SubgraphBoundary> ConstructSubgraphBoundary(const GNode& quantBmmv4Node)
{
    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();
    if (boundary == nullptr) {
        return nullptr;
    }

    size_t inputIdx = 0;

    // Input 0: x1 (direct input to QuantBmmV4)
    SubgraphInput input0;
    input0.AddInput(NodeIo{quantBmmv4Node, kX1Index});
    if (boundary->AddInput(inputIdx++, std::move(input0)) != SUCCESS) {
        return nullptr;
    }

    // Input 1: x2 (from Transpose/TransposeD's input, not output)
    auto x2Pair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2Index);
    auto transposeNode = x2Pair.first;
    if (transposeNode == nullptr) {
        return nullptr;
    }
    // The boundary input is the Transpose/TransposeD node's input port 0
    SubgraphInput input1;
    input1.AddInput(NodeIo{*transposeNode, 0});
    if (boundary->AddInput(inputIdx++, std::move(input1)) != SUCCESS) {
        return nullptr;
    }

    // Input 2: y_scale (optional, input 5 of QuantBmmV4)
    auto yScalePair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kYScaleIndex);
    if (yScalePair.first != nullptr) {
        SubgraphInput input2;
        input2.AddInput(NodeIo{quantBmmv4Node, kYScaleIndex});
        if (boundary->AddInput(inputIdx++, std::move(input2)) != SUCCESS) {
            return nullptr;
        }
    }

    // Input 3: x2_scale (from Transpose/TransposeD/Reshape's input)
    auto x2ScalePair = quantBmmv4Node.GetInDataNodesAndPortIndexs(kX2ScaleIndex);
    auto x2ScaleNode = x2ScalePair.first;
    if (x2ScaleNode == nullptr) {
        return nullptr;
    }

    AscendString x2ScaleType;
    if (x2ScaleNode->GetType(x2ScaleType) != GRAPH_SUCCESS) {
        return nullptr;
    }

    SubgraphInput input3;
    if (IsTransposeOrTransposeD(x2ScaleType)) {
        // For Transpose/TransposeD case, get node's input 0
        input3.AddInput(NodeIo{*x2ScaleNode, 0});
    } else if (x2ScaleType == "Reshape") {
        // For Reshape case (simple or Pack+Gather+Shape), get Reshape's input 0
        input3.AddInput(NodeIo{*x2ScaleNode, 0});
    } else {
        return nullptr;
    }
    if (boundary->AddInput(inputIdx++, std::move(input3)) != SUCCESS) {
        return nullptr;
    }

    // Output 0: QuantBmmV4 output
    SubgraphOutput subgraphOutput(NodeIo{quantBmmv4Node, 0});
    if (boundary->AddOutput(0, std::move(subgraphOutput)) != SUCCESS) {
        return nullptr;
    }

    return boundary;
}

static GraphUniqPtr BuildReplacementGraph(const std::vector<SubgraphInput>& subgraphInputs, const GNode& quantBmmv4Node)
{
    // Get TensorDesc info from boundary inputs
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    auto replacementBuilder = es::EsGraphBuilder("replacement");

    // Create inputs with proper TensorDesc
    size_t inputCount = subgraphInputs.size();
    std::vector<es::EsTensorHolder> replaceInputs;
    for (size_t i = 0; i < inputCount; ++i) {
        std::string inputName = "input_" + std::to_string(i);
        DataType inputDtype = (i < inputDtypes.size()) ? inputDtypes[i] : DT_FLOAT;
        Format inputFormat = (i < inputFormats.size()) ? inputFormats[i] : FORMAT_ND;
        std::vector<int64_t> inputShapeDims =
            (i < inputShapes.size()) ? inputShapes[i].GetDims() : std::vector<int64_t>{};

        auto inputTensor = replacementBuilder.CreateInput(
            static_cast<int64_t>(i), inputName.c_str(), inputDtype, inputFormat, inputShapeDims);
        replaceInputs.push_back(inputTensor);
    }

    // Get attributes from original QuantBatchMatmulV4
    bool transposeX1 = false;
    quantBmmv4Node.GetAttr("transpose_x1", transposeX1);

    bool transposeX2 = false;
    quantBmmv4Node.GetAttr("transpose_x2", transposeX2);

    int64_t dtypeAttr = DT_BF16;
    quantBmmv4Node.GetAttr("dtype", dtypeAttr);

    int64_t computeType = -1;
    quantBmmv4Node.GetAttr("compute_type", computeType);

    int64_t groupSize = 32;
    quantBmmv4Node.GetAttr("group_size", groupSize);

    // Flip transpose_x2
    bool newTransposeX2 = !transposeX2;

    // Map inputs by index to QuantBatchMatmulV4 inputs
    // Boundary inputs order: 0->x1, 1->x2, 2->y_scale(optional), 3->x2_scale
    // QuantBatchMatmulV4 inputs: 0->x1, 1->x2, 2->bias, 3->x1_scale, 4->x2_scale, 5->y_scale, 6->x1_offset,
    // 7->x2_offset, 8->y_offset, 9->x2_table
    es::EsTensorHolder x1Input = (replaceInputs.size() > 0) ? replaceInputs[0] : es::EsTensorHolder();
    es::EsTensorHolder x2Input = (replaceInputs.size() > 1) ? replaceInputs[1] : es::EsTensorHolder();
    es::EsTensorHolder biasInput = es::EsTensorHolder();
    es::EsTensorHolder x1ScaleInput = es::EsTensorHolder();
    es::EsTensorHolder x2ScaleInput = (replaceInputs.size() > 3) ? replaceInputs[3] : es::EsTensorHolder();
    es::EsTensorHolder yScaleInput = (replaceInputs.size() > 2) ? replaceInputs[2] : es::EsTensorHolder();
    es::EsTensorHolder x1OffsetInput = es::EsTensorHolder();
    es::EsTensorHolder x2OffsetInput = es::EsTensorHolder();
    es::EsTensorHolder yOffsetInput = es::EsTensorHolder();
    es::EsTensorHolder x2TableInput = es::EsTensorHolder();

    auto newQuantBmmv4 = es::QuantBatchMatmulV4(
        x1Input, x2Input, biasInput, x1ScaleInput, x2ScaleInput, yScaleInput, x1OffsetInput, x2OffsetInput,
        yOffsetInput, x2TableInput, dtypeAttr, computeType, transposeX1, newTransposeX2, groupSize);

    std::vector<es::EsTensorHolder> outputs = {newQuantBmmv4};
    GraphUniqPtr replaceGraph = replacementBuilder.BuildAndReset(outputs);

    // InferShape to propagate shape information
    if (GeUtils::InferShape(*replaceGraph, inputShapes) != SUCCESS) {
        return nullptr;
    }

    return replaceGraph;
}

static bool FuseQuantBmmv4Transpose(const GNode& quantBmmv4Node)
{
    auto boundary = ConstructSubgraphBoundary(quantBmmv4Node);
    if (boundary == nullptr) {
        return false;
    }

    // Get all inputs from boundary
    std::vector<SubgraphInput> subgraphInputs;
    if (boundary->GetAllInputs(subgraphInputs) != SUCCESS) {
        return false;
    }

    const auto replacement = BuildReplacementGraph(subgraphInputs, quantBmmv4Node);
    if (!replacement) {
        return false;
    }

    if (SubgraphRewriter::Replace(*boundary, *replacement) != SUCCESS) {
        return false;
    }

    return true;
}

class QuantBatchMatmulV4TransposeFusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& passContext) override
    {
        Graph originGraph = *graph;

        std::vector<GNode> targetNodes;
        if (!FindQuantBmmv4NodesMeetRequirements(graph, targetNodes)) {
            *graph = originGraph;
            return FAILED;
        }

        if (targetNodes.empty()) {
            return SUCCESS;
        }

        for (auto& node : targetNodes) {
            if (!FuseQuantBmmv4Transpose(node)) {
                *graph = originGraph;
                return FAILED;
            }
        }

        return SUCCESS;
    }
};

REG_FUSION_PASS(QuantBatchMatmulV4TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops