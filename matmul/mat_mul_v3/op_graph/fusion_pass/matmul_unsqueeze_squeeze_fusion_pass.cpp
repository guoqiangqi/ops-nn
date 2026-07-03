/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_unsqueeze_squeeze_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "MatMulUnsqueezeSqueezeFusionPass";
constexpr int64_t kMaxInputNum = 4;
constexpr int64_t kUnsqueezeAxisX1 = 0;
constexpr int64_t kUnsqueezeAxisX2 = 1;

EsTensorHolder CreateUnsqueezeNode(EsGraphBuilder& builder, const EsTensorHolder& input, int64_t axis)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Unsqueeze")
                    .Name("unsqueeze")
                    .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({{"axes", CompliantNodeBuilder::kEsAttrRequired, "ListInt",
                                  CreateFrom(std::vector<int64_t>{axis})}})
                    .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    auto* yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return EsTensorHolder(yHolder);
}

EsTensorHolder CreateSqueezeNode(EsGraphBuilder& builder, const EsTensorHolder& input, int64_t axis)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Squeeze")
                    .Name("squeeze")
                    .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({{"axis", CompliantNodeBuilder::kEsAttrRequired, "ListInt",
                                  CreateFrom(std::vector<int64_t>{axis})}})
                    .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    auto* yHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return EsTensorHolder(yHolder);
}

void GetInputsInfo(const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
                   std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        const auto& allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto matchNode = allInputs[0];
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
{
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        const auto& allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto matchNode = allInputs[0];
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

bool IsBatchMatMulType(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return false;
    }
    return opType == kOpTypeBatchMatMul || opType == kOpTypeBatchMatMulV2;
}

bool GetMatchedNodeAttrs(const GNode& matchedNode, bool& isBatch, bool& transX1, bool& transX2)
{
    isBatch = IsBatchMatMulType(matchedNode);
    const char* transStrX1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transStrX2 = isBatch ? "adj_x2" : "transpose_x2";
    if (matchedNode.GetAttr(transStrX1, transX1) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX1);
        return false;
    }
    if (matchedNode.GetAttr(transStrX2, transX2) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX2);
        return false;
    }
    return true;
}

void CreateReplaceInputs(const GNode& matchedNode, EsGraphBuilder& builder, EsTensorHolder replaceInput[])
{
    const char* inputNames[] = {"x1", "x2", "bias", "offset_w"};
    TensorDesc matchedInputDesc;
    int32_t inputNum = static_cast<int32_t>(matchedNode.GetInputsSize());
    int64_t createIdx = 0;
    for (int32_t idx = 0; idx < inputNum && idx < kMaxInputNum; idx++) {
        if (matchedNode.GetInputDesc(idx, matchedInputDesc) != GRAPH_SUCCESS) {
            continue;
        }
        DataType dtype = matchedInputDesc.GetDataType();
        Format format = matchedInputDesc.GetFormat();
        std::vector<int64_t> dims = matchedInputDesc.GetShape().GetDims();
        replaceInput[idx] = builder.CreateInput(createIdx, inputNames[idx], dtype, format, dims);

        GNode inputNode = *replaceInput[idx].GetProducer();
        TensorDesc desc;
        inputNode.GetOutputDesc(0, desc);
        desc.SetDataType(dtype);
        desc.SetFormat(format);
        desc.SetShape(matchedInputDesc.GetShape());
        desc.SetOriginShape(matchedInputDesc.GetShape());
        desc.SetOriginFormat(format);
        inputNode.UpdateOutputDesc(0, desc);
        createIdx++;
    }
}

int64_t CalcSqueezeAxis(size_t dimNumX1, size_t dimNumX2)
{
    size_t dimX1New = (dimNumX1 == 1) ? 2 : dimNumX1;
    size_t dimX2New = (dimNumX2 == 1) ? 2 : dimNumX2;
    size_t outputDim = std::max(dimX1New, dimX2New);
    if (dimNumX1 == 1) {
        return static_cast<int64_t>(outputDim) - 2;
    }
    return static_cast<int64_t>(outputDim) - 1;
}

} // namespace

std::vector<PatternUniqPtr> MatMulUnsqueezeSqueezeFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;
    auto matMulPatterns = BuildMatMulPatterns("pattern");
    auto matMulV2Patterns = BuildMatMulV2Patterns("pattern");
    auto batchMatMulPatterns = BuildBatchMatMulPatterns("pattern");
    auto batchMatMulV2Patterns = BuildBatchMatMulV2Patterns("pattern");
    patternGraphs.insert(patternGraphs.end(), std::make_move_iterator(matMulPatterns.begin()),
                         std::make_move_iterator(matMulPatterns.end()));
    patternGraphs.insert(patternGraphs.end(), std::make_move_iterator(matMulV2Patterns.begin()),
                         std::make_move_iterator(matMulV2Patterns.end()));
    patternGraphs.insert(patternGraphs.end(), std::make_move_iterator(batchMatMulPatterns.begin()),
                         std::make_move_iterator(batchMatMulPatterns.end()));
    patternGraphs.insert(patternGraphs.end(), std::make_move_iterator(batchMatMulV2Patterns.begin()),
                         std::make_move_iterator(batchMatMulV2Patterns.end()));
    return patternGraphs;
}

bool MatMulUnsqueezeSqueezeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulUnsqueezeSqueezeFusionPass MeetRequirements.");
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor."), return false);
    GNode matchedNode = nodeIo.node;

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    FUSION_PASS_CHECK(matchedNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return false);

    size_t dimNumX1 = x1Desc.GetShape().GetDimNum();
    size_t dimNumX2 = x2Desc.GetShape().GetDimNum();
    if (dimNumX1 != 1 && dimNumX2 != 1) {
        OPS_LOG_D(kPassName, "Neither x1 nor x2 is 1-dim, skip fusion.");
        return false;
    }

    return true;
}

GraphUniqPtr MatMulUnsqueezeSqueezeFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulUnsqueezeSqueezeFusionPass Replacement.");
    NodeIo nodeIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureTensorIdx, nodeIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured tensor in Replacement."), return nullptr);
    GNode matchedNode = nodeIo.node;

    AscendString opTypeStr;
    FUSION_PASS_CHECK(matchedNode.GetType(opTypeStr) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get op type."), return nullptr);
    const char* opType = opTypeStr.GetString();

    bool isBatch = false;
    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(!GetMatchedNodeAttrs(matchedNode, isBatch, transX1, transX2),
                      OPS_LOG_E(kPassName, "Get matched node attrs failed."), return nullptr);

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matchedNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return nullptr);
    FUSION_PASS_CHECK(matchedNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return nullptr);
    FUSION_PASS_CHECK(matchedNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output desc failed."), return nullptr);

    size_t dimNumX1 = x1Desc.GetShape().GetDimNum();
    size_t dimNumX2 = x2Desc.GetShape().GetDimNum();
    bool bothOneDim = (dimNumX1 == 1 && dimNumX2 == 1);

    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);
    FUSION_PASS_CHECK(inputDtypes.size() < 2,
                      OPS_LOG_E(kPassName, "inputDtypes size[%zu] less than 2.", inputDtypes.size()), return nullptr);

    auto builder = es::EsGraphBuilder("replacement");

    EsTensorHolder replaceInput[kMaxInputNum] = {nullptr, nullptr, nullptr, nullptr};
    CreateReplaceInputs(matchedNode, builder, replaceInput);

    EsTensorHolder rX1 = replaceInput[kX1InputIdx];
    EsTensorHolder rX2 = replaceInput[kX2InputIdx];
    EsTensorHolder rBias = replaceInput[kBiasInputIdx];
    EsTensorHolder rOffsetW = replaceInput[kOffsetWInputIdx];

    if (dimNumX1 == 1) {
        rX1 = CreateUnsqueezeNode(builder, rX1, kUnsqueezeAxisX1);
    }
    if (dimNumX2 == 1) {
        rX2 = CreateUnsqueezeNode(builder, rX2, kUnsqueezeAxisX2);
    }

    auto rMatMul = CreateMatMulLikeNode(builder, opType, rX1, rX2, rBias, rOffsetW);
    GNode matmulNode = *rMatMul.GetProducer();

    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    matmulNode.SetAttr(transAttr1, transX1);
    matmulNode.SetAttr(transAttr2, transX2);
    CopyOtherAttrs(matchedNode, matmulNode, kPassName);

    EsTensorHolder rY = rMatMul;
    if (!bothOneDim && (dimNumX1 == 1 || dimNumX2 == 1)) {
        int64_t squeezeAxis = CalcSqueezeAxis(dimNumX1, dimNumX2);
        rY = CreateSqueezeNode(builder, rMatMul, squeezeAxis);
        GNode squeezeNode = *rY.GetProducer();
        squeezeNode.UpdateOutputDesc(0, outputDesc);
    } else {
        matmulNode.UpdateOutputDesc(0, outputDesc);
    }

    GraphUniqPtr replaceGraph = builder.BuildAndReset({rY});
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName, "InferShape failed.");
        return nullptr;
    }

    return replaceGraph;
}

REG_FUSION_PASS(MatMulUnsqueezeSqueezeFusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
