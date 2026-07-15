/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_biasadd_fusion_pass.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "MatMulBiasAddFusionPass";
constexpr int64_t kBiasAddBiasInputIdx = 1;
constexpr int64_t kCaptureMatMulIdx = 0;
constexpr int64_t kCaptureBiasAddIdx = 1;
constexpr int64_t k2D = 2;
constexpr int32_t kGeCompilerVersion900 = 90000000;
constexpr char kOpTypeBiasAdd[] = "BiasAdd";
constexpr char kOpTypeAdd[] = "Add";
constexpr char kAttrHasBias[] = "has_bias";

bool IsBatchMatMulType(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return false;
    }
    return opType == kOpTypeBatchMatMul || opType == kOpTypeBatchMatMulV2;
}

GNode BuildBiasAddOrAddNode(Graph* graph, const char* biasAddOpType, const EsTensorHolder& matmulY,
                            const EsTensorHolder& bias, int64_t matmulInputIdx)
{
    if (strcmp(biasAddOpType, kOpTypeBiasAdd) == 0) {
        auto node = CompliantNodeBuilder(graph)
                        .OpType(kOpTypeBiasAdd)
                        .Name(kOpTypeBiasAdd)
                        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                      {"bias", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .IrDefAttrs({{"data_format", CompliantNodeBuilder::kEsAttrOptional, "String",
                                      CreateFrom(AscendString("NHWC"))}})
                        .Build();
        AddEdgeAndUpdatePeerDesc(*graph, *matmulY.GetProducer(), matmulY.GetProducerOutIndex(), node, 0);
        AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, kBiasAddBiasInputIdx);
        return node;
    }

    auto node = CompliantNodeBuilder(graph)
                    .OpType(kOpTypeAdd)
                    .Name(kOpTypeAdd)
                    .IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();
    int64_t biasInputIdx = 1 - matmulInputIdx;
    AddEdgeAndUpdatePeerDesc(*graph, *matmulY.GetProducer(), matmulY.GetProducerOutIndex(), node, matmulInputIdx);
    AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, biasInputIdx);
    return node;
}

PatternUniqPtr BuildMatMulBiasAddPattern(const std::string& patternName, const char* matmulOpType,
                                         const char* biasAddOpType, int64_t matmulInputIdx)
{
    auto graphBuilder = EsGraphBuilder(patternName.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1 = graphBuilder.CreateInput(kX1InputIdx);
    auto x2 = graphBuilder.CreateInput(kX2InputIdx);
    auto bias = graphBuilder.CreateInput(kBiasInputIdx);

    auto matmulY = CreateMatMulLikeNode(graphBuilder, matmulOpType, x1, x2, nullptr, nullptr);

    auto biasAddNode = BuildBiasAddOrAddNode(graph, biasAddOpType, matmulY, bias, matmulInputIdx);

    auto biasAddY = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));
    auto patternGraph = graphBuilder.BuildAndReset({biasAddY});
    auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
    pattern->CaptureTensor({*matmulY.GetProducer(), kCaptureTensorIdx});
    pattern->CaptureTensor({biasAddNode, kCaptureTensorIdx});
    return pattern;
}

std::vector<PatternUniqPtr> BuildAllMatMulBiasAddPatterns(const std::string& prefix, const char* matmulOpType)
{
    std::vector<PatternUniqPtr> patterns;
    patterns.emplace_back(BuildMatMulBiasAddPattern(prefix + "_biasadd", matmulOpType, kOpTypeBiasAdd, 0));
    patterns.emplace_back(BuildMatMulBiasAddPattern(prefix + "_add_mm_first", matmulOpType, kOpTypeAdd, 0));
    patterns.emplace_back(BuildMatMulBiasAddPattern(prefix + "_add_mm_second", matmulOpType, kOpTypeAdd, 1));
    return patterns;
}

bool CheckAddDtype(const GNode& matmulNode, const GNode& biasAddNode)
{
    TensorDesc input0Desc;
    TensorDesc input1Desc;
    if (biasAddNode.GetInputDesc(0, input0Desc) != GRAPH_SUCCESS) {
        OPS_LOG_W(kPassName, "inputDesc0 is null");
        return false;
    }
    if (biasAddNode.GetInputDesc(1, input1Desc) != GRAPH_SUCCESS) {
        OPS_LOG_W(kPassName, "inputDesc1 is null");
        return false;
    }

    auto firstShape = input0Desc.GetShape().GetDims();
    auto secondShape = input1Desc.GetShape().GetDims();
    if (firstShape.size() != 1 && secondShape.size() != 1) {
        OPS_LOG_I(kPassName, "Added input is not equaled to 1");
        return false;
    }

    int64_t biasDim = 0;
    int64_t inputNdim = 0;
    bool isBatch = IsBatchMatMulType(matmulNode);
    if (secondShape.size() == 1) {
        if (!isBatch) {
            if (firstShape.size() != static_cast<size_t>(k2D)) {
                OPS_LOG_I(kPassName, "Matmul output shape no match.");
                return false;
            }
        }
        biasDim = secondShape[0];
        inputNdim = firstShape[firstShape.size() - 1];
    } else {
        if (!isBatch) {
            if (secondShape.size() != static_cast<size_t>(k2D)) {
                OPS_LOG_I(kPassName, "Matmul output shape no match.");
                return false;
            }
        }
        biasDim = firstShape[0];
        inputNdim = secondShape[secondShape.size() - 1];
    }

    if (biasDim > 0 && inputNdim > 0 && biasDim != inputNdim) {
        OPS_LOG_I(kPassName, "bias shape %ld, is not equal to input second dim %ld.", biasDim, inputNdim);
        return false;
    }
    return true;
}

bool GetMatchedNodeAttrs(const GNode& matmulNode, bool& isBatch, bool& transX1, bool& transX2)
{
    isBatch = IsBatchMatMulType(matmulNode);
    const char* transStrX1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transStrX2 = isBatch ? "adj_x2" : "transpose_x2";
    if (matmulNode.GetAttr(transStrX1, transX1) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX1);
        return false;
    }
    if (matmulNode.GetAttr(transStrX2, transX2) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from node failed.", transStrX2);
        return false;
    }
    return true;
}

void UpdateReplacementNodeDescs(const GNode& matmulNode, GNode& newNode, const TensorDesc& biasDesc,
                               const TensorDesc& outputDesc)
{
    TensorDesc matchedInputDesc;
    for (int32_t idx = 0; idx < static_cast<int32_t>(kBaseNodeNum); idx++) {
        if (matmulNode.GetInputDesc(idx, matchedInputDesc) == GRAPH_SUCCESS) {
            newNode.UpdateInputDesc(idx, matchedInputDesc);
        }
    }
    newNode.UpdateInputDesc(kBiasInputIdx, biasDesc);
    newNode.UpdateOutputDesc(0, outputDesc);
}

} // namespace

std::vector<PatternUniqPtr> MatMulBiasAddFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    auto matMulPatterns = BuildAllMatMulBiasAddPatterns("pattern_matmul", kOpTypeMatMul);
    auto matMulV2Patterns = BuildAllMatMulBiasAddPatterns("pattern_matmulv2", kOpTypeMatMulV2);
    auto batchMatMulPatterns = BuildAllMatMulBiasAddPatterns("pattern_batchmatmul", kOpTypeBatchMatMul);
    auto batchMatMulV2Patterns = BuildAllMatMulBiasAddPatterns("pattern_batchmatmulv2", kOpTypeBatchMatMulV2);
    patterns.insert(patterns.end(), std::make_move_iterator(matMulPatterns.begin()),
                    std::make_move_iterator(matMulPatterns.end()));
    patterns.insert(patterns.end(), std::make_move_iterator(matMulV2Patterns.begin()),
                    std::make_move_iterator(matMulV2Patterns.end()));
    patterns.insert(patterns.end(), std::make_move_iterator(batchMatMulPatterns.begin()),
                    std::make_move_iterator(batchMatMulPatterns.end()));
    patterns.insert(patterns.end(), std::make_move_iterator(batchMatMulV2Patterns.begin()),
                    std::make_move_iterator(batchMatMulV2Patterns.end()));
    return patterns;
}

bool MatMulBiasAddFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulBiasAddFusionPass MeetRequirements.");
    if (GetGeCompilerVersionNum() < kGeCompilerVersion900) {
        OPS_LOG_D(kPassName, "GE runtime < 9.0.0, skip fusion (compat empty run).");
        return false;
    }

    NodeIo matmulIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureMatMulIdx, matmulIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured matmul tensor."), return false);
    GNode matmulNode = matmulIo.node;

    AscendString matmulName;
    FUSION_PASS_CHECK(matmulNode.GetName(matmulName) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get matmul name failed."), return false);
    OPS_LOG_I(kPassName, "MeetRequirements: matmul name=%s.", matmulName.GetString());

    NodeIo biasAddIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureBiasAddIdx, biasAddIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured biasadd tensor."), return false);
    GNode biasAddNode = biasAddIo.node;

    AscendString biasAddName;
    FUSION_PASS_CHECK(biasAddNode.GetName(biasAddName) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get biasadd name failed."), return false);
    OPS_LOG_I(kPassName, "MeetRequirements: biasAdd name=%s.", biasAddName.GetString());

    AscendString biasAddType;
    FUSION_PASS_CHECK(biasAddNode.GetType(biasAddType) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get biasadd node type."), return false);

    AscendString matmulType;
    FUSION_PASS_CHECK(matmulNode.GetType(matmulType) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get matmul node type."), return false);
    OPS_LOG_I(kPassName, "MeetRequirements: matmul type=%s, biasAdd type=%s, matmul inputsSize=%zu, matmul outputsSize=%zu.",
              matmulType.GetString(), biasAddType.GetString(), matmulNode.GetInputsSize(), matmulNode.GetOutputsSize());

    if (biasAddType == kOpTypeAdd) {
        FUSION_PASS_CHECK(!CheckAddDtype(matmulNode, biasAddNode),
                          OPS_LOG_D(kPassName, "Add dtype check failed, skip fusion."), return false);
    }

    FUSION_PASS_CHECK(matmulNode.GetInputsSize() != static_cast<size_t>(kBaseNodeNum),
                      OPS_LOG_I(kPassName, "MatMul node should have 2 inputs, actual %zu.", matmulNode.GetInputsSize()),
                      return false);

    auto matmulOutNodes = matmulNode.GetOutDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(matmulOutNodes.size() != 1,
                      OPS_LOG_I(kPassName, "MatMul node should only have 1 output, actual %zu.", matmulOutNodes.size()),
                      return false);

    FUSION_PASS_CHECK(biasAddNode.GetOutputsSize() != 1,
                      OPS_LOG_I(kPassName, "BiasAdd node should only have 1 output, actual %zu.",
                                biasAddNode.GetOutputsSize()),
                      return false);

    TensorDesc matmulOutputDesc;
    FUSION_PASS_CHECK(matmulNode.GetOutputDesc(0, matmulOutputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get matmul output desc failed."), return false);

    OPS_LOG_I(kPassName, "MeetRequirements passed, ready to fuse.");
    return true;
}

std::unique_ptr<Graph> MatMulBiasAddFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_I(kPassName, "Replacement begin.");
    NodeIo matmulIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureMatMulIdx, matmulIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured matmul tensor in Replacement."), return nullptr);
    GNode matmulNode = matmulIo.node;

    AscendString matmulName;
    FUSION_PASS_CHECK(matmulNode.GetName(matmulName) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get matmul name failed."), return nullptr);
    OPS_LOG_I(kPassName, "Replacement: matmul name=%s.", matmulName.GetString());

    NodeIo biasAddIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(kCaptureBiasAddIdx, biasAddIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get captured biasadd tensor in Replacement."), return nullptr);
    GNode biasAddNode = biasAddIo.node;

    AscendString biasAddName;
    FUSION_PASS_CHECK(biasAddNode.GetName(biasAddName) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get biasadd name failed."), return nullptr);
    OPS_LOG_I(kPassName, "Replacement: biasAdd name=%s.", biasAddName.GetString());

    bool isBatch = false;
    bool transX1 = false;
    bool transX2 = false;
    FUSION_PASS_CHECK(!GetMatchedNodeAttrs(matmulNode, isBatch, transX1, transX2),
                      OPS_LOG_E(kPassName, "Get matched node attrs failed."), return nullptr);

    AscendString matmulOpTypeStr;
    FUSION_PASS_CHECK(matmulNode.GetType(matmulOpTypeStr) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get matmul type failed."), return nullptr);
    const char* matmulOpType = matmulOpTypeStr.GetString();
    OPS_LOG_I(kPassName, "Replacement: matmul type=%s, isBatch=%d, transX1=%d, transX2=%d, matmul inputsSize=%zu.",
              matmulOpType, isBatch, transX1, transX2, matmulNode.GetInputsSize());

    AscendString biasAddTypeStr;
    FUSION_PASS_CHECK(biasAddNode.GetType(biasAddTypeStr) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get biasadd type failed."), return nullptr);

    int64_t biasInputIdx = kBiasAddBiasInputIdx;
    if (biasAddTypeStr == kOpTypeAdd) {
        AscendString mmName;
        FUSION_PASS_CHECK(matmulNode.GetName(mmName) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Get matmul name failed."), return nullptr);
        auto in0Pair = biasAddNode.GetInDataNodesAndPortIndexs(0);
        AscendString in0Name;
        if (in0Pair.first != nullptr) {
            in0Pair.first->GetName(in0Name);
        }
        biasInputIdx = (in0Name == mmName) ? 1 : 0;
        OPS_LOG_I(kPassName, "Replacement: Add biasInputIdx=%ld (in0Name=%s, matmulName=%s).", biasInputIdx,
                  in0Name.GetString(), mmName.GetString());
    }

    TensorDesc biasDesc;
    FUSION_PASS_CHECK(biasAddNode.GetInputDesc(biasInputIdx, biasDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get bias input desc failed."), return nullptr);
    auto biasDims = biasDesc.GetShape().GetDims();
    OPS_LOG_I(kPassName, "Replacement: biasInputIdx=%ld, biasDesc dtype=%d, biasDims size=%zu.", biasInputIdx,
              biasDesc.GetDataType(), biasDims.size());

    TensorDesc outputDesc;
    FUSION_PASS_CHECK(biasAddNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get biasadd output desc failed."), return nullptr);
    auto outputDims = outputDesc.GetShape().GetDims();
    OPS_LOG_I(kPassName, "Replacement: outputDesc dtype=%d, outputDims size=%zu.", outputDesc.GetDataType(),
              outputDims.size());

    auto replaceGraphBuilder = EsGraphBuilder("replacement");
    auto rX1 = replaceGraphBuilder.CreateInput(kX1InputIdx);
    auto rX2 = replaceGraphBuilder.CreateInput(kX2InputIdx);
    auto rBias = replaceGraphBuilder.CreateInput(kBiasInputIdx);

    OPS_LOG_I(kPassName, "Replacement: before CreateMatMulLikeNode, matmulOpType=%s.", matmulOpType);
    auto rY = CreateMatMulLikeNode(replaceGraphBuilder, matmulOpType, rX1, rX2, rBias, nullptr);
    OPS_LOG_I(kPassName, "Replacement: after CreateMatMulLikeNode.");

    GNode newNode = *rY.GetProducer();
    OPS_LOG_I(kPassName, "Replacement: newNode type=%s, inputsSize=%zu, outputsSize=%zu.", matmulOpType,
              newNode.GetInputsSize(), newNode.GetOutputsSize());
    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    newNode.SetAttr(transAttr1, transX1);
    newNode.SetAttr(transAttr2, transX2);
    bool hasBias = true;
    newNode.SetAttr(kAttrHasBias, hasBias);
    OPS_LOG_I(kPassName, "Replacement: set attrs %s=%d, %s=%d, %s=%d.", transAttr1, transX1, transAttr2, transX2,
              kAttrHasBias, hasBias);

    FUSION_PASS_CHECK(!CopyOtherAttrs(matmulNode, newNode, kPassName), OPS_LOG_E(kPassName, "Copy other attrs failed."),
                      return nullptr);
    OPS_LOG_I(kPassName, "Replacement: CopyOtherAttrs done.");

    UpdateReplacementNodeDescs(matmulNode, newNode, biasDesc, outputDesc);
    OPS_LOG_I(kPassName, "Replacement: UpdateReplacementNodeDescs done. newNode inputsSize=%zu, outputsSize=%zu.",
              newNode.GetInputsSize(), newNode.GetOutputsSize());

    auto result = replaceGraphBuilder.BuildAndReset({rY});
    OPS_LOG_I(kPassName, "Replacement: BuildAndReset done, result=%p.", result.get());
    return result;
}

REG_FUSION_PASS(MatMulBiasAddFusionPass).Stage(GetCompatPassStage());

} // namespace ops
