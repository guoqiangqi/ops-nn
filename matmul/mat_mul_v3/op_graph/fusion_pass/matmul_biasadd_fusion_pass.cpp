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
 * \file matmul_biasadd_fusion_pass.cpp
 * \brief matmul biasadd fusion pass (matmul/batchmatmul + biasadd/add --> matmul/batchmatmul with has_bias)
 *
 * 融合规则：将 MatMul/MatMulV2/BatchMatMul/BatchMatMulV2 + BiasAdd/Add 融合为
 *           带 has_bias=true 属性的 MatMul/MatMulV2/BatchMatMul/BatchMatMulV2（bias 作为第三个输入）。
 *
 *     x1   x2                 x1   x2  bias
 *      \  /                     \  |  /
 *    MatMul   bias              MatMul(has_bias=true)
 *        \   /                      |
 *      BiasAdd/Add   ====>          |
 *          |                        |
 *        output                   output
 */

#include "matmul_biasadd_fusion_pass.h"

#include <cstdint>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "MatMulBiasAddFusionPass";
constexpr int64_t k2D = 2;
constexpr char kOpTypeBiasAdd[] = "BiasAdd";
constexpr char kOpTypeAdd[] = "Add";
constexpr char kAttrHasBias[] = "has_bias";

bool IsTargetVersion()
{
    int32_t version = 0;
    if (aclsysGetVersionNum("ge-compiler", &version) != ACL_SUCCESS) {
        OPS_LOG_W(kPassName, "Failed to get ge-compiler version, skip fusion.");
        return false;
    }
    return version >= kTargetGeCompilerVersion;
}

bool IsMatMulType(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return false;
    }
    return opType == kOpTypeMatMul || opType == kOpTypeMatMulV2 || opType == kOpTypeBatchMatMul ||
           opType == kOpTypeBatchMatMulV2;
}

bool IsBatchMatMulType(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return false;
    }
    return opType == kOpTypeBatchMatMul || opType == kOpTypeBatchMatMulV2;
}

bool IsType(const GNodePtr& nodePtr, const char* type)
{
    if (nodePtr == nullptr) {
        return false;
    }
    AscendString opType;
    return nodePtr->GetType(opType) == GRAPH_SUCCESS && opType == type;
}

bool IsMatMulType(const GNodePtr& nodePtr)
{
    return IsType(nodePtr, kOpTypeMatMul) || IsType(nodePtr, kOpTypeMatMulV2) || IsType(nodePtr, kOpTypeBatchMatMul) ||
           IsType(nodePtr, kOpTypeBatchMatMulV2);
}

bool IsBatchOpType(const AscendString& opTypeStr)
{
    return opTypeStr == kOpTypeBatchMatMul || opTypeStr == kOpTypeBatchMatMulV2;
}

bool HasOffsetWInput(const AscendString& opTypeStr)
{
    return opTypeStr == kOpTypeMatMulV2 || opTypeStr == kOpTypeBatchMatMulV2;
}

bool ExtractBiasAndInputDim(const std::vector<int64_t>& biasShape, const std::vector<int64_t>& otherShape, bool isBatch,
                            int64_t& biasDim, int64_t& inputNdim)
{
    if (!isBatch) {
        if (otherShape.size() != static_cast<size_t>(k2D)) {
            OPS_LOG_I(kPassName, "Matmul output shape no match.");
            return false;
        }
    } else if (otherShape.empty()) {
        OPS_LOG_I(kPassName, "Matmul output shape is empty, skip fusion.");
        return false;
    }
    biasDim = biasShape[0];
    inputNdim = otherShape[otherShape.size() - 1];
    return true;
}

bool CheckAddDtype(const GNode& matmulOpNode, const GNode& addOpNode)
{
    TensorDesc input0Desc;
    TensorDesc input1Desc;
    FUSION_PASS_CHECK(addOpNode.GetInputDesc(0, input0Desc) != GRAPH_SUCCESS,
                      OPS_LOG_W(kPassName, "inputDesc0 is null"), return false);
    FUSION_PASS_CHECK(addOpNode.GetInputDesc(1, input1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_W(kPassName, "inputDesc1 is null"), return false);

    auto firstShape = input0Desc.GetShape().GetDims();
    auto secondShape = input1Desc.GetShape().GetDims();
    if (firstShape.size() != 1 && secondShape.size() != 1) {
        OPS_LOG_I(kPassName, "Added input is not equaled to 1");
        return false;
    }

    int64_t biasDim = 0;
    int64_t inputNdim = 0;
    bool isBatch = IsBatchMatMulType(matmulOpNode);
    if (secondShape.size() == 1) {
        if (!ExtractBiasAndInputDim(secondShape, firstShape, isBatch, biasDim, inputNdim)) {
            return false;
        }
    } else {
        if (!ExtractBiasAndInputDim(firstShape, secondShape, isBatch, biasDim, inputNdim)) {
            return false;
        }
    }

    if (biasDim > 0 && inputNdim > 0 && biasDim != inputNdim) {
        OPS_LOG_I(kPassName, "bias shape %lld, is not equal to input second dim %lld.", static_cast<long long>(biasDim),
                  static_cast<long long>(inputNdim));
        return false;
    }
    return true;
}

bool ResolveFusionPorts(const GNode& addOpNode, int32_t& matmulInputIdx, int32_t& biasInputIdx)
{
    AscendString biasAddType;
    if (addOpNode.GetType(biasAddType) != GRAPH_SUCCESS) {
        return false;
    }
    matmulInputIdx = 0;
    biasInputIdx = 1;
    if (biasAddType == kOpTypeAdd) {
        auto in0OpNode = addOpNode.GetInDataNodesAndPortIndexs(0).first;
        if (!IsMatMulType(in0OpNode)) {
            matmulInputIdx = 1;
            biasInputIdx = 0;
        }
    }
    return true;
}

bool ValidateFusionPreconditions(const GNode& matmulOpNode, const GNode& addOpNode, const GNode& biasDataNode)
{
    AscendString biasAddType;
    if (addOpNode.GetType(biasAddType) != GRAPH_SUCCESS) {
        return false;
    }
    if (biasAddType == kOpTypeAdd) {
        if (!CheckAddDtype(matmulOpNode, addOpNode)) {
            OPS_LOG_D(kPassName, "Add dtype check failed, skip fusion.");
            return false;
        }
    }

    if (matmulOpNode.GetInputsSize() != static_cast<size_t>(kBaseNodeNum)) {
        OPS_LOG_I(kPassName, "MatMul node should have 2 inputs, actual %zu.", matmulOpNode.GetInputsSize());
        return false;
    }

    auto matmulOutNodes = matmulOpNode.GetOutDataNodesAndPortIndexs(0);
    if (matmulOutNodes.size() != 1) {
        OPS_LOG_I(kPassName, "MatMul node should only have 1 output, actual %zu.", matmulOutNodes.size());
        return false;
    }

    if (addOpNode.GetOutputsSize() != 1) {
        OPS_LOG_I(kPassName, "BiasAdd node should only have 1 output, actual %zu.", addOpNode.GetOutputsSize());
        return false;
    }

    if (biasDataNode.GetOutputsSize() != 1) {
        OPS_LOG_I(kPassName, "Bias node should only have 1 output, skip fusion.");
        return false;
    }

    return true;
}

bool GetMatchedNodes(const std::unique_ptr<MatchResult>& matchResult, GNode& matmulNode, GNode& addNode)
{
    NodeIo matmulIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(0, matmulIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get matmul captured tensor."), return false);
    matmulNode = matmulIo.node;

    NodeIo addIo;
    FUSION_PASS_CHECK(matchResult->GetCapturedTensor(1, addIo) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get add captured tensor."), return false);
    addNode = addIo.node;
    return true;
}

EsTensorHolder CreateBiasAddOrAddNode(EsGraphBuilder& builder, const char* opType, const EsTensorHolder& input0,
                                      const EsTensorHolder& input1)
{
    auto* cBuilder = builder.GetCGraphBuilder();
    FUSION_PASS_CHECK(cBuilder == nullptr, OPS_LOG_E(kPassName, "Get CGraphBuilder failed."),
                      return EsTensorHolder(nullptr));
    auto* graph = cBuilder->GetGraph();
    FUSION_PASS_CHECK(graph == nullptr, OPS_LOG_E(kPassName, "Get graph failed."), return EsTensorHolder(nullptr));
    std::vector<CompliantNodeBuilder::IrInputDef> inputs;
    if (strcmp(opType, kOpTypeBiasAdd) == 0) {
        inputs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                  {"bias", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    } else {
        inputs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                  {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    }
    auto node = CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(opType)
                    .IrDefInputs(inputs)
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();
    FUSION_PASS_CHECK(input0.GetProducer() == nullptr, OPS_LOG_E(kPassName, "input0 producer is null."),
                      return EsTensorHolder(nullptr));
    FUSION_PASS_CHECK(input1.GetProducer() == nullptr, OPS_LOG_E(kPassName, "input1 producer is null."),
                      return EsTensorHolder(nullptr));
    FUSION_PASS_CHECK(
        AddEdgeAndUpdatePeerDesc(*graph, *input0.GetProducer(), input0.GetProducerOutIndex(), node, 0) != GRAPH_SUCCESS,
        OPS_LOG_E(kPassName, "AddEdge for input0 failed."), return EsTensorHolder(nullptr));
    FUSION_PASS_CHECK(
        AddEdgeAndUpdatePeerDesc(*graph, *input1.GetProducer(), input1.GetProducerOutIndex(), node, 1) != GRAPH_SUCCESS,
        OPS_LOG_E(kPassName, "AddEdge for input1 failed."), return EsTensorHolder(nullptr));
    auto* yHolder = cBuilder->GetTensorHolderFromNode(node, 0);
    FUSION_PASS_CHECK(yHolder == nullptr, OPS_LOG_E(kPassName, "Get tensor holder from node failed."),
                      return EsTensorHolder(nullptr));
    return EsTensorHolder(yHolder);
}

PatternUniqPtr BuildBiasAddPattern(const std::string& patternName, const char* matmulOpType, const char* addOpType,
                                   bool reversed)
{
    auto graphBuilder = EsGraphBuilder(patternName.c_str());
    auto x1 = graphBuilder.CreateInput(kX1InputIdx);
    auto x2 = graphBuilder.CreateInput(kX2InputIdx);
    auto bias = graphBuilder.CreateInput(kBiasInputIdx);

    auto matmulY = CreateMatMulLikeNode(graphBuilder, matmulOpType, x1, x2, nullptr, nullptr);

    EsTensorHolder addY;
    if (strcmp(addOpType, kOpTypeBiasAdd) == 0) {
        addY = CreateBiasAddOrAddNode(graphBuilder, kOpTypeBiasAdd, matmulY, bias);
    } else if (!reversed) {
        addY = CreateBiasAddOrAddNode(graphBuilder, kOpTypeAdd, matmulY, bias);
    } else {
        addY = CreateBiasAddOrAddNode(graphBuilder, kOpTypeAdd, bias, matmulY);
    }

    auto graph = graphBuilder.BuildAndReset({addY});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*matmulY.GetProducer(), kCaptureTensorIdx});
    pattern->CaptureTensor({*addY.GetProducer(), kCaptureTensorIdx});
    return pattern;
}

std::vector<PatternUniqPtr> BuildAllBiasAddPatterns(const std::string& prefix)
{
    struct MatMulOpConfig {
        const char* suffix;
        const char* opType;
    };
    const MatMulOpConfig opConfigs[] = {
        {"_matmul", kOpTypeMatMul},
        {"_matmulv2", kOpTypeMatMulV2},
        {"_batchmatmul", kOpTypeBatchMatMul},
        {"_batchmatmulv2", kOpTypeBatchMatMulV2},
    };
    std::vector<PatternUniqPtr> patterns;
    for (const auto& opCfg : opConfigs) {
        patterns.emplace_back(
            BuildBiasAddPattern(prefix + opCfg.suffix + "_biasadd", opCfg.opType, kOpTypeBiasAdd, false));
        patterns.emplace_back(
            BuildBiasAddPattern(prefix + opCfg.suffix + "_add_mmfirst", opCfg.opType, kOpTypeAdd, false));
        patterns.emplace_back(
            BuildBiasAddPattern(prefix + opCfg.suffix + "_add_mmsecond", opCfg.opType, kOpTypeAdd, true));
    }
    return patterns;
}

EsTensorHolder CreateReplaceInput(EsGraphBuilder& builder, int64_t idx, const char* name, const TensorDesc& srcDesc)
{
    auto input = builder.CreateInput(idx, name, srcDesc.GetDataType(), srcDesc.GetFormat(),
                                     srcDesc.GetShape().GetDims());
    GNode inputNode = *input.GetProducer();
    TensorDesc desc;
    FUSION_PASS_CHECK(inputNode.GetOutputDesc(0, desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output desc failed for idx %lld.", static_cast<long long>(idx)),
                      return EsTensorHolder(nullptr));
    desc.SetDataType(srcDesc.GetDataType());
    desc.SetFormat(srcDesc.GetFormat());
    desc.SetShape(srcDesc.GetShape());
    desc.SetOriginShape(srcDesc.GetShape());
    desc.SetOriginFormat(srcDesc.GetFormat());
    FUSION_PASS_CHECK(inputNode.UpdateOutputDesc(0, desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Update output desc failed for idx %lld.", static_cast<long long>(idx)),
                      return EsTensorHolder(nullptr));
    return input;
}

Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
{
    std::vector<ge::Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        const auto& allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            continue;
        }
        auto matchNode = allInputs[0];
        TensorDesc tensorDesc;
        if (matchNode.node.GetInputDesc(matchNode.index, tensorDesc) != GRAPH_SUCCESS) {
            OPS_LOG_W(kPassName, "Get input desc failed, skip this input.");
            continue;
        }
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

bool ResolveTargetOpType(const GNode& matchedMatmulNode, AscendString& targetOpTypeStr)
{
    FUSION_PASS_CHECK(matchedMatmulNode.GetType(targetOpTypeStr) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get matmul type failed."), return false);
    if (targetOpTypeStr == kOpTypeBatchMatMul) {
        targetOpTypeStr = kOpTypeBatchMatMulV2;
        OPS_LOG_I(kPassName, "Switch BatchMatMul to BatchMatMulV2 for bias fusion.");
    }
    return true;
}

bool GetMatchedTensorDescs(const GNode& matchedMatmulNode, const GNode& biasDataNode, TensorDesc& x1Desc,
                           TensorDesc& x2Desc, TensorDesc& biasDesc, TensorDesc& outputDesc)
{
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX1InputIdx, x1Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x1 input desc failed."), return false);
    FUSION_PASS_CHECK(matchedMatmulNode.GetInputDesc(kX2InputIdx, x2Desc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get x2 input desc failed."), return false);
    FUSION_PASS_CHECK(biasDataNode.GetOutputDesc(0, biasDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get bias output desc failed."), return false);
    FUSION_PASS_CHECK(matchedMatmulNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Get output desc failed."), return false);
    return true;
}

bool CopyMatMulAttrs(const GNode& matchedMatmulNode, GNode& newMatmulNode, const AscendString& targetOpTypeStr)
{
    bool isBatch = IsBatchOpType(targetOpTypeStr);
    const char* transAttr1 = isBatch ? kAttrAdjX1 : kAttrTransposeX1;
    const char* transAttr2 = isBatch ? kAttrAdjX2 : kAttrTransposeX2;

    bool transX1 = false;
    bool transX2 = false;
    if (matchedMatmulNode.GetAttr(transAttr1, transX1) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName, "Get %s attr failed, use default false.", transAttr1);
        transX1 = false;
    }
    if (matchedMatmulNode.GetAttr(transAttr2, transX2) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName, "Get %s attr failed, use default false.", transAttr2);
        transX2 = false;
    }
    FUSION_PASS_CHECK(newMatmulNode.SetAttr(transAttr1, transX1) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Set %s attr failed.", transAttr1), return false);
    FUSION_PASS_CHECK(newMatmulNode.SetAttr(transAttr2, transX2) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Set %s attr failed.", transAttr2), return false);

    int64_t offsetX = 0;
    if (matchedMatmulNode.GetAttr(kAttrOffsetX, offsetX) == GRAPH_SUCCESS) {
        FUSION_PASS_CHECK(newMatmulNode.SetAttr(kAttrOffsetX, offsetX) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Set offset_x attr failed."), return false);
        OPS_LOG_D(kPassName, "Copy offset_x = %lld to new node.", static_cast<long long>(offsetX));
    }

    if (!CopyOtherAttrs(matchedMatmulNode, newMatmulNode, kPassName)) {
        return false;
    }

    bool hasBias = true;
    FUSION_PASS_CHECK(newMatmulNode.SetAttr(kAttrHasBias, hasBias) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Set has_bias attr failed."), return false);
    return true;
}

} // namespace

std::vector<PatternUniqPtr> MatMulBiasAddFusionPass::Patterns() { return BuildAllBiasAddPatterns("pattern"); }

bool MatMulBiasAddFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulBiasAddFusionPass MeetRequirements.");
    if (!IsTargetVersion()) {
        OPS_LOG_D(kPassName, "GE compiler version not supported, skip fusion pass.");
        return false;
    }

    GNode matchedMatmulNode;
    GNode matchedAddNode;
    FUSION_PASS_CHECK(!GetMatchedNodes(matchResult, matchedMatmulNode, matchedAddNode),
                      OPS_LOG_E(kPassName, "Get matched nodes failed."), return false);

    int32_t matmulInputIdx = 0;
    int32_t biasInputIdx = 0;
    if (!ResolveFusionPorts(matchedAddNode, matmulInputIdx, biasInputIdx)) {
        OPS_LOG_D(kPassName, "Resolve fusion ports failed, skip fusion.");
        return false;
    }

    auto matmulOpNodePtr = matchedAddNode.GetInDataNodesAndPortIndexs(matmulInputIdx).first;
    auto biasDataNodePtr = matchedAddNode.GetInDataNodesAndPortIndexs(biasInputIdx).first;
    if (matmulOpNodePtr == nullptr || biasDataNodePtr == nullptr) {
        OPS_LOG_D(kPassName, "matmul or bias input node is null.");
        return false;
    }
    if (!IsMatMulType(matmulOpNodePtr)) {
        OPS_LOG_D(kPassName, "Input node is not matmul type, skip fusion.");
        return false;
    }

    if (!ValidateFusionPreconditions(*matmulOpNodePtr, matchedAddNode, *biasDataNodePtr)) {
        OPS_LOG_D(kPassName, "Validate fusion preconditions failed, skip fusion.");
        return false;
    }

    return true;
}

GraphUniqPtr MatMulBiasAddFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulBiasAddFusionPass Replacement.");
    GNode matchedMatmulNode;
    GNode matchedAddNode;
    FUSION_PASS_CHECK(!GetMatchedNodes(matchResult, matchedMatmulNode, matchedAddNode),
                      OPS_LOG_E(kPassName, "Get matched nodes failed."), return nullptr);

    int32_t matmulInputIdx = 0;
    int32_t biasInputIdx = 0;
    FUSION_PASS_CHECK(!ResolveFusionPorts(matchedAddNode, matmulInputIdx, biasInputIdx),
                      OPS_LOG_E(kPassName, "Resolve fusion ports failed."), return nullptr);

    auto biasDataNodePtr = matchedAddNode.GetInDataNodesAndPortIndexs(biasInputIdx).first;
    FUSION_PASS_CHECK(biasDataNodePtr == nullptr, OPS_LOG_E(kPassName, "bias node is null."), return nullptr);
    GNode biasDataNode = *biasDataNodePtr;

    AscendString targetOpTypeStr;
    FUSION_PASS_CHECK(!ResolveTargetOpType(matchedMatmulNode, targetOpTypeStr),
                      OPS_LOG_E(kPassName, "Resolve target op type failed."), return nullptr);

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc biasDesc;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(!GetMatchedTensorDescs(matchedMatmulNode, biasDataNode, x1Desc, x2Desc, biasDesc, outputDesc),
                      OPS_LOG_E(kPassName, "Get matched tensor descs failed."), return nullptr);

    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    auto builder = EsGraphBuilder("replacement");
    auto rX1 = CreateReplaceInput(builder, kX1InputIdx, "x1", x1Desc);
    FUSION_PASS_CHECK(rX1.GetCTensorHolder() == nullptr, OPS_LOG_E(kPassName, "Create replace input x1 failed."),
                      return nullptr);
    auto rX2 = CreateReplaceInput(builder, kX2InputIdx, "x2", x2Desc);
    FUSION_PASS_CHECK(rX2.GetCTensorHolder() == nullptr, OPS_LOG_E(kPassName, "Create replace input x2 failed."),
                      return nullptr);
    auto rBias = CreateReplaceInput(builder, kBiasInputIdx, "bias", biasDesc);
    FUSION_PASS_CHECK(rBias.GetCTensorHolder() == nullptr, OPS_LOG_E(kPassName, "Create replace input bias failed."),
                      return nullptr);

    auto rMatMul = CreateMatMulLikeNode(builder, targetOpTypeStr.GetString(), rX1, rX2, rBias, nullptr);
    FUSION_PASS_CHECK(rMatMul.GetCTensorHolder() == nullptr, OPS_LOG_E(kPassName, "Create matmul like node failed."),
                      return nullptr);
    FUSION_PASS_CHECK(rMatMul.GetProducer() == nullptr, OPS_LOG_E(kPassName, "Matmul node producer is null."),
                      return nullptr);
    GNode newMatmulNode = *rMatMul.GetProducer();

    FUSION_PASS_CHECK(!CopyMatMulAttrs(matchedMatmulNode, newMatmulNode, targetOpTypeStr),
                      OPS_LOG_E(kPassName, "Copy matmul attrs failed."), return nullptr);
    FUSION_PASS_CHECK(newMatmulNode.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
                      OPS_LOG_E(kPassName, "Update output desc failed."), return nullptr);

    OPS_LOG_I(kPassName, "Created new matmul node with bias, type=%s.", targetOpTypeStr.GetString());

    GraphUniqPtr replaceGraph = builder.BuildAndReset({rMatMul});
    FUSION_PASS_CHECK(InferShape(replaceGraph, subgraphInputs) != SUCCESS, OPS_LOG_E(kPassName, "InferShape failed."),
                      return nullptr);
    return replaceGraph;
}

#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(MatMulBiasAddFusionPass)
    .Stage(IsTargetVersion() ? CustomPassStage::kCompatibleInherited : CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
