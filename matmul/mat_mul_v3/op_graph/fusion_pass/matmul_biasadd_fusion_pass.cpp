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
#include <cstring>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"

using namespace ge;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "MatMulBiasAddFusionPass";
constexpr int64_t k2D = 2;
constexpr int32_t kGeCompilerVersion900 = 90000000;
constexpr char kOpTypeBiasAdd[] = "BiasAdd";
constexpr char kOpTypeAdd[] = "Add";
constexpr char kAttrHasBias[] = "has_bias";
constexpr int32_t kBiasAddBiasInputIdx = 1;
constexpr int32_t kMatMulIrInputNum = 3;
constexpr int32_t kBatchMatMulIrInputNum = 2;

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

bool IsBiasAddOrAddType(const GNode& node)
{
    AscendString opType;
    if (node.GetType(opType) != GRAPH_SUCCESS) {
        return false;
    }
    return opType == kOpTypeBiasAdd || opType == kOpTypeAdd;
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
    return IsType(nodePtr, kOpTypeMatMul) || IsType(nodePtr, kOpTypeMatMulV2) ||
           IsType(nodePtr, kOpTypeBatchMatMul) || IsType(nodePtr, kOpTypeBatchMatMulV2);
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

struct FusionCandidate {
    GNode matmulNode;
    GNode biasNode;
    GNode biasAddNode;
    int32_t matmulInputIdx;
    int32_t biasInputIdx;
    GNodePtr x1NodePtr;
    int32_t x1OutPort;
    GNodePtr x2NodePtr;
    int32_t x2OutPort;
};

bool ResolveFusionCandidate(const GNode& biasAddNode, FusionCandidate& candidate)
{
    AscendString biasAddType;
    if (biasAddNode.GetType(biasAddType) != GRAPH_SUCCESS) {
        return false;
    }

    candidate.biasAddNode = biasAddNode;
    if (biasAddType == kOpTypeBiasAdd) {
        candidate.matmulInputIdx = 0;
        candidate.biasInputIdx = kBiasAddBiasInputIdx;
    } else {
        auto in0Node = biasAddNode.GetInDataNodesAndPortIndexs(0).first;
        if (IsMatMulType(in0Node)) {
            candidate.matmulInputIdx = 0;
            candidate.biasInputIdx = 1;
        } else {
            candidate.matmulInputIdx = 1;
            candidate.biasInputIdx = 0;
        }
    }

    auto [matmulNodePtr, matmulOutPort] = biasAddNode.GetInDataNodesAndPortIndexs(candidate.matmulInputIdx);
    auto [biasNodePtr, biasOutPort] = biasAddNode.GetInDataNodesAndPortIndexs(candidate.biasInputIdx);
    if (matmulNodePtr == nullptr || biasNodePtr == nullptr) {
        OPS_LOG_D(kPassName, "matmul or bias input node is null.");
        return false;
    }
    if (!IsMatMulType(matmulNodePtr)) {
        return false;
    }

    candidate.matmulNode = *matmulNodePtr;
    candidate.biasNode = *biasNodePtr;

    auto [x1Ptr, x1Port] = candidate.matmulNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(kX1InputIdx));
    auto [x2Ptr, x2Port] = candidate.matmulNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(kX2InputIdx));
    candidate.x1NodePtr = x1Ptr;
    candidate.x1OutPort = x1Port;
    candidate.x2NodePtr = x2Ptr;
    candidate.x2OutPort = x2Port;
    return true;
}

bool ValidateFusionPreconditions(const FusionCandidate& candidate)
{
    const GNode& matmulNode = candidate.matmulNode;
    const GNode& biasAddNode = candidate.biasAddNode;
    const GNode& biasNode = candidate.biasNode;

    AscendString biasAddType;
    if (biasAddNode.GetType(biasAddType) != GRAPH_SUCCESS) {
        return false;
    }
    if (biasAddType == kOpTypeAdd) {
        if (!CheckAddDtype(matmulNode, biasAddNode)) {
            OPS_LOG_D(kPassName, "Add dtype check failed, skip fusion.");
            return false;
        }
    }

    if (matmulNode.GetInputsSize() != static_cast<size_t>(kBaseNodeNum)) {
        OPS_LOG_I(kPassName, "MatMul node should have 2 inputs, actual %zu.", matmulNode.GetInputsSize());
        return false;
    }

    auto matmulOutNodes = matmulNode.GetOutDataNodesAndPortIndexs(0);
    if (matmulOutNodes.size() != 1) {
        OPS_LOG_I(kPassName, "MatMul node should only have 1 output, actual %zu.", matmulOutNodes.size());
        return false;
    }

    if (biasAddNode.GetOutputsSize() != 1) {
        OPS_LOG_I(kPassName, "BiasAdd node should only have 1 output, actual %zu.", biasAddNode.GetOutputsSize());
        return false;
    }

    if (biasNode.GetOutputsSize() != 1) {
        OPS_LOG_I(kPassName, "Bias node should only have 1 output, skip fusion.");
        return false;
    }

    return true;
}

std::vector<ge::es::CompliantNodeBuilder::IrInputDef> BuildNewMatMulIrInputs(const char* opType)
{
    std::vector<ge::es::CompliantNodeBuilder::IrInputDef> inputs = {
        {"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
    };
    bool hasOffsetW = (strcmp(opType, kOpTypeMatMulV2) == 0 || strcmp(opType, kOpTypeBatchMatMulV2) == 0);
    if (hasOffsetW) {
        inputs.push_back({"offset_w", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""});
    }
    return inputs;
}

std::vector<ge::es::CompliantNodeBuilder::IrAttrDef> BuildNewMatMulIrAttrs(const char* opType)
{
    bool isBatch = (strcmp(opType, kOpTypeBatchMatMul) == 0 || strcmp(opType, kOpTypeBatchMatMulV2) == 0);
    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    std::vector<ge::es::CompliantNodeBuilder::IrAttrDef> attrs = {
        {transAttr1, ge::es::CompliantNodeBuilder::kEsAttrRequired, "Bool", ge::es::CreateFrom(false)},
        {transAttr2, ge::es::CompliantNodeBuilder::kEsAttrRequired, "Bool", ge::es::CreateFrom(false)},
    };
    bool hasOffsetW = (strcmp(opType, kOpTypeMatMulV2) == 0 || strcmp(opType, kOpTypeBatchMatMulV2) == 0);
    if (hasOffsetW) {
        attrs.push_back({"offset_x", ge::es::CompliantNodeBuilder::kEsAttrOptional, "Int", ge::AttrValue()});
    }
    return attrs;
}

bool CopyMatMulAttrs(const GNode& oldNode, GNode& newNode)
{
    bool isBatch = IsBatchMatMulType(oldNode);
    const char* transAttr1 = isBatch ? "adj_x1" : "transpose_x1";
    const char* transAttr2 = isBatch ? "adj_x2" : "transpose_x2";
    bool transX1 = false;
    bool transX2 = false;
    if (oldNode.GetAttr(transAttr1, transX1) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from old node failed.", transAttr1);
        return false;
    }
    if (oldNode.GetAttr(transAttr2, transX2) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get %s from old node failed.", transAttr2);
        return false;
    }
    newNode.SetAttr(transAttr1, transX1);
    newNode.SetAttr(transAttr2, transX2);

    int64_t opImplModeEnum = 0;
    if (oldNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        newNode.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }
    return true;
}

void UpdateNewNodeDescs(const GNode& oldMatmulNode, GNode& newNode, const GNode& biasNode, const GNode& biasAddNode)
{
    TensorDesc desc;
    if (oldMatmulNode.GetInputDesc(static_cast<int32_t>(kX1InputIdx), desc) == GRAPH_SUCCESS) {
        newNode.UpdateInputDesc(static_cast<int32_t>(kX1InputIdx), desc);
    }
    if (oldMatmulNode.GetInputDesc(static_cast<int32_t>(kX2InputIdx), desc) == GRAPH_SUCCESS) {
        newNode.UpdateInputDesc(static_cast<int32_t>(kX2InputIdx), desc);
    }
    TensorDesc biasDesc;
    if (biasNode.GetOutputDesc(0, biasDesc) == GRAPH_SUCCESS) {
        newNode.UpdateInputDesc(static_cast<int32_t>(kBiasInputIdx), biasDesc);
    }
    TensorDesc outputDesc;
    if (biasAddNode.GetOutputDesc(0, outputDesc) == GRAPH_SUCCESS) {
        newNode.UpdateOutputDesc(0, outputDesc);
    } else if (oldMatmulNode.GetOutputDesc(0, outputDesc) == GRAPH_SUCCESS) {
        newNode.UpdateOutputDesc(0, outputDesc);
    }
}

Status FuseOneBiasAddNode(const GraphPtr& graph, GNode& biasAddNode, CustomPassContext& passContext)
{
    if (!IsBiasAddOrAddType(biasAddNode)) {
        return GRAPH_NOT_CHANGED;
    }

    FusionCandidate candidate;
    if (!ResolveFusionCandidate(biasAddNode, candidate)) {
        return GRAPH_NOT_CHANGED;
    }

    if (!ValidateFusionPreconditions(candidate)) {
        return GRAPH_NOT_CHANGED;
    }

    GNode& oldMatmulNode = candidate.matmulNode;
    GNode& biasNode = candidate.biasNode;
    GNode& biasAddNodeRef = candidate.biasAddNode;

    AscendString matmulOpType;
    if (oldMatmulNode.GetType(matmulOpType) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get matmul type failed.");
        return GRAPH_FAILED;
    }
    AscendString matmulName;
    oldMatmulNode.GetName(matmulName);

    auto* rawGraph = graph.get();
    auto newNode = ge::es::CompliantNodeBuilder(rawGraph)
                       .OpType(matmulOpType.GetString())
                       .Name(matmulName.GetString())
                       .IrDefInputs(BuildNewMatMulIrInputs(matmulOpType.GetString()))
                       .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .IrDefAttrs(BuildNewMatMulIrAttrs(matmulOpType.GetString()))
                       .Build();

    if (candidate.x1NodePtr != nullptr) {
        ge::es::AddEdgeAndUpdatePeerDesc(*rawGraph, *candidate.x1NodePtr, candidate.x1OutPort, newNode,
                                          static_cast<int32_t>(kX1InputIdx));
    }
    if (candidate.x2NodePtr != nullptr) {
        ge::es::AddEdgeAndUpdatePeerDesc(*rawGraph, *candidate.x2NodePtr, candidate.x2OutPort, newNode,
                                          static_cast<int32_t>(kX2InputIdx));
    }
    ge::es::AddEdgeAndUpdatePeerDesc(*rawGraph, biasNode, 0, newNode,
                                      static_cast<int32_t>(kBiasInputIdx));

    if (!CopyMatMulAttrs(oldMatmulNode, newNode)) {
        OPS_LOG_E(kPassName, "Copy matmul attrs failed.");
        return GRAPH_FAILED;
    }
    UpdateNewNodeDescs(oldMatmulNode, newNode, biasNode, biasAddNodeRef);

    bool hasBias = true;
    newNode.SetAttr(kAttrHasBias, hasBias);

    auto outPairs = biasAddNodeRef.GetOutDataNodesAndPortIndexs(0);
    for (auto& [dstNodePtr, dstPort] : outPairs) {
        if (dstNodePtr == nullptr) {
            continue;
        }
        GNode dstNode = *dstNodePtr;
        graph->RemoveEdge(biasAddNodeRef, 0, dstNode, dstPort);
        graph->AddDataEdge(newNode, 0, dstNode, dstPort);
    }

    std::vector<GNode> nodesBeforeFuse = {oldMatmulNode, biasAddNodeRef};
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {newNode}, passContext) != SUCCESS) {
        OPS_LOG_W(kPassName, "Failed to report fusion result.");
    }

    graph->RemoveEdge(oldMatmulNode, 0, biasAddNodeRef, candidate.matmulInputIdx);
    graph->RemoveEdge(biasNode, 0, biasAddNodeRef, candidate.biasInputIdx);
    graph->RemoveNode(biasAddNodeRef);

    graph->RemoveEdge(*candidate.x1NodePtr, candidate.x1OutPort, oldMatmulNode,
                      static_cast<int32_t>(kX1InputIdx));
    graph->RemoveEdge(*candidate.x2NodePtr, candidate.x2OutPort, oldMatmulNode,
                      static_cast<int32_t>(kX2InputIdx));
    graph->RemoveNode(oldMatmulNode);

    OPS_LOG_I(kPassName, "matmul biasadd fusion success! matmul=%s.", matmulName.GetString());
    return SUCCESS;
}

} // namespace

Status MatMulBiasAddFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OPS_LOG_D(kPassName, "Begin to do MatMulBiasAddFusionPass.");
    if (graph == nullptr || !graph->IsValid()) {
        OPS_LOG_W(kPassName, "Graph is null or invalid, skip fusion pass.");
        return GRAPH_NOT_CHANGED;
    }

    if (GetGeCompilerVersionNum() < kGeCompilerVersion900) {
        OPS_LOG_D(kPassName, "GE runtime < 9.0.0, skip fusion (compat empty run).");
        return GRAPH_NOT_CHANGED;
    }

    passContext.SetPassName(kPassName);

    std::vector<GNode> biasAddNodes;
    for (auto& node : graph->GetDirectNode()) {
        if (IsBiasAddOrAddType(node)) {
            biasAddNodes.emplace_back(node);
        }
    }
    if (biasAddNodes.empty()) {
        OPS_LOG_D(kPassName, "No BiasAdd/Add node, skip fusion pass.");
        return GRAPH_NOT_CHANGED;
    }

    bool changed = false;
    for (auto& biasAddNode : biasAddNodes) {
        auto status = FuseOneBiasAddNode(graph, biasAddNode, passContext);
        if (status == SUCCESS) {
            changed = true;
            continue;
        }
        if (status != GRAPH_NOT_CHANGED) {
            return status;
        }
    }

    OPS_LOG_D(kPassName, "Exit MatMulBiasAddFusionPass.");
    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

REG_FUSION_PASS(MatMulBiasAddFusionPass).Stage(GetCompatPassStage());

} // namespace ops
