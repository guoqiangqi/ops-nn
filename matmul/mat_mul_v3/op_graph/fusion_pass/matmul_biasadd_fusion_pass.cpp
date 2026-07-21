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
#include "acl/acl_rt.h"

using namespace ge;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "MatMulBiasAddFusionPass";
constexpr int64_t k2D = 2;
constexpr char kOpTypeBiasAdd[] = "BiasAdd";
constexpr char kOpTypeAdd[] = "Add";
constexpr char kAttrHasBias[] = "has_bias";
constexpr int32_t kBiasAddBiasInputIdx = 1;

bool IsTargetVersion()
{
    int32_t version = 0;
    aclsysGetVersionNum("ge-compiler", &version);
    return version >= 90100000;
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

GNode AddBiasToMatMulNode(const GraphPtr& graph, GNode& matmulNode, GNode& biasNode, bool& createdNewNode)
{
    createdNewNode = false;

    AscendString opTypeStr;
    if (matmulNode.GetType(opTypeStr) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get matmul type failed.");
        return matmulNode;
    }

    TensorDesc biasDesc;
    if (biasNode.GetOutputDesc(0, biasDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get bias output desc failed.");
        return matmulNode;
    }

    if (opTypeStr == kOpTypeBatchMatMul) {
        createdNewNode = true;
        AscendString matmulName;
        matmulNode.GetName(matmulName);

        auto* rawGraph = graph.get();
        auto newNode = ge::es::CompliantNodeBuilder(rawGraph)
                           .OpType(opTypeStr.GetString())
                           .Name(matmulName.GetString())
                           .IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                           .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .IrDefAttrs({{"adj_x1", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Bool",
                                          ge::es::CreateFrom(false)},
                                        {"adj_x2", ge::es::CompliantNodeBuilder::kEsAttrRequired, "Bool",
                                          ge::es::CreateFrom(false)}})
                           .Build();

        auto [x1Ptr, x1Port] = matmulNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(kX1InputIdx));
        auto [x2Ptr, x2Port] = matmulNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(kX2InputIdx));
        if (x1Ptr != nullptr) {
            ge::es::AddEdgeAndUpdatePeerDesc(*rawGraph, *x1Ptr, x1Port, newNode,
                                              static_cast<int32_t>(kX1InputIdx));
        }
        if (x2Ptr != nullptr) {
            ge::es::AddEdgeAndUpdatePeerDesc(*rawGraph, *x2Ptr, x2Port, newNode,
                                              static_cast<int32_t>(kX2InputIdx));
        }
        ge::es::AddEdgeAndUpdatePeerDesc(*rawGraph, biasNode, 0, newNode,
                                          static_cast<int32_t>(kBiasInputIdx));

        bool adjX1 = false;
        bool adjX2 = false;
        matmulNode.GetAttr("adj_x1", adjX1);
        matmulNode.GetAttr("adj_x2", adjX2);
        newNode.SetAttr("adj_x1", adjX1);
        newNode.SetAttr("adj_x2", adjX2);
        CopyOtherAttrs(matmulNode, newNode, kPassName);

        TensorDesc desc;
        if (matmulNode.GetInputDesc(static_cast<int32_t>(kX1InputIdx), desc) == GRAPH_SUCCESS) {
            newNode.UpdateInputDesc(static_cast<int32_t>(kX1InputIdx), desc);
        }
        if (matmulNode.GetInputDesc(static_cast<int32_t>(kX2InputIdx), desc) == GRAPH_SUCCESS) {
            newNode.UpdateInputDesc(static_cast<int32_t>(kX2InputIdx), desc);
        }
        newNode.UpdateInputDesc(static_cast<int32_t>(kBiasInputIdx), biasDesc);
        TensorDesc outputDesc;
        if (matmulNode.GetOutputDesc(0, outputDesc) == GRAPH_SUCCESS) {
            newNode.UpdateOutputDesc(0, outputDesc);
        }

        bool hasBias = true;
        newNode.SetAttr(kAttrHasBias, hasBias);
        OPS_LOG_I(kPassName, "Created new BatchMatMul node with bias, name=%s.", matmulName.GetString());
        return newNode;
    }

    if (graph->AddDataEdge(biasNode, 0, matmulNode, static_cast<int32_t>(kBiasInputIdx)) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "AddDataEdge for bias to matmul port %ld failed.", kBiasInputIdx);
        return matmulNode;
    }
    matmulNode.UpdateInputDesc(static_cast<int32_t>(kBiasInputIdx), biasDesc);

    bool hasBias = true;
    matmulNode.SetAttr(kAttrHasBias, hasBias);

    AscendString matmulName;
    matmulNode.GetName(matmulName);
    OPS_LOG_I(kPassName, "Added bias to existing matmul node, name=%s, type=%s.", matmulName.GetString(),
              opTypeStr.GetString());
    return matmulNode;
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

    AscendString matmulName;
    oldMatmulNode.GetName(matmulName);

    bool createdNewNode = false;
    GNode newMatmulNode = AddBiasToMatMulNode(graph, oldMatmulNode, biasNode, createdNewNode);

    TensorDesc outputDesc;
    if (biasAddNodeRef.GetOutputDesc(0, outputDesc) == GRAPH_SUCCESS) {
        newMatmulNode.UpdateOutputDesc(0, outputDesc);
    }

    auto outPairs = biasAddNodeRef.GetOutDataNodesAndPortIndexs(0);
    for (auto& [dstNodePtr, dstPort] : outPairs) {
        if (dstNodePtr == nullptr) {
            continue;
        }
        GNode dstNode = *dstNodePtr;
        graph->RemoveEdge(biasAddNodeRef, 0, dstNode, dstPort);
        graph->AddDataEdge(newMatmulNode, 0, dstNode, dstPort);
    }

    std::vector<GNode> nodesBeforeFuse = {oldMatmulNode, biasAddNodeRef};
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {newMatmulNode}, passContext) != SUCCESS) {
        OPS_LOG_W(kPassName, "Failed to report fusion result.");
    }

    graph->RemoveEdge(oldMatmulNode, 0, biasAddNodeRef, candidate.matmulInputIdx);
    graph->RemoveEdge(biasNode, 0, biasAddNodeRef, candidate.biasInputIdx);
    graph->RemoveNode(biasAddNodeRef);

    if (createdNewNode) {
        graph->RemoveEdge(*candidate.x1NodePtr, candidate.x1OutPort, oldMatmulNode,
                          static_cast<int32_t>(kX1InputIdx));
        graph->RemoveEdge(*candidate.x2NodePtr, candidate.x2OutPort, oldMatmulNode,
                          static_cast<int32_t>(kX2InputIdx));
        graph->RemoveNode(oldMatmulNode);
    }

    OPS_LOG_I(kPassName, "matmul biasadd fusion success! matmul=%s, createdNewNode=%d.", matmulName.GetString(),
              createdNewNode);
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

    if (!IsTargetVersion()) {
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

#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(MatMulBiasAddFusionPass)
    .Stage(IsTargetVersion() ? CustomPassStage::kCompatibleInherited : CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
