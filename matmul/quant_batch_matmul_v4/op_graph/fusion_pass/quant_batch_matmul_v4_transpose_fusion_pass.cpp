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
 * Fusion pattern: bypass Transpose/Reshape nodes before QuantBatchMatmulV4's x2 and x2_scale inputs
 * by flipping the transpose_x2 attribute.
 *
 * parse nodes matched in mapping and call graph DoFusion. fusion rule like this:
 *
 *
 *                     x2          x2_scale
 *                      |             /
 *            x1     transpose    transpose                    x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *
 *                      x2          x2_scale
 *                      |             /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *                                    x2_scale
 *                                    |    \
 *                                    |     \
 *                                    |     shape
 *                                    |       /
 *                                    |    gather
 *                                    |     /
 *                      x2            |   pack
 *                      |             |   /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 */

#include <algorithm>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "log/log.h"
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "quant_batch_matmul_v4_transpose_fusion_pass.h"

using namespace ge;
using namespace fusion;

namespace ops {
static const char* kFusedOpType = "QuantBatchMatmulV4TransposeFusionPass";

bool QuantBatchMatmulV4TransposeFusionPass::IsTargetVersion()
{
    int32_t version = 0;
    if (aclsysGetVersionNum("ge-compiler", &version) != ACL_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to get ge-compiler version");
        return false;
    }
    constexpr int32_t kMinGeCompilerVersion = 90100000;
    if (version >= kMinGeCompilerVersion) {
        return true;
    }
    return false;
}

constexpr int64_t kX1 = 0, kX2 = 1, kX2Scale = 4;
static const std::vector<DataType> kLegalX1 = {DT_FLOAT8_E4M3FN}, kLegalX2 = {DT_FLOAT4_E2M1, DT_FLOAT},
                                   kLegalOut = {DT_BF16, DT_FLOAT16};

static GNodePtr GetInputNode(const GNode& n, int64_t i)
{
    return n.GetInDataNodesAndPortIndexs(i).first;
}

static bool IsTrans(const AscendString& nodeType)
{
    return nodeType == "Transpose" || nodeType == "TransposeD";
}

static bool Legal(DataType dtype, const std::vector<DataType>& legalDtypes)
{
    return std::find(legalDtypes.begin(), legalDtypes.end(), dtype) != legalDtypes.end();
}

static bool UpInputDesc(const GNode& n, int64_t i, TensorDesc& desc)
{
    auto peer = n.GetInDataNodesAndPortIndexs(i);
    if (!peer.first) {
        return false;
    }
    TensorDesc inDesc;
    if (peer.first->GetInputDesc(0, inDesc) != GRAPH_SUCCESS) {
        return false;
    }
    desc = inDesc;
    return true;
}

static bool UpDesc(const GNode& n, int64_t i, TensorDesc& desc)
{
    auto peer = n.GetInDataNodesAndPortIndexs(i);
    return peer.first && peer.first->GetOutputDesc(peer.second, desc) == GRAPH_SUCCESS;
}

static bool IsReshapeValid(const GNode& n)
{
    auto pack = GetInputNode(n, 1);
    AscendString nodeType;
    if (!pack || pack->GetType(nodeType) != GRAPH_SUCCESS || nodeType != "Pack") {
        return false;
    }
    auto gather = GetInputNode(*pack, 0);
    AscendString gatherType;
    if (!gather || gather->GetType(gatherType) != GRAPH_SUCCESS || gatherType != "Gather") {
        return false;
    }
    auto shape = GetInputNode(*gather, 0);
    AscendString shapeType;
    return shape && shape->GetType(shapeType) == GRAPH_SUCCESS && shapeType == "Shape";
}

static bool IsSimpleReshape(const GNode& n)
{
    TensorDesc inputDesc;
    if (!UpInputDesc(n, 0, inputDesc)) {
        return false;
    }
    auto shape = inputDesc.GetShape();
    if (shape.GetDimNum() != 2) {
        return false;
    }
    return shape.GetDim(0) == 1 || shape.GetDim(1) == 1;
}

static bool X2ScaleOk(const GNode& n)
{
    auto scaleInput = GetInputNode(n, kX2Scale);
    if (!scaleInput) {
        return false;
    }
    AscendString nodeType;
    if (scaleInput->GetType(nodeType) != GRAPH_SUCCESS) {
        return false;
    }
    if (IsTrans(nodeType)) {
        return true;
    }
    if (nodeType == "Reshape") {
        if (IsSimpleReshape(*scaleInput)) {
            return true;
        }
        return IsReshapeValid(*scaleInput);
    }
    return true;
}

static bool CheckDtype(const GNode& n)
{
    int64_t dtype = static_cast<int64_t>(DT_BF16);
    if (n.GetAttr("dtype", dtype) != GRAPH_SUCCESS || !Legal(static_cast<DataType>(dtype), kLegalOut)) {
        return false;
    }
    TensorDesc x1Desc;
    if (UpDesc(n, kX1, x1Desc)) {
        auto x1DataType = x1Desc.GetDataType();
        auto x1Shape = x1Desc.GetOriginShape();
        if (x1DataType != DT_UNDEFINED && !Legal(x1DataType, kLegalX1)) {
            return false;
        }
        if (x1Shape.GetDimNum() > 0 && x1Shape.GetDimNum() != 2) {
            return false;
        }
    }
    auto x2Node = GetInputNode(n, kX2);
    if (!x2Node) {
        return true;
    }
    TensorDesc x2Desc;
    if (UpDesc(*x2Node, 0, x2Desc)) {
        auto x2DataType = x2Desc.GetDataType();
        auto x2Shape = x2Desc.GetOriginShape();
        if (x2DataType != DT_UNDEFINED && !Legal(x2DataType, kLegalX2)) {
            return false;
        }
        if (x2Shape.GetDimNum() > 0 && x2Shape.GetDimNum() != 2) {
            return false;
        }
    }
    return true;
}

static bool IsTarget(const GNode& n)
{
    AscendString nodeType;
    if (n.GetType(nodeType) != GRAPH_SUCCESS || nodeType != "QuantBatchMatmulV4") {
        return false;
    }
    if (!CheckDtype(n)) {
        OP_LOGW(kFusedOpType, "CheckDtype failed for QuantBatchMatmulV4 node");
        return false;
    }
    auto x2Node = GetInputNode(n, kX2);
    AscendString x2NodeType;
    if (!x2Node || x2Node->GetType(x2NodeType) != GRAPH_SUCCESS || !IsTrans(x2NodeType)) {
        OP_LOGD(kFusedOpType, "x2 input is not a Transpose node");
        return false;
    }
    if (!X2ScaleOk(n)) {
        OP_LOGW(kFusedOpType, "X2Scale check failed");
        return false;
    }
    return true;
}

static bool ExtractPackGatherShapeChain(
    const GNode& reshapeNode, GNodePtr& packNode, GNodePtr& gatherNode, GNodePtr& shapeNode)
{
    packNode = GetInputNode(reshapeNode, 1);
    if (!packNode) {
        OP_LOGW(kFusedOpType, "Failed to get pack node");
        return false;
    }

    gatherNode = GetInputNode(*packNode, 0);
    if (!gatherNode) {
        OP_LOGW(kFusedOpType, "Failed to get gather node");
        return false;
    }

    shapeNode = GetInputNode(*gatherNode, 0);
    if (!shapeNode) {
        OP_LOGW(kFusedOpType, "Failed to get shape node");
        return false;
    }

    return true;
}

static bool RemovePackGatherShapeChain(const GraphPtr& graph, const GNodePtr& reshapeNode)
{
    if (!reshapeNode) {
        return true;
    }

    AscendString reshapeType;
    if (reshapeNode->GetType(reshapeType) != GRAPH_SUCCESS || reshapeType != "Reshape") {
        return true;
    }

    if (!IsReshapeValid(*reshapeNode)) {
        return true;
    }

    OP_LOGD(kFusedOpType, "Removing Pack-Gather-Shape chain for dynamic reshape");

    GNodePtr packNode, gatherNode, shapeNode;
    if (!ExtractPackGatherShapeChain(*reshapeNode, packNode, gatherNode, shapeNode)) {
        return false;
    }

    if (graph->RemoveEdge(*packNode, 0, *reshapeNode, 1) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove edge between pack and reshape");
        return false;
    }

    if (graph->RemoveEdge(*gatherNode, 0, *packNode, 0) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove edge between gather and pack");
        return false;
    }

    if (graph->RemoveEdge(*shapeNode, 0, *gatherNode, 0) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove edge between shape and gather");
        return false;
    }

    if (graph->RemoveNode(*packNode) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove pack node");
        return false;
    }

    if (graph->RemoveNode(*gatherNode) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove gather node");
        return false;
    }

    if (graph->RemoveNode(*shapeNode) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove shape node");
        return false;
    }

    OP_LOGD(kFusedOpType, "Successfully removed Pack-Gather-Shape chain");
    return true;
}

static bool RelinkNode(
    const GraphPtr& graph, const GNodePtr& nodeToRemove, GNode& targetNode, int64_t targetInputIdx)
{
    OP_LOGD(kFusedOpType, "Relinking input %ld of target node", targetInputIdx);
    if (!RemovePackGatherShapeChain(graph, nodeToRemove)) {
        return false;
    }

    auto [dataNode, dataOutputIdx] = nodeToRemove->GetInDataNodesAndPortIndexs(0);
    if (!dataNode) {
        OP_LOGW(kFusedOpType, "Failed to get input data node of node to relink");
        return false;
    }

    TensorDesc dataDesc;
    if (dataNode->GetOutputDesc(dataOutputIdx, dataDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to get output desc of data node");
        return false;
    }

    if (graph->RemoveEdge(*nodeToRemove, 0, targetNode, targetInputIdx) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove edge from node to remove to target");
        return false;
    }

    if (graph->AddDataEdge(*dataNode, dataOutputIdx, targetNode, targetInputIdx) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to add data edge from data node to target");
        return false;
    }

    if (targetNode.UpdateInputDesc(targetInputIdx, dataDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to update input desc of target node");
        return false;
    }

    OP_LOGD(kFusedOpType, "Successfully relinked input %ld", targetInputIdx);
    return true;
}

static bool HasOtherConsumers(const GNodePtr& node)
{
    auto outputs = node->GetOutDataNodesAndPortIndexs(0);
    return outputs.size() > 1;
}

static bool RemoveFusedNode(const GraphPtr& graph, const GNodePtr& nodeToRemove)
{
    if (HasOtherConsumers(nodeToRemove)) {
        OP_LOGW(kFusedOpType, "Node has other consumers, skip removal");
        return true;
    }

    size_t inputSize = nodeToRemove->GetInputsSize();
    for (size_t i = 0; i < inputSize; ++i) {
        auto [inNode, inOutputIdx] = nodeToRemove->GetInDataNodesAndPortIndexs(i);
        if (!inNode) {
            continue;
        }
        if (graph->RemoveEdge(*inNode, inOutputIdx, *nodeToRemove, i) != GRAPH_SUCCESS) {
            OP_LOGW(kFusedOpType, "Failed to remove edge from input node at index %zu", i);
            return false;
        }
    }

    if (graph->RemoveNode(*nodeToRemove) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove node");
        return false;
    }

    OP_LOGD(kFusedOpType, "Successfully removed fused node");
    return true;
}

static bool FlipTransposeX2Attr(GNode& n)
{
    bool transposeX2 = false;
    if (n.GetAttr("transpose_x2", transposeX2) != GRAPH_SUCCESS) {
        transposeX2 = false;
    }
    transposeX2 = !transposeX2;
    if (n.SetAttr("transpose_x2", transposeX2) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to set transpose_x2 attribute");
        return false;
    }
    OP_LOGD(kFusedOpType, "Successfully set transpose_x2 to %d", transposeX2);
    return true;
}

static void ReportTransposeFusion(const std::vector<GNode>& nodesBeforeFuse, const GNode& nodeQbmmv4,
    CustomPassContext& passContext)
{
    if (GraphFuseInspectorUtils::ReportFuse == nullptr) {
        return;
    }
    if (GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {nodeQbmmv4}, passContext) != SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to report fusion result.");
    }
}

static void AddNodeToRemove(std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove,
    const GNodePtr& node)
{
    if (node == nullptr || std::find(nodesToRemove.begin(), nodesToRemove.end(), node) != nodesToRemove.end()) {
        return;
    }
    nodesToRemove.emplace_back(node);
    nodesBeforeFuse.emplace_back(*node);
}

static void CollectFusionNodes(const GNode& qbmmNode, const GNodePtr& x2Trans, const GNodePtr& x2ScaleNode,
    bool hasX2Scale, std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    nodesBeforeFuse = {qbmmNode};
    nodesToRemove.clear();
    AddNodeToRemove(nodesBeforeFuse, nodesToRemove, x2Trans);
    if (hasX2Scale) {
        AddNodeToRemove(nodesBeforeFuse, nodesToRemove, x2ScaleNode);
    }
}

static bool RelinkFusionNodes(const GraphPtr& graph, GNode& qbmmNode, const GNodePtr& x2Trans,
    const GNodePtr& x2ScaleNode, bool hasX2Scale)
{
    if (!RelinkNode(graph, x2Trans, qbmmNode, kX2)) {
        OP_LOGW(kFusedOpType, "Failed to relink x2 transpose node");
        return false;
    }
    if (hasX2Scale && !RelinkNode(graph, x2ScaleNode, qbmmNode, kX2Scale)) {
        OP_LOGW(kFusedOpType, "Failed to relink x2_scale node");
        return false;
    }
    return true;
}

static bool RemoveFusionNodes(const GraphPtr& graph, const std::vector<GNodePtr>& nodesToRemove)
{
    for (const auto& node : nodesToRemove) {
        if (!RemoveFusedNode(graph, node)) {
            OP_LOGW(kFusedOpType, "Failed to remove fused node");
            return false;
        }
    }
    return true;
}

static Status ProcessSingleNodeFusion(const GraphPtr& graph, GNode& n, CustomPassContext& passContext)
{
    auto x2Trans = GetInputNode(n, kX2);
    if (!x2Trans) {
        OP_LOGW(kFusedOpType, "Failed to get x2 transpose node");
        return FAILED;
    }

    auto x2ScaleNode = GetInputNode(n, kX2Scale);
    AscendString x2ScaleType;
    bool hasX2ScaleTranspose =
        x2ScaleNode && x2ScaleNode->GetType(x2ScaleType) == GRAPH_SUCCESS && IsTrans(x2ScaleType);
    bool hasX2ScaleReshape =
        x2ScaleNode && x2ScaleNode->GetType(x2ScaleType) == GRAPH_SUCCESS && x2ScaleType == "Reshape";
    bool hasX2Scale = hasX2ScaleTranspose || hasX2ScaleReshape;

    OP_LOGD(kFusedOpType, "hasX2ScaleTranspose: %d, hasX2ScaleReshape: %d", hasX2ScaleTranspose, hasX2ScaleReshape);

    std::vector<GNode> nodesBeforeFuse;
    std::vector<GNodePtr> nodesToRemove;
    CollectFusionNodes(n, x2Trans, x2ScaleNode, hasX2Scale, nodesBeforeFuse, nodesToRemove);

    if (!RelinkFusionNodes(graph, n, x2Trans, x2ScaleNode, hasX2Scale)) {
        return FAILED;
    }

    ReportTransposeFusion(nodesBeforeFuse, n, passContext);

    if (!RemoveFusionNodes(graph, nodesToRemove)) {
        return FAILED;
    }

    if (!FlipTransposeX2Attr(n)) {
        return FAILED;
    }

    return SUCCESS;
}

Status QuantBatchMatmulV4TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    if (!IsTargetVersion()) {
        return GRAPH_NOT_CHANGED;
    }
    OP_LOGD(kFusedOpType, "Enter QuantBatchMatmulV4TransposeFusionPass");
    Graph orig = *graph;

    std::vector<GNode> tg;
    for (auto& n : graph->GetDirectNode()) {
        if (IsTarget(n)) {
            tg.emplace_back(n);
        }
    }

    if (tg.empty()) {
        OP_LOGD(kFusedOpType, "No matched QuantBatchMatmulV4 node found, exit fusion pass");
        return GRAPH_NOT_CHANGED;
    }

    OP_LOGD(kFusedOpType, "Found %zu QuantBatchMatmulV4 nodes to fuse", tg.size());
    bool changed = false;
    for (auto& n : tg) {
        OP_LOGD(kFusedOpType, "Processing QuantBatchMatmulV4 node");
        auto status = ProcessSingleNodeFusion(graph, n, passContext);
        if (status == SUCCESS) {
            changed = true;
            continue;
        }
        if (status != GRAPH_NOT_CHANGED) {
            *graph = orig;
            return status;
        }
    }

    OP_LOGD(kFusedOpType, "QuantBatchMatmulV4TransposeFusionPass completed successfully");
    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

} // namespace ops

// 90100000 对应 ge-compiler 版本号 9.1.0 (9*10000000 + 1*100000 + 0*1000)
#if GE_COMPILER_VERSION_NUM >= 90100000
using namespace ge;
using namespace fusion;
REG_FUSION_PASS(ops::QuantBatchMatmulV4TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);
#endif
