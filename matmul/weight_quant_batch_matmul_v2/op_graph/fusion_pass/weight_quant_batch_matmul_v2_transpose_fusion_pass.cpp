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
 * \file weight_quant_batch_matmul_v2_transpose_fusion_pass.cpp
 * \brief WeightQuantBatchMatmulV2 Transpose Fusion Pass
 *
 * Fusion pattern: bypass Transpose/Reshape nodes before WeightQuantBatchMatmulV2's inputs
 * by flipping the transpose_x / transpose_weight attributes.
 *
 * parse nodes matched in mapping and call graph DoFusion. fusion rule like this:
 *
 *
 *                     x             weight
 *                     |                |
 *                 transpose        transpose                 x             weight
 *                     |            |    \                       |              |
 *                     |            |  transpose/reshape          |              |
 *                     |            |     /                        |              |
 *              WeightQuantBatchMatmulV2                     WeightQuantBatchMatmulV2
 *                           |             -------->                      |
 *                           |                                            |
 *                           |                                            |
 *                          out                                         out
 *
 */

#include <algorithm>
#include "ge/fusion/pass/fusion_base_pass.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "log/log.h"
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "weight_quant_batch_matmul_v2_transpose_fusion_pass.h"

using namespace ge;
using namespace fusion;

namespace ops {

bool IsTargetVersion(){
    int32_t version = 0;
    aclsysGetVersionNum("ge-compiler", &version);
    if(version >= 90100000){
        return true;
    }
    return false;
}

static const char* kFusedOpType = "WeightQuantBatchMatmulV2TransposeFusionPass";

constexpr int64_t kX = 0, kWeight = 1, kAntiQuantScale = 2, kAntiQuantOffset = 3;

static GNodePtr In(const GNode& n, int64_t i)
{
    return n.GetInDataNodesAndPortIndexs(i).first;
}

static bool IsTrans(const AscendString& t)
{
    return t == "Transpose" || t == "TransposeD";
}

static bool UpDesc(const GNode& n, int64_t i, TensorDesc& d)
{
    auto p = n.GetInDataNodesAndPortIndexs(i);
    return p.first && p.first->GetOutputDesc(p.second, d) == GRAPH_SUCCESS;
}

static bool IsSimpleReshape(const GNode& n)
{
    TensorDesc inDesc;
    if (!UpDesc(n, 0, inDesc)) {
        return false;
    }
    auto inShape = inDesc.GetShape();

    TensorDesc outDesc;
    if (n.GetOutputDesc(0, outDesc) != GRAPH_SUCCESS) {
        return false;
    }
    auto outShape = outDesc.GetShape();

    if (inShape.GetDimNum() == 1 && outShape.GetDimNum() == 1) {
        return true;
    }
    if (inShape.GetDimNum() != 2 && outShape.GetDimNum() != 2) {
        return false;
    }
    if (inShape.GetDimNum() == 2) {
        if (inShape.GetDim(0) < 0 || inShape.GetDim(1) < 0) {
            return false;
        }
        if (inShape.GetDim(0) != 1 && inShape.GetDim(1) != 1) {
            return false;
        }
    }
    if (outShape.GetDimNum() == 2) {
        if (outShape.GetDim(0) < 0 || outShape.GetDim(1) < 0) {
            return false;
        }
        if (outShape.GetDim(0) != 1 && outShape.GetDim(1) != 1) {
            return false;
        }
    }
    return true;
}

static bool CheckScaleOffsetOk(const GNode& n, int64_t idx)
{
    auto x = In(n, idx);
    AscendString t;
    if (!x || x->GetType(t) != GRAPH_SUCCESS) {
        return false;
    }
    if (IsTrans(t)) {
        return true;
    }
    if (t == "Reshape") {
        return IsSimpleReshape(*x);
    }
    return false;
}

static bool CheckDtype(const GNode& n)
{
    // Check x dtype: must be FLOAT16 or BF16
    TensorDesc xDesc;
    if (n.GetInputDesc(kX, xDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get x input desc");
        return false;
    }
    DataType xDtype = xDesc.GetDataType();
    if (xDtype != DT_FLOAT16 && xDtype != DT_BF16) {
        OP_LOGD(kFusedOpType, "Input x dtype is %d, must be FLOAT16 or BF16", static_cast<int>(xDtype));
        return false;
    }

    // Check weight dtype
    TensorDesc wDesc;
    if (n.GetInputDesc(kWeight, wDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get weight input desc");
        return false;
    }
    DataType wDtype = wDesc.GetDataType();
    if (wDtype != DT_INT4 && wDtype != DT_INT8 && wDtype != DT_INT32 &&
        wDtype != DT_FLOAT && wDtype != DT_FLOAT4_E2M1 &&
        wDtype != DT_FLOAT8_E4M3FN && wDtype != DT_HIFLOAT8) {
        OP_LOGD(kFusedOpType, "Input weight dtype is %d, must be INT4/INT8/INT32/FP32/FP4/FP8/HIFLOAT8",
                 static_cast<int>(wDtype));
        return false;
    }

    // Check output dtype: must be FLOAT16, BF16, or INT8
    TensorDesc outDesc;
    if (n.GetOutputDesc(0, outDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get output desc");
        return false;
    }
    DataType outDtype = outDesc.GetDataType();
    if (outDtype != DT_FLOAT16 && outDtype != DT_BF16 && outDtype != DT_INT8) {
        OP_LOGD(kFusedOpType, "Output dtype is %d, must be FLOAT16/BF16/INT8",
                 static_cast<int>(outDtype));
        return false;
    }

    return true;
}

static bool CheckShape(const GNode& n)
{
    TensorDesc xDesc;
    if (n.GetInputDesc(kX, xDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get x input desc for shape check");
        return false;
    }
    auto xShape = xDesc.GetShape();
    if (xShape.GetDimNum() != 2) {
        OP_LOGD(kFusedOpType, "Input x shape must be 2D, got %zu", xShape.GetDimNum());
        return false;
    }

    TensorDesc wDesc;
    if (n.GetInputDesc(kWeight, wDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get weight input desc for shape check");
        return false;
    }
    auto wShape = wDesc.GetShape();
    if (wShape.GetDimNum() != 2) {
        OP_LOGD(kFusedOpType, "Input weight shape must be 2D, got %zu", wShape.GetDimNum());
        return false;
    }

    return true;
}

static bool IsTarget(const GNode& n)
{
    AscendString t;
    if (n.GetType(t) != GRAPH_SUCCESS || t != "WeightQuantBatchMatmulV2") {
        return false;
    }
    if (!CheckDtype(n)) {
        OP_LOGW(kFusedOpType, "CheckDtype failed for WeightQuantBatchMatmulV2 node");
        return false;
    }
    if (!CheckShape(n)) {
        OP_LOGW(kFusedOpType, "CheckShape failed for WeightQuantBatchMatmulV2 node");
        return false;
    }

    // Check if there are any transpose nodes to fuse
    auto xNode = In(n, kX);
    AscendString xType;
    bool hasXTranspose = xNode && xNode->GetType(xType) == GRAPH_SUCCESS && IsTrans(xType);

    auto wNode = In(n, kWeight);
    AscendString wType;
    bool hasWeightTranspose = wNode && wNode->GetType(wType) == GRAPH_SUCCESS && IsTrans(wType);

    if (!hasXTranspose && !hasWeightTranspose) {
        OP_LOGD(kFusedOpType, "No transpose nodes found on x or weight inputs, skip fusion");
        return false;
    }

    return true;
}

static std::vector<GNodePtr> CollectOrphanConstNodes(const GNodePtr& nodeToRemove)
{
    std::vector<GNodePtr> orphanConstNodes;
    size_t inputSize = nodeToRemove->GetInputsSize();
    for (size_t i = 1; i < inputSize; ++i) {
        auto [inNode, inOutputIdx] = nodeToRemove->GetInDataNodesAndPortIndexs(i);
        if (!inNode) {
            continue;
        }
        AscendString inType;
        if (inNode->GetType(inType) == GRAPH_SUCCESS && (inType == "Const" || inType == "Data")) {
            orphanConstNodes.push_back(inNode);
        }
    }
    return orphanConstNodes;
}

static bool DisconnectNodeInputs(const GraphPtr& graph, const GNodePtr& node)
{
    size_t inputSize = node->GetInputsSize();
    for (size_t i = 0; i < inputSize; ++i) {
        auto [inNode, inOutputIdx] = node->GetInDataNodesAndPortIndexs(i);
        if (!inNode) {
            continue;
        }
        if (graph->RemoveEdge(*inNode, inOutputIdx, *node, i) != GRAPH_SUCCESS) {
            OP_LOGW(kFusedOpType, "Failed to remove edge from input node at index %zu", i);
            return false;
        }
    }
    return true;
}

static void CleanupOrphanConstNodes(const GraphPtr& graph, const std::vector<GNodePtr>& orphanConstNodes)
{
    for (const auto& constNode : orphanConstNodes) {
        if (constNode->GetOutDataNodesAndPortIndexs(0).empty()) {
            if (graph->RemoveNode(*constNode) != GRAPH_SUCCESS) {
                OP_LOGW(kFusedOpType, "Failed to remove orphan const node");
            }
        }
    }
}

static bool RemoveNodeAndRelink(
    const GraphPtr& graph, const GNodePtr& nodeToRemove, GNode& targetNode, int64_t targetInputIdx)
{
    OP_LOGD(kFusedOpType, "Removing node and relinking to input %ld of target node", targetInputIdx);

    auto [dataNode, dataOutputIdx] = nodeToRemove->GetInDataNodesAndPortIndexs(0);
    if (!dataNode) {
        OP_LOGW(kFusedOpType, "Failed to get input data node of node to remove");
        return false;
    }

    TensorDesc dataDesc;
    if (dataNode->GetOutputDesc(dataOutputIdx, dataDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to get output desc of data node");
        return false;
    }

    auto orphanConstNodes = CollectOrphanConstNodes(nodeToRemove);

    if (!DisconnectNodeInputs(graph, nodeToRemove)) {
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

    if (graph->RemoveNode(*nodeToRemove) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove node");
        return false;
    }

    CleanupOrphanConstNodes(graph, orphanConstNodes);

    OP_LOGD(kFusedOpType, "Successfully removed node and relinked");
    return true;
}

static bool FlipTransposeAttr(GNode& n, const char* attrName)
{
    bool val = false;
    if (n.GetAttr(attrName, val) != GRAPH_SUCCESS) {
        val = false;
    }
    val = !val;
    if (n.SetAttr(attrName, val) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to set %s attribute", attrName);
        return false;
    }
    OP_LOGD(kFusedOpType, "Successfully set %s to %d", attrName, val);
    return true;
}

static void ReportTransposeFusion(const std::vector<GNode>& nodesBeforeFuse, const GNode& nodeWqbmmv2,
    CustomPassContext& passContext)
{
    if (GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {nodeWqbmmv2}, passContext) != SUCCESS) {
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

static Status FuseXTranspose(const GraphPtr& graph, GNode& n,
    std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    auto xTrans = In(n, kX);
    AscendString xType;
    bool hasXTranspose = xTrans && xTrans->GetType(xType) == GRAPH_SUCCESS && IsTrans(xType);
    if (!hasXTranspose) {
        return SUCCESS;
    }

    bool txVal = false;
    if (n.GetAttr("transpose_x", txVal) == GRAPH_SUCCESS && txVal) {
        OP_LOGD(kFusedOpType, "transpose_x is already true, skip x transpose fusion");
        return SUCCESS;
    }

    AddNodeToRemove(nodesBeforeFuse, nodesToRemove, xTrans);
    if (!RemoveNodeAndRelink(graph, xTrans, n, kX)) {
        OP_LOGW(kFusedOpType, "Failed to remove x transpose node and relink");
        return FAILED;
    }
    if (!FlipTransposeAttr(n, "transpose_x")) {
        return FAILED;
    }
    OP_LOGD(kFusedOpType, "Successfully removed x transpose node");
    return SUCCESS;
}

static Status FuseScaleOffsetTranspose(const GraphPtr& graph, GNode& n, int64_t idx,
    std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    auto node = In(n, idx);
    if (!CheckScaleOffsetOk(n, idx)) {
        return SUCCESS;
    }
    AddNodeToRemove(nodesBeforeFuse, nodesToRemove, node);
    if (!RemoveNodeAndRelink(graph, node, n, idx)) {
        OP_LOGW(kFusedOpType, "Failed to remove anti-quant scale/offset transpose/reshape node");
        return FAILED;
    }
    OP_LOGD(kFusedOpType, "Successfully removed anti-quant scale/offset transpose/reshape node");
    return SUCCESS;
}

static Status FuseWeightTranspose(const GraphPtr& graph, GNode& n,
    std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    auto wTrans = In(n, kWeight);
    AscendString wType;
    bool hasWeightTranspose = wTrans && wTrans->GetType(wType) == GRAPH_SUCCESS && IsTrans(wType);
    if (!hasWeightTranspose) {
        return SUCCESS;
    }

    bool twVal = false;
    if (n.GetAttr("transpose_weight", twVal) == GRAPH_SUCCESS && twVal) {
        OP_LOGD(kFusedOpType, "transpose_weight is already true, skip weight transpose fusion");
        return SUCCESS;
    }

    AddNodeToRemove(nodesBeforeFuse, nodesToRemove, wTrans);
    if (!RemoveNodeAndRelink(graph, wTrans, n, kWeight)) {
        OP_LOGW(kFusedOpType, "Failed to remove weight transpose node and relink");
        return FAILED;
    }
    OP_LOGD(kFusedOpType, "Successfully removed weight transpose node");

    auto status = FuseScaleOffsetTranspose(graph, n, kAntiQuantScale, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }
    status = FuseScaleOffsetTranspose(graph, n, kAntiQuantOffset, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }

    if (!FlipTransposeAttr(n, "transpose_weight")) {
        return FAILED;
    }
    return SUCCESS;
}

static Status ProcessSingleNodeFusion(const GraphPtr& graph, GNode& n, CustomPassContext& passContext)
{
    std::vector<GNode> nodesBeforeFuse;
    std::vector<GNodePtr> nodesToRemove;
    nodesBeforeFuse.emplace_back(n);

    auto status = FuseXTranspose(graph, n, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }

    status = FuseWeightTranspose(graph, n, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }

    if (nodesToRemove.size() > 0) {
        ReportTransposeFusion(nodesBeforeFuse, n, passContext);
    }

    return SUCCESS;
}

Status WeightQuantBatchMatmulV2TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    if(!IsTargetVersion()){
        return GRAPH_NOT_CHANGED;
    }
    OP_LOGD(kFusedOpType, "Enter WeightQuantBatchMatmulV2TransposeFusionPass");

    Graph orig = *graph;

    std::vector<GNode> tg;
    for (auto& n : graph->GetDirectNode()) {
        if (IsTarget(n)) {
            tg.emplace_back(n);
        }
    }

    if (tg.empty()) {
        OP_LOGD(kFusedOpType, "No matched WeightQuantBatchMatmulV2 node found, exit fusion pass");
        return SUCCESS;
    }

    OP_LOGD(kFusedOpType, "Found %zu WeightQuantBatchMatmulV2 nodes to fuse", tg.size());
    for (auto& n : tg) {
        OP_LOGD(kFusedOpType, "Processing WeightQuantBatchMatmulV2 node");
        auto status = ProcessSingleNodeFusion(graph, n, passContext);
        if (status != SUCCESS) {
            *graph = orig;
            return status;
        }
    }

    OP_LOGD(kFusedOpType, "WeightQuantBatchMatmulV2TransposeFusionPass completed successfully");
    return SUCCESS;
}

#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(WeightQuantBatchMatmulV2TransposeFusionPass).Stage(IsTargetVersion() ? CustomPassStage::kCompatibleInherited : CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
