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
    // 90100000 对应 ge-compiler 版本号 9.1.0
    // version_num = major * 10000000 + minor * 100000 + patch * 1000
    //             = 9 * 10000000 + 1 * 100000 + 0 * 1000 = 90100000
    constexpr int32_t kMinGeCompilerVersion = 90100000;
    if (version >= kMinGeCompilerVersion) {
        return true;
    }
    return false;
}

constexpr int64_t kX1 = 0, kX2 = 1, kX2Scale = 4;
static const std::vector<DataType> kLegalX1 = {DT_FLOAT8_E4M3FN}, kLegalX2 = {DT_FLOAT4_E2M1, DT_FLOAT},
                                   kLegalOut = {DT_BF16, DT_FLOAT16};

static GNodePtr In(const GNode& n, int64_t i)
{
    return n.GetInDataNodesAndPortIndexs(i).first;
}

static bool IsTrans(const AscendString& t)
{
    return t == "Transpose" || t == "TransposeD";
}

static bool Legal(DataType d, const std::vector<DataType>& l)
{
    return std::find(l.begin(), l.end(), d) != l.end();
}

static bool UpInputDesc(const GNode& n, int64_t i, TensorDesc& d)
{
    auto p = n.GetInDataNodesAndPortIndexs(i);
    if (!p.first) {
        return false;
    }
    TensorDesc inDesc;
    if (p.first->GetInputDesc(0, inDesc) != GRAPH_SUCCESS) {
        return false;
    }
    d = inDesc;
    return true;
}

static bool UpDesc(const GNode& n, int64_t i, TensorDesc& d)
{
    auto p = n.GetInDataNodesAndPortIndexs(i);
    return p.first && p.first->GetOutputDesc(p.second, d) == GRAPH_SUCCESS;
}

static bool IsReshapeValid(const GNode& n)
{
    auto pack = In(n, 1);
    AscendString t;
    if (!pack || pack->GetType(t) != GRAPH_SUCCESS || t != "Pack") {
        return false;
    }
    auto g = In(*pack, 0);
    AscendString gt;
    if (!g || g->GetType(gt) != GRAPH_SUCCESS || gt != "Gather") {
        return false;
    }
    auto s = In(*g, 0);
    AscendString st;
    return s && s->GetType(st) == GRAPH_SUCCESS && st == "Shape";
}

static bool IsSimpleReshape(const GNode& n)
{
    TensorDesc d;
    if (!UpInputDesc(n, 0, d)) {
        return false;
    }
    auto s = d.GetShape();
    if (s.GetDimNum() != 2) {
        return false;
    }
    return s.GetDim(0) == 1 || s.GetDim(1) == 1;
}

static bool X2ScaleOk(const GNode& n)
{
    auto x = In(n, kX2Scale);
    if (!x) {
        return false;
    }
    AscendString t;
    if (x->GetType(t) != GRAPH_SUCCESS) {
        return true;
    }
    if (IsTrans(t)) {
        return true;
    }
    if (t == "Reshape") {
        if (IsSimpleReshape(*x)) {
            return true;
        }
        return IsReshapeValid(*x);
    }
    return true;
}

static bool CheckDtype(const GNode& n)
{
    int64_t d = DT_BF16;
    if (n.GetAttr("dtype", d) != GRAPH_SUCCESS || !Legal(static_cast<DataType>(d), kLegalOut)) {
        return false;
    }
    TensorDesc d1;
    if (UpDesc(n, kX1, d1)) {
        auto dt = d1.GetDataType();
        auto s = d1.GetOriginShape();
        if (dt != DT_UNDEFINED && !Legal(dt, kLegalX1)) {
            return false;
        }
        if (s.GetDimNum() > 0 && s.GetDimNum() != 2) {
            return false;
        }
    }
    auto x2 = In(n, kX2);
    if (!x2) {
        return true;
    }
    TensorDesc d2;
    if (UpDesc(*x2, 0, d2)) {
        auto dt = d2.GetDataType();
        auto s = d2.GetOriginShape();
        if (dt != DT_UNDEFINED && !Legal(dt, kLegalX2)) {
            return false;
        }
        if (s.GetDimNum() > 0 && s.GetDimNum() != 2) {
            return false;
        }
    }
    return true;
}

static bool IsTarget(const GNode& n)
{
    AscendString t;
    if (n.GetType(t) != GRAPH_SUCCESS || t != "QuantBatchMatmulV4") {
        return false;
    }
    if (!CheckDtype(n)) {
        OP_LOGW(kFusedOpType, "CheckDtype failed for QuantBatchMatmulV4 node");
        return false;
    }
    auto x2 = In(n, kX2);
    AscendString x2t;
    if (!x2 || x2->GetType(x2t) != GRAPH_SUCCESS || !IsTrans(x2t)) {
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
    packNode = In(reshapeNode, 1);
    if (!packNode) {
        OP_LOGW(kFusedOpType, "Failed to get pack node");
        return false;
    }

    gatherNode = In(*packNode, 0);
    if (!gatherNode) {
        OP_LOGW(kFusedOpType, "Failed to get gather node");
        return false;
    }

    shapeNode = In(*gatherNode, 0);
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

static bool RemoveFusedNode(const GraphPtr& graph, const GNodePtr& nodeToRemove)
{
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

static Status ProcessSingleNodeFusion(const GraphPtr& graph, GNode& n, CustomPassContext& passContext)
{
    std::vector<GNode> nodesBeforeFuse;
    std::vector<GNodePtr> nodesToRemove;
    nodesBeforeFuse.emplace_back(n);

    auto x2Trans = In(n, kX2);
    if (!x2Trans) {
        OP_LOGW(kFusedOpType, "Failed to get x2 transpose node");
        return FAILED;
    }
    nodesBeforeFuse.emplace_back(*x2Trans);
    nodesToRemove.emplace_back(x2Trans);

    auto x2ScaleNode = In(n, kX2Scale);
    AscendString x2ScaleType;
    bool hasX2ScaleTranspose =
        x2ScaleNode && x2ScaleNode->GetType(x2ScaleType) == GRAPH_SUCCESS && IsTrans(x2ScaleType);
    bool hasX2ScaleReshape =
        x2ScaleNode && x2ScaleNode->GetType(x2ScaleType) == GRAPH_SUCCESS && x2ScaleType == "Reshape";

    OP_LOGD(kFusedOpType, "hasX2ScaleTranspose: %d, hasX2ScaleReshape: %d", hasX2ScaleTranspose, hasX2ScaleReshape);

    if (hasX2ScaleTranspose || hasX2ScaleReshape) {
        if (!x2ScaleNode) {
            OP_LOGW(kFusedOpType, "x2ScaleNode is null but hasX2ScaleTranspose or hasX2ScaleReshape is true");
            return FAILED;
        }
        nodesBeforeFuse.emplace_back(*x2ScaleNode);
        nodesToRemove.emplace_back(x2ScaleNode);
    }

    if (!RelinkNode(graph, x2Trans, n, kX2)) {
        OP_LOGW(kFusedOpType, "Failed to relink x2 transpose node");
        return FAILED;
    }
    OP_LOGD(kFusedOpType, "Successfully relinked x2 transpose node");

    if (hasX2ScaleTranspose || hasX2ScaleReshape) {
        if (!RelinkNode(graph, x2ScaleNode, n, kX2Scale)) {
            OP_LOGW(kFusedOpType, "Failed to relink x2_scale node");
            return FAILED;
        }
        OP_LOGD(kFusedOpType, "Successfully relinked x2_scale transpose/reshape node");
    }

    ReportTransposeFusion(nodesBeforeFuse, n, passContext);

    for (const auto& node : nodesToRemove) {
        if (!RemoveFusedNode(graph, node)) {
            OP_LOGW(kFusedOpType, "Failed to remove fused node");
            return FAILED;
        }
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
