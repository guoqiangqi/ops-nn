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
#include "quant_batch_matmul_v4_transpose_fusion_pass.h"

using namespace ge;
using namespace fusion;

namespace ops {

constexpr int64_t kX1 = 0, kX2 = 1, kBias = 2, kX1Scale = 3, kX2Scale = 4, kYScale = 5;
constexpr int64_t kX1Offset = 6, kX2Offset = 7, kYOffset = 8, kX2Table = 9;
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

static bool UpDesc(const GNode& n, int64_t i, TensorDesc& d)
{
    auto p = n.GetInDataNodesAndPortIndexs(i);
    return p.first && p.first->GetOutputDesc(p.second, d) == GRAPH_SUCCESS;
}

static bool IsReshapeValid(const GNode& n)
{
    auto pack = In(n, 1);
    AscendString t;
    if (!pack || pack->GetType(t) != GRAPH_SUCCESS || t != "Pack")
        return false;
    for (size_t i = 0; i < pack->GetInputsSize(); ++i) {
        auto g = In(*pack, i);
        AscendString gt;
        if (g && g->GetType(gt) == GRAPH_SUCCESS && gt == "Gather") {
            auto s = In(*g, 0);
            AscendString st;
            return s && s->GetType(st) == GRAPH_SUCCESS && st == "Shape";
        }
    }
    return false;
}

static bool IsSimpleReshape(const GNode& n)
{
    TensorDesc d;
    if (!UpDesc(n, 0, d))
        return false;
    auto s = d.GetShape();
    return s.GetDimNum() == 2 && (s.GetDim(0) == 1 || s.GetDim(1) == 1);
}

static bool X2ScaleOk(const GNode& n)
{
    auto x = In(n, kX2Scale);
    AscendString t;
    if (!x || x->GetType(t) != GRAPH_SUCCESS)
        return false;
    if (IsTrans(t))
        return true;
    if (t == "Reshape")
        return IsSimpleReshape(*x) || IsReshapeValid(*x);
    return true;
}

static bool CheckDtype(const GNode& n)
{
    int64_t d = DT_BF16;
    if (n.GetAttr("dtype", d) != GRAPH_SUCCESS || !Legal(static_cast<DataType>(d), kLegalOut))
        return false;
    TensorDesc d1;
    if (UpDesc(n, kX1, d1)) {
        auto dt = d1.GetDataType();
        auto s = d1.GetOriginShape();
        if (dt != DT_UNDEFINED && !Legal(dt, kLegalX1))
            return false;
        if (s.GetDimNum() > 0 && s.GetDimNum() != 2)
            return false;
    }
    auto x2 = In(n, kX2);
    if (!x2)
        return true;
    TensorDesc d2;
    if (UpDesc(*x2, 0, d2)) {
        auto dt = d2.GetDataType();
        auto s = d2.GetOriginShape();
        if (dt != DT_UNDEFINED && !Legal(dt, kLegalX2))
            return false;
        if (s.GetDimNum() > 0 && s.GetDimNum() != 2)
            return false;
    }
    return true;
}

static bool IsTarget(const GNode& n)
{
    AscendString t;
    if (n.GetType(t) != GRAPH_SUCCESS || t != "QuantBatchMatmulV4")
        return false;
    if (!CheckDtype(n))
        return false;
    bool tx2 = false;
    n.GetAttr("transpose_x2", tx2);
    if (tx2)
        return false;
    auto x2 = In(n, kX2);
    AscendString x2t;
    return x2 && x2->GetType(x2t) == GRAPH_SUCCESS && IsTrans(x2t) && X2ScaleOk(n);
}

static bool RemovePackGatherShapeChain(const GraphPtr& graph, const GNodePtr& reshapeNode)
{
    if (!reshapeNode)
        return true;

    AscendString reshapeType;
    if (reshapeNode->GetType(reshapeType) != GRAPH_SUCCESS || reshapeType != "Reshape")
        return true;

    if (!IsReshapeValid(*reshapeNode))
        return true;

    auto packNode = In(*reshapeNode, 1);
    if (!packNode)
        return false;

    GNodePtr gatherNode = nullptr;
    GNodePtr shapeNode = nullptr;

    for (size_t i = 0; i < packNode->GetInputsSize(); ++i) {
        auto g = In(*packNode, i);
        AscendString gt;
        if (g && g->GetType(gt) == GRAPH_SUCCESS && gt == "Gather") {
            gatherNode = g;
            shapeNode = In(*g, 0);
            break;
        }
    }

    // 先断开所有边（参考旧代码RelinkGraph的BreakInput逻辑）
    // 断开reshape-pack边（第1个输入）
    if (graph->RemoveEdge(*packNode, 0, *reshapeNode, 1) != GRAPH_SUCCESS)
        return false;

    // 断开pack-gather边
    if (gatherNode) {
        for (size_t i = 0; i < packNode->GetInputsSize(); ++i) {
            auto [inNode, inOutputIdx] = packNode->GetInDataNodesAndPortIndexs(i);
            if (inNode && inNode == gatherNode) {
                if (graph->RemoveEdge(*gatherNode, 0, *packNode, i) != GRAPH_SUCCESS)
                    return false;
                break;
            }
        }
    }

    // 断开gather-shape边
    if (shapeNode && gatherNode) {
        if (graph->RemoveEdge(*shapeNode, 0, *gatherNode, 0) != GRAPH_SUCCESS)
            return false;
    }

    // 移除节点：从叶子节点开始（Shape -> Gather -> Pack）
    // 顺序与旧代码相反，旧代码是Pack -> Gather -> Shape
    // 但逻辑上应该先移除没有输出边的节点
    if (shapeNode && graph->RemoveNode(*shapeNode) != GRAPH_SUCCESS)
        return false;

    if (gatherNode && graph->RemoveNode(*gatherNode) != GRAPH_SUCCESS)
        return false;

    if (graph->RemoveNode(*packNode) != GRAPH_SUCCESS)
        return false;

    return true;
}

static bool RemoveNodeAndRelink(
    const GraphPtr& graph, const GNodePtr& nodeToRemove, GNode& targetNode, int64_t targetInputIdx)
{
    // 先移除Pack-Gather-Shape链（在断开reshape输入边之前）
    if (!RemovePackGatherShapeChain(graph, nodeToRemove))
        return false;

    auto [dataNode, dataOutputIdx] = nodeToRemove->GetInDataNodesAndPortIndexs(0);
    if (!dataNode)
        return false;

    TensorDesc dataDesc;
    if (dataNode->GetOutputDesc(dataOutputIdx, dataDesc) != GRAPH_SUCCESS)
        return false;

    std::vector<GNodePtr> nodesToRemoveAfterRelink;
    size_t inputSize = nodeToRemove->GetInputsSize();
    for (size_t i = 0; i < inputSize; ++i) {
        auto [inNode, inOutputIdx] = nodeToRemove->GetInDataNodesAndPortIndexs(i);
        if (!inNode)
            continue;
        if (graph->RemoveEdge(*inNode, inOutputIdx, *nodeToRemove, i) != GRAPH_SUCCESS)
            return false;
        if (i > 0) {
            AscendString inType;
            if (inNode->GetType(inType) == GRAPH_SUCCESS && inType == "Const") {
                nodesToRemoveAfterRelink.push_back(inNode);
            }
        }
    }

    if (graph->RemoveEdge(*nodeToRemove, 0, targetNode, targetInputIdx) != GRAPH_SUCCESS)
        return false;

    if (graph->AddDataEdge(*dataNode, dataOutputIdx, targetNode, targetInputIdx) != GRAPH_SUCCESS)
        return false;

    if (targetNode.UpdateInputDesc(targetInputIdx, dataDesc) != GRAPH_SUCCESS)
        return false;

    if (graph->RemoveNode(*nodeToRemove) != GRAPH_SUCCESS)
        return false;

    for (auto& extraNode : nodesToRemoveAfterRelink) {
        graph->RemoveNode(*extraNode);
    }

    return true;
}

Status QuantBatchMatmulV4TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext&)
{
    Graph orig = *graph;
    std::vector<GNode> tg;
    for (auto& n : graph->GetDirectNode())
        if (IsTarget(n))
            tg.emplace_back(n);
    if (tg.empty())
        return SUCCESS;

    for (auto& n : tg) {
        auto x2Trans = In(n, kX2);
        auto x2ScaleNode = In(n, kX2Scale);

        AscendString x2ScaleType;
        bool hasX2ScaleTranspose =
            x2ScaleNode && x2ScaleNode->GetType(x2ScaleType) == GRAPH_SUCCESS && IsTrans(x2ScaleType);
        bool hasX2ScaleReshape =
            x2ScaleNode && x2ScaleNode->GetType(x2ScaleType) == GRAPH_SUCCESS && x2ScaleType == "Reshape";

        if (!RemoveNodeAndRelink(graph, x2Trans, n, kX2)) {
            *graph = orig;
            return FAILED;
        }

        if (hasX2ScaleTranspose || hasX2ScaleReshape) {
            if (!RemoveNodeAndRelink(graph, x2ScaleNode, n, kX2Scale)) {
                *graph = orig;
                return FAILED;
            }
        }

        bool transposeX2 = true;
        if (n.SetAttr("transpose_x2", transposeX2) != GRAPH_SUCCESS) {
            *graph = orig;
            return FAILED;
        }
    }
    return SUCCESS;
}

REG_FUSION_PASS(QuantBatchMatmulV4TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops