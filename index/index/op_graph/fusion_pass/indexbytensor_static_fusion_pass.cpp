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
 * \file indexbytensor_static_fusion_pass.cpp
 * \brief indexbytensor_static_fusion_pass
 * static: IndexByTensor => Index;
 * dynamic: skip, do nothing;
 */

#include <vector>
#include <string>
#include <algorithm>

#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/compliant_node_builder.h"
#include "ge/fusion/subgraph_boundary.h"
#include "ge/fusion/graph_rewriter.h"
#include "common/inc/error_util.h"
#include "indexbytensor_static_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

static const std::string kPassName = "IndexByTensorStaticFusionPass";

static bool IsDynamicShape(const std::vector<int64_t>& dims)
{
    return std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d < 0; });
}

static bool CheckRequirements(const GNode& node)
{
    TensorDesc xDesc;
    if (node.GetInputDesc(0, xDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get input x desc.");
        return false;
    }
    if (IsDynamicShape(xDesc.GetShape().GetDims())) {
        OPS_LOG_D(kPassName.c_str(), "Skip because of dynamic input shape.");
        return false;
    }

    TensorDesc yDesc;
    if (node.GetOutputDesc(0, yDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get output y desc.");
        return false;
    }
    if (IsDynamicShape(yDesc.GetShape().GetDims())) {
        OPS_LOG_D(kPassName.c_str(), "Skip because of dynamic output shape.");
        return false;
    }

    std::vector<int64_t> indicesMask;
    if (node.GetAttr("indices_mask", indicesMask) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get indices_mask attribute.");
        return false;
    }

    if (node.GetInputsSize() < 2) {
        OPS_LOG_D(kPassName.c_str(), "IndexByTensor should have at least 2 inputs, got %zu.",
                  node.GetInputsSize());
        return false;
    }

    return true;
}

static GraphUniqPtr BuildReplacement(const GNode& matchedNode)
{
    TensorDesc xDesc;
    matchedNode.GetInputDesc(0, xDesc);
    Shape xShape = xDesc.GetShape();
    DataType xDtype = xDesc.GetDataType();
    Format xFormat = xDesc.GetFormat();

    size_t indicesCount = matchedNode.GetInputsSize() - 1;
    std::vector<Shape> indicesShapes(indicesCount);
    std::vector<DataType> indicesDtypes(indicesCount);
    std::vector<Format> indicesFormats(indicesCount);
    for (size_t i = 0; i < indicesCount; i++) {
        TensorDesc idxDesc;
        matchedNode.GetInputDesc(static_cast<uint32_t>(1 + i), idxDesc);
        indicesShapes[i] = idxDesc.GetShape();
        indicesDtypes[i] = idxDesc.GetDataType();
        indicesFormats[i] = idxDesc.GetFormat();
    }

    std::vector<int64_t> indicesMask;
    matchedNode.GetAttr("indices_mask", indicesMask);

    TensorDesc yDesc;
    matchedNode.GetOutputDesc(0, yDesc);

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    auto rX = replaceGraphBuilder.CreateInput(0, "x", xDtype, xFormat, xShape.GetDims());

    std::vector<es::EsTensorHolder> rIndices;
    for (size_t i = 0; i < indicesCount; i++) {
        std::string idxName = "indices" + std::to_string(i);
        auto rIdx = replaceGraphBuilder.CreateInput(static_cast<int64_t>(i + 1), idxName.c_str(),
                                                     indicesDtypes[i], indicesFormats[i],
                                                     indicesShapes[i].GetDims());
        rIndices.push_back(rIdx);
    }

    auto rIndexedSizes = replaceGraphBuilder.CreateVector(indicesMask);
    auto rIndexedStrides = replaceGraphBuilder.CreateVector(yDesc.GetShape().GetDims());

    auto indexOutput = es::Index(rX, rIndexedSizes, rIndexedStrides, rIndices);

    TensorDesc xOutputDesc;
    auto xProducer = rX.GetProducer();
    if (xProducer != nullptr) {
        xProducer->GetOutputDesc(0, xOutputDesc);
        xOutputDesc.SetDataType(xDtype);
        xOutputDesc.SetShape(xShape);
        xOutputDesc.SetFormat(xFormat);
        xProducer->UpdateOutputDesc(0, xOutputDesc);
    }

    for (size_t i = 0; i < rIndices.size(); i++) {
        TensorDesc idxOutputDesc;
        auto idxProducer = rIndices[i].GetProducer();
        if (idxProducer != nullptr) {
            idxProducer->GetOutputDesc(0, idxOutputDesc);
            idxOutputDesc.SetDataType(indicesDtypes[i]);
            idxOutputDesc.SetShape(indicesShapes[i]);
            idxOutputDesc.SetFormat(indicesFormats[i]);
            idxProducer->UpdateOutputDesc(0, idxOutputDesc);
        }
    }

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({indexOutput});
    if (replaceGraph == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Failed to build replacement graph.");
        return nullptr;
    }

    std::vector<Shape> allInputShapes;
    allInputShapes.push_back(xShape);
    for (size_t i = 0; i < indicesCount; i++) {
        allInputShapes.push_back(indicesShapes[i]);
    }

    if (GeUtils::InferShape(*replaceGraph, allInputShapes) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    return replaceGraph;
}

// --- PatternFusionPass 接口实现 ---

Status IndexByTensorStaticFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Run for IndexByTensorStaticFusionPass");

    bool changed = false;
    auto nodes = graph->GetAllNodes();
    for (auto& node : nodes) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (std::string(nodeType.GetString()) != "IndexByTensor") {
            continue;
        }

        if (!CheckRequirements(node)) {
            continue;
        }

        OPS_LOG_D(kPassName.c_str(), "Replacing IndexByTensor node.");
        GraphUniqPtr replaceGraph = BuildReplacement(node);
        if (replaceGraph == nullptr) {
            OPS_LOG_E(kPassName.c_str(), "Failed to build replacement.");
            continue;
        }

        // 构建子图边界并替换
        SubgraphBoundary boundary;
        for (size_t i = 0; i < node.GetInputsSize(); i++) {
            SubgraphInput subInput;
            subInput.AddInput({node, static_cast<int64_t>(i)});
            boundary.AddInput(static_cast<int64_t>(i), subInput);
        }
        SubgraphOutput subOutput({node, 0});
        boundary.AddOutput(0, subOutput);

        if (SubgraphRewriter::Replace(boundary, std::move(*replaceGraph)) != SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Replace subgraph failed.");
            continue;
        }
        changed = true;
    }

    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

std::vector<PatternUniqPtr> IndexByTensorStaticFusionPass::Patterns()
{
    return {};
}

bool IndexByTensorStaticFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    return false;
}

GraphUniqPtr IndexByTensorStaticFusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    return nullptr;
}

REG_FUSION_PASS(IndexByTensorStaticFusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
