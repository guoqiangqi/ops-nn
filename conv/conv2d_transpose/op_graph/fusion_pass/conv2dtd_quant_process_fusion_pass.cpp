/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "conv2dtd_quant_process_fusion_pass.h"

#include <memory>
#include <vector>

#include "error_util.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace ops {
namespace {
constexpr const char* kPassName = "Conv2DTDQuantProcessFusionPass";
constexpr const char* kConv2DTD = "Conv2DTransposeD";
constexpr const char* kCinCoutReverse = "quant_cin_cout_reverse";
constexpr int32_t kInputPort = 0;
constexpr int32_t kOutputPort = 0;

bool HasType(const ge::GNodePtr& node, const ge::AscendString& type)
{
    ge::AscendString nodeType;
    return node != nullptr && node->GetType(nodeType) == ge::GRAPH_SUCCESS && nodeType == type;
}

ge::GNodePtr GetDequantConsumer(const ge::GNode& cube)
{
    for (const auto& consumer : cube.GetOutDataNodesAndPortIndexs(kOutputPort)) {
        if (consumer.second == kInputPort && HasType(consumer.first, ASCEND_DEQUANT)) {
            return consumer.first;
        }
    }
    return nullptr;
}
} // namespace

ge::Status Conv2DTDQuantProcessFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    (void)passContext;
    OPS_LOG_I(kPassName, "[OPS_NN_CONV2DTD_QUANT_PROCESS] pass invoked.");
    if (graph == nullptr || !graph->IsValid()) {
        return ge::GRAPH_NOT_CHANGED;
    }

    bool changed = false;
    for (auto cube : graph->GetAllNodes()) {
        auto cubeNode = std::make_shared<ge::GNode>(cube);
        if (!HasType(cubeNode, kConv2DTD)) {
            continue;
        }
        const auto quantInput = cube.GetInDataNodesAndPortIndexs(kInputPort);
        if (quantInput.second != kOutputPort || !HasType(quantInput.first, ASCEND_QUANT)) {
            continue;
        }
        const auto dequantNode = GetDequantConsumer(cube);
        if (dequantNode == nullptr) {
            continue;
        }
        std::vector<ge::GNodePtr> fusionNodes;
        std::vector<ge::GNodePtr> nodesToRemove;
        if (OptimizeMainProc(graph, quantInput.first, dequantNode, cubeNode, fusionNodes, nodesToRemove) !=
            ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Quant process failed for Conv2DTransposeD.");
            return ge::FAILED;
        }
        for (const auto& node : nodesToRemove) {
            if (node == nullptr || graph->RemoveNode(*node) != ge::GRAPH_SUCCESS) {
                OPS_LOG_E(kPassName, "Remove quant process node failed for Conv2DTransposeD.");
                return ge::FAILED;
            }
        }
        if (!fusionNodes.empty()) {
            OPS_LOG_I(kPassName, "[OPS_NN_CONV2DTD_QUANT_PROCESS] optimized Conv2DTransposeD quant chain.");
        }
        changed = changed || !fusionNodes.empty();
    }
    return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

void Conv2DTDQuantProcessFusionPass::SetCinCoutReverse(const ge::GNodePtr& node)
{
    bool reverse = true;
    if (node == nullptr || node->SetAttr(kCinCoutReverse, reverse) != ge::GRAPH_SUCCESS) {
        OPS_LOG_W(kPassName, "Set quant_cin_cout_reverse failed.");
    }
}

#if GE_COMPILER_VERSION_NUM >= 90300000U
REG_FUSION_PASS(Conv2DTDQuantProcessFusionPass).Stage(ge::CustomPassStage::kAfterInferShape);
#endif
} // namespace ops
