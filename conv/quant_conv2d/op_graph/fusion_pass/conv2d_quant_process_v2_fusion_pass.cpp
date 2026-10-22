/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://www.huaweicloud.com/legal/cann_v2/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "conv2d_quant_process_v2_fusion_pass.h"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "error_util.h"
#include "ge/fusion/pass/fusion_pass_reg.h"
#include "register/register_custom_pass.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/gnode.h"

using namespace ge;
using namespace ge::fusion;

namespace ops {
namespace nn {
namespace {
constexpr const char *const kLogTag = "Conv2DQuantProcessV2";
constexpr int32_t kCubeFmapPort = 0;
constexpr int32_t kDequantXPort = 0;

std::string NodeTypeName(const ge::GNode &node)
{
    ge::AscendString type;
    if (node.GetType(type) != ge::GRAPH_SUCCESS) {
        return "";
    }
    return (type.GetString() == nullptr) ? "" : type.GetString();
}
} // namespace

ge::Status Conv2DQuantProcessV2FusionPass::GetQuantProcessMode(const ge::GNodePtr &quantNode,
                                                               const ge::GNodePtr &cubeNode,
                                                               QuantProcessMode &quantProcessMode)
{
    const char *forceMode = std::getenv("ST_FORCE_MODE");
    if (forceMode != nullptr) {
        const std::string mode(forceMode);
        if (mode == "rollback") {
            quantProcessMode = QuantProcessMode::QUANT_ROLLBACK;
            return ge::SUCCESS;
        }
        if (mode == "optimize") {
            quantProcessMode = QuantProcessMode::BIAS_OPTIMIZE;
            return ge::SUCCESS;
        }
    }
    return BiasOptimizeQuantRollbackBase::GetQuantProcessMode(quantNode, cubeNode, quantProcessMode);
}

ge::Status Conv2DQuantProcessV2FusionPass::Run(ge::GraphPtr &graph, ge::CustomPassContext &passContext)
{
    OPS_LOG_I(kLogTag, "Conv2DQuantProcessV2FusionPass Run enter.");
    if (graph == nullptr) {
        OPS_LOG_E(kLogTag, "Graph is null.");
        return ge::FAILED;
    }
    for (const auto &cubeNode : graph->GetDirectNode()) {
        if (NodeTypeName(cubeNode) != "Conv2D") {
            continue;
        }
        const auto quantPeer = cubeNode.GetInDataNodesAndPortIndexs(kCubeFmapPort);
        if (quantPeer.first == nullptr || NodeTypeName(*quantPeer.first) != "AscendQuant") {
            continue;
        }
        ge::GNodePtr dequantNode = nullptr;
        for (const auto &consumer : cubeNode.GetOutDataNodesAndPortIndexs(0)) {
            if (consumer.first == nullptr || consumer.second != kDequantXPort) {
                continue;
            }
            if (NodeTypeName(*consumer.first) == "AscendDequant") {
                dequantNode = consumer.first;
                break;
            }
        }
        if (dequantNode == nullptr) {
            continue;
        }
        OPS_LOG_I(kLogTag, "Match quant process pattern, cube node[%s].", NodeTypeName(cubeNode).c_str());
        const auto quantNode = std::make_shared<ge::GNode>(*quantPeer.first);
        const auto cubePtr = std::make_shared<ge::GNode>(cubeNode);
        std::vector<ge::GNodePtr> fusionNodes;
        const ge::Status ret = OptimizeMainProc(graph, quantNode, dequantNode, cubePtr, fusionNodes);
        if (ret != ge::SUCCESS) {
            OPS_LOG_E(kLogTag, "OptimizeMainProc failed for cube node[%s].", NodeTypeName(cubeNode).c_str());
            return ret;
        }
        OPS_LOG_I(kLogTag, "OptimizeMainProc success for cube node[%s], new nodes size %zu.",
                  NodeTypeName(cubeNode).c_str(), fusionNodes.size());
        if (std::getenv("ST_MARK") != nullptr) {
            int64_t marker = 1;
            (void)cubeNode.SetAttr(ge::AscendString("_quant_process_v2_marker"), marker);
        }
    }
    return ge::SUCCESS;
}

namespace {
ge::Status RunConv2DQuantProcessV2(ge::GraphPtr &graph, ge::CustomPassContext &passContext)
{
    Conv2DQuantProcessV2FusionPass pass;
    return pass.Run(graph, passContext);
}
const ge::PassReceiver g_conv2DQuantProcessV2 = ge::PassRegistrationData("Conv2DQuantProcessV2FusionPass")
                                                    .CustomPassFn(RunConv2DQuantProcessV2)
                                                    .Stage(ge::CustomPassStage::kAfterInferShape);
}

ge::Status ConvDTQuantProcessV2FusionPass::GetQuantProcessMode(const ge::GNodePtr &quantNode,
                                                               const ge::GNodePtr &cubeNode,
                                                               QuantProcessMode &quantProcessMode)
{
    const char *forceMode = std::getenv("ST_FORCE_MODE");
    if (forceMode != nullptr) {
        const std::string mode(forceMode);
        if (mode == "rollback") {
            quantProcessMode = QuantProcessMode::QUANT_ROLLBACK;
            return ge::SUCCESS;
        }
        if (mode == "optimize") {
            quantProcessMode = QuantProcessMode::BIAS_OPTIMIZE;
            return ge::SUCCESS;
        }
    }
    return BiasOptimizeQuantRollbackBase::GetQuantProcessMode(quantNode, cubeNode, quantProcessMode);
}

ge::Status ConvDTQuantProcessV2FusionPass::Run(ge::GraphPtr &graph, ge::CustomPassContext &passContext)
{
    OPS_LOG_I(kLogTag, "ConvDTQuantProcessV2FusionPass Run enter.");
    if (graph == nullptr) {
        OPS_LOG_E(kLogTag, "Graph is null.");
        return ge::FAILED;
    }
    for (const auto &cubeNode : graph->GetDirectNode()) {
        if (NodeTypeName(cubeNode) != "Conv2DTranspose") {
            continue;
        }
        const auto quantPeer = cubeNode.GetInDataNodesAndPortIndexs(kCubeFmapPort);
        if (quantPeer.first == nullptr || NodeTypeName(*quantPeer.first) != "AscendQuant") {
            continue;
        }
        ge::GNodePtr dequantNode = nullptr;
        for (const auto &consumer : cubeNode.GetOutDataNodesAndPortIndexs(0)) {
            if (consumer.first == nullptr || consumer.second != kDequantXPort) {
                continue;
            }
            if (NodeTypeName(*consumer.first) == "AscendDequant") {
                dequantNode = consumer.first;
                break;
            }
        }
        if (dequantNode == nullptr) {
            continue;
        }
        OPS_LOG_I(kLogTag, "Match ConvDT quant pattern, cube node[%s].", NodeTypeName(cubeNode).c_str());
        const auto quantNode = std::make_shared<ge::GNode>(*quantPeer.first);
        const auto cubePtr = std::make_shared<ge::GNode>(cubeNode);
        std::vector<ge::GNodePtr> fusionNodes;
        const ge::Status ret = OptimizeMainProc(graph, quantNode, dequantNode, cubePtr, fusionNodes);
        if (ret != ge::SUCCESS) {
            OPS_LOG_E(kLogTag, "OptimizeMainProc failed for ConvDT node[%s].", NodeTypeName(cubeNode).c_str());
            return ret;
        }
        OPS_LOG_I(kLogTag, "OptimizeMainProc success for ConvDT node[%s], new nodes size %zu.",
                  NodeTypeName(cubeNode).c_str(), fusionNodes.size());
        if (std::getenv("ST_MARK") != nullptr) {
            int64_t marker = 2;
            (void)cubeNode.SetAttr(ge::AscendString("_quant_process_v2_marker"), marker);
        }
    }
    return ge::SUCCESS;
}

namespace {
ge::Status RunConvDTQuantProcessV2(ge::GraphPtr &graph, ge::CustomPassContext &passContext)
{
    ConvDTQuantProcessV2FusionPass pass;
    return pass.Run(graph, passContext);
}
const ge::PassReceiver g_convDTQuantProcessV2 = ge::PassRegistrationData("ConvDTQuantProcessV2FusionPass")
                                                    .CustomPassFn(RunConvDTQuantProcessV2)
                                                    .Stage(ge::CustomPassStage::kAfterInferShape);
}
} // namespace nn
} // namespace ops
