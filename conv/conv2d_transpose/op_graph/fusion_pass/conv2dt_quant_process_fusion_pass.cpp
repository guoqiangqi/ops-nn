/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "conv2dt_quant_process_fusion_pass.h"

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "conv/common/op_host/conv_npu_arch_resolver.h"
#include "error_util.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace ops {
namespace {
constexpr const char* kPassName = "Conv2DTQuantProcessFusionPass";
constexpr const char* kConv2DT = "Conv2DTranspose";
constexpr const char* kConvTranspose = "ConvTranspose";
constexpr const char* kCinCoutReverse = "quant_cin_cout_reverse";
constexpr int32_t kCubeXInputPort = 1;
constexpr int32_t kDequantXInputPort = 0;
constexpr int32_t kOutputPort = 0;
const std::map<std::string, NpuArch> kSupportSocList = {{"Ascend950", NpuArch::DAV_3510},
                                                        {"Ascend350", NpuArch::DAV_3510}};

bool IsFuseSoc()
{
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] Fuse SoC platform info unavailable.");
        return false;
    }
    std::string combineMode;
    (void)platformInfo.GetPlatformRes("SoCInfo", "cube_vector_combine", combineMode);
    OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] cube_vector_combine[%s].", combineMode.c_str());
    return conv_arch::IsCubeVectorFuseSoc(platformInfo);
}

std::string NodeName(const ge::GNodePtr& node)
{
    ge::AscendString name;
    return node != nullptr && node->GetName(name) == ge::GRAPH_SUCCESS && name.GetString() != nullptr ?
               name.GetString() :
               "<none>";
}

std::string NodeType(const ge::GNodePtr& node)
{
    ge::AscendString type;
    return node != nullptr && node->GetType(type) == ge::GRAPH_SUCCESS && type.GetString() != nullptr ?
               type.GetString() :
               "<none>";
}

bool HasType(const ge::GNodePtr& node, const ge::AscendString& type)
{
    ge::AscendString nodeType;
    return node != nullptr && node->GetType(nodeType) == ge::GRAPH_SUCCESS && nodeType == type;
}

ge::GNodePtr GetDequantConsumer(const ge::GNode& cube, const std::string& cubeName)
{
    for (const auto& consumer : cube.GetOutDataNodesAndPortIndexs(kOutputPort)) {
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] node[%s] output consumer[%s] type[%s] input port[%d].",
                  cubeName.c_str(), NodeName(consumer.first).c_str(), NodeType(consumer.first).c_str(),
                  consumer.second);
        if (consumer.second == kDequantXInputPort && HasType(consumer.first, ASCEND_DEQUANT)) {
            return consumer.first;
        }
    }
    return nullptr;
}
} // namespace

ge::Status Conv2DTQuantProcessFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    (void)passContext;
    OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] pass invoked.");
    if (graph == nullptr || !graph->IsValid()) {
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] skip: graph is null or invalid.");
        return ge::GRAPH_NOT_CHANGED;
    }
    if (!CheckSoc()) {
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] skip: SoC check failed.");
        return ge::GRAPH_NOT_CHANGED;
    }

    bool changed = false;
    size_t matchedTypeCount = 0;
    size_t matchedQuantCount = 0;
    size_t matchedChainCount = 0;
    const auto nodes = graph->GetAllNodes();
    OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] scanning %zu graph nodes.", nodes.size());
    for (const auto& cube : nodes) {
        auto cubeNode = std::make_shared<ge::GNode>(cube);
        ge::AscendString name;
        ge::AscendString type;
        (void)cube.GetName(name);
        (void)cube.GetType(type);
        const std::string nodeName = name.GetString() == nullptr ? "" : name.GetString();
        const std::string nodeType = type.GetString() == nullptr ? "" : type.GetString();
        if (nodeName.find("conv") != std::string::npos || nodeType.find("Conv") != std::string::npos ||
            nodeType == kConvTranspose) {
            OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] candidate node[%s] type[%s], expected[%s].",
                      nodeName.c_str(), nodeType.c_str(), kConv2DT);
        }
        if (!HasType(cubeNode, kConv2DT)) {
            continue;
        }
        ++matchedTypeCount;
        const auto quantInput = cube.GetInDataNodesAndPortIndexs(kCubeXInputPort);
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] node[%s] x input[%d] source[%s] type[%s] output port[%d].",
                  nodeName.c_str(), kCubeXInputPort, NodeName(quantInput.first).c_str(),
                  NodeType(quantInput.first).c_str(), quantInput.second);
        if (quantInput.second != kOutputPort || !HasType(quantInput.first, ASCEND_QUANT)) {
            OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] skip node[%s]: x input[%d] is not AscendQuant.",
                      nodeName.c_str(), kCubeXInputPort);
            continue;
        }
        ++matchedQuantCount;
        const auto dequantNode = GetDequantConsumer(cube, nodeName);
        if (dequantNode == nullptr) {
            OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] skip node[%s]: output has no AscendDequant consumer.",
                      nodeName.c_str());
            continue;
        }
        ++matchedChainCount;
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] matched quant chain at node[%s].", nodeName.c_str());
        std::vector<ge::GNodePtr> fusionNodes;
        std::vector<ge::GNodePtr> nodesToRemove;
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] entering OptimizeMainProc for node[%s].",
                  nodeName.c_str());
        if (OptimizeMainProc(graph, quantInput.first, dequantNode, cubeNode, fusionNodes, nodesToRemove) !=
            ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Quant process failed for Conv2DTranspose.");
            return ge::FAILED;
        }
        OPS_LOG_I(kPassName,
                  "[OPS_NN_CONV2DT_QUANT_PROCESS] OptimizeMainProc succeeded for node[%s], fusion nodes[%zu], nodes to "
                  "remove[%zu].",
                  nodeName.c_str(), fusionNodes.size(), nodesToRemove.size());
        for (const auto& node : nodesToRemove) {
            if (node == nullptr || graph->RemoveNode(*node) != ge::GRAPH_SUCCESS) {
                OPS_LOG_E(kPassName, "Remove quant process node failed for Conv2DTranspose.");
                return ge::FAILED;
            }
        }
        if (!fusionNodes.empty()) {
            OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] optimized Conv2DTranspose quant chain.");
        }
        changed = changed || !fusionNodes.empty();
    }
    OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] summary: type[%zu], quant[%zu], chain[%zu], changed[%d].",
              matchedTypeCount, matchedQuantCount, matchedChainCount, static_cast<int32_t>(changed));
    return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

ge::Status Conv2DTQuantProcessFusionPass::GetQuantProcessMode(const ge::GNodePtr& quantNode,
                                                              const ge::GNodePtr& cubeNode,
                                                              QuantProcessMode& quantProcessMode)
{
    (void)quantNode;
    (void)cubeNode;
    quantProcessMode = QuantProcessMode::BIAS_OPTIMIZE;
    return ge::SUCCESS;
}

void Conv2DTQuantProcessFusionPass::SetCinCoutReverse(const ge::GNodePtr& node)
{
    bool reverse = true;
    if (node == nullptr || node->SetAttr(kCinCoutReverse, reverse) != ge::GRAPH_SUCCESS) {
        OPS_LOG_W(kPassName, "Set quant_cin_cout_reverse failed.");
    }
}

bool Conv2DTQuantProcessFusionPass::CheckSoc() const
{
    NpuArch npuArch = NpuArch::DAV_RESV;
    if (Ops::NN::Conv::ConvFusionUtils::ConvFusionUtilsPass::CheckSocList(kSupportSocList, npuArch)) {
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] short SoC accepted with NpuArch[%u].",
                  static_cast<uint32_t>(npuArch));
        return true;
    }

    if (IsFuseSoc()) {
        OPS_LOG_I(kPassName, "[OPS_NN_CONV2DT_QUANT_PROCESS] Fuse SoC accepted.");
        return true;
    }
    OPS_LOG_D(kPassName, "Current SoC does not support this pass.");
    return false;
}

#if GE_COMPILER_VERSION_NUM >= 90300000U
REG_FUSION_PASS(Conv2DTQuantProcessFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);
#endif
} // namespace ops
