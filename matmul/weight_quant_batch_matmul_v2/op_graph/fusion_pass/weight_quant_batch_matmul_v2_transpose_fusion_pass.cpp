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
 *        x        weight   antiquant_scale  antiquant_offset
 *        |          |          |               |
 *    transpose  transpose  transpose/       transpose/
 *        |          |      reshape          reshape
 *        |          |          |               |
 *        +----------+----------+---------------+
 *                   |
 *          WeightQuantBatchMatmulV2
 *                   |
 *                  out
 *
 *            -------->
 *
 *        x        weight   antiquant_scale  antiquant_offset
 *        |          |          |               |
 *        +----------+----------+---------------+
 *                   |
 *          WeightQuantBatchMatmulV2
 *        (flip transpose_x / transpose_weight)
 *                   |
 *                  out
 *
 */

#include <array>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "log/log.h"
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "platform/platform_info.h"
#include "weight_quant_batch_matmul_v2_transpose_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

static const char* kFusedOpType = "WeightQuantBatchMatmulV2TransposeFusionPass";
static const char* kFusedOpTypeNZ = "WeightQuantBatchMatmulV2TransposeNZFusionPass";

constexpr int64_t kX = 0;
constexpr int64_t kWeight = 1;
constexpr int64_t kAntiQuantScale = 2;
constexpr int64_t kAntiQuantOffset = 3;
constexpr int64_t kMatMulDimNum = 2;

bool WeightQuantBatchMatmulV2TransposeFusionPass::IsTargetVersion()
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

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckPlatForm()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGW(kFusedOpType, "Fail to get platform info");
        return false;
    }
    bool supportL0c2out = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                          platformInfo.ai_core_intrinsic_dtype_map.end();
    if (!supportL0c2out) {
        OP_LOGW(kFusedOpType, "The pattern need support l0c2out");
        return false;
    }
    return true;
}

bool WeightQuantBatchMatmulV2TransposeNZFusionPass::CheckPlatForm()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGW(kFusedOpTypeNZ, "Fail to get platform info");
        return false;
    }
    bool supportL0c2out = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                          platformInfo.ai_core_intrinsic_dtype_map.end();
    if (supportL0c2out) {
        OP_LOGW(kFusedOpTypeNZ, "The pattern need not support l0c2out");
        return false;
    }
    return true;
}

static GNodePtr GetInputNode(const GNode& n, int64_t i)
{
    return n.GetInDataNodesAndPortIndexs(i).first;
}

static bool IsTrans(const AscendString& nodeType)
{
    return nodeType == "Transpose" || nodeType == "TransposeD";
}

static bool UpDesc(const GNode& n, int64_t i, TensorDesc& desc)
{
    auto p = n.GetInDataNodesAndPortIndexs(i);
    return p.first && p.first->GetOutputDesc(p.second, desc) == GRAPH_SUCCESS;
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
    if (inShape.GetDimNum() != kMatMulDimNum || outShape.GetDimNum() != kMatMulDimNum) {
        return false;
    }
    return inShape.GetDim(0) == 1 || inShape.GetDim(1) == 1;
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
    auto xShape = xDesc.GetOriginShape();
    if (xShape.GetDimNum() != 2) {
        OP_LOGD(kFusedOpType, "Input x shape must be 2D, got %zu", xShape.GetDimNum());
        return false;
    }

    TensorDesc wDesc;
    if (n.GetInputDesc(kWeight, wDesc) != GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get weight input desc for shape check");
        return false;
    }
    auto wShape = wDesc.GetOriginShape();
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
    auto xNode = GetInputNode(n, kX);
    AscendString xType;
    bool hasXTranspose = xNode && xNode->GetType(xType) == GRAPH_SUCCESS && IsTrans(xType);

    auto wNode = GetInputNode(n, kWeight);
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
    if (GraphFuseInspectorUtils::ReportFuse == nullptr) {
        return;
    }
    if (GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {nodeWqbmmv2}, passContext) != SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to report fusion result.");
    }
}

static bool IsSameNode(const GNodePtr& a, const GNodePtr& b)
{
    if (a == b) {
        return true;
    }
    if (!a || !b) {
        return false;
    }
    AscendString nameA, nameB;
    if (a->GetName(nameA) != GRAPH_SUCCESS || b->GetName(nameB) != GRAPH_SUCCESS) {
        return false;
    }
    return nameA == nameB;
}

static void AddNodeToRemove(std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove,
    const GNodePtr& node)
{
    if (node == nullptr) {
        return;
    }
    for (const auto& existing : nodesToRemove) {
        if (IsSameNode(existing, node)) {
            return;
        }
    }
    nodesToRemove.emplace_back(node);
    nodesBeforeFuse.emplace_back(*node);
}

static Status FuseXTranspose(const GNode& n,
    std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    auto xTrans = GetInputNode(n, kX);
    AscendString xType;
    bool hasXTranspose = xTrans && xTrans->GetType(xType) == GRAPH_SUCCESS && IsTrans(xType);
    if (!hasXTranspose) {
        return SUCCESS;
    }

    AddNodeToRemove(nodesBeforeFuse, nodesToRemove, xTrans);
    OP_LOGD(kFusedOpType, "Detected x transpose node for fusion");
    return SUCCESS;
}

static Status FuseScaleOffsetTranspose(const GNode& n, int64_t idx,
    std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    auto node = GetInputNode(n, idx);
    if (!node) {
        if (idx == kAntiQuantScale) {
            OP_LOGW(kFusedOpType, "anti-quant scale node is null, abort fusion");
            return GRAPH_NOT_CHANGED;
        }
        return SUCCESS;
    }
    AscendString t;
    if (node->GetType(t) != GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "failed to get type of anti-quant scale/offset node, abort fusion");
        return GRAPH_NOT_CHANGED;
    }
    if (IsTrans(t)) {
        AddNodeToRemove(nodesBeforeFuse, nodesToRemove, node);
        OP_LOGD(kFusedOpType, "Detected anti-quant scale/offset transpose node for fusion");
        return SUCCESS;
    }
    if (t == "Reshape") {
        if (!IsSimpleReshape(*node)) {
            OP_LOGW(kFusedOpType, "anti-quant scale/offset reshape is not simple, abort fusion");
            return GRAPH_NOT_CHANGED;
        }
        AddNodeToRemove(nodesBeforeFuse, nodesToRemove, node);
        OP_LOGD(kFusedOpType, "Detected anti-quant scale/offset reshape node for fusion");
        return SUCCESS;
    }
    return SUCCESS;
}

static Status FuseWeightTranspose(const GNode& n,
    std::vector<GNode>& nodesBeforeFuse, std::vector<GNodePtr>& nodesToRemove)
{
    auto wTrans = GetInputNode(n, kWeight);
    AscendString wType;
    bool hasWeightTranspose = wTrans && wTrans->GetType(wType) == GRAPH_SUCCESS && IsTrans(wType);
    if (!hasWeightTranspose) {
        return SUCCESS;
    }

    AddNodeToRemove(nodesBeforeFuse, nodesToRemove, wTrans);
    OP_LOGD(kFusedOpType, "Detected weight transpose node for fusion");

    auto status = FuseScaleOffsetTranspose(n, kAntiQuantScale, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }
    status = FuseScaleOffsetTranspose(n, kAntiQuantOffset, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }

    return SUCCESS;
}

struct TransNodeMapping {
    GNodePtr transNode;
    GNodePtr srcNode;
    int64_t srcPort;
    TensorDesc srcDesc;
    std::vector<int64_t> targetPorts;
};

static Status BuildTransNodeMappings(const GNode& n,
    const std::vector<GNodePtr>& nodesToRemove, std::vector<TransNodeMapping>& mappings)
{
    constexpr std::array<int64_t, 4> inputPorts = {kX, kWeight, kAntiQuantScale, kAntiQuantOffset};
    for (const auto& transNode : nodesToRemove) {
        TransNodeMapping m;
        m.transNode = transNode;
        for (int64_t port : inputPorts) {
            if (IsSameNode(GetInputNode(n, port), transNode)) {
                m.targetPorts.push_back(port);
            }
        }
        if (m.targetPorts.empty()) {
            continue;
        }
        auto [srcNode, srcPort] = transNode->GetInDataNodesAndPortIndexs(0);
        if (!srcNode) {
            OP_LOGW(kFusedOpType, "Failed to get source node");
            return GRAPH_NOT_CHANGED;
        }
        m.srcNode = srcNode;
        m.srcPort = srcPort;
        if (srcNode->GetOutputDesc(srcPort, m.srcDesc) != GRAPH_SUCCESS) {
            OP_LOGW(kFusedOpType, "Failed to get source output desc");
            return GRAPH_NOT_CHANGED;
        }
        mappings.push_back(std::move(m));
    }
    return SUCCESS;
}

static Status UpdateAndRewireEdges(const GraphPtr& graph, GNode& n,
    const std::vector<TransNodeMapping>& mappings)
{
    for (const auto& m : mappings) {
        for (int64_t port : m.targetPorts) {
            if (n.UpdateInputDesc(port, m.srcDesc) != GRAPH_SUCCESS) {
                OP_LOGW(kFusedOpType, "Failed to update input desc for port %ld", port);
                return FAILED;
            }
            if (graph->RemoveEdge(*m.transNode, 0, n, port) != GRAPH_SUCCESS) {
                OP_LOGW(kFusedOpType, "Failed to remove edge from transpose to port %ld", port);
                return FAILED;
            }
            if (graph->AddDataEdge(*m.srcNode, m.srcPort, n, port) != GRAPH_SUCCESS) {
                OP_LOGW(kFusedOpType, "Failed to add edge to port %ld", port);
                return FAILED;
            }
        }
    }
    return SUCCESS;
}

static bool HasOtherConsumers(const GNodePtr& node)
{
    auto outputs = node->GetOutDataNodesAndPortIndexs(0);
    return outputs.size() > 1;
}

static Status RemoveFusedNodes(const GraphPtr& graph, const std::vector<GNodePtr>& nodesToRemove)
{
    std::vector<GNodePtr> orphanConstNodes;
    for (const auto& node : nodesToRemove) {
        if (HasOtherConsumers(node)) {
            OP_LOGW(kFusedOpType, "Node has other consumers, skip removal");
            continue;
        }
        auto orphans = CollectOrphanConstNodes(node);
        orphanConstNodes.insert(orphanConstNodes.end(), orphans.begin(), orphans.end());
        if (!DisconnectNodeInputs(graph, node)) {
            return FAILED;
        }
        if (graph->RemoveNode(*node) != GRAPH_SUCCESS) {
            OP_LOGW(kFusedOpType, "Failed to remove node");
            return FAILED;
        }
    }
    CleanupOrphanConstNodes(graph, orphanConstNodes);
    return SUCCESS;
}

static Status FlipTransposeAttrsForMappings(GNode& n, const std::vector<TransNodeMapping>& mappings)
{
    for (const auto& m : mappings) {
        for (int64_t port : m.targetPorts) {
            if (port == kX && !FlipTransposeAttr(n, "transpose_x")) {
                return GRAPH_NOT_CHANGED;
            }
            if (port == kWeight && !FlipTransposeAttr(n, "transpose_weight")) {
                return GRAPH_NOT_CHANGED;
            }
        }
    }
    return SUCCESS;
}

static Status CommitFusion(const GraphPtr& graph, GNode& n,
    const std::vector<GNode>& nodesBeforeFuse, const std::vector<GNodePtr>& nodesToRemove,
    CustomPassContext& passContext)
{
    std::vector<TransNodeMapping> mappings;
    auto status = BuildTransNodeMappings(n, nodesToRemove, mappings);
    if (status != SUCCESS) {
        return status;
    }
    status = UpdateAndRewireEdges(graph, n, mappings);
    if (status != SUCCESS) {
        return status;
    }
    ReportTransposeFusion(nodesBeforeFuse, n, passContext);
    status = RemoveFusedNodes(graph, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }
    return FlipTransposeAttrsForMappings(n, mappings);
}

static Status ProcessSingleNodeFusion(const GraphPtr& graph, GNode& n, CustomPassContext& passContext)
{
    std::vector<GNode> nodesBeforeFuse;
    std::vector<GNodePtr> nodesToRemove;
    nodesBeforeFuse.emplace_back(n);

    auto status = FuseXTranspose(n, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }

    status = FuseWeightTranspose(n, nodesBeforeFuse, nodesToRemove);
    if (status != SUCCESS) {
        return status;
    }

    if (nodesToRemove.empty()) {
        return GRAPH_NOT_CHANGED;
    }

    return CommitFusion(graph, n, nodesBeforeFuse, nodesToRemove, passContext);
}

Status WeightQuantBatchMatmulV2TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    if(!IsTargetVersion()){
        return GRAPH_NOT_CHANGED;
    }
    if (!CheckPlatForm()) {
        return GRAPH_NOT_CHANGED;
    }
    OP_LOGD(kFusedOpType, "Enter WeightQuantBatchMatmulV2TransposeFusionPass");

    std::vector<GNode> tg;
    for (auto& n : graph->GetDirectNode()) {
        if (IsTarget(n)) {
            tg.emplace_back(n);
        }
    }

    if (tg.empty()) {
        OP_LOGD(kFusedOpType, "No matched WeightQuantBatchMatmulV2 node found, exit fusion pass");
        return GRAPH_NOT_CHANGED;
    }

    OP_LOGD(kFusedOpType, "Found %zu WeightQuantBatchMatmulV2 nodes to fuse", tg.size());
    bool changed = false;
    for (auto& n : tg) {
        OP_LOGD(kFusedOpType, "Processing WeightQuantBatchMatmulV2 node");
        auto status = ProcessSingleNodeFusion(graph, n, passContext);
        if (status == SUCCESS) {
            changed = true;
            continue;
        }
        if (status != GRAPH_NOT_CHANGED) {
            return status;
        }
    }

    OP_LOGD(kFusedOpType, "WeightQuantBatchMatmulV2TransposeFusionPass completed successfully");
    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

} // namespace ops

#if GE_COMPILER_VERSION_NUM >= 90100000
using namespace ge;
using namespace fusion;
REG_FUSION_PASS(ops::WeightQuantBatchMatmulV2TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);
REG_FUSION_PASS(ops::WeightQuantBatchMatmulV2TransposeNZFusionPass).Stage(CustomPassStage::kCompatibleInherited);
#endif
