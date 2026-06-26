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
#include "log/log.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "weight_quant_batch_matmul_v2_transpose_fusion_pass.h"

using namespace ge;
using namespace fe;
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
static const char* kFusedOpTypeNZ = "WeightQuantBatchMatmulV2TransposeNZFusionPass";

constexpr int64_t kX = 0, kWeight = 1, kAntiQuantScale = 2, kAntiQuantOffset = 3;
constexpr int64_t kQuantScale = 4, kQuantOffset = 5, kBias = 6;

static GNodePtr In(const GNode& n, int64_t i)
{
    return n.GetInDataNodesAndPortIndexs(i).first;
}

static bool IsTrans(const AscendString& t)
{
    return t == "Transpose" || t == "TransposeD";
}

static bool LegalDtype(DataType d, const std::vector<DataType>& l)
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
    if (!UpDesc(n, 0, d)) {
        return false;
    }
    auto s = d.GetShape();
    if (s.GetDimNum() != 2) {
        return false;
    }
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        if (s.GetDim(i) < 0) {
            return false;
        }
    }
    return s.GetDim(0) == 1 || s.GetDim(1) == 1;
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
        if (IsSimpleReshape(*x)) {
            return true;
        }
        return IsReshapeValid(*x);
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

static bool RemoveNodeAndRelink(
    const GraphPtr& graph, const GNodePtr& nodeToRemove, GNode& targetNode, int64_t targetInputIdx)
{
    OP_LOGD(kFusedOpType, "Removing node and relinking to input %ld of target node", targetInputIdx);
    if (!RemovePackGatherShapeChain(graph, nodeToRemove)) {
        return false;
    }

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

static Status ProcessSingleNodeFusion(const GraphPtr& graph, GNode& n, const Graph& orig)
{
    // Handle x transpose
    auto xTrans = In(n, kX);
    AscendString xType;
    bool hasXTranspose = xTrans && xTrans->GetType(xType) == GRAPH_SUCCESS && IsTrans(xType);

    if (hasXTranspose) {
        // Check transpose_x is not already true
        bool txVal = false;
        n.GetAttr("transpose_x", txVal);
        if (txVal) {
            OP_LOGD(kFusedOpType, "transpose_x is already true, skip x transpose fusion");
        } else {
            if (!RemoveNodeAndRelink(graph, xTrans, n, kX)) {
                OP_LOGW(kFusedOpType, "Failed to remove x transpose node and relink");
                return FAILED;
            }
            if (!FlipTransposeAttr(n, "transpose_x")) {
                return FAILED;
            }
            OP_LOGD(kFusedOpType, "Successfully removed x transpose node");
        }
    }

    // Handle weight transpose
    auto wTrans = In(n, kWeight);
    AscendString wType;
    bool hasWeightTranspose = wTrans && wTrans->GetType(wType) == GRAPH_SUCCESS && IsTrans(wType);

    if (hasWeightTranspose) {
        // Check transpose_weight is not already true
        bool twVal = false;
        n.GetAttr("transpose_weight", twVal);
        if (twVal) {
            OP_LOGD(kFusedOpType, "transpose_weight is already true, skip weight transpose fusion");
        } else {
            // Remove weight transpose
            if (!RemoveNodeAndRelink(graph, wTrans, n, kWeight)) {
                OP_LOGW(kFusedOpType, "Failed to remove weight transpose node and relink");
                return FAILED;
            }
            OP_LOGD(kFusedOpType, "Successfully removed weight transpose node");

            // Handle anti-quant scale transpose/reshape
            auto scaleNode = In(n, kAntiQuantScale);
            AscendString scaleType;
            bool hasScaleTranspose =
                scaleNode && scaleNode->GetType(scaleType) == GRAPH_SUCCESS && IsTrans(scaleType);
            bool hasScaleReshape =
                scaleNode && scaleNode->GetType(scaleType) == GRAPH_SUCCESS && scaleType == "Reshape" &&
                CheckScaleOffsetOk(n, kAntiQuantScale);

            if (hasScaleTranspose || hasScaleReshape) {
                if (!RemoveNodeAndRelink(graph, scaleNode, n, kAntiQuantScale)) {
                    OP_LOGW(kFusedOpType, "Failed to remove anti-quant scale transpose/reshape node");
                    return FAILED;
                }
                OP_LOGD(kFusedOpType, "Successfully removed anti-quant scale transpose/reshape node");
            }

            // Handle anti-quant offset transpose/reshape
            auto offsetNode = In(n, kAntiQuantOffset);
            AscendString offsetType;
            bool hasOffsetTranspose =
                offsetNode && offsetNode->GetType(offsetType) == GRAPH_SUCCESS && IsTrans(offsetType);
            bool hasOffsetReshape =
                offsetNode && offsetNode->GetType(offsetType) == GRAPH_SUCCESS && offsetType == "Reshape" &&
                CheckScaleOffsetOk(n, kAntiQuantOffset);

            if (hasOffsetTranspose || hasOffsetReshape) {
                if (!RemoveNodeAndRelink(graph, offsetNode, n, kAntiQuantOffset)) {
                    OP_LOGW(kFusedOpType, "Failed to remove anti-quant offset transpose/reshape node");
                    return FAILED;
                }
                OP_LOGD(kFusedOpType, "Successfully removed anti-quant offset transpose/reshape node");
            }

            // Flip transpose_weight attribute
            if (!FlipTransposeAttr(n, "transpose_weight")) {
                return FAILED;
            }
        }
    }

    return SUCCESS;
}

bool WeightQuantBatchMatmulV2TransposeFusionPass::CheckPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGW(kFusedOpType, "Get platform info failed");
        return false;
    }

    bool supportL0c2out = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                          platformInfo.ai_core_intrinsic_dtype_map.end();
    if (!supportL0c2out) {
        OP_LOGD(kFusedOpType, "The pattern needs l0c2out support");
        return false;
    }

    return true;
}

bool WeightQuantBatchMatmulV2TransposeNZFusionPass::CheckPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGW(kFusedOpTypeNZ, "Get platform info failed");
        return false;
    }

    bool supportL0c2out = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_fix_pipe_l0c2out") !=
                          platformInfo.ai_core_intrinsic_dtype_map.end();
    if (supportL0c2out) {
        OP_LOGD(kFusedOpTypeNZ, "The NZ pattern does not need l0c2out support");
        return false;
    }

    return true;
}

Status WeightQuantBatchMatmulV2TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    if(!IsTargetVersion()){
        return GRAPH_NOT_CHANGED;
    }
    OP_LOGD(kFusedOpType, "Enter WeightQuantBatchMatmulV2TransposeFusionPass");

    if (!CheckPlatform()) {
        OP_LOGD(kFusedOpType, "Platform check failed, skip fusion");
        return SUCCESS;
    }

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
        auto status = ProcessSingleNodeFusion(graph, n, orig);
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
REG_FUSION_PASS(WeightQuantBatchMatmulV2TransposeNZFusionPass).Stage(IsTargetVersion() ? CustomPassStage::kCompatibleInherited : CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
