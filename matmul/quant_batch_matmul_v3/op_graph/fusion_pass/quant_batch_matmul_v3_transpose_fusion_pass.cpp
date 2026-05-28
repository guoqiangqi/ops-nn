/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_batch_matmul_v3_transpose_fusion_pass.h"

#include <algorithm>
#include <array>
#include <vector>

// #include "ge/fusion/pass/graph_fuse_inspector_utils.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"

using namespace ge;
using namespace ge::fusion;

namespace ops {
namespace {
constexpr char PASS_NAME[] = "QuantBatchMatmulV3TransposeFusionPass";
constexpr char LIMIT_PASS_NAME[] = "QuantBatchMatmulV3TransposeLimitFusionPass";
constexpr char OP_TYPE_QUANTBMMV3[] = "QuantBatchMatmulV3";
constexpr char OP_TYPE_TRANSPOSE[] = "Transpose";
constexpr char OP_TYPE_TRANSPOSED[] = "TransposeD";
constexpr char OP_TYPE_RESHAPE[] = "Reshape";
constexpr char OP_TYPE_BITCAST[] = "Bitcast";
constexpr char ASCEND_950[] = "Ascend950";

constexpr int X1_INDEX = 0;
constexpr int X2_INDEX = 1;
constexpr int X2_SCALE_INDEX = 2;
constexpr int X1_SCALE_INDEX = 5;
constexpr int MINI_SHAPE_LEN = 2;
constexpr int MX_SCALE_LEN = 3;
constexpr int INNER_SHAPE_LIMIT = 65535;
constexpr size_t LAST_FIRST_DIM_INDEX = 1;
constexpr size_t LAST_SECOND_DIM_INDEX = 2;

struct PlatformSupport {
    bool supportL12btBf16 = false;
    bool supportMmadS8S4 = false;
};

bool enableReshapeEqualTrans;
bool isDynamic;

bool IsType(const GNodePtr& node, const char* type)
{
    if (node == nullptr) {
        return false;
    }
    AscendString nodeType;
    return node->GetType(nodeType) == GRAPH_SUCCESS && nodeType == type;
}

bool IsTransposeType(const GNodePtr& node)
{
    return IsType(node, OP_TYPE_TRANSPOSE) || IsType(node, OP_TYPE_TRANSPOSED);
}

GNodePtr GetInputNode(const GNode& node, int64_t inputIndex, int64_t* outputIndex = nullptr)
{
    auto [nodeInput, inputPort] = node.GetInDataNodesAndPortIndexs(inputIndex);
    if (outputIndex != nullptr) {
        *outputIndex = inputPort;
    }
    return nodeInput;
}

bool IsLegalDataType(DataType dtype, const std::vector<DataType>& legalDtypes)
{
    return std::find(legalDtypes.begin(), legalDtypes.end(), dtype) != legalDtypes.end();
}

bool IsUnknownShape(const Shape& shape)
{
    const auto dims = shape.GetDims();
    return std::any_of(dims.begin(), dims.end(), [](const int64_t dim) {
        return dim == ge::UNKNOWN_DIM || dim == ge::UNKNOWN_DIM_NUM || dim < 0;
    });
}

PlatformSupport GetPlatformSupport()
{
    PlatformSupport platformSupport;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to get platform info.");
        return platformSupport;
    }

    enableReshapeEqualTrans = platformInfo.str_info.short_soc_version != ASCEND_950;

    auto l12btIter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    if (l12btIter != platformInfo.ai_core_intrinsic_dtype_map.end()) {
        platformSupport.supportL12btBf16 = std::find(l12btIter->second.begin(), l12btIter->second.end(), "bf16") !=
                                           l12btIter->second.end();
    }
    auto mmadIter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_mmad");
    if (mmadIter != platformInfo.ai_core_intrinsic_dtype_map.end()) {
        platformSupport.supportMmadS8S4 = std::find(mmadIter->second.begin(), mmadIter->second.end(), "s8s4") !=
                                          mmadIter->second.end();
    }
    return platformSupport;
}

bool CheckNodeDtype(const GNode& nodeQuantBmmv3)
{
    static const std::vector<DataType> legalInputDtypes = {
        DT_INT8, DT_INT4, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2, DT_HIFLOAT8, DT_FLOAT4_E2M1};
    static const std::vector<DataType> legalOutDtypes = {DT_INT8, DT_FLOAT16, DT_BF16, DT_INT32, DT_FLOAT};

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    if (nodeQuantBmmv3.GetInputDesc(X1_INDEX, x1Desc) != GRAPH_SUCCESS ||
        nodeQuantBmmv3.GetInputDesc(X2_INDEX, x2Desc) != GRAPH_SUCCESS ||
        nodeQuantBmmv3.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to get QuantBatchMatmulV3 input or output desc.");
        return false;
    }
    if (!IsLegalDataType(x1Desc.GetDataType(), legalInputDtypes)) {
        OP_LOGW(PASS_NAME, "X1 dtype does not support QuantBatchMatmulV3 transpose fusion.");
        return false;
    }
    if (!IsLegalDataType(x2Desc.GetDataType(), legalInputDtypes)) {
        OP_LOGW(PASS_NAME, "X2 dtype does not support QuantBatchMatmulV3 transpose fusion.");
        return false;
    }
    if (!IsLegalDataType(outputDesc.GetDataType(), legalOutDtypes)) {
        OP_LOGW(PASS_NAME, "Output dtype does not support QuantBatchMatmulV3 transpose fusion.");
        return false;
    }
    return true;
}

bool CheckNodeShape(const GNode& nodeQuantBmmv3)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    if (nodeQuantBmmv3.GetInputDesc(X1_INDEX, x1Desc) != GRAPH_SUCCESS ||
        nodeQuantBmmv3.GetInputDesc(X2_INDEX, x2Desc) != GRAPH_SUCCESS) {
        return false;
    }
    return x1Desc.GetOriginShape().GetDimNum() >= MINI_SHAPE_LEN &&
           x2Desc.GetOriginShape().GetDimNum() >= MINI_SHAPE_LEN;
}

bool IsDynamicNode(const GNode& nodeQuantBmmv3)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    if (nodeQuantBmmv3.GetInputDesc(X1_INDEX, x1Desc) != GRAPH_SUCCESS ||
        nodeQuantBmmv3.GetInputDesc(X2_INDEX, x2Desc) != GRAPH_SUCCESS) {
        return false;
    }

    const bool nodeIsDynamic = IsUnknownShape(x1Desc.GetShape()) || IsUnknownShape(x2Desc.GetShape());
    OP_LOGD(PASS_NAME, "isDynamic %d", nodeIsDynamic);
    return nodeIsDynamic;
}

bool IsReshapeTrans(const TensorDesc& inputDesc, const GNodePtr& nodePerInput)
{
    if (!IsType(nodePerInput, OP_TYPE_RESHAPE)) {
        return false;
    }
    if (isDynamic) {
        return true;
    }

    auto shape = inputDesc.GetShape();
    if (shape.GetDimNum() < MINI_SHAPE_LEN) {
        return false;
    }

    TensorDesc reshapeInputDesc;
    TensorDesc reshapeOutputDesc;
    if (nodePerInput->GetInputDesc(0, reshapeInputDesc) != GRAPH_SUCCESS ||
        nodePerInput->GetOutputDesc(0, reshapeOutputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    auto shapeInput = reshapeInputDesc.GetShape();
    auto shapeOut = reshapeOutputDesc.GetShape();
    if (inputDesc.GetDataType() == DT_FLOAT8_E8M0 && shapeInput.GetDimNum() == MX_SCALE_LEN &&
        shapeOut.GetDimNum() == MX_SCALE_LEN && shapeInput.GetDim(0) == shapeOut.GetDim(1) &&
        shapeInput.GetDim(1) == shapeOut.GetDim(0) &&
        (shapeInput.GetDim(0) == 1 || shapeInput.GetDim(1) == 1)) {
        return true;
    }

    return shape.GetDim(shape.GetDimNum() - LAST_FIRST_DIM_INDEX) == 1 ||
           shape.GetDim(shape.GetDimNum() - LAST_SECOND_DIM_INDEX) == 1;
}

bool IsNodeEqualTrans(const TensorDesc& inputDesc, const GNodePtr& nodePerInput)
{
    if (IsTransposeType(nodePerInput)) {
        return true;
    }
    return enableReshapeEqualTrans && IsReshapeTrans(inputDesc, nodePerInput);
}

GNodePtr GetInputBeforeBitcast(const GNode& node, int64_t inputIndex, bool isBitcastPattern)
{
    auto nodeBeforeInput = GetInputNode(node, inputIndex);
    if (isBitcastPattern && IsType(nodeBeforeInput, OP_TYPE_BITCAST)) {
        return GetInputNode(*nodeBeforeInput, 0);
    }
    return nodeBeforeInput;
}

bool IsBitcastPattern(const GNode& nodeQuantBmmv3)
{
    static const std::array<int64_t, 4> indicesToCheck = {X1_INDEX, X2_INDEX, X1_SCALE_INDEX, X2_SCALE_INDEX};
    for (auto index : indicesToCheck) {
        auto nodeBeforeInput = GetInputNode(nodeQuantBmmv3, index);
        if (!IsType(nodeBeforeInput, OP_TYPE_BITCAST)) {
            continue;
        }
        auto nodeBefore = GetInputNode(*nodeBeforeInput, 0);
        if (index == X1_SCALE_INDEX || index == X2_SCALE_INDEX) {
            TensorDesc inputDesc;
            if (nodeQuantBmmv3.GetInputDesc(index, inputDesc) == GRAPH_SUCCESS &&
                IsNodeEqualTrans(inputDesc, nodeBefore)) {
                return true;
            }
        } else if (IsTransposeType(nodeBefore)) {
            return true;
        }
    }
    return false;
}

bool CheckQuantBatchMatmulV3(const GNode& nodeQuantBmmv3)
{
    AscendString nodeType;
    return nodeQuantBmmv3.GetType(nodeType) == GRAPH_SUCCESS && nodeType == OP_TYPE_QUANTBMMV3;
}

bool CheckTranspose(const GNode& nodeQuantBmmv3, bool isBitcastPattern)
{
    auto nodeX1 = GetInputBeforeBitcast(nodeQuantBmmv3, X1_INDEX, isBitcastPattern);
    auto nodeX2 = GetInputBeforeBitcast(nodeQuantBmmv3, X2_INDEX, isBitcastPattern);
    if (nodeX1 == nullptr || nodeX2 == nullptr) {
        return false;
    }
    return IsTransposeType(nodeX1) || IsTransposeType(nodeX2);
}

bool GetIntrinsicsLimit(const GNode& nodeQuantBmmv3, const PlatformSupport& platformSupport, bool limitPass,
    bool& isDelTransx1, bool& isDelTransx2)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    if (nodeQuantBmmv3.GetInputDesc(X1_INDEX, x1Desc) != GRAPH_SUCCESS ||
        nodeQuantBmmv3.GetInputDesc(X2_INDEX, x2Desc) != GRAPH_SUCCESS) {
        return false;
    }
    auto x1Shape = x1Desc.GetOriginShape();
    auto x2Shape = x2Desc.GetOriginShape();
    if (x1Shape.GetDimNum() < MINI_SHAPE_LEN || x2Shape.GetDimNum() < MINI_SHAPE_LEN) {
        return false;
    }

    const auto x1Inner = x1Shape.GetDim(x1Shape.GetDimNum() - LAST_FIRST_DIM_INDEX);
    const auto x1Outer = x1Shape.GetDim(x1Shape.GetDimNum() - LAST_SECOND_DIM_INDEX);
    const auto x2Inner = x2Shape.GetDim(x2Shape.GetDimNum() - LAST_FIRST_DIM_INDEX);
    const auto x2Outer = x2Shape.GetDim(x2Shape.GetDimNum() - LAST_SECOND_DIM_INDEX);
    if (limitPass) {
        if (platformSupport.supportL12btBf16) {
            return true;
        }
        isDelTransx1 = x1Outer > 0 && x1Outer <= INNER_SHAPE_LIMIT && x1Inner > INNER_SHAPE_LIMIT;
        isDelTransx2 = x2Outer > 0 && x2Outer <= INNER_SHAPE_LIMIT && x2Inner > INNER_SHAPE_LIMIT;
        return true;
    }

    isDelTransx1 = x1Outer <= INNER_SHAPE_LIMIT || platformSupport.supportL12btBf16;
    isDelTransx2 = x2Outer <= INNER_SHAPE_LIMIT || platformSupport.supportL12btBf16 ||
                   x2Desc.GetFormat() == FORMAT_FRACTAL_NZ;
    return true;
}

void GetTransposeNode(const GNode& nodeQuantBmmv3, bool isBitcastPattern, bool isDelTransx1, bool isDelTransx2,
    GNodePtr& nodeTransX1, GNodePtr& nodeTransX2)
{
    auto nodeX1 = GetInputBeforeBitcast(nodeQuantBmmv3, X1_INDEX, isBitcastPattern);
    auto nodeX2 = GetInputBeforeBitcast(nodeQuantBmmv3, X2_INDEX, isBitcastPattern);
    if (isDelTransx1 && IsTransposeType(nodeX1)) {
        nodeTransX1 = nodeX1;
    }
    if (isDelTransx2 && IsTransposeType(nodeX2)) {
        nodeTransX2 = nodeX2;
    }
}

bool GetScaleTransNode(const GNode& nodeQuantBmmv3, const GNodePtr& nodeTransX1, const GNodePtr& nodeTransX2,
    bool isBitcastPattern, GNodePtr& nodeTransX1Scale, GNodePtr& nodeTransX2Scale)
{
    if (nodeTransX1 == nullptr && nodeTransX2 == nullptr) {
        return true;
    }

    auto nodeX1Scale = GetInputBeforeBitcast(nodeQuantBmmv3, X1_SCALE_INDEX, isBitcastPattern);
    auto nodeX2Scale = GetInputBeforeBitcast(nodeQuantBmmv3, X2_SCALE_INDEX, isBitcastPattern);

    TensorDesc x1ScaleDesc;
    if (nodeTransX1 != nullptr && nodeX1Scale != nullptr &&
        nodeQuantBmmv3.GetInputDesc(X1_SCALE_INDEX, x1ScaleDesc) == GRAPH_SUCCESS &&
        IsNodeEqualTrans(x1ScaleDesc, nodeX1Scale)) {
        nodeTransX1Scale = nodeX1Scale;
    }

    TensorDesc x2ScaleDesc;
    if (nodeTransX2 != nullptr && nodeX2Scale != nullptr &&
        nodeQuantBmmv3.GetInputDesc(X2_SCALE_INDEX, x2ScaleDesc) == GRAPH_SUCCESS &&
        IsNodeEqualTrans(x2ScaleDesc, nodeX2Scale)) {
        nodeTransX2Scale = nodeX2Scale;
    }
    return true;
}

bool RemoveNode(const GraphPtr& graph, const GNodePtr& node)
{
    if (node == nullptr || !node->GetOutDataNodesAndPortIndexs(0).empty()) {
        return true;
    }

    const auto inputSize = node->GetInputsSize();
    for (size_t i = 0; i < inputSize; ++i) {
        int64_t inputPort = 0;
        auto nodeInput = GetInputNode(*node, static_cast<int64_t>(i), &inputPort);
        if (nodeInput == nullptr) {
            continue;
        }
        if (graph->RemoveEdge(*nodeInput, inputPort, *node, i) != GRAPH_SUCCESS) {
            OP_LOGW(PASS_NAME, "Failed to remove input edge before removing transpose-like node.");
            return false;
        }
    }
    if (graph->RemoveNode(*node) != GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to remove unused transpose-like node.");
        return false;
    }
    return true;
}

bool RelinkNode(const GraphPtr& graph, GNode& nodeQuantBmmv3, const GNodePtr& nodeTrans, int64_t inputIndex,
    bool isBitcastPattern)
{
    if (nodeTrans == nullptr) {
        return true;
    }

    int64_t dataOutputIndex = 0;
    auto nodeBeforeInput = GetInputNode(*nodeTrans, 0, &dataOutputIndex);
    if (nodeBeforeInput == nullptr) {
        OP_LOGW(PASS_NAME, "Failed to get input node of transpose-like node.");
        return false;
    }

    TensorDesc inputDesc;
    if (nodeBeforeInput->GetOutputDesc(dataOutputIndex, inputDesc) != GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to get source output desc.");
        return false;
    }

    auto nodeBeforeQuant = GetInputNode(nodeQuantBmmv3, inputIndex);
    const bool relinkToBitcast = isBitcastPattern && IsType(nodeBeforeQuant, OP_TYPE_BITCAST);
    auto& nodeAfterRelink = relinkToBitcast ? *nodeBeforeQuant : nodeQuantBmmv3;
    const int64_t inputIndexAfterRelink = relinkToBitcast ? 0 : inputIndex;

    if (graph->RemoveEdge(*nodeTrans, 0, nodeAfterRelink, inputIndexAfterRelink) != GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to remove edge from transpose-like node.");
        return false;
    }
    if (graph->AddDataEdge(*nodeBeforeInput, dataOutputIndex, nodeAfterRelink, inputIndexAfterRelink) !=
        GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to add edge from source node.");
        return false;
    }

    if (relinkToBitcast) {
        TensorDesc quantInputDesc;
        if (nodeQuantBmmv3.GetInputDesc(inputIndex, quantInputDesc) != GRAPH_SUCCESS) {
            OP_LOGW(PASS_NAME, "Failed to get QuantBatchMatmulV3 input desc.");
            return false;
        }
        if (nodeAfterRelink.UpdateInputDesc(inputIndexAfterRelink, inputDesc) != GRAPH_SUCCESS) {
            OP_LOGW(PASS_NAME, "Failed to update Bitcast input desc.");
            return false;
        }
        inputDesc.SetDataType(quantInputDesc.GetDataType());
    }
    if (nodeQuantBmmv3.UpdateInputDesc(inputIndex, inputDesc) != GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to update QuantBatchMatmulV3 input desc.");
        return false;
    }
    return true;
}

bool FlipTransposeAttr(GNode& node, const char* attrName)
{
    bool newAttrValue = true;
    if (node.SetAttr(attrName, newAttrValue) != GRAPH_SUCCESS) {
        OP_LOGW(PASS_NAME, "Failed to set transpose attr.");
        return false;
    }
    return true;
}

Status Fusion(const GraphPtr& graph, GNode& nodeQuantBmmv3, const PlatformSupport& platformSupport, bool limitPass,
    bool& changed)
{
    if (!CheckQuantBatchMatmulV3(nodeQuantBmmv3) || !CheckNodeDtype(nodeQuantBmmv3) ||
        !CheckNodeShape(nodeQuantBmmv3)) {
        return SUCCESS;
    }

    isDynamic = IsDynamicNode(nodeQuantBmmv3);
    const bool isBitcastPattern = IsBitcastPattern(nodeQuantBmmv3);
    if (platformSupport.supportMmadS8S4 && isBitcastPattern) {
        OP_LOGW(PASS_NAME, "Bitcast transpose fusion is not supported on MMAD S8S4 platform.");
        return SUCCESS;
    }
    if (!CheckTranspose(nodeQuantBmmv3, isBitcastPattern)) {
        return SUCCESS;
    }

    bool isDelTransx1 = false;
    bool isDelTransx2 = false;
    if (!GetIntrinsicsLimit(nodeQuantBmmv3, platformSupport, limitPass, isDelTransx1, isDelTransx2)) {
        return SUCCESS;
    }
    if (!isDelTransx1 && !isDelTransx2) {
        return SUCCESS;
    }

    GNodePtr nodeTransX1 = nullptr;
    GNodePtr nodeTransX2 = nullptr;
    GNodePtr nodeTransX1Scale = nullptr;
    GNodePtr nodeTransX2Scale = nullptr;
    GetTransposeNode(nodeQuantBmmv3, isBitcastPattern, isDelTransx1, isDelTransx2, nodeTransX1, nodeTransX2);
    if (nodeTransX1 == nullptr && nodeTransX2 == nullptr) {
        return SUCCESS;
    }
    if (!GetScaleTransNode(nodeQuantBmmv3, nodeTransX1, nodeTransX2, isBitcastPattern, nodeTransX1Scale,
            nodeTransX2Scale)) {
        return FAILED;
    }

    std::vector<GNode> nodesBeforeFuse = {nodeQuantBmmv3};
    std::vector<GNodePtr> nodesToRemove;
    auto addNodeToRemove = [&nodesBeforeFuse, &nodesToRemove](const GNodePtr& node) {
        if (node == nullptr || std::find(nodesToRemove.begin(), nodesToRemove.end(), node) != nodesToRemove.end()) {
            return;
        }
        nodesToRemove.emplace_back(node);
        nodesBeforeFuse.emplace_back(*node);
    };
    addNodeToRemove(nodeTransX1);
    addNodeToRemove(nodeTransX2);
    addNodeToRemove(nodeTransX1Scale);
    addNodeToRemove(nodeTransX2Scale);

    if (nodeTransX1 != nullptr && !FlipTransposeAttr(nodeQuantBmmv3, "transpose_x1")) {
        return FAILED;
    }
    if (nodeTransX2 != nullptr && !FlipTransposeAttr(nodeQuantBmmv3, "transpose_x2")) {
        return FAILED;
    }
    if (!RelinkNode(graph, nodeQuantBmmv3, nodeTransX1, X1_INDEX, isBitcastPattern) ||
        !RelinkNode(graph, nodeQuantBmmv3, nodeTransX2, X2_INDEX, isBitcastPattern) ||
        !RelinkNode(graph, nodeQuantBmmv3, nodeTransX1Scale, X1_SCALE_INDEX, isBitcastPattern) ||
        !RelinkNode(graph, nodeQuantBmmv3, nodeTransX2Scale, X2_SCALE_INDEX, isBitcastPattern)) {
        return FAILED;
    }
#if defined(GE_COMPILER_VERSION_NUM) && (GE_COMPILER_VERSION_NUM >= 90100000)
    // if (!GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {nodeQuantBmmv3},
    //         limitPass ? LIMIT_PASS_NAME : PASS_NAME)) {
    //     OP_LOGW(PASS_NAME, "Failed to report fusion result.");
    // }
#endif
    for (const auto& nodeToRemove : nodesToRemove) {
        if (!RemoveNode(graph, nodeToRemove)) {
            return FAILED;
        }
    }

    changed = true;
    return SUCCESS;
}

Status RunQuantBatchMatmulV3TransposeFusion(const GraphPtr& graph, bool limitPass)
{
    OP_LOGD(limitPass ? LIMIT_PASS_NAME : PASS_NAME, "Enter QuantBatchMatmulV3 transpose fusion pass.");
    Graph originGraph = *graph;
    enableReshapeEqualTrans = true;
    isDynamic = false;
    auto platformSupport = GetPlatformSupport();

    bool changed = false;
    std::vector<GNode> nodes = graph->GetDirectNode();
    for (auto& nodeQuantBmmv3 : nodes) {
        auto status = Fusion(graph, nodeQuantBmmv3, platformSupport, limitPass, changed);
        if (status != SUCCESS) {
            *graph = originGraph;
            return status;
        }
    }
    OP_LOGD(limitPass ? LIMIT_PASS_NAME : PASS_NAME, "Exit QuantBatchMatmulV3 transpose fusion pass.");
    return SUCCESS;
}
} // namespace

Status QuantBatchMatmulV3TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext&)
{
    return RunQuantBatchMatmulV3TransposeFusion(graph, false);
}

Status QuantBatchMatmulV3TransposeLimitFusionPass::Run(GraphPtr& graph, CustomPassContext&)
{
    return RunQuantBatchMatmulV3TransposeFusion(graph, true);
}

REG_FUSION_PASS(QuantBatchMatmulV3TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);
REG_FUSION_PASS(QuantBatchMatmulV3TransposeLimitFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
