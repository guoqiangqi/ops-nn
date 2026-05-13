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

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace ge::fusion;

namespace ops {
namespace {
constexpr char kPassName[] = "QuantBatchMatmulV3TransposeFusionPass";
constexpr char kLimitPassName[] = "QuantBatchMatmulV3TransposeLimitFusionPass";
constexpr char kQuantBatchMatmulV3[] = "QuantBatchMatmulV3";
constexpr char kTranspose[] = "Transpose";
constexpr char kTransposeD[] = "TransposeD";
constexpr char kReshape[] = "Reshape";
constexpr char kBitcast[] = "Bitcast";

constexpr int64_t kX1Index = 0;
constexpr int64_t kX2Index = 1;
constexpr int64_t kX2ScaleIndex = 2;
constexpr int64_t kX1ScaleIndex = 5;
constexpr int64_t kMinShapeLen = 2;
constexpr int64_t kMxScaleShapeLen = 3;
constexpr int64_t kInnerShapeLimit = 65535;
constexpr size_t kLastDimOffset = 1;
constexpr size_t kSecondLastDimOffset = 2;

struct PlatformSupport {
    bool l12btBf16 = false;
    bool mmadS8S4 = false;
};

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
    return IsType(node, kTranspose) || IsType(node, kTransposeD);
}

GNodePtr GetInputNode(const GNode& node, int64_t inputIndex, int64_t* outputIndex = nullptr)
{
    auto [inputNode, inputPort] = node.GetInDataNodesAndPortIndexs(inputIndex);
    if (outputIndex != nullptr) {
        *outputIndex = inputPort;
    }
    return inputNode;
}

bool IsLegalDataType(DataType dtype, const std::vector<DataType>& legalDtypes)
{
    return std::find(legalDtypes.begin(), legalDtypes.end(), dtype) != legalDtypes.end();
}

bool HasDynamicDim(const ge::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

PlatformSupport GetPlatformSupport()
{
    PlatformSupport support;
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to get platform info.");
        return support;
    }

    auto l12btIter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    if (l12btIter != platformInfo.ai_core_intrinsic_dtype_map.end()) {
        support.l12btBf16 = std::find(l12btIter->second.begin(), l12btIter->second.end(), "bf16") !=
                            l12btIter->second.end();
    }
    auto mmadIter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_mmad");
    if (mmadIter != platformInfo.ai_core_intrinsic_dtype_map.end()) {
        support.mmadS8S4 = std::find(mmadIter->second.begin(), mmadIter->second.end(), "s8s4") !=
                           mmadIter->second.end();
    }
    return support;
}

bool CheckNodeDtype(const GNode& node)
{
    static const std::vector<DataType> kLegalInputDtypes = {
        DT_INT8, DT_INT4, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2, DT_HIFLOAT8, DT_FLOAT4_E2M1};
    static const std::vector<DataType> kLegalOutputDtypes = {DT_INT8, DT_FLOAT16, DT_BF16, DT_INT32, DT_FLOAT};

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    if (node.GetInputDesc(kX1Index, x1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(kX2Index, x2Desc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to get QuantBatchMatmulV3 input or output desc.");
        return false;
    }
    if (!IsLegalDataType(x1Desc.GetDataType(), kLegalInputDtypes)) {
        OP_LOGW(kPassName, "X1 dtype does not support QuantBatchMatmulV3 transpose fusion.");
        return false;
    }
    if (!IsLegalDataType(x2Desc.GetDataType(), kLegalInputDtypes)) {
        OP_LOGW(kPassName, "X2 dtype does not support QuantBatchMatmulV3 transpose fusion.");
        return false;
    }
    if (!IsLegalDataType(outputDesc.GetDataType(), kLegalOutputDtypes)) {
        OP_LOGW(kPassName, "Output dtype does not support QuantBatchMatmulV3 transpose fusion.");
        return false;
    }
    return true;
}

bool CheckNodeShape(const GNode& node)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    if (node.GetInputDesc(kX1Index, x1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(kX2Index, x2Desc) != GRAPH_SUCCESS) {
        return false;
    }
    return x1Desc.GetOriginShape().GetDimNum() >= kMinShapeLen &&
           x2Desc.GetOriginShape().GetDimNum() >= kMinShapeLen;
}

bool IsReshapeTrans(const TensorDesc& inputDesc, const GNodePtr& inputNode, bool isDynamic)
{
    if (!IsType(inputNode, kReshape)) {
        return false;
    }
    if (isDynamic) {
        return true;
    }

    auto shape = inputDesc.GetShape();
    if (shape.GetDimNum() < kMinShapeLen) {
        return false;
    }

    TensorDesc reshapeInputDesc;
    TensorDesc reshapeOutputDesc;
    if (inputNode->GetInputDesc(0, reshapeInputDesc) != GRAPH_SUCCESS ||
        inputNode->GetOutputDesc(0, reshapeOutputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    auto inputShape = reshapeInputDesc.GetShape();
    auto outputShape = reshapeOutputDesc.GetShape();
    if (inputDesc.GetDataType() == DT_FLOAT8_E8M0 && inputShape.GetDimNum() == kMxScaleShapeLen &&
        outputShape.GetDimNum() == kMxScaleShapeLen && inputShape.GetDim(0) == outputShape.GetDim(1) &&
        inputShape.GetDim(1) == outputShape.GetDim(0) &&
        (inputShape.GetDim(0) == 1 || inputShape.GetDim(1) == 1)) {
        return true;
    }

    return shape.GetDim(shape.GetDimNum() - kLastDimOffset) == 1 ||
           shape.GetDim(shape.GetDimNum() - kSecondLastDimOffset) == 1;
}

bool IsNodeEqualTrans(const TensorDesc& inputDesc, const GNodePtr& inputNode, bool isDynamic)
{
    return IsTransposeType(inputNode) || IsReshapeTrans(inputDesc, inputNode, isDynamic);
}

GNodePtr GetInputBeforeBitcast(const GNode& node, int64_t inputIndex, bool isBitcastPattern)
{
    auto inputNode = GetInputNode(node, inputIndex);
    if (isBitcastPattern && IsType(inputNode, kBitcast)) {
        return GetInputNode(*inputNode, 0);
    }
    return inputNode;
}

bool IsBitcastPattern(const GNode& node, bool isDynamic)
{
    static const std::array<int64_t, 4> kIndicesToCheck = {kX1Index, kX2Index, kX1ScaleIndex, kX2ScaleIndex};
    for (auto index : kIndicesToCheck) {
        auto inputNode = GetInputNode(node, index);
        if (!IsType(inputNode, kBitcast)) {
            continue;
        }
        auto preNode = GetInputNode(*inputNode, 0);
        if (index == kX1ScaleIndex || index == kX2ScaleIndex) {
            TensorDesc inputDesc;
            if (node.GetInputDesc(index, inputDesc) == GRAPH_SUCCESS &&
                IsNodeEqualTrans(inputDesc, preNode, isDynamic)) {
                return true;
            }
        } else if (IsTransposeType(preNode)) {
            return true;
        }
    }
    return false;
}

bool CheckQuantBatchMatmulV3(const GNode& node)
{
    AscendString nodeType;
    return node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == kQuantBatchMatmulV3;
}

bool IsDynamicNode(const GNode& node)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    if (node.GetInputDesc(kX1Index, x1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(kX2Index, x2Desc) != GRAPH_SUCCESS) {
        return false;
    }
    return HasDynamicDim(x1Desc.GetShape()) || HasDynamicDim(x2Desc.GetShape());
}

bool CheckTranspose(const GNode& node, bool isBitcastPattern)
{
    auto x1Node = GetInputBeforeBitcast(node, kX1Index, isBitcastPattern);
    auto x2Node = GetInputBeforeBitcast(node, kX2Index, isBitcastPattern);
    if (x1Node == nullptr || x2Node == nullptr) {
        return false;
    }
    return IsTransposeType(x1Node) || IsTransposeType(x2Node);
}

bool GetIntrinsicsLimit(const GNode& node, const PlatformSupport& support, bool limitPass, bool& delTransX1,
    bool& delTransX2)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    if (node.GetInputDesc(kX1Index, x1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(kX2Index, x2Desc) != GRAPH_SUCCESS) {
        return false;
    }
    auto x1Shape = x1Desc.GetOriginShape();
    auto x2Shape = x2Desc.GetOriginShape();
    if (x1Shape.GetDimNum() < kMinShapeLen || x2Shape.GetDimNum() < kMinShapeLen) {
        return false;
    }

    const auto x1Inner = x1Shape.GetDim(x1Shape.GetDimNum() - kLastDimOffset);
    const auto x1Outer = x1Shape.GetDim(x1Shape.GetDimNum() - kSecondLastDimOffset);
    const auto x2Inner = x2Shape.GetDim(x2Shape.GetDimNum() - kLastDimOffset);
    const auto x2Outer = x2Shape.GetDim(x2Shape.GetDimNum() - kSecondLastDimOffset);
    if (limitPass) {
        if (support.l12btBf16) {
            return true;
        }
        delTransX1 = x1Outer > 0 && x1Outer <= kInnerShapeLimit && x1Inner > kInnerShapeLimit;
        delTransX2 = x2Outer > 0 && x2Outer <= kInnerShapeLimit && x2Inner > kInnerShapeLimit;
        return true;
    }

    delTransX1 = x1Outer <= kInnerShapeLimit || support.l12btBf16;
    delTransX2 = x2Outer <= kInnerShapeLimit || support.l12btBf16 || x2Desc.GetFormat() == FORMAT_FRACTAL_NZ;
    return true;
}

void GetTransposeNode(const GNode& node, bool isBitcastPattern, bool delTransX1, bool delTransX2,
    GNodePtr& transX1, GNodePtr& transX2)
{
    auto x1Node = GetInputBeforeBitcast(node, kX1Index, isBitcastPattern);
    auto x2Node = GetInputBeforeBitcast(node, kX2Index, isBitcastPattern);
    if (delTransX1 && IsTransposeType(x1Node)) {
        transX1 = x1Node;
    }
    if (delTransX2 && IsTransposeType(x2Node)) {
        transX2 = x2Node;
    }
}

bool GetScaleTransNode(const GNode& node, const GNodePtr& transX1, const GNodePtr& transX2, bool isBitcastPattern,
    bool isDynamic, GNodePtr& transX1Scale, GNodePtr& transX2Scale)
{
    if (transX1 == nullptr && transX2 == nullptr) {
        return true;
    }

    auto x1ScaleNode = GetInputBeforeBitcast(node, kX1ScaleIndex, isBitcastPattern);
    auto x2ScaleNode = GetInputBeforeBitcast(node, kX2ScaleIndex, isBitcastPattern);

    TensorDesc x1ScaleDesc;
    if (transX1 != nullptr && x1ScaleNode != nullptr &&
        node.GetInputDesc(kX1ScaleIndex, x1ScaleDesc) == GRAPH_SUCCESS &&
        IsNodeEqualTrans(x1ScaleDesc, x1ScaleNode, isDynamic)) {
        transX1Scale = x1ScaleNode;
    }

    TensorDesc x2ScaleDesc;
    if (transX2 != nullptr && x2ScaleNode != nullptr &&
        node.GetInputDesc(kX2ScaleIndex, x2ScaleDesc) == GRAPH_SUCCESS &&
        IsNodeEqualTrans(x2ScaleDesc, x2ScaleNode, isDynamic)) {
        transX2Scale = x2ScaleNode;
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
        auto inputNode = GetInputNode(*node, static_cast<int64_t>(i), &inputPort);
        if (inputNode == nullptr) {
            continue;
        }
        if (graph->RemoveEdge(*inputNode, inputPort, *node, i) != GRAPH_SUCCESS) {
            OP_LOGW(kPassName, "Failed to remove input edge before removing transpose-like node.");
            return false;
        }
    }
    if (graph->RemoveNode(*node) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to remove unused transpose-like node.");
        return false;
    }
    return true;
}

bool RelinkNode(const GraphPtr& graph, GNode& quantNode, const GNodePtr& transNode, int64_t inputIndex,
    bool isBitcastPattern)
{
    if (transNode == nullptr) {
        return true;
    }

    int64_t dataOutputIndex = 0;
    auto dataNode = GetInputNode(*transNode, 0, &dataOutputIndex);
    if (dataNode == nullptr) {
        OP_LOGW(kPassName, "Failed to get input node of transpose-like node.");
        return false;
    }

    TensorDesc dataDesc;
    if (dataNode->GetOutputDesc(dataOutputIndex, dataDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to get source output desc.");
        return false;
    }

    auto dstNode = GetInputNode(quantNode, inputIndex);
    const bool relinkToBitcast = isBitcastPattern && IsType(dstNode, kBitcast);
    auto& realDstNode = relinkToBitcast ? *dstNode : quantNode;
    const int64_t realDstIndex = relinkToBitcast ? 0 : inputIndex;

    if (graph->RemoveEdge(*transNode, 0, realDstNode, realDstIndex) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to remove edge from transpose-like node.");
        return false;
    }
    if (graph->AddDataEdge(*dataNode, dataOutputIndex, realDstNode, realDstIndex) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to add edge from source node.");
        return false;
    }

    if (relinkToBitcast) {
        TensorDesc quantInputDesc;
        if (quantNode.GetInputDesc(inputIndex, quantInputDesc) != GRAPH_SUCCESS) {
            OP_LOGW(kPassName, "Failed to get QuantBatchMatmulV3 input desc.");
            return false;
        }
        if (realDstNode.UpdateInputDesc(realDstIndex, dataDesc) != GRAPH_SUCCESS) {
            OP_LOGW(kPassName, "Failed to update Bitcast input desc.");
            return false;
        }
        dataDesc.SetDataType(quantInputDesc.GetDataType());
    }
    if (quantNode.UpdateInputDesc(inputIndex, dataDesc) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to update QuantBatchMatmulV3 input desc.");
        return false;
    }
    return RemoveNode(graph, transNode);
}

bool FlipTransposeAttr(GNode& node, const char* attrName)
{
    bool attrValue = false;
    if (node.GetAttr(attrName, attrValue) != GRAPH_SUCCESS) {
        attrValue = false;
    }
    bool newAttrValue = !attrValue;
    if (node.SetAttr(attrName, newAttrValue) != GRAPH_SUCCESS) {
        OP_LOGW(kPassName, "Failed to set transpose attr.");
        return false;
    }
    return true;
}

Status Fusion(const GraphPtr& graph, GNode& node, const PlatformSupport& support, bool limitPass, bool& changed)
{
    if (!CheckQuantBatchMatmulV3(node) || !CheckNodeDtype(node) || !CheckNodeShape(node)) {
        return SUCCESS;
    }

    const bool isDynamic = IsDynamicNode(node);
    const bool isBitcastPattern = IsBitcastPattern(node, isDynamic);
    if (support.mmadS8S4 && isBitcastPattern) {
        OP_LOGW(kPassName, "Bitcast transpose fusion is not supported on MMAD S8S4 platform.");
        return SUCCESS;
    }
    if (!CheckTranspose(node, isBitcastPattern)) {
        return SUCCESS;
    }

    bool delTransX1 = false;
    bool delTransX2 = false;
    if (!GetIntrinsicsLimit(node, support, limitPass, delTransX1, delTransX2)) {
        return SUCCESS;
    }
    if (!delTransX1 && !delTransX2) {
        return SUCCESS;
    }

    GNodePtr transX1 = nullptr;
    GNodePtr transX2 = nullptr;
    GNodePtr transX1Scale = nullptr;
    GNodePtr transX2Scale = nullptr;
    GetTransposeNode(node, isBitcastPattern, delTransX1, delTransX2, transX1, transX2);
    if (transX1 == nullptr && transX2 == nullptr) {
        return SUCCESS;
    }
    if (!GetScaleTransNode(node, transX1, transX2, isBitcastPattern, isDynamic, transX1Scale, transX2Scale)) {
        return FAILED;
    }

    if (transX1 != nullptr && !FlipTransposeAttr(node, "transpose_x1")) {
        return FAILED;
    }
    if (transX2 != nullptr && !FlipTransposeAttr(node, "transpose_x2")) {
        return FAILED;
    }
    if (!RelinkNode(graph, node, transX1, kX1Index, isBitcastPattern) ||
        !RelinkNode(graph, node, transX2, kX2Index, isBitcastPattern) ||
        !RelinkNode(graph, node, transX1Scale, kX1ScaleIndex, isBitcastPattern) ||
        !RelinkNode(graph, node, transX2Scale, kX2ScaleIndex, isBitcastPattern)) {
        return FAILED;
    }

    changed = true;
    return SUCCESS;
}

Status RunQuantBatchMatmulV3TransposeFusion(const GraphPtr& graph, bool limitPass)
{
    OP_LOGD(limitPass ? kLimitPassName : kPassName, "Enter QuantBatchMatmulV3 transpose fusion pass.");
    Graph originGraph = *graph;
    auto support = GetPlatformSupport();

    bool changed = false;
    std::vector<GNode> nodes = graph->GetDirectNode();
    for (auto& node : nodes) {
        auto status = Fusion(graph, node, support, limitPass, changed);
        if (status != SUCCESS) {
            *graph = originGraph;
            return status;
        }
    }
    OP_LOGD(limitPass ? kLimitPassName : kPassName, "Exit QuantBatchMatmulV3 transpose fusion pass.");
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
