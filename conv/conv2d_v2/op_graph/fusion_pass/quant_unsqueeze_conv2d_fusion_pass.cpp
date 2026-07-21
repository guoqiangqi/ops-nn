/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use it in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_unsqueeze_conv2d_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "graph/graph.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace QuantUnsqueezeConv2dFusion;
using namespace ge;

namespace {
ge::GNodePtr FindOutConsumerByType(const GNode& node, const AscendString& expectType)
{
    for (auto& consumer : node.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX)) {
        AscendString type;
        FUSION_PASS_CHECK_NOLOG(consumer.first->GetType(type) != GRAPH_SUCCESS, continue);
        if (type == expectType) {
            return consumer.first;
        }
    }
    return nullptr;
}

bool IsNodeType(const GNodePtr& node, const AscendString& expectType)
{
    if (node == nullptr) {
        return false;
    }
    AscendString type;
    FUSION_PASS_CHECK_NOLOG(node->GetType(type) != GRAPH_SUCCESS, return false);
    return type == expectType;
}
} // namespace

void QuantUnsqueezeConv2DFusionPass::InitMember()
{
    quantNode_ = nullptr;
    unsqueezeNode_ = nullptr;
    squeezeNode_ = nullptr;
    dequantNode_ = nullptr;
    broadcastNode_ = nullptr;
    broadcastFlag_ = false;
}

bool QuantUnsqueezeConv2DFusionPass::CheckCapability() const
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optiInfo) != 0) {
        OP_LOGD(FUSION_NAME, "Get platform info failed, not support fusion.");
        return false;
    }
    const auto& intrMap = platformInfo.ai_core_intrinsic_dtype_map;
    bool ub2ub = intrMap.find(INTRINSIC_CONV_UB_TO_UB) != intrMap.end();
    bool dn2nz = intrMap.find(INTRINSIC_DATA_MOVE_OUT2L1_DN2NZ) != intrMap.end();
    if (!ub2ub && !dn2nz) {
        OP_LOGD(FUSION_NAME, "Neither conv_ub2ub nor dn2nz instr is supported, not support fusion.");
        return false;
    }
    return true;
}

bool QuantUnsqueezeConv2DFusionPass::FindChainNodes(const GNode& convNode)
{
    auto unsqueezePair = convNode.GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    unsqueezeNode_ = unsqueezePair.first;
    FUSION_PASS_CHECK(!IsNodeType(unsqueezeNode_, UNSQUEEZE),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D input producer is not Unsqueeze, no fusion."),
                      return false);

    auto quantPair = unsqueezeNode_->GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    quantNode_ = quantPair.first;
    FUSION_PASS_CHECK(!IsNodeType(quantNode_, ASCEND_QUANT),
                      OP_LOGD(convDescInfo.nodeNameStr, "Unsqueeze input producer is not AscendQuant, no fusion."),
                      return false);

    squeezeNode_ = FindOutConsumerByType(convNode, SQUEEZE);
    FUSION_PASS_CHECK(squeezeNode_ == nullptr,
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D output consumer Squeeze not found, no fusion."),
                      return false);

    dequantNode_ = FindOutConsumerByType(*squeezeNode_, ASCEND_DEQUANT);
    FUSION_PASS_CHECK(dequantNode_ == nullptr,
                      OP_LOGD(convDescInfo.nodeNameStr, "Squeeze output consumer AscendDequant not found, no fusion."),
                      return false);
    return true;
}

bool QuantUnsqueezeConv2DFusionPass::CheckNodeNoControlAnchor(const GNode& node) const
{
    return node.GetInControlNodes().empty() && node.GetOutControlNodes().empty();
}

bool QuantUnsqueezeConv2DFusionPass::CheckUnsqueezeDim() const
{
    TensorDesc desc;
    FUSION_PASS_CHECK(unsqueezeNode_->GetInputDesc(INPUT_FMAP_INDEX, desc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get Unsqueeze input desc failed."), return false);
    int64_t dimSize = static_cast<int64_t>(desc.GetShape().GetDimNum());
    if (dimSize != CONV1D_DIM_SIZE) {
        OP_LOGD(convDescInfo.nodeNameStr, "Unsqueeze input dim size [%lld] is invalid.", dimSize);
        return false;
    }
    return true;
}

bool QuantUnsqueezeConv2DFusionPass::DetectBroadcast()
{
    broadcastFlag_ = false;
    broadcastNode_ = nullptr;
    auto consumers = dequantNode_->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    if (consumers.size() != 1) {
        return true;
    }
    AscendString type;
    FUSION_PASS_CHECK_NOLOG(consumers[0].first->GetType(type) != GRAPH_SUCCESS, return true);
    for (const auto& opType : BROADCAST_WHITELIST) {
        if (type == opType) {
            broadcastFlag_ = true;
            broadcastNode_ = consumers[0].first;
            OP_LOGD(convDescInfo.nodeNameStr, "Detect broadcast node [%s].", type.GetString());
            break;
        }
    }
    return true;
}

bool QuantUnsqueezeConv2DFusionPass::MeetRequirements(const GNode& convNode)
{
    FUSION_PASS_CHECK(!CheckCapability(), OP_LOGD(FUSION_NAME, "Capability not support, no fusion."), return false);
    FUSION_PASS_CHECK(!FindChainNodes(convNode), OP_LOGD(convDescInfo.nodeNameStr, "Chain nodes not found, no fusion."),
                      return false);

    FUSION_PASS_CHECK(!CheckNodeNoControlAnchor(*quantNode_),
                      OP_LOGD(convDescInfo.nodeNameStr, "Quant node has control anchor, no fusion."), return false);
    FUSION_PASS_CHECK(!CheckNodeNoControlAnchor(*unsqueezeNode_),
                      OP_LOGD(convDescInfo.nodeNameStr, "Unsqueeze node has control anchor, no fusion."), return false);
    FUSION_PASS_CHECK(!CheckNodeNoControlAnchor(convNode),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D node has control anchor, no fusion."), return false);
    FUSION_PASS_CHECK(!CheckNodeNoControlAnchor(*squeezeNode_),
                      OP_LOGD(convDescInfo.nodeNameStr, "Squeeze node has control anchor, no fusion."), return false);
    FUSION_PASS_CHECK(!CheckNodeNoControlAnchor(*dequantNode_),
                      OP_LOGD(convDescInfo.nodeNameStr, "Dequant node has control anchor, no fusion."), return false);

    FUSION_PASS_CHECK_NOLOG(!CheckUnsqueezeDim(), return false);
    (void)DetectBroadcast();
    return true;
}

std::set<AscendString> QuantUnsqueezeConv2DFusionPass::GetNodeTypes() const { return {CONV2D}; }

void QuantUnsqueezeConv2DFusionPass::PrintGraphStructure() const
{
    OP_LOGI(convDescInfo.nodeNameStr, "QuantUnsqueezeConv2D fusion done: unsqueeze->quant->conv2d->dequant%s->squeeze.",
            broadcastFlag_ ? "->broadcast" : "");
}

bool QuantUnsqueezeConv2DFusionPass::UpdateQuantUnsqueezeDesc()
{
    TensorDesc quantIn, quantOut, unsqueezeIn, unsqueezeOut;
    FUSION_PASS_CHECK_NOLOG(quantNode_->GetInputDesc(INPUT_FMAP_INDEX, quantIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(quantNode_->GetOutputDesc(OUTPUT_INDEX, quantOut) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(unsqueezeNode_->GetInputDesc(INPUT_FMAP_INDEX, unsqueezeIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(unsqueezeNode_->GetOutputDesc(OUTPUT_INDEX, unsqueezeOut) != GRAPH_SUCCESS, return false);

    Shape outShape = unsqueezeOut.GetShape();
    int64_t realDimCnt = static_cast<int64_t>(outShape.GetDimNum());
    quantIn.SetShape(outShape);
    quantIn.SetOriginShape(outShape);
    quantIn.SetRealDimCnt(realDimCnt);
    quantOut.SetShape(outShape);
    quantOut.SetOriginShape(outShape);
    quantOut.SetRealDimCnt(realDimCnt);
    unsqueezeIn.SetDataType(DT_FLOAT16);
    unsqueezeOut.SetDataType(DT_FLOAT16);

    FUSION_PASS_CHECK_NOLOG(quantNode_->UpdateInputDesc(INPUT_FMAP_INDEX, quantIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(quantNode_->UpdateOutputDesc(OUTPUT_INDEX, quantOut) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(unsqueezeNode_->UpdateInputDesc(INPUT_FMAP_INDEX, unsqueezeIn) != GRAPH_SUCCESS,
                            return false);
    FUSION_PASS_CHECK_NOLOG(unsqueezeNode_->UpdateOutputDesc(OUTPUT_INDEX, unsqueezeOut) != GRAPH_SUCCESS,
                            return false);
    return true;
}

bool QuantUnsqueezeConv2DFusionPass::UpdateSqueezeDequantDesc()
{
    TensorDesc squeezeIn, squeezeOut, dequantIn, dequantOut;
    FUSION_PASS_CHECK_NOLOG(squeezeNode_->GetInputDesc(INPUT_FMAP_INDEX, squeezeIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(squeezeNode_->GetOutputDesc(OUTPUT_INDEX, squeezeOut) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(dequantNode_->GetInputDesc(INPUT_FMAP_INDEX, dequantIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(dequantNode_->GetOutputDesc(OUTPUT_INDEX, dequantOut) != GRAPH_SUCCESS, return false);

    Shape shape = squeezeIn.GetShape();
    int64_t realDimCnt = static_cast<int64_t>(shape.GetDimNum());
    dequantIn.SetShape(shape);
    dequantIn.SetOriginShape(shape);
    dequantIn.SetRealDimCnt(realDimCnt);
    dequantOut.SetShape(shape);
    dequantOut.SetOriginShape(shape);
    dequantOut.SetRealDimCnt(realDimCnt);
    squeezeIn.SetDataType(DT_FLOAT16);
    squeezeOut.SetDataType(DT_FLOAT16);

    FUSION_PASS_CHECK_NOLOG(dequantNode_->UpdateInputDesc(INPUT_FMAP_INDEX, dequantIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(dequantNode_->UpdateOutputDesc(OUTPUT_INDEX, dequantOut) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(squeezeNode_->UpdateInputDesc(INPUT_FMAP_INDEX, squeezeIn) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK_NOLOG(squeezeNode_->UpdateOutputDesc(OUTPUT_INDEX, squeezeOut) != GRAPH_SUCCESS, return false);

    if (broadcastFlag_) {
        TensorDesc bIn, bOut;
        FUSION_PASS_CHECK_NOLOG(broadcastNode_->GetInputDesc(INPUT_FMAP_INDEX, bIn) != GRAPH_SUCCESS, return false);
        FUSION_PASS_CHECK_NOLOG(broadcastNode_->GetOutputDesc(OUTPUT_INDEX, bOut) != GRAPH_SUCCESS, return false);
        bIn.SetShape(shape);
        bIn.SetOriginShape(shape);
        bIn.SetRealDimCnt(realDimCnt);
        bOut.SetShape(shape);
        bOut.SetOriginShape(shape);
        bOut.SetRealDimCnt(realDimCnt);
        FUSION_PASS_CHECK_NOLOG(broadcastNode_->UpdateInputDesc(INPUT_FMAP_INDEX, bIn) != GRAPH_SUCCESS, return false);
        FUSION_PASS_CHECK_NOLOG(broadcastNode_->UpdateOutputDesc(OUTPUT_INDEX, bOut) != GRAPH_SUCCESS, return false);
    }
    return true;
}

Status QuantUnsqueezeConv2DFusionPass::RelinkQuantUnsqueezeEdges(Graph& graph)
{
    auto [preNode, preOutPort] = quantNode_->GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    FUSION_PASS_CHECK(preNode == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Get quant input producer failed."),
                      return FAILED);

    FUSION_PASS_CHECK(graph.RemoveEdge(*preNode, preOutPort, *quantNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove preNode-quant edge failed."), return FAILED);
    FUSION_PASS_CHECK(graph.RemoveEdge(*quantNode_, OUTPUT_INDEX, *unsqueezeNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove quant-unsqueeze edge failed."), return FAILED);

    auto consumers = unsqueezeNode_->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& [consumer, inPort] : consumers) {
        FUSION_PASS_CHECK(graph.RemoveEdge(*unsqueezeNode_, OUTPUT_INDEX, *consumer, inPort) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Remove unsqueeze-outnode edge failed."), return FAILED);
        FUSION_PASS_CHECK(graph.AddDataEdge(*quantNode_, OUTPUT_INDEX, *consumer, inPort) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Add quant-outnode edge failed."), return FAILED);
    }

    FUSION_PASS_CHECK(graph.AddDataEdge(*unsqueezeNode_, OUTPUT_INDEX, *quantNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add unsqueeze-quant edge failed."), return FAILED);
    FUSION_PASS_CHECK(graph.AddDataEdge(*preNode, preOutPort, *unsqueezeNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add preNode-unsqueeze edge failed."), return FAILED);
    return SUCCESS;
}

Status QuantUnsqueezeConv2DFusionPass::RelinkSqueezeDequantEdges(Graph& graph)
{
    auto [convProd, convPort] = squeezeNode_->GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    FUSION_PASS_CHECK(convProd == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Get squeeze input producer failed."),
                      return FAILED);
    FUSION_PASS_CHECK(graph.RemoveEdge(*convProd, convPort, *squeezeNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove conv-squeeze edge failed."), return FAILED);

    auto [sqProd, sqPort] = dequantNode_->GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    FUSION_PASS_CHECK(sqProd == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Get dequant input producer failed."),
                      return FAILED);
    FUSION_PASS_CHECK(graph.RemoveEdge(*sqProd, sqPort, *dequantNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove squeeze-dequant edge failed."), return FAILED);

    GNodePtr linkNode = broadcastFlag_ ? broadcastNode_ : dequantNode_;
    auto consumers = linkNode->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& [consumer, inPort] : consumers) {
        FUSION_PASS_CHECK(graph.RemoveEdge(*linkNode, OUTPUT_INDEX, *consumer, inPort) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Remove linkNode-outnode edge failed."), return FAILED);
        FUSION_PASS_CHECK(graph.AddDataEdge(*squeezeNode_, OUTPUT_INDEX, *consumer, inPort) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Add squeeze-outnode edge failed."), return FAILED);
    }

    FUSION_PASS_CHECK(graph.AddDataEdge(*convProd, convPort, *dequantNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add conv-dequant edge failed."), return FAILED);
    FUSION_PASS_CHECK(graph.AddDataEdge(*linkNode, OUTPUT_INDEX, *squeezeNode_, INPUT_FMAP_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add linkNode-squeeze edge failed."), return FAILED);
    return SUCCESS;
}

Status QuantUnsqueezeConv2DFusionPass::ConvFusionPreImpl(GraphPtr& graph, GNode& convNode,
                                                         const CustomPassContext& passContext)
{
    (void)convNode;
    (void)passContext;
    FUSION_PASS_CHECK(!UpdateQuantUnsqueezeDesc(),
                      OP_LOGE(convDescInfo.nodeNameStr, "Update quant/unsqueeze desc failed."), return FAILED);
    FUSION_PASS_CHECK(RelinkQuantUnsqueezeEdges(*graph) != SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Relink quant/unsqueeze edges failed."), return FAILED);
    FUSION_PASS_CHECK(!UpdateSqueezeDequantDesc(),
                      OP_LOGE(convDescInfo.nodeNameStr, "Update squeeze/dequant desc failed."), return FAILED);
    FUSION_PASS_CHECK(RelinkSqueezeDequantEdges(*graph) != SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Relink squeeze/dequant edges failed."), return FAILED);
    return SUCCESS;
}

} // namespace Ops

using namespace Ops;
using namespace ge;
REG_FUSION_PASS(QuantUnsqueezeConv2DFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);
