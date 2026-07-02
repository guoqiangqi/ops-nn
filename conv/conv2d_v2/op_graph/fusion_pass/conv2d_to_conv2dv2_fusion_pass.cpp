/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv2d_to_conv2dv2_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_nn_ops.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace Conv2dToConv2dV2Fusion;
using namespace ge;
using namespace fusion;

namespace {

// Check whether a node is a valid Transpose (FP16 NCHW<->NHWC) that can be removed.
// Used by AdjustLayout to identify removable Transpose nodes around Conv2DV2.
bool CheckTransposeValid(const GNodePtr &node)
{
    if (node == nullptr) {
        return false;
    }
    AscendString nodeType;
    if (node->GetType(nodeType) != GRAPH_SUCCESS || nodeType != TRANSPOSE_OP) {
        return false;
    }
    TensorDesc inDesc;
    TensorDesc outDesc;
    if (node->GetInputDesc(0, inDesc) != GRAPH_SUCCESS || node->GetOutputDesc(0, outDesc) != GRAPH_SUCCESS) {
        return false;
    }
    Format inFormat = inDesc.GetFormat();
    Format outFormat = outDesc.GetFormat();
    bool formatMatch = (inFormat == FORMAT_NCHW && outFormat == FORMAT_NHWC) ||
                       (inFormat == FORMAT_NHWC && outFormat == FORMAT_NCHW);
    return inDesc.GetDataType() == DT_FLOAT16 && outDesc.GetDataType() == DT_FLOAT16 && formatMatch;
}

std::vector<int64_t> ReorderNchwToNhwc(const std::vector<int64_t> &attr)
{
    return {attr[0], attr[2], attr[3], attr[1]};
}

std::vector<int64_t> ReorderNhwcToNchw(const std::vector<int64_t> &attr)
{
    return {attr[0], attr[3], attr[1], attr[2]};
}

// Remove a Transpose node by rewiring its predecessor directly to its downstream
// consumer, then removing the node from the graph.
// Note: the new ge Graph API (cann-9.0.0) provides RemoveEdge/AddDataEdge/RemoveNode
// on Graph, replacing the old fe anchor-based API (UnlinkAll/GetPeerOutAnchor etc.).
bool RemoveTransposeNode(const GraphPtr &graph, GNode &transposeNode, GNode &downstreamNode,
    int32_t downstreamPort, const std::string &fusionName)
{
    auto [preNode, prePort] = transposeNode.GetInDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(preNode == nullptr,
        OP_LOGE(fusionName, "get transpose preNode unsuccessful."), return false);

    FUSION_PASS_CHECK(graph->RemoveEdge(*preNode, prePort, transposeNode, 0) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "remove edge preNode->transpose failed."), return false);
    FUSION_PASS_CHECK(graph->RemoveEdge(transposeNode, 0, downstreamNode, downstreamPort) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "remove edge transpose->downstream failed."), return false);
    FUSION_PASS_CHECK(graph->AddDataEdge(*preNode, prePort, downstreamNode, downstreamPort) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "add edge preNode->downstream failed."), return false);
    FUSION_PASS_CHECK(graph->RemoveNode(transposeNode) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "remove transpose node failed."), return false);
    return true;
}

// Adjust Conv2DV2 input layout: if the fmap input has a preceding Transpose (NCHW->NHWC
// or NHWC->NCHW, FP16), remove it and reorder strides/dilations accordingly.
// Note: DecomposePass::Run replaces the matched Conv2D with Conv2DV2 by rebuilding edges
// from the original graph inputs, so the preceding Transpose is bypassed during replacement.
// This means AdjustConvInputLayout can only find and remove a Transpose that remains
// connected after replacement. In practice, pre-Transpose removal works when the
// SubgraphRewriter preserves the edge chain, but DecomposePass rebuilds edges from
// graph inputs directly. Post-Transpose removal always works because the output edge
// is preserved.
bool AdjustConvInputLayout(const GraphPtr &graph, GNode &convNode, const std::string &fusionName)
{
    auto [preNode, prePort] = convNode.GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    if (preNode == nullptr || !CheckTransposeValid(preNode)) {
        return true;
    }

    TensorDesc transInDesc;
    TensorDesc transOutDesc;
    FUSION_PASS_CHECK(preNode->GetInputDesc(0, transInDesc) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "get transpose input desc failed."), return false);
    FUSION_PASS_CHECK(preNode->GetOutputDesc(0, transOutDesc) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "get transpose output desc failed."), return false);
    Format transInFormat = transInDesc.GetFormat();
    Format transOutFormat = transOutDesc.GetFormat();

    FUSION_PASS_CHECK_NOLOG(!RemoveTransposeNode(graph, *preNode, convNode, INPUT_FMAP_INDEX, fusionName),
        return false);

    FUSION_PASS_CHECK(convNode.UpdateInputDesc(INPUT_FMAP_INDEX, transInDesc) != GRAPH_SUCCESS,
        OP_LOGE(fusionName, "update conv input desc failed."), return false);

    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    if (convNode.GetAttr(STRIDES, strides) == GRAPH_SUCCESS &&
        convNode.GetAttr(DILATIONS, dilations) == GRAPH_SUCCESS &&
        strides.size() == 4 && dilations.size() == 4) {
        if (transInFormat == FORMAT_NCHW && transOutFormat == FORMAT_NHWC) {
            auto newStrides = ReorderNhwcToNchw(strides);
            auto newDilations = ReorderNhwcToNchw(dilations);
            convNode.SetAttr(STRIDES, newStrides);
            convNode.SetAttr(DILATIONS, newDilations);
        } else if (transInFormat == FORMAT_NHWC && transOutFormat == FORMAT_NCHW) {
            auto newStrides = ReorderNchwToNhwc(strides);
            auto newDilations = ReorderNchwToNhwc(dilations);
            convNode.SetAttr(STRIDES, newStrides);
            convNode.SetAttr(DILATIONS, newDilations);
        }
    }
    OP_LOGD(fusionName, "AdjustConvInputLayout Pre Transpose Success.");
    return true;
}
} // namespace

// Override Run to call AdjustLayout after DecomposePass::Run completes node replacement.
// DecomposePass::Run replaces Conv2D -> Conv2DV2 but does not provide a post-replacement
// hook, so we override Run to: (1) call base Run, (2) iterate the graph to find new
// Conv2DV2 nodes, (3) call AdjustLayout on each.
// To observe graph changes during debugging, use:
//   graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString("dump_after_pass"));
// This produces a .pbtxt file showing all nodes and their input/output connections.
Status Conv2dToConv2dV2FusionPass::Run(GraphPtr &graph, CustomPassContext &pass_context)
{
    auto status = DecomposePass::Run(graph, pass_context);
    if (status != SUCCESS) {
        return status;
    }

    for (auto &node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS) {
            continue;
        }
        if (nodeType == CONV2DV2) {
            FUSION_PASS_CHECK(!AdjustLayout(graph, node),
                OP_LOGE(FUSION_NAME, "AdjustLayout failed for Conv2DV2."), return FAILED);
        }
    }
    return SUCCESS;
}

void Conv2dToConv2dV2FusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    convDescInfo = ConvDescInfo();
}

bool Conv2dToConv2dV2FusionPass::MeetRequirements(const GNode &convNode)
{
    InitMember();

    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSocSupport(SUPPORT_SOC_LIST, npuArch),
        OP_LOGD(FUSION_NAME, "Current soc not supported, no fusion."), return false);

    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvDescInfo(convNode, convDescInfo), return false);

    std::vector<DataType> convDtypes = {convDescInfo.fmapDtype, convDescInfo.filterDtype, convDescInfo.outputDtype};
    if (convDescInfo.hasBias) {
        convDtypes.emplace_back(convDescInfo.biasDtype);
    }
    const auto &convSupportList =
        (npuArch == NpuArch::DAV_3510) ? CONV_SUPPORT_DTYPES_DAV_3510 : CONV_SUPPORT_DTYPES_DAV_5102;
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSupportList<DataType>(convSupportList, convDtypes),
        OP_LOGD(convDescInfo.nodeNameStr, "Conv2D dtype not supported, no fusion."), return false);

    return true;
}

GraphUniqPtr Conv2dToConv2dV2FusionPass::Replacement(const GNode &convNode)
{
    auto graphBuilder = es::EsGraphBuilder("replacement");

    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(convNode, baseAttrs, convDescInfo),
        return nullptr);

    auto [fmap, filter] = graphBuilder.CreateInputs<REQUIRED_INPUT_NUMS>();
    auto bias = convDescInfo.hasBias ?
        graphBuilder.CreateInput(static_cast<int64_t>(INPUT_BIAS_INDEX)) : nullptr;

    auto conv2dV2 = es::Conv2DV2(fmap, filter, bias, nullptr, baseAttrs.strides, baseAttrs.pads,
        baseAttrs.dilations, baseAttrs.groups, baseAttrs.dataFormat.GetString(),
        baseAttrs.offsetX, baseAttrs.padMode.GetString(), baseAttrs.enableHf32);

    auto conv2dV2Node = conv2dV2.GetProducer();
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::UpdateInputDesc(conv2dV2Node, convDescInfo), return nullptr);
    FUSION_PASS_CHECK(conv2dV2Node->UpdateOutputDesc(OUTPUT_INDEX, convDescInfo.outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Update Conv2DV2 output tensor desc failed."), return nullptr);
    FUSION_PASS_CHECK(conv2dV2Node->SetAttr(OP_IMPL_MODE_ENUM, baseAttrs.opImplModeEnum) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set _op_impl_mode_enum for Conv2DV2 failed."), return nullptr);

    return graphBuilder.BuildAndReset({conv2dV2});
}

// AdjustLayout: DAV_5102 only. Removes NCHW<->NHWC Transpose nodes around Conv2DV2
// and reorders strides/dilations to match the layout change.
// Pre-Transpose: removed if still connected after DecomposePass replacement.
// Post-Transpose: removed if Conv2DV2 has exactly one output consumer that is a valid Transpose.
// Multi-output or non-Transpose consumers are left unchanged.
// Verification: dump graph before/after with DumpToFile to confirm Transpose nodes are removed.
bool Conv2dToConv2dV2FusionPass::AdjustLayout(const GraphPtr &graph, GNode &convNode)
{
    OP_LOGD(FUSION_NAME, "Conv2D AdjustLayout Start.");
    FUSION_PASS_CHECK(npuArch != NpuArch::DAV_5102,
        OP_LOGD(FUSION_NAME, "soc version not support adjust layout."), return true);

    FUSION_PASS_CHECK_NOLOG(!AdjustConvInputLayout(graph, convNode, FUSION_NAME), return false);

    auto outNodes = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(outNodes.size() != 1,
        OP_LOGD(FUSION_NAME, "peerInDataAnchors size > 1."), return true);
    FUSION_PASS_CHECK(outNodes[0].first == nullptr,
        OP_LOGE(FUSION_NAME, "get peerInDataAnchors0 unsuccessful."), return false);

    GNodePtr postNode = outNodes[0].first;
    if (CheckTransposeValid(postNode)) {
        auto transOutNodes = postNode->GetOutDataNodesAndPortIndexs(0);
        FUSION_PASS_CHECK(transOutNodes.size() != 1,
            OP_LOGD(FUSION_NAME, "post transpose output size > 1."), return true);
        FUSION_PASS_CHECK(transOutNodes[0].first == nullptr,
            OP_LOGE(FUSION_NAME, "get post transpose downstream unsuccessful."), return false);
        GNodePtr downstreamNode = transOutNodes[0].first;
        int32_t downstreamPort = transOutNodes[0].second;
        TensorDesc postOutDesc;
        FUSION_PASS_CHECK(postNode->GetOutputDesc(0, postOutDesc) != GRAPH_SUCCESS,
            OP_LOGE(FUSION_NAME, "get transpose output desc failed."), return false);
        FUSION_PASS_CHECK_NOLOG(!RemoveTransposeNode(graph, *postNode, *downstreamNode, downstreamPort, FUSION_NAME),
            return false);
        FUSION_PASS_CHECK(convNode.UpdateOutputDesc(OUTPUT_INDEX, postOutDesc) != GRAPH_SUCCESS,
            OP_LOGE(FUSION_NAME, "update conv output desc failed."), return false);
        OP_LOGD(FUSION_NAME, "Conv2D AdjustLayout Post Transpose Success.");
    }
    return true;
}

} // namespace Ops
