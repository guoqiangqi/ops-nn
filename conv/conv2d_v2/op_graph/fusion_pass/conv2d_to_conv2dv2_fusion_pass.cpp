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
#include "ge/es_graph_builder.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace Conv2dToConv2dV2Fusion;
using namespace ge;
using namespace fusion;

void Conv2dToConv2dV2FusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    convDescInfo = ConvDescInfo();
}

bool Conv2dToConv2dV2FusionPass::MeetRequirements(const GNode& convNode)
{
    InitMember();

    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSocList(SUPPORT_SOC_LIST, npuArch, true),
                      OP_LOGD(convDescInfo.nodeNameStr, "Current soc not supported, no fusion."), return false);

    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvDescInfo(convNode, convDescInfo), return false);
    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do Conv2dToConv2dV2FusionPass.");

    std::vector<DataType> convDtypes = {convDescInfo.fmapDtype, convDescInfo.filterDtype, convDescInfo.outputDtype};
    if (convDescInfo.hasBias) {
        convDtypes.emplace_back(convDescInfo.biasDtype);
    }
    const auto& convSupportList = CONV_SUPPORT_DTYPES_MAP.at(ConvFusionUtilsPass::GetArchKey());
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSupportList<DataType>(convSupportList, convDtypes),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D dtype not supported, no fusion."), return false);

    return true;
}

std::set<AscendString> Conv2dToConv2dV2FusionPass::GetNodeTypes() const { return {ConvFusionUtils::CONV2D}; }

void Conv2dToConv2dV2FusionPass::PrintGraphStructure() const
{
    OP_LOGI(convDescInfo.nodeNameStr, "graph structure: cube node: [%s] -> Conv2DV2.",
            convDescInfo.nodeNameStr.c_str());
}

bool Conv2dToConv2dV2FusionPass::AdjustLayout(const GraphPtr& graph, GNode& fusedNode)
{
    FUSION_PASS_CHECK_NOLOG(!AdjustConvInputLayout(graph, fusedNode), return false);

    auto outNodes = fusedNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(outNodes.size() != 1, OP_LOGD(convDescInfo.nodeNameStr, "Output consumers != 1, skip transpose."),
                      return true);
    auto postNode = outNodes[0].first;
    FUSION_PASS_CHECK_NOLOG(!CheckTransposeValid(*postNode), return true);

    GNode transposeNode = *postNode;
    TensorDesc transOutDesc;
    FUSION_PASS_CHECK(transposeNode.GetOutputDesc(OUTPUT_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get Transpose output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!RemoveTransposeNode(graph, transposeNode), return false);
    FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(OUTPUT_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update fused node output desc failed."), return false);
    OP_LOGD(convDescInfo.nodeNameStr, "AdjustLayout post transpose success.");
    return true;
}

bool Conv2dToConv2dV2FusionPass::CheckTransposeValid(const GNode& transposeNode, bool isPreFusion)
{
    AscendString nodeType;
    FUSION_PASS_CHECK(transposeNode.GetType(nodeType) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Get node type failed."), return false);
    if (nodeType != "Transpose") {
        return false;
    }

    if (isPreFusion) {
        auto outNodes = transposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
        FUSION_PASS_CHECK(outNodes.size() != 1,
                          OP_LOGD(convDescInfo.nodeNameStr, "Pre-fusion transpose output size != 1."), return false);
    }

    TensorDesc inDesc;
    TensorDesc outDesc;
    FUSION_PASS_CHECK(transposeNode.GetInputDesc(INPUT_INDEX_0, inDesc) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Get transpose input desc failed."), return false);
    FUSION_PASS_CHECK(transposeNode.GetOutputDesc(OUTPUT_INDEX, outDesc) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Get transpose output desc failed."), return false);

    auto inFormat = static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(inDesc.GetFormat())));
    auto outFormat = static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(outDesc.GetFormat())));
    bool formatMatch = (inFormat == FORMAT_NCHW && outFormat == FORMAT_NHWC) ||
                       (inFormat == FORMAT_NHWC && outFormat == FORMAT_NCHW);
    return inDesc.GetDataType() == DT_FLOAT16 && outDesc.GetDataType() == DT_FLOAT16 && formatMatch;
}

bool Conv2dToConv2dV2FusionPass::RemoveTransposeNode(const GraphPtr& graph, GNode& transposeNode)
{
    auto inPair = transposeNode.GetInDataNodesAndPortIndexs(INPUT_INDEX_0);
    FUSION_PASS_CHECK(inPair.first == nullptr,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get transpose input producer failed."), return false);
    auto producer = inPair.first;
    int32_t producerPort = inPair.second;

    auto outNodes = transposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);

    FUSION_PASS_CHECK(graph->RemoveEdge(*producer, producerPort, transposeNode, INPUT_INDEX_0) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove transpose input edge failed."), return false);

    for (auto& outPair : outNodes) {
        if (outPair.first == nullptr) {
            continue;
        }
        FUSION_PASS_CHECK(
            graph->RemoveEdge(transposeNode, OUTPUT_INDEX, *outPair.first, outPair.second) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Remove transpose output edge failed."), return false);
        FUSION_PASS_CHECK(graph->AddDataEdge(*producer, producerPort, *outPair.first, outPair.second) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Add bypass edge failed."), return false);
    }

    FUSION_PASS_CHECK(graph->RemoveNode(transposeNode) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove transpose node failed."), return false);
    return true;
}

bool Conv2dToConv2dV2FusionPass::AdjustConvInputLayout(const GraphPtr& graph, GNode& convNode)
{
    auto inPair = convNode.GetInDataNodesAndPortIndexs(INPUT_FMAP_INDEX);
    FUSION_PASS_CHECK(inPair.first == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "Get conv input producer failed."),
                      return true);

    GNode preNode = *inPair.first;
    if (!CheckTransposeValid(preNode, true)) {
        return true;
    }

    TensorDesc transInDesc;
    TensorDesc transOutDesc;
    (void)preNode.GetInputDesc(INPUT_INDEX_0, transInDesc);
    (void)preNode.GetOutputDesc(OUTPUT_INDEX, transOutDesc);
    auto transInFormat = static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(transInDesc.GetFormat())));
    auto transOutFormat = static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(transOutDesc.GetFormat())));

    FUSION_PASS_CHECK_NOLOG(!RemoveTransposeNode(graph, preNode), return false);

    FUSION_PASS_CHECK(convNode.UpdateInputDesc(INPUT_FMAP_INDEX, transInDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update conv input desc failed."), return false);

    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    if (convNode.GetAttr(STRIDES, strides) == GRAPH_SUCCESS &&
        convNode.GetAttr(DILATIONS, dilations) == GRAPH_SUCCESS && strides.size() == 4 && dilations.size() == 4) {
        if (transInFormat == FORMAT_NCHW && transOutFormat == FORMAT_NHWC) {
            strides = ReorderNhwcToNchw(strides);
            dilations = ReorderNhwcToNchw(dilations);
            (void)convNode.SetAttr(STRIDES, strides);
            (void)convNode.SetAttr(DILATIONS, dilations);
        } else if (transInFormat == FORMAT_NHWC && transOutFormat == FORMAT_NCHW) {
            strides = ReorderNchwToNhwc(strides);
            dilations = ReorderNchwToNhwc(dilations);
            (void)convNode.SetAttr(STRIDES, strides);
            (void)convNode.SetAttr(DILATIONS, dilations);
        }
    }
    OP_LOGD(convDescInfo.nodeNameStr, "AdjustConvInputLayout pre transpose success.");
    return true;
}

std::vector<int64_t> Conv2dToConv2dV2FusionPass::ReorderNchwToNhwc(const std::vector<int64_t>& attr)
{
    return {attr[0], attr[2], attr[3], attr[1]};
}

std::vector<int64_t> Conv2dToConv2dV2FusionPass::ReorderNhwcToNchw(const std::vector<int64_t>& attr)
{
    return {attr[0], attr[3], attr[1], attr[2]};
}

bool Conv2dToConv2dV2FusionPass::CreateConv2DV2Node(const GraphPtr& graph, const GNode& convNode,
                                                    GNode& newConv2dV2Node)
{
    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(convNode, baseAttrs, convDescInfo), return false);

    newConv2dV2Node = es::CompliantNodeBuilder(graph.get())
                          .OpType(ConvFusionUtils::CONV2DV2.GetString())
                          .Name((convDescInfo.nodeNameStr + "_to_Conv2DV2").c_str())
                          .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                        {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                        {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                          .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .Build();

    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::UpdateInputDesc(&newConv2dV2Node, convDescInfo), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.UpdateOutputDesc(OUTPUT_INDEX, convDescInfo.outputDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update Conv2DV2 output tensor desc failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(OP_IMPL_MODE_ENUM, baseAttrs.opImplModeEnum) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set _op_impl_mode_enum for Conv2DV2 failed."), return false);

    int64_t fixedShiftValue = 0;
    (void)convNode.GetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue);
    if (fixedShiftValue == 0) {
        fixedShiftValue = (convDescInfo.filterDtype == DT_FLOAT16) ? FIXED_SHIFT_VALUE_DEFAULT_A16W16 :
                                                                     FIXED_SHIFT_VALUE_DEFAULT_A16W8;
    }
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set fixed_shift_value for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(STRIDES, baseAttrs.strides) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set strides for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(PADS, baseAttrs.pads) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set pads for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(DILATIONS, baseAttrs.dilations) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set dilations for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(GROUPS, baseAttrs.groups) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set groups for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(OFFSET_X, baseAttrs.offsetX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set offset_x for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(DATA_FORMAT, baseAttrs.dataFormat) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set data_format for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(PAD_MODE, baseAttrs.padMode) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set pad_mode for Conv2DV2 failed."), return false);
    FUSION_PASS_CHECK(newConv2dV2Node.SetAttr(ENABLE_HF32, baseAttrs.enableHf32) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set enable_hf32 for Conv2DV2 failed."), return false);
    return true;
}

bool Conv2dToConv2dV2FusionPass::RelinkConvEdges(const GraphPtr& graph, GNode& convNode, GNode& newConv2dV2Node)
{
    for (size_t i = 0; i < convNode.GetInputsSize(); ++i) {
        auto inPair = convNode.GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        if (inPair.first != nullptr) {
            FUSION_PASS_CHECK(
                graph->RemoveEdge(*inPair.first, inPair.second, convNode, static_cast<int32_t>(i)) != GRAPH_SUCCESS,
                OP_LOGE(convDescInfo.nodeNameStr, "Remove old input edge failed."), return false);
            FUSION_PASS_CHECK(graph->AddDataEdge(*inPair.first, inPair.second, newConv2dV2Node,
                                                 static_cast<int32_t>(i)) != GRAPH_SUCCESS,
                              OP_LOGE(convDescInfo.nodeNameStr, "Add new input edge failed."), return false);
        }
    }
    auto outNodes = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& outPair : outNodes) {
        if (outPair.first != nullptr) {
            FUSION_PASS_CHECK(
                graph->RemoveEdge(convNode, OUTPUT_INDEX, *outPair.first, outPair.second) != GRAPH_SUCCESS,
                OP_LOGE(convDescInfo.nodeNameStr, "Remove old output edge failed."), return false);
            FUSION_PASS_CHECK(
                graph->AddDataEdge(newConv2dV2Node, OUTPUT_INDEX, *outPair.first, outPair.second) != GRAPH_SUCCESS,
                OP_LOGE(convDescInfo.nodeNameStr, "Add new output edge failed."), return false);
        }
    }
    return true;
}

bool Conv2dToConv2dV2FusionPass::ConvFusionReplaceImpl(GraphPtr& graph, GNode& convNode, CustomPassContext& passContext)
{
    FUSION_PASS_CHECK(graph == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Graph is nullptr."), return false);

    std::vector<GNode> nodesBeforeFuse = {convNode};

    AscendString failedReason;
#if GE_COMPILER_VERSION_NUM >= 90100000U
    FUSION_PASS_CHECK(!ge::fusion::GraphFuseInspectorUtils::CanFuse(nodesBeforeFuse, failedReason),
                      OP_LOGD(convDescInfo.nodeNameStr, "CanFuse failed, reason: %s.", failedReason.GetString()),
                      return false);
#endif

    GNode newConv2dV2Node;
    FUSION_PASS_CHECK_NOLOG(!CreateConv2DV2Node(graph, convNode, newConv2dV2Node), return false);
    FUSION_PASS_CHECK_NOLOG(!RelinkConvEdges(graph, convNode, newConv2dV2Node), return false);
    FUSION_PASS_CHECK_NOLOG(!AdjustLayout(graph, newConv2dV2Node), return false);

    std::vector<GNode> nodesAfterFuse = {newConv2dV2Node};
#if GE_COMPILER_VERSION_NUM >= 90100000U
    FUSION_PASS_CHECK(
        ge::fusion::GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, nodesAfterFuse, passContext) != SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "ReportFuse failed."), return false);
#endif

    FUSION_PASS_CHECK(graph->RemoveNode(convNode) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove old Conv2D node failed."), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Conv2dToConv2dV2FusionPass replace success.");
    return true;
}

#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(Conv2dToConv2dV2FusionPass).Stage(CustomPassStage::kCompatibleInherited);
#endif
} // namespace Ops
