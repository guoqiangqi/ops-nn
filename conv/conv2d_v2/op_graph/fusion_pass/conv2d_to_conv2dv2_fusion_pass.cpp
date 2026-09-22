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
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AdjustConvInputLayout(graph, fusedNode, npuArch), return false);

    auto outNodes = fusedNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(outNodes.size() != 1, OP_LOGD(convDescInfo.nodeNameStr, "Output consumers != 1, skip transpose."),
                      return true);
    auto postNode = outNodes[0].first;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::CheckTransposeValid(*postNode), return true);

    GNode transposeNode = *postNode;
    TensorDesc transOutDesc;
    FUSION_PASS_CHECK(transposeNode.GetOutputDesc(OUTPUT_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get Transpose output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::RemoveTransposeNode(graph, transposeNode), return false);
    FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(OUTPUT_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update fused node output desc failed."), return false);
    OP_LOGD(convDescInfo.nodeNameStr, "AdjustLayout post transpose success.");
    return true;
}

std::unique_ptr<SubgraphBoundary> Conv2dToConv2dV2FusionPass::ConstructBoundary(const GNode& convNode)
{
    auto boundary = std::make_unique<SubgraphBoundary>();
    for (size_t i = 0; i < convNode.GetInputsSize(); ++i) {
        SubgraphInput subgraphInput;
        FUSION_PASS_CHECK(subgraphInput.AddInput({convNode, static_cast<int64_t>(i)}) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Create SubgraphInput for input %zu failed.", i),
                          return nullptr);
        FUSION_PASS_CHECK(boundary->AddInput(static_cast<int64_t>(i), std::move(subgraphInput)) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Add boundary input %zu failed.", i), return nullptr);
    }
    SubgraphOutput subgraphOutput;
    FUSION_PASS_CHECK(subgraphOutput.SetOutput({convNode, OUTPUT_INDEX}) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Create SubgraphOutput failed."), return nullptr);
    FUSION_PASS_CHECK(boundary->AddOutput(OUTPUT_INDEX, std::move(subgraphOutput)) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add boundary output failed."), return nullptr);
    return boundary;
}

GraphUniqPtr Conv2dToConv2dV2FusionPass::Replacement(const GNode& convNode)
{
    auto graphBuilder = es::EsGraphBuilder("replacement");

    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(convNode, baseAttrs, convDescInfo), return nullptr);

    auto [fmap, filter] = graphBuilder.CreateInputs<REQUIRED_INPUT_NUMS>();
    auto bias = convDescInfo.hasBias ? graphBuilder.CreateInput(static_cast<int64_t>(INPUT_BIAS_INDEX)) : nullptr;

    auto conv2dV2 = es::Conv2DV2(fmap, filter, bias, nullptr, baseAttrs.strides, baseAttrs.pads, baseAttrs.dilations,
                                 baseAttrs.groups, baseAttrs.dataFormat.GetString(), baseAttrs.offsetX,
                                 baseAttrs.padMode.GetString(), baseAttrs.enableHf32);

    auto conv2dV2Node = conv2dV2.GetProducer();
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::UpdateInputDesc(conv2dV2Node, convDescInfo), return nullptr);
    FUSION_PASS_CHECK(conv2dV2Node->UpdateOutputDesc(OUTPUT_INDEX, convDescInfo.outputDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update Conv2DV2 output tensor desc failed."), return nullptr);
    FUSION_PASS_CHECK(conv2dV2Node->SetAttr(OP_IMPL_MODE_ENUM, baseAttrs.opImplModeEnum) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set _op_impl_mode_enum for Conv2DV2 failed."), return nullptr);

    int64_t fixedShiftValue = 0;
    (void)convNode.GetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue);
    if (fixedShiftValue == 0) {
        fixedShiftValue = (convDescInfo.filterDtype == DT_FLOAT16) ? FIXED_SHIFT_VALUE_DEFAULT_A16W16 :
                                                                     FIXED_SHIFT_VALUE_DEFAULT_A16W8;
    }
    FUSION_PASS_CHECK(conv2dV2Node->SetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set fixed_shift_value for Conv2DV2 failed."), return nullptr);

    (void)ConvFusionUtilsPass::CopyConvOtherAttrs(convNode, *conv2dV2Node);

    return graphBuilder.BuildAndReset({conv2dV2});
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

    auto boundary = ConstructBoundary(convNode);
    FUSION_PASS_CHECK(boundary == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Construct boundary failed."),
                      return false);

    auto replacement = Replacement(convNode);
    FUSION_PASS_CHECK(replacement == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Construct replacement failed."),
                      return false);

    auto conv2dV2NamesBefore = ConvFusionUtilsPass::CollectNodeTypeNames(graph, ConvFusionUtils::CONV2DV2);

#if GE_COMPILER_VERSION_NUM >= 90100000U
    FUSION_PASS_CHECK(SubgraphRewriter::Replace(*boundary, *replacement, passContext) != SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "SubgraphRewriter::Replace failed."), return false);
#endif

    GNode newConv2dV2Node;
    FUSION_PASS_CHECK(
        !ConvFusionUtilsPass::FindNewNodeOfType(graph, ConvFusionUtils::CONV2DV2, conv2dV2NamesBefore, newConv2dV2Node),
        OP_LOGE(convDescInfo.nodeNameStr, "Find new Conv2DV2 node after replace failed."), return false);

    FUSION_PASS_CHECK_NOLOG(!AdjustLayout(graph, newConv2dV2Node), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Conv2dToConv2dV2FusionPass replace success.");
    return true;
}

#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(Conv2dToConv2dV2FusionPass).Stage(CustomPassStage::kCompatibleInherited);
#endif
} // namespace Ops
