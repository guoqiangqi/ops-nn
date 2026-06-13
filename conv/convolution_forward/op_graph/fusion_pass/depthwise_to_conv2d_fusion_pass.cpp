/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "depthwise_to_conv2d_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "graph/graph.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace DepthwiseToConv2dFusion;
using namespace ge;
using namespace fusion;

void DepthwiseToConv2dFusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    isNdSoc = false;
    fmapChannel = 0;
    convDescInfo = ConvDescInfo();
    depthwiseAttrs = ConvBaseAttrs();
}

bool DepthwiseToConv2dFusionPass::CheckDynamicShape() const
{
    if (isNdSoc) {
        return true;
    }

    FUSION_PASS_CHECK(!ConvFusionUtilsPass::IsUnknownShape(convDescInfo.fmapDesc),
        OP_LOGD(convDescInfo.nodeNameStr, "Only support dynamic mode on non-ND soc."), return false);

    return true;
}

bool DepthwiseToConv2dFusionPass::GetFmapChannel()
{
    auto originFormat = convDescInfo.fmapDesc.GetOriginFormat();
    auto inputShape = convDescInfo.fmapDesc.GetOriginShape().GetDims();
    FUSION_PASS_CHECK(inputShape.size() != MAX_DIM_NUM,
        OP_LOGE(convDescInfo.nodeNameStr, "fmap origin shape dim not equal to 4."), return false);

    if (originFormat == Format::FORMAT_NCHW) {
        fmapChannel = inputShape[FMAP_CHANNEL_NCHW_INDEX];
    } else if (originFormat == Format::FORMAT_NHWC) {
        fmapChannel = inputShape[FMAP_CHANNEL_NHWC_INDEX];
    } else {
        OP_LOGE(convDescInfo.nodeNameStr, "DepthwiseToConv2dFusionPass not support format [%s].",
            TypeUtils::FormatToAscendString(originFormat).GetString());
        return false;
    }

    FUSION_PASS_CHECK(fmapChannel == -1,
        OP_LOGD(convDescInfo.nodeNameStr, "DepthwiseToConv2dFusionPass not support fmapChannel is -1."),
        return false);

    return true;
}

bool DepthwiseToConv2dFusionPass::GetDepthwiseConvAttrs(const GNode &depthwiseNode)
{
    depthwiseAttrs = ConvBaseAttrs();
    FUSION_PASS_CHECK(depthwiseNode.GetAttr(STRIDES, depthwiseAttrs.strides) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Get strides failed."), return false);
    FUSION_PASS_CHECK(depthwiseNode.GetAttr(PADS, depthwiseAttrs.pads) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Get pads failed."), return false);
    FUSION_PASS_CHECK(depthwiseNode.GetAttr(DILATIONS, depthwiseAttrs.dilations) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Get dilations failed."), return false);
    FUSION_PASS_CHECK(depthwiseNode.GetAttr(DATA_FORMAT, depthwiseAttrs.dataFormat) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Get data_format failed."), return false);

    if (isNdSoc) {
        FUSION_PASS_CHECK(depthwiseNode.GetAttr(OFFSET_X, depthwiseAttrs.offsetX) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Get offset_x failed."), return false);
    }

    depthwiseNode.GetAttr(PADDING, depthwiseAttrs.padding);
    return true;
}

bool DepthwiseToConv2dFusionPass::MeetRequirements(const GNode &depthwiseNode)
{
    InitMember();

    isNdSoc = ConvFusionUtilsPass::CheckSocList(ND_SOC_LIST, npuArch);
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvDescInfo(depthwiseNode, convDescInfo), return false);
    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do DepthwiseToConv2dFusionPass.");

    FUSION_PASS_CHECK_NOLOG(!CheckDynamicShape(), return false);
    FUSION_PASS_CHECK_NOLOG(!GetFmapChannel(), return false);
    FUSION_PASS_CHECK_NOLOG(!GetDepthwiseConvAttrs(depthwiseNode), return false);

    return true;
}

GraphUniqPtr DepthwiseToConv2dFusionPass::Replacement(const GNode &depthwiseNode)
{
    auto graphBuilder = es::EsGraphBuilder("replacement");
    auto [fmap, filter] = graphBuilder.CreateInputs<REQUIRED_INPUT_NUMS>();
    es::EsTensorHolder biasHolder;
    if (convDescInfo.hasBias) {
        biasHolder = graphBuilder.CreateInput(static_cast<int64_t>(INPUT_BIAS_INDEX));
    }

    auto *replaceGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode conv2dNode = es::CompliantNodeBuilder(replaceGraph)
        .OpType(CONV2D.GetString())
        .Name("Conv2D")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    FUSION_PASS_CHECK(
        replaceGraph->AddDataEdge(*fmap.GetProducer(), fmap.GetProducerOutIndex(), conv2dNode, INPUT_FMAP_INDEX) !=
            GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Add fmap edge failed."), return nullptr);
    FUSION_PASS_CHECK(
        replaceGraph->AddDataEdge(*filter.GetProducer(), filter.GetProducerOutIndex(), conv2dNode,
            INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Add filter edge failed."), return nullptr);
    if (convDescInfo.hasBias) {
        FUSION_PASS_CHECK(
            replaceGraph->AddDataEdge(*biasHolder.GetProducer(), biasHolder.GetProducerOutIndex(), conv2dNode,
                INPUT_BIAS_INDEX) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Add bias edge failed."), return nullptr);
    }

    FUSION_PASS_CHECK_NOLOG(!SetConv2dAttrs(conv2dNode, depthwiseNode), return nullptr);
    FUSION_PASS_CHECK_NOLOG(!UpdateConv2dDesc(conv2dNode), return nullptr);

    auto *yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(conv2dNode, OUTPUT_INDEX);
    FUSION_PASS_CHECK(yHolder == nullptr,
        OP_LOGE(convDescInfo.nodeNameStr, "Get Conv2D output tensor holder failed."), return nullptr);

    return graphBuilder.BuildAndReset({es::EsTensorHolder(yHolder)});
}

bool DepthwiseToConv2dFusionPass::SetConv2dAttrs(GNode &conv2dNode, const GNode &depthwiseNode)
{
    FUSION_PASS_CHECK(conv2dNode.SetAttr(STRIDES, depthwiseAttrs.strides) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set strides failed."), return false);
    FUSION_PASS_CHECK(conv2dNode.SetAttr(PADS, depthwiseAttrs.pads) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set pads failed."), return false);
    FUSION_PASS_CHECK(conv2dNode.SetAttr(DILATIONS, depthwiseAttrs.dilations) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set dilations failed."), return false);
    FUSION_PASS_CHECK(conv2dNode.SetAttr(DATA_FORMAT, depthwiseAttrs.dataFormat) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set data_format failed."), return false);
    FUSION_PASS_CHECK(conv2dNode.SetAttr(GROUPS, fmapChannel) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set groups failed."), return false);
    if (isNdSoc) {
        FUSION_PASS_CHECK(conv2dNode.SetAttr(OFFSET_X, depthwiseAttrs.offsetX) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Set offset_x failed."), return false);
    }
    FUSION_PASS_CHECK(conv2dNode.SetAttr(PADDING, depthwiseAttrs.padding) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set padding failed."), return false);

    int64_t opImplModeEnum = 0;
    if (depthwiseNode.GetAttr(OP_IMPL_MODE_ENUM, opImplModeEnum) == GRAPH_SUCCESS) {
        (void)conv2dNode.SetAttr(OP_IMPL_MODE_ENUM, opImplModeEnum);
    }

    return true;
}

bool DepthwiseToConv2dFusionPass::UpdateConv2dDesc(GNode &conv2dNode)
{
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::UpdateInputDesc(&conv2dNode, convDescInfo), return false);
    FUSION_PASS_CHECK(conv2dNode.UpdateOutputDesc(OUTPUT_INDEX, convDescInfo.outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Update Conv2D output tensor desc failed."), return false);

    return true;
}

#if GE_COMPILER_VERSION_NUM >= 90000000U
REG_DECOMPOSE_PASS(DepthwiseToConv2dFusionPass, {DepthwiseToConv2dFusion::DEPTHWISE_CONV2D})
    .Stage(CustomPassStage::kCompatibleInherited);
#endif

} // namespace Ops
