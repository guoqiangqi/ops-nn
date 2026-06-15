/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv2d_backprop_filter_to_v3_fusion_pass.h"

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace ConvBackpropFusionUtils;

namespace {
constexpr size_t kXIndex = 0;
constexpr size_t kFilterSizeIndex = 1;
constexpr size_t kOutBackpropIndex = 2;
constexpr size_t kConv2dBpFilterInputNum = 3;

constexpr int64_t kFilterSizeDim2d = 4;
constexpr int64_t kFilterSizeDim3d = 5;

void ExpandAttrs(std::vector<int64_t>& strides, std::vector<int64_t>& pads,
                 std::vector<int64_t>& dilations, std::string& dataFormat)
{
    if (dataFormat == "NCHW") {
        strides.insert(strides.begin() + D_DIM_NCDHW_INDEX, EXPAND_AXIS_DEFAULT_VALUE);
        dilations.insert(dilations.begin() + D_DIM_NCDHW_INDEX, EXPAND_AXIS_DEFAULT_VALUE);
    } else if (dataFormat == "NHWC") {
        strides.insert(strides.begin() + D_DIM_NDHWC_INDEX, EXPAND_AXIS_DEFAULT_VALUE);
        dilations.insert(dilations.begin() + D_DIM_NDHWC_INDEX, EXPAND_AXIS_DEFAULT_VALUE);
    } else if (dataFormat == "HWCN") {
        strides.insert(strides.begin(), EXPAND_AXIS_DEFAULT_VALUE);
        dilations.insert(dilations.begin(), EXPAND_AXIS_DEFAULT_VALUE);
    }
    pads.insert(pads.begin(), EXPAND_PAD_INSERT_COUNT, EXPAND_PAD_DEFAULT_VALUE);
    dataFormat = ConvBackpropFusionUtilsPass::Get3DDataFormatStr(dataFormat);
}

TensorDesc ExpandFilterSizeDesc(const TensorDesc& filterSizeDesc)
{
    TensorDesc filterSize3DDesc = filterSizeDesc;
    auto shapeDims = filterSizeDesc.GetShape().GetDims();
    if (shapeDims.size() > 0 && shapeDims[0] == kFilterSizeDim2d) {
        shapeDims[0] = kFilterSizeDim3d;
        filterSize3DDesc.SetShape(Shape(shapeDims));
        filterSize3DDesc.SetOriginShape(Shape(shapeDims));
    }
    return filterSize3DDesc;
}

} // namespace

AscendString Conv2DBackpropFilterToV3FusionPass::GetNodeType() const
{
    return CONV2D_BP_FILTER_TO_V3_PASS;
}

bool Conv2DBackpropFilterToV3FusionPass::GetNodeAttrs(const ge::GNode& node)
{
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeAttrs(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeAttrs failed"), return false);
    ExpandAttrs(convBpAttr.strides, convBpAttr.pads, convBpAttr.dilations, convBpAttr.dataFormat);
    return true;
}

bool Conv2DBackpropFilterToV3FusionPass::CheckTransposeNeeded()
{
    return true;
}

bool Conv2DBackpropFilterToV3FusionPass::BuildConv3DBackpropFilterNode(
    EsGraphBuilder& builder,
    EsTensorHolder& iFilterSize,
    UnsqueezeNodeInfo& unsqueezeXInfo,
    UnsqueezeNodeInfo& unsqueezeGradOutputInfo,
    const std::string& nodeNamePrefix,
    GNode& outNode, TensorDesc& output3DDesc)
{
    auto* cGraph = builder.GetCGraphBuilder()->GetGraph();

    output3DDesc.SetFormat(ConvBackpropFusionUtilsPass::Get3DFormat(outputDesc.GetFormat()));
    output3DDesc.SetOriginFormat(ConvBackpropFusionUtilsPass::Get3DFormat(outputDesc.GetOriginFormat()));
    output3DDesc.SetDataType(outputDesc.GetDataType());
    output3DDesc.SetShape(ConvBackpropFusionUtilsPass::Get3DShape(outputDesc.GetShape(), outputDesc.GetFormat()));
    output3DDesc.SetOriginShape(ConvBackpropFusionUtilsPass::Get3DShape(outputDesc.GetOriginShape(),
                                                                         outputDesc.GetOriginFormat()));

    std::string conv3dBpFilterName = nodeNamePrefix + "_to_Conv3DBackpropFilter";
    outNode = CompliantNodeBuilder(cGraph)
        .OpType("Conv3DBackpropFilter")
        .Name(conv3dBpFilterName.c_str())
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter_size", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, unsqueezeXInfo.node,
        0, outNode, static_cast<int32_t>(kXIndex)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for unsqueeze x failed"), return false);

    auto* filterSizeProducer = iFilterSize.GetProducer();
    OP_CHECK_IF(filterSizeProducer == nullptr,
        OP_LOGE(GetNodeType().GetString(), "Filter_size producer is nullptr"), return false);
    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, *filterSizeProducer,
        iFilterSize.GetProducerOutIndex(), outNode,
        static_cast<int32_t>(kFilterSizeIndex)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for filter_size failed"), return false);

    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, unsqueezeGradOutputInfo.node,
        0, outNode, static_cast<int32_t>(kOutBackpropIndex)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for unsqueeze grad_output failed"), return false);

    TensorDesc filterSize3DDesc = ExpandFilterSizeDesc(input1Desc);
    SetConv3DBackpropFilterAttrsAndDescs(outNode, filterSize3DDesc,
                                          unsqueezeXInfo.outDesc,
                                          unsqueezeGradOutputInfo.outDesc, output3DDesc);

    return true;
}

void Conv2DBackpropFilterToV3FusionPass::SetConv3DBackpropFilterAttrsAndDescs(
    GNode& outNode,
    const TensorDesc& filterSize3DDesc,
    const TensorDesc& unsqueezeXOutDesc,
    const TensorDesc& unsqueezeGradOutputOutDesc,
    const TensorDesc& output3DDesc)
{
    outNode.SetAttr("strides", convBpAttr.strides);
    outNode.SetAttr("pads", convBpAttr.pads);
    outNode.SetAttr("dilations", convBpAttr.dilations);
    outNode.SetAttr("groups", convBpAttr.groups);
    AscendString fmt = convBpAttr.dataFormat.c_str();
    outNode.SetAttr("data_format", fmt);
    outNode.SetAttr("_op_impl_mode_enum", convBpAttr.opImplModeEnum);
    outNode.SetAttr("enable_hf32", convBpAttr.hf32);

    outNode.UpdateInputDesc(kXIndex, unsqueezeXOutDesc);
    outNode.UpdateInputDesc(kFilterSizeIndex, filterSize3DDesc);
    outNode.UpdateInputDesc(kOutBackpropIndex, unsqueezeGradOutputOutDesc);
    outNode.UpdateOutputDesc(OUTPUT_INDEX, output3DDesc);
}

GraphUniqPtr Conv2DBackpropFilterToV3FusionPass::Replacement(const GNode& convBpFilterNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    OP_CHECK_IF(!GetNodeDesc(convBpFilterNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeDesc failed"), return nullptr);

    OP_CHECK_IF(!GetNodeAttrs(convBpFilterNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed"), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    auto [iX, iFilterSize, iGradOutput] = builder.CreateInputs<kConv2dBpFilterInputNum>();

    AscendString matchedNodeName;
    convBpFilterNode.GetName(matchedNodeName);
    std::string nodeNamePrefix = matchedNodeName.GetString();

    UnsqueezeNodeInfo unsqueezeXInfo;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::CreateUnsqueezeNode(builder, iX, input0Desc,
                 nodeNamePrefix + "_Unsqueeze_0", unsqueezeXInfo, GetNodeType()),
                 OP_LOGE(GetNodeType().GetString(), "Create unsqueeze x node failed"), return nullptr);

    UnsqueezeNodeInfo unsqueezeGradOutputInfo;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::CreateUnsqueezeNode(builder, iGradOutput, input2Desc,
                 nodeNamePrefix + "_Unsqueeze_1", unsqueezeGradOutputInfo, GetNodeType()),
                 OP_LOGE(GetNodeType().GetString(), "Create unsqueeze grad_output node failed"), return nullptr);

    GNode conv3dBpFilterNode;
    TensorDesc output3DDesc;
    OP_CHECK_IF(!BuildConv3DBackpropFilterNode(builder, iFilterSize,
                 unsqueezeXInfo, unsqueezeGradOutputInfo,
                 nodeNamePrefix, conv3dBpFilterNode, output3DDesc),
                 OP_LOGE(GetNodeType().GetString(), "Build Conv3DBackpropFilter node failed"), return nullptr);

    GNode squeezeNode;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::BuildSqueezeNode(builder, conv3dBpFilterNode, output3DDesc,
                 outputDesc, nodeNamePrefix, squeezeNode, GetNodeType()),
                 OP_LOGE(GetNodeType().GetString(), "Build Squeeze node failed"), return nullptr);

    auto rSqueezeOutput = EsTensorHolder(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(squeezeNode, OUTPUT_INDEX));
    std::vector<EsTensorHolder> outputs = {rSqueezeOutput};
    OP_LOGD(GetNodeType().GetString(), "Conv2DBackpropFilter trans to Conv3DBackpropFilter fusion success!");
    return builder.BuildAndReset(outputs);
}

REG_DECOMPOSE_PASS(Conv2DBackpropFilterToV3FusionPass, {CONV2D_BACKPROP_FILTER})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
