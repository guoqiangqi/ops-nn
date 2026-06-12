/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv2d_transpose_to_v2_fusion_pass.h"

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
const AscendString PASS_NAME = "Conv2DTransposeToV2FusionPass";
const AscendString CONV2D_TRANSPOSE = "Conv2DTranspose";

constexpr size_t INPUT_SIZE_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t FILTER_INDEX = 2;
constexpr size_t BIAS_INDEX = 3;
constexpr size_t OFFSET_W_INDEX = 4;
constexpr size_t CONV2D_TRANSPOSE_INPUT_NUM = 3;

constexpr int64_t DEFAULT_OFFSET_X = 0;
constexpr int32_t kDimNum = 5;
constexpr int32_t kInputDim = 4;
constexpr int32_t kFilterDim = 4;
constexpr int32_t kOutputDim = 4;
constexpr int32_t kPadTimes = 2;
constexpr int64_t kDefaultValue = 1;
constexpr int64_t kDefaultOutpadValue = 0;
constexpr int32_t kNcdhwDIndex = 2;
constexpr int32_t kNdhwcDIndex = 1;

int32_t GetExpandAxis(Format format2D)
{
    if (format2D == FORMAT_NCHW) {
        return kNcdhwDIndex;
    } else if (format2D == FORMAT_NHWC) {
        return kNdhwcDIndex;
    }
    return 0;
}

Format Get3DFormat(Format format2D)
{
    if (format2D == FORMAT_NHWC) {
        return FORMAT_NDHWC;
    } else if (format2D == FORMAT_NCHW) {
        return FORMAT_NCDHW;
    } else if (format2D == FORMAT_HWCN) {
        return FORMAT_DHWCN;
    }
    return FORMAT_ND;
}

std::string Get3DDataFormatStr(const std::string& format2D)
{
    if (format2D == "NCHW") {
        return "NCDHW";
    } else if (format2D == "NHWC") {
        return "NDHWC";
    } else if (format2D == "HWCN") {
        return "DHWCN";
    }
    return format2D;
}

Shape Get3DShape(const Shape& shape2D, Format format2D)
{
    auto dims = shape2D.GetDims();
    if (format2D == FORMAT_NHWC) {
        dims.insert(dims.begin() + kNdhwcDIndex, kDefaultValue);
    } else if (format2D == FORMAT_HWCN) {
        dims.insert(dims.begin(), kDefaultValue);
    } else if (format2D == FORMAT_NCHW) {
        dims.insert(dims.begin() + kNcdhwDIndex, kDefaultValue);
    }
    return Shape(dims);
}

void ExpandAttrs(std::vector<int64_t>& strides, std::vector<int64_t>& pads,
                 std::vector<int64_t>& dilations, std::vector<int64_t>& outputPadding,
                 std::string& dataFormat)
{
    if (dataFormat == "NCHW") {
        strides.insert(strides.begin() + kNcdhwDIndex, kDefaultValue);
        dilations.insert(dilations.begin() + kNcdhwDIndex, kDefaultValue);
        outputPadding.insert(outputPadding.begin() + kNcdhwDIndex, kDefaultOutpadValue);
    } else if (dataFormat == "NHWC") {
        strides.insert(strides.begin() + kNdhwcDIndex, kDefaultValue);
        dilations.insert(dilations.begin() + kNdhwcDIndex, kDefaultValue);
        outputPadding.insert(outputPadding.begin() + kNdhwcDIndex, kDefaultOutpadValue);
    } else if (dataFormat == "HWCN") {
        strides.insert(strides.begin(), kDefaultValue);
        dilations.insert(dilations.begin(), kDefaultValue);
        outputPadding.insert(outputPadding.begin(), kDefaultOutpadValue);
    }

    pads.insert(pads.begin(), kPadTimes, kDefaultOutpadValue);
    dataFormat = Get3DDataFormatStr(dataFormat);
}
} // namespace

AscendString Conv2DTransposeToV2FusionPass::GetNodeType() const
{
    return PASS_NAME;
}

bool Conv2DTransposeToV2FusionPass::CheckSocAndIntrinsic()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    OP_CHECK_IF(
        fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OP_LOGD(GetNodeType().GetString(), "Can't get platformInfo."), return false);

    bool supportOut2L1Dn2Nz = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") !=
                               platformInfo.ai_core_intrinsic_dtype_map.end();
    OP_CHECK_IF(!supportOut2L1Dn2Nz,
        OP_LOGD(GetNodeType().GetString(), "Does not support current SOC version."), return false);

    return true;
}

bool Conv2DTransposeToV2FusionPass::IsInputInt8(const GNode& matchedNode)
{
    TensorDesc xDesc;
    OP_CHECK_IF(matchedNode.GetInputDesc(X_INDEX, xDesc) != GRAPH_SUCCESS,
        OP_LOGD(GetNodeType().GetString(), "Failed to get x desc."), return false);
    TensorDesc filterDesc;
    OP_CHECK_IF(matchedNode.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS,
        OP_LOGD(GetNodeType().GetString(), "Failed to get filter desc."), return false);
    OP_CHECK_IF(xDesc.GetDataType() == DT_INT8 || filterDesc.GetDataType() == DT_INT8,
        OP_LOGD(GetNodeType().GetString(), "Input dtype is INT8, skip fusion."), return true);
    return false;
}

bool Conv2DTransposeToV2FusionPass::MeetRequirements(const GNode& matchedNode)
{
    OP_LOGD(GetNodeType().GetString(), "Enter MeetRequirements");

    OP_CHECK_IF(!CheckSocAndIntrinsic(),
        OP_LOGD(GetNodeType().GetString(), "SOC check failed."), return false);

    OP_CHECK_IF(IsInputInt8(matchedNode),
        OP_LOGD(GetNodeType().GetString(), "INT8 dtype detected, skip fusion."), return false);

    return true;
}

bool Conv2DTransposeToV2FusionPass::GetNodeDesc(const GNode& node)
{
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeDesc(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeDesc failed"), return false);

    hasBias = false;
    biasDesc = TensorDesc();
    offsetWDesc = TensorDesc();

    if (node.GetInputsSize() > BIAS_INDEX) {
        node.GetInputDesc(BIAS_INDEX, biasDesc);
        hasBias = true;
    }
    if (node.GetInputsSize() > OFFSET_W_INDEX) {
        node.GetInputDesc(OFFSET_W_INDEX, offsetWDesc);
    }

    return true;
}

bool Conv2DTransposeToV2FusionPass::GetNodeAttrs(const GNode& node)
{
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeAttrs(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeAttrs failed"), return false);
    outputPadding = {0, 0, 0, 0};
    node.GetAttr("output_padding", outputPadding);
    offsetX = DEFAULT_OFFSET_X;
    node.GetAttr("offset_x", offsetX);

    ExpandAttrs(convBpAttr.strides, convBpAttr.pads, convBpAttr.dilations, outputPadding, convBpAttr.dataFormat);

    return true;
}

bool Conv2DTransposeToV2FusionPass::CheckTransposeNeeded()
{
    return true;
}

bool Conv2DTransposeToV2FusionPass::CreateUnsqueezeNode(
    EsGraphBuilder& builder, EsTensorHolder& inputHolder, const TensorDesc& inputDesc,
    int32_t expandAxis, const std::string& nodeName, GNode& outNode, TensorDesc& outDesc)
{
    auto* cGraph = builder.GetCGraphBuilder()->GetGraph();

    outDesc.SetFormat(Get3DFormat(inputDesc.GetFormat()));
    outDesc.SetOriginFormat(Get3DFormat(inputDesc.GetOriginFormat()));
    outDesc.SetDataType(inputDesc.GetDataType());
    outDesc.SetShape(Get3DShape(inputDesc.GetShape(), inputDesc.GetFormat()));
    outDesc.SetOriginShape(Get3DShape(inputDesc.GetOriginShape(), inputDesc.GetOriginFormat()));

    auto outDims = outDesc.GetShape().GetDims();
    outNode = CompliantNodeBuilder(cGraph)
        .OpType("Unsqueeze")
        .Name(nodeName.c_str())
        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .InstanceOutputDataType("y", inputDesc.GetDataType())
        .InstanceOutputShape("y", outDims)
        .InstanceOutputFormat("y", Get3DFormat(inputDesc.GetFormat()))
        .Build();

    auto* producer = inputHolder.GetProducer();
    OP_CHECK_IF(producer == nullptr,
        OP_LOGE(GetNodeType().GetString(), "Producer is nullptr"), return false);
    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, *producer,
        inputHolder.GetProducerOutIndex(), outNode, 0) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge to Unsqueeze failed"), return false);
    outNode.UpdateInputDesc(0, inputDesc);
    outNode.UpdateOutputDesc(0, outDesc);
    std::vector<int64_t> axes = {expandAxis};
    outNode.SetAttr("axes", axes);

    return true;
}

bool Conv2DTransposeToV2FusionPass::ConnectOptionalInput(
    EsGraphBuilder& builder, size_t nodeInputsSize, size_t inputIndex,
    const TensorDesc& inputDesc, GNode& outNode)
{
    if (nodeInputsSize <= inputIndex) {
        return true;
    }

    auto* cGraph = builder.GetCGraphBuilder()->GetGraph();
    auto rInput = builder.CreateInput(static_cast<int64_t>(inputIndex));
    auto* producer = rInput.GetProducer();
    OP_CHECK_IF(producer == nullptr,
        OP_LOGE(GetNodeType().GetString(), "Optional input producer is nullptr"), return false);
    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, *producer,
        rInput.GetProducerOutIndex(), outNode,
        static_cast<int32_t>(inputIndex)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for optional input failed"), return false);
    outNode.UpdateInputDesc(inputIndex, inputDesc);

    return true;
}

void Conv2DTransposeToV2FusionPass::SetConv3DTransposeAttrsAndDescs(
    GNode& outNode, const TensorDesc& unsqueezeXOutDesc,
    const TensorDesc& unsqueezeFilterOutDesc, const TensorDesc& output3DDesc)
{
    outNode.SetAttr("strides", convBpAttr.strides);
    outNode.SetAttr("pads", convBpAttr.pads);
    outNode.SetAttr("dilations", convBpAttr.dilations);
    outNode.SetAttr("groups", convBpAttr.groups);
    AscendString fmt = convBpAttr.dataFormat.c_str();
    outNode.SetAttr("data_format", fmt);
    outNode.SetAttr("output_padding", outputPadding);
    outNode.SetAttr("offset_x", offsetX);
    outNode.SetAttr("_op_impl_mode_enum", convBpAttr.opImplModeEnum);
    outNode.SetAttr("enable_hf32", convBpAttr.hf32);

    outNode.UpdateInputDesc(INPUT_SIZE_INDEX, input0Desc);
    outNode.UpdateInputDesc(X_INDEX, unsqueezeXOutDesc);
    outNode.UpdateInputDesc(FILTER_INDEX, unsqueezeFilterOutDesc);
    outNode.UpdateOutputDesc(OUTPUT_INDEX, output3DDesc);
}

bool Conv2DTransposeToV2FusionPass::BuildConv3DTransposeNode(
    EsGraphBuilder& builder, const GNode& convTransposeNode, EsTensorHolder& rInputSize,
    GNode& unsqueezeXNode, GNode& unsqueezeFilterNode,
    const TensorDesc& unsqueezeXOutDesc, const TensorDesc& unsqueezeFilterOutDesc,
    const std::string& nodeNamePrefix, GNode& outNode, TensorDesc& output3DDesc)
{
    auto* cGraph = builder.GetCGraphBuilder()->GetGraph();

    output3DDesc.SetFormat(Get3DFormat(outputDesc.GetFormat()));
    output3DDesc.SetOriginFormat(Get3DFormat(outputDesc.GetOriginFormat()));
    output3DDesc.SetDataType(outputDesc.GetDataType());
    output3DDesc.SetShape(Get3DShape(outputDesc.GetShape(), outputDesc.GetFormat()));
    output3DDesc.SetOriginShape(Get3DShape(outputDesc.GetOriginShape(), outputDesc.GetOriginFormat()));
    auto output3DDims = output3DDesc.GetShape().GetDims();

    size_t nodeInputsSize = convTransposeNode.GetInputsSize();
    std::string conv3dTransposeName = nodeNamePrefix + "_to_Conv3DTranspose";

    outNode = CompliantNodeBuilder(cGraph)
        .OpType("Conv3DTranspose")
        .Name(conv3dTransposeName.c_str())
        .IrDefInputs({
            {"input_size", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .InstanceOutputDataType("y", outputDesc.GetDataType())
        .InstanceOutputShape("y", output3DDims)
        .InstanceOutputFormat("y", Get3DFormat(outputDesc.GetFormat()))
        .Build();

    auto* inputSizeProducer = rInputSize.GetProducer();
    OP_CHECK_IF(inputSizeProducer == nullptr,
        OP_LOGE(GetNodeType().GetString(), "Input_size producer is nullptr"), return false);
    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, *inputSizeProducer,
        rInputSize.GetProducerOutIndex(), outNode,
        static_cast<int32_t>(INPUT_SIZE_INDEX)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for input_size failed"), return false);

    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, unsqueezeXNode,
        0, outNode, static_cast<int32_t>(X_INDEX)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for unsqueeze x failed"), return false);

    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, unsqueezeFilterNode,
        0, outNode, static_cast<int32_t>(FILTER_INDEX)) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for unsqueeze filter failed"), return false);

    OP_CHECK_IF(!ConnectOptionalInput(builder, nodeInputsSize, BIAS_INDEX, biasDesc, outNode),
        OP_LOGE(GetNodeType().GetString(), "Connect bias input failed"), return false);
    OP_CHECK_IF(!ConnectOptionalInput(builder, nodeInputsSize, OFFSET_W_INDEX, offsetWDesc, outNode),
        OP_LOGE(GetNodeType().GetString(), "Connect offset_w input failed"), return false);

    SetConv3DTransposeAttrsAndDescs(outNode, unsqueezeXOutDesc, unsqueezeFilterOutDesc, output3DDesc);

    return true;
}

bool Conv2DTransposeToV2FusionPass::BuildSqueezeNode(
    EsGraphBuilder& builder, GNode& conv3dTransposeNode,
    const TensorDesc& output3DDesc, int32_t expandOutputAxis,
    const std::string& nodeNamePrefix, GNode& outNode)
{
    auto* cGraph = builder.GetCGraphBuilder()->GetGraph();

    std::string squeezeName = nodeNamePrefix + "_Squeeze_0";
    outNode = CompliantNodeBuilder(cGraph)
        .OpType("Squeeze")
        .Name(squeezeName.c_str())
        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .InstanceOutputDataType("y", outputDesc.GetDataType())
        .InstanceOutputShape("y", outputDesc.GetShape().GetDims())
        .InstanceOutputFormat("y", outputDesc.GetFormat())
        .Build();

    OP_CHECK_IF(AddEdgeAndUpdatePeerDesc(*cGraph, conv3dTransposeNode,
        static_cast<int32_t>(OUTPUT_INDEX), outNode, 0) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge for Conv3DTranspose to Squeeze failed"), return false);

    outNode.UpdateInputDesc(0, output3DDesc);
    outNode.UpdateOutputDesc(0, outputDesc);
    std::vector<int64_t> squeezeAxis = {expandOutputAxis};
    outNode.SetAttr("axis", squeezeAxis);

    return true;
}

GraphUniqPtr Conv2DTransposeToV2FusionPass::Replacement(const GNode& convTransposeNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    OP_CHECK_IF(!GetNodeDesc(convTransposeNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeDesc failed"), return nullptr);

    OP_CHECK_IF(!GetNodeAttrs(convTransposeNode),
                OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed"), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    auto [rInputSize, rX, rFilter] = builder.CreateInputs<CONV2D_TRANSPOSE_INPUT_NUM>();

    int32_t expandXAxis = GetExpandAxis(input1Desc.GetFormat());
    int32_t expandFilterAxis = GetExpandAxis(input2Desc.GetFormat());
    int32_t expandOutputAxis = GetExpandAxis(outputDesc.GetFormat());

    auto* cGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(cGraph == nullptr,
        OP_LOGE(GetNodeType().GetString(), "Get C graph failed"), return nullptr);

    AscendString matchedNodeName;
    convTransposeNode.GetName(matchedNodeName);
    std::string nodeNamePrefix = matchedNodeName.GetString();

    GNode unsqueezeXNode;
    TensorDesc unsqueezeXOutDesc;
    OP_CHECK_IF(!CreateUnsqueezeNode(builder, rX, input1Desc, expandXAxis,
                 nodeNamePrefix + "_Unsqueeze_0", unsqueezeXNode, unsqueezeXOutDesc),
                 OP_LOGE(GetNodeType().GetString(), "Create unsqueeze x node failed"), return nullptr);

    GNode unsqueezeFilterNode;
    TensorDesc unsqueezeFilterOutDesc;
    OP_CHECK_IF(!CreateUnsqueezeNode(builder, rFilter, input2Desc, expandFilterAxis,
                 nodeNamePrefix + "_Unsqueeze_1", unsqueezeFilterNode, unsqueezeFilterOutDesc),
                 OP_LOGE(GetNodeType().GetString(), "Create unsqueeze filter node failed"), return nullptr);

    GNode conv3dTransposeNode;
    TensorDesc output3DDesc;
    OP_CHECK_IF(!BuildConv3DTransposeNode(builder, convTransposeNode, rInputSize,
                 unsqueezeXNode, unsqueezeFilterNode, unsqueezeXOutDesc, unsqueezeFilterOutDesc,
                 nodeNamePrefix, conv3dTransposeNode, output3DDesc),
                 OP_LOGE(GetNodeType().GetString(), "Build Conv3DTranspose node failed"), return nullptr);

    GNode squeezeNode;
    OP_CHECK_IF(!BuildSqueezeNode(builder, conv3dTransposeNode, output3DDesc, expandOutputAxis,
                 nodeNamePrefix, squeezeNode),
                 OP_LOGE(GetNodeType().GetString(), "Build Squeeze node failed"), return nullptr);

    auto rSqueezeOutput = EsTensorHolder(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(squeezeNode, OUTPUT_INDEX));
    std::vector<EsTensorHolder> outputs = {rSqueezeOutput};
    OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose trans to Conv3DTranspose fusion success!");
    return builder.BuildAndReset(outputs);
}

REG_DECOMPOSE_PASS(Conv2DTransposeToV2FusionPass, {CONV2D_TRANSPOSE})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
