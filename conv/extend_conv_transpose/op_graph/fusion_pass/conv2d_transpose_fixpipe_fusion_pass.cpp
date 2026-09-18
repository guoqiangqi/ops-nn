/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_transpose_fixpipe_fusion_pass.cpp
 * \brief conv2dtranspose to extendconvtranspose fusion pass
 * (conv2dtranspose -> postcube ===> extendConvTranspose, 2D input expand to 3D, 3D output squeeze to 2D)
 */
#include "conv2d_transpose_fixpipe_fusion_pass.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_nn_ops.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/graph_rewriter.h"
#include "version/ge-compiler_version.h"

namespace ops {
using namespace Conv2DTransposeFixpipeFusion;
using namespace ConvBackpropFusionUtils;
using namespace ge;
using namespace ge::es;
using namespace fusion;

// alias to avoid name conflicts between ConvFusionUtils and ConvBackpropFusionUtils/cube_utils
using ConvFusionUtilsPassAlias = Ops::NN::Conv::ConvFusionUtils::ConvFusionUtilsPass;
namespace ConvFusionUtilsAlias = Ops::NN::Conv::ConvFusionUtils;

namespace {
// SetM1Dequant node attribute names, keep consistent with cube_utils
constexpr char const* kAttrSingleOp = "_is_single_op";
constexpr char const* kAttrOutDtype = "dequantouttype";
constexpr char const* kAttrOffset = "offset";

// read the "offset" attr as float, the attr may also be stored as int64 by some graph sources
bool GetOffsetAttr(const GNode& node, float& offset)
{
    if (node.GetAttr(kAttrOffset, offset) == GRAPH_SUCCESS) {
        return true;
    }
    int64_t intOffset = 0;
    if (node.GetAttr(kAttrOffset, intOffset) == GRAPH_SUCCESS) {
        offset = static_cast<float>(intOffset);
        return true;
    }
    return false;
}
} // namespace

void Conv2DTransposeFixpipeFusionPass::InitMember()
{
    ConvBackpropFusionBasePass::InitMember();
    postCubeNode = nullptr;
    postCubeFusionOps.clear();
    hasPostCube = false;
    hasScale = false;
    hasBias = false;
    biasDesc = TensorDesc();
    outputPadding = {0, 0, 0, 0};
    offsetX = 0;
    fusionMode = DEFAULT_FUSION_MODE;
    nodeNameStr = FUSION_NAME;
    requantOffset = 0.0f;
}

ge::AscendString Conv2DTransposeFixpipeFusionPass::GetNodeType() const
{
    static const AscendString kPassName(FUSION_NAME.c_str());
    return kPassName;
}

void Conv2DTransposeFixpipeFusionPass::UpdateNodeName(const GNode& node)
{
    // the invalid input reports are printed with the graph node name to locate the node in the model
    if (!ConvBackpropFusionUtilsPass::GetNodeName(node, nodeNameStr) || nodeNameStr.empty()) {
        nodeNameStr = FUSION_NAME;
    }
}

bool Conv2DTransposeFixpipeFusionPass::CheckNodeSupport(const GNode& convTransposeNode) const
{
    TensorDesc xDesc;
    TensorDesc filterDesc;
    TensorDesc yDesc;
    FUSION_PASS_CHECK(convTransposeNode.GetInputDesc(X_INDEX, xDesc) != GRAPH_SUCCESS ||
                          convTransposeNode.GetInputDesc(FILTER_INDEX, filterDesc) != GRAPH_SUCCESS ||
                          convTransposeNode.GetOutputDesc(OUTPUT_INDEX, yDesc) != GRAPH_SUCCESS,
                      OP_LOGE(GetNodeType().GetString(), "Get x/filter/y tensor desc failed."), return false);

    // ExtendConvTranspose only supports int8 x/filter, the other dtypes are handled by the Conv3DTranspose pass
    if (xDesc.GetDataType() != SUPPORT_X_FILTER_DTYPE || filterDesc.GetDataType() != SUPPORT_X_FILTER_DTYPE) {
        std::vector<DataType> checkDtypes = {xDesc.GetDataType(), filterDesc.GetDataType()};
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(nodeNameStr, "x, filter",
                                               ConvFusionUtilsAlias::VectorToString(checkDtypes),
                                               "ExtendConvTranspose only supports the INT8 dtype for x and filter");
        return false;
    }

    // only NCHW expands to NCDHW consistently, NHWC and the other formats are not supported by ExtendConvTranspose
    std::vector<Format> checkFormats = {xDesc.GetFormat(), filterDesc.GetFormat(), yDesc.GetFormat()};
    for (const auto& checkFormat : checkFormats) {
        if (checkFormat != SUPPORT_FORMAT_2D) {
            OP_LOGE_FOR_INVALID_FORMAT(nodeNameStr, "x, filter, y", ConvFusionUtilsAlias::GeFormatToString(checkFormat),
                                       ConvFusionUtilsAlias::GeFormatToString(SUPPORT_FORMAT_2D));
            return false;
        }
    }

    // ExpandAttrs only expands strides/dilations for NCHW/NHWC/HWCN, the other formats produce invalid attrs
    AscendString dataFormat;
    FUSION_PASS_CHECK(convTransposeNode.GetAttr("data_format", dataFormat) != GRAPH_SUCCESS,
                      OP_LOGE(GetNodeType().GetString(), "Get data_format attr failed."), return false);
    if (dataFormat != AscendString(SUPPORT_DATA_FORMAT.c_str())) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(nodeNameStr, "data_format", dataFormat.GetString(),
                                               "The data_format attribute must be " + SUPPORT_DATA_FORMAT);
        return false;
    }

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::CheckOutputDesc() const
{
    DataType outDtype = outputDesc.GetDataType();
    if (std::find(SUPPORT_OUTPUT_DTYPES.begin(), SUPPORT_OUTPUT_DTYPES.end(), outDtype) ==
        SUPPORT_OUTPUT_DTYPES.end()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeNameStr, "y", ConvFusionUtilsAlias::GeDtypeToString(outDtype),
                                              "The output dtype of ExtendConvTranspose should be within the range " +
                                                  ConvFusionUtilsAlias::VectorToString(SUPPORT_OUTPUT_DTYPES));
        return false;
    }

    Format outFormat = outputDesc.GetFormat();
    if (outFormat != SUPPORT_FORMAT_2D) {
        OP_LOGE_FOR_INVALID_FORMAT(nodeNameStr, "y", ConvFusionUtilsAlias::GeFormatToString(outFormat),
                                   ConvFusionUtilsAlias::GeFormatToString(SUPPORT_FORMAT_2D));
        return false;
    }

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::MeetRequirements(const GNode& convTransposeNode)
{
    OP_LOGD(GetNodeType().GetString(), "Enter MeetRequirements");

    UpdateNodeName(convTransposeNode);

    // soc check: support DAV_3510 arch or cube_vector_combine = fuse
    OP_CHECK_IF(!ConvFusionUtilsPassAlias::CheckSocList(SUPPORT_SOC_LIST, npuArch, true),
                OP_LOGD(GetNodeType().GetString(), "Current soc not supported, no fusion."), return false);

    OP_CHECK_IF(!CheckNodeSupport(convTransposeNode),
                OP_LOGD(GetNodeType().GetString(), "Current node not supported, no fusion."), return false);

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::GetNodeDesc(const GNode& node)
{
    // the base GetNodeDesc re-enters InitMember, so the node name is set again after it
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeDesc(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeDesc failed"), return false);
    UpdateNodeName(node);

    // for 2D transpose, x and filter are both 4 dims input
    OP_CHECK_IF(!Update2DInputDesc(input1Desc), OP_LOGE(GetNodeType().GetString(), "Update input1Desc failed"),
                return false);
    OP_CHECK_IF(!Update2DInputDesc(input2Desc), OP_LOGE(GetNodeType().GetString(), "Update input2Desc failed"),
                return false);

    hasBias = node.GetInputsSize() > static_cast<size_t>(BIAS_INDEX);
    if (hasBias) {
        OP_CHECK_IF(node.GetInputDesc(BIAS_INDEX, biasDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Get bias desc failed"), return false);
    }

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::GetNodeAttrs(const GNode& node)
{
    // the base pass also reads hf32/_op_impl_mode_enum/padding, they are not propagated to
    // ExtendConvTranspose: only int8 x/filter is fused by this pass, so there is no fp32 or hf32 path
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeAttrs(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeAttrs failed"), return false);

    outputPadding = {0, 0, 0, 0};
    if (node.GetAttr("output_padding", outputPadding) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get output_padding attr failed, use default value.");
        outputPadding = {0, 0, 0, 0};
    }
    offsetX = 0;
    if (node.GetAttr("offset_x", offsetX) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get offset_x attr failed, use default value.");
        offsetX = 0;
    }

    // expand 2D attrs to 3D: strides/dilations/output_padding insert D dim, pads insert 2 pad values ahead
    ConvBackpropFusionUtilsPass::ExpandAttrs(convBpAttr.strides, convBpAttr.pads, convBpAttr.dilations,
                                             convBpAttr.dataFormat, &outputPadding);

    // ExtendConvTranspose needs 5 strides/dilations and 6 pads, invalid attrs would produce a wrong kernel
    if (convBpAttr.strides.size() != static_cast<size_t>(CONV_DIM_LENGTH)) {
        OP_LOGE_FOR_INVALID_LISTSIZE(GetNodeType().GetString(), "strides", std::to_string(convBpAttr.strides.size()),
                                     std::to_string(CONV_DIM_LENGTH));
        return false;
    }
    if (convBpAttr.dilations.size() != static_cast<size_t>(CONV_DIM_LENGTH)) {
        OP_LOGE_FOR_INVALID_LISTSIZE(GetNodeType().GetString(), "dilations",
                                     std::to_string(convBpAttr.dilations.size()), std::to_string(CONV_DIM_LENGTH));
        return false;
    }
    if (convBpAttr.pads.size() != PADS_3D_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(GetNodeType().GetString(), "pads", std::to_string(convBpAttr.pads.size()),
                                     std::to_string(PADS_3D_SIZE));
        return false;
    }

    return true;
}

void Conv2DTransposeFixpipeFusionPass::SelectPostCubePassByWhiteList(
    std::vector<ops::PostCubePassInfo>& matchLists) const
{
    std::vector<ops::PostCubePassInfo> tmpLists(matchLists);
    matchLists.clear();
    for (auto& postCubePass : tmpLists) {
        std::vector<AscendString> nodeTypeList;
        for (size_t index = 0; index < postCubePass.m_opnodes.size(); ++index) {
            auto curNode = postCubePass.m_opnodes[index].GetNode();
            FUSION_PASS_CHECK(curNode == nullptr,
                              OP_LOGD(GetNodeType().GetString(), "Node is nullptr in postCubePass."), return);
            AscendString nodeType;
            curNode->GetType(nodeType);
            nodeTypeList.push_back(nodeType);
            if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), nodeType) ==
                SUPPORTED_NODE_TYPES.end()) {
                OP_LOGD(GetNodeType().GetString(), "Node[%s] is not supported, removing cur list.",
                        nodeType.GetString());
                break;
            }

            if (index == postCubePass.m_opnodes.size() - 1) {
                matchLists.push_back(postCubePass);
                AscendString nodeTypeListStr = ConvFusionUtilsPassAlias::ListToAscendString(nodeTypeList);
                OP_LOGD(GetNodeType().GetString(), "PostCubePass after selected by white list is %s.",
                        nodeTypeListStr.GetString());
            }
        }
    }
}

bool Conv2DTransposeFixpipeFusionPass::HasScaleNode() const
{
    return std::find(postCubeFusionOps.begin(), postCubeFusionOps.end(), kAscendDequantOp) != postCubeFusionOps.end() ||
           std::find(postCubeFusionOps.begin(), postCubeFusionOps.end(), kAscendRequantOp) != postCubeFusionOps.end() ||
           std::find(postCubeFusionOps.begin(), postCubeFusionOps.end(), kAscendQuantOp) != postCubeFusionOps.end();
}

bool Conv2DTransposeFixpipeFusionPass::HasReluNode() const
{
    return std::find(postCubeFusionOps.begin(), postCubeFusionOps.end(), kReluOp) != postCubeFusionOps.end();
}

ge::GNodePtr Conv2DTransposeFixpipeFusionPass::GetScaleSetM1Node() const
{
    FUSION_PASS_CHECK_NOLOG(postCubeNode == nullptr, return nullptr);
    auto setM1Pair = postCubeNode->GetInDataNodesAndPortIndexs(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX);
    FUSION_PASS_CHECK_NOLOG(setM1Pair.first == nullptr, return nullptr);
    AscendString setM1Type;
    FUSION_PASS_CHECK_NOLOG(setM1Pair.first->GetType(setM1Type) != GRAPH_SUCCESS || setM1Type != SET_M1_DEQUANT_OP,
                            return nullptr);
    return setM1Pair.first;
}

bool Conv2DTransposeFixpipeFusionPass::ResolveRequantOffset()
{
    requantOffset = 0.0f;

    // the rebuilt SetM1Dequant needs the requant offset only in the requant scenario: postcube
    // fused with a scale op and the final output is int8
    if (!hasPostCube || !hasScale || outputDesc.GetDataType() != ge::DT_INT8) {
        return true;
    }
    auto setM1Node = GetScaleSetM1Node();
    if (setM1Node == nullptr) {
        // quant_scale_0 is not produced by SetM1Dequant, no SetM1Dequant is rebuilt
        return true;
    }
    if (GetOffsetAttr(*setM1Node, requantOffset)) {
        return true;
    }
    // no requant offset on the original SetM1Dequant: the with-offset M1 packing path would pack
    // a guessed zero point and silently corrupt the int8 output, skip the conversion of this
    // node instead and keep the postcube graph unchanged
    OP_LOGW(GetNodeType().GetString(), "No requant offset found on node[%s], skip converting node[%s].",
            SET_M1_DEQUANT_OP.GetString(), nodeNameStr.c_str());
    return false;
}

bool Conv2DTransposeFixpipeFusionPass::ReadAndCheckPostCubeFusionOps()
{
    // read fusion op list from PostCube, all ops must be in white list
    FUSION_PASS_CHECK(postCubeNode->GetAttr(FUSION_OP_LIST, postCubeFusionOps) != GRAPH_SUCCESS,
                      OP_LOGE(GetNodeType().GetString(), "Get fusion op list from PostCube unsuccessfully."),
                      return false);

    AscendString supportedListStr = ConvFusionUtilsPassAlias::ListToAscendString(SUPPORTED_NODE_TYPES);
    for (auto& fusionOp : postCubeFusionOps) {
        if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), fusionOp) ==
            SUPPORTED_NODE_TYPES.end()) {
            std::stringstream reason;
            reason << "In the fusion pass " << FUSION_NAME
                   << ", the postcube fusion op list can only contain the following types: "
                   << supportedListStr.GetString() << ", but got " << fusionOp.GetString();
            OP_LOGE_FOR_INVALID_GRAPH_NODE(nodeNameStr, reason.str());
            return false;
        }
    }

    if (HasScaleNode()) {
        // check postcube unit input format: quant_scale_0
        TensorDesc quantScale0Desc;
        FUSION_PASS_CHECK(
            postCubeNode->GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, quantScale0Desc) != GRAPH_SUCCESS,
            OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."), return false);
        Format quantScale0Format = quantScale0Desc.GetFormat();
        if (quantScale0Format != FORMAT_ND && quantScale0Format != FORMAT_NCHW) {
            std::string correctFormat = ConvFusionUtilsAlias::GeFormatToString(FORMAT_ND) + ", " +
                                        ConvFusionUtilsAlias::GeFormatToString(FORMAT_NCHW);
            OP_LOGE_FOR_INVALID_FORMAT(nodeNameStr, "quant_scale_0",
                                       ConvFusionUtilsAlias::GeFormatToString(quantScale0Format), correctFormat);
            return false;
        }

        // check postcube unit input dtype: quant_scale_0, ExtendConvTranspose only accepts uint64 scale
        DataType quantScale0Dtype = quantScale0Desc.GetDataType();
        if (quantScale0Dtype != DT_UINT64) {
            OP_LOGE_FOR_INVALID_DTYPE(nodeNameStr, "quant_scale_0",
                                      ConvFusionUtilsAlias::GeDtypeToString(quantScale0Dtype),
                                      ConvFusionUtilsAlias::GeDtypeToString(DT_UINT64));
            return false;
        }
    }

    return true;
}

PostCubeFusionResult Conv2DTransposeFixpipeFusionPass::GetPostCubeNodes(const GNode& convTransposeNode)
{
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    OP_CHECK_IF(convOutputNodes.empty(),
                OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose has no out data nodes, no postcube fusion."),
                return PostCubeFusionResult::kNoPostCube);

    int32_t postCubeNum = 0;
    int32_t otherNum = 0;
    for (auto& outputNode : convOutputNodes) {
        GNodePtr nodePtr = outputNode.first;
        if (nodePtr == nullptr) {
            continue;
        }
        AscendString nodeType;
        OP_CHECK_IF(nodePtr->GetType(nodeType) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Get node type failed."),
                    return PostCubeFusionResult::kSkipNode);
        if (nodeType == POST_CUBE_OP) {
            postCubeNum += 1;
            postCubeNode = nodePtr;
        } else {
            otherNum += 1;
        }
    }

    if (postCubeNum == 0) {
        OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose output does not have postcube node, no postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    OP_CHECK_IF(postCubeNode == nullptr, OP_LOGE(GetNodeType().GetString(), "Get postCubeNode failed."),
                return PostCubeFusionResult::kSkipNode);

    // dual postcube outputs are not supported yet
    if (postCubeNum >= DUAL_OUTPUT_NUM) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME << ", only one postcube output of Conv2DTranspose is supported, "
               << "but got " << postCubeNum << " postcube nodes";
        OP_LOGE_FOR_INVALID_GRAPH_NODE(nodeNameStr, reason.str());
        return PostCubeFusionResult::kSkipNode;
    }

    // the postcube output is the only subgraph output, so the conv2dtranspose output must have no other
    // consumer, otherwise the subgraph is not self-contained and the replace would break the graph
    if (otherNum != 0) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME
               << ", the Conv2DTranspose output consumed by both postcube and other nodes is not supported, "
               << "other consumer num is " << otherNum;
        OP_LOGE_FOR_INVALID_GRAPH_NODE(nodeNameStr, reason.str());
        return PostCubeFusionResult::kSkipNode;
    }

    // check postcube not supported case
    OP_CHECK_IF(!ReadAndCheckPostCubeFusionOps(),
                OP_LOGW(GetNodeType().GetString(), "PostCube case not supported, skip this node."),
                return PostCubeFusionResult::kSkipNode);

    return PostCubeFusionResult::kFused;
}

PostCubeFusionResult Conv2DTransposeFixpipeFusionPass::PostCubeFusionImpl(ge::GraphPtr& graph,
                                                                          const GNode& convTransposeNode,
                                                                          ge::CustomPassContext& passContext)
{
    // conv2dtranspose must have output nodes before postcube fusion
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    if (convOutputNodes.empty()) {
        OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose out nodes is empty, skip postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    std::string nodeNameStr;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::GetNodeName(convTransposeNode, nodeNameStr),
                OP_LOGE(GetNodeType().GetString(), "Get node name failed."), return PostCubeFusionResult::kNoPostCube);

    GNodePtr nodePtr = graph->FindNodeByName(nodeNameStr.c_str());
    OP_CHECK_IF(nodePtr == nullptr, OP_LOGE(GetNodeType().GetString(), "Find node by name failed."),
                return PostCubeFusionResult::kNoPostCube);

    // [Step 1] Determine which nodes in the subsequent nodes satisfy postcube hardware unit
    ops::PostCubeUtils postCubeUtils;
    if (postCubeUtils.GetPostCubeNodeList(nodePtr, passContext) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "GetPostCubeNodeList failed, skip postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    // [Step 2] To customize the selection of the postcube fusion range
    SelectPostCubePassByWhiteList(postCubeUtils.m_matchpasses_);

    // [Step 3] PostCube tool method selects 1~2 PostCube paths
    if (postCubeUtils.SelectPostCubeNodeList(true) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "SelectPostCubeNodeList failed, skip postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    // [Step 4] Create the PostCube operator node and modify the graph, the graph may have been changed
    // even when it fails, so the created nodes are checked in both cases by GetPostCubeNodes
    std::vector<GNodePtr> newNodes;
    if (postCubeUtils.CreatePostCubeNode(nodeNameStr, *graph, newNodes) != GRAPH_SUCCESS) {
        OP_LOGW(GetNodeType().GetString(), "CreatePostCubeNode failed, check the created postcube nodes.");
    }

    // [Step 5] Get the created PostCube node and check the support case
    return GetPostCubeNodes(convTransposeNode);
}

bool Conv2DTransposeFixpipeFusionPass::UpdateExtendConvTransposeDesc(GNode& extendConvTransposeNode,
                                                                     const TensorDesc& unsqueezeXOutDesc,
                                                                     const TensorDesc& unsqueezeFilterOutDesc,
                                                                     const TensorDesc& output3DDesc)
{
    // step1: update input_size, keep the 4 elements desc: ExtendConvTranspose inserts the D dim itself
    // for a 4 elements input_size (see InferShapeForConvBackpropExtend3D), the const data is not changed
    OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(INPUT_SIZE_INDEX, input0Desc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update input_size tensor desc failed."), return false);

    // step2: update x, 2D desc expand to 3D desc by Unsqueeze
    OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(X_INDEX, unsqueezeXOutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update x tensor desc failed."), return false);

    // step3: update filter, 2D desc expand to 3D desc by Unsqueeze
    OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(FILTER_INDEX, unsqueezeFilterOutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update filter tensor desc failed."), return false);

    // step4: update bias
    if (hasBias) {
        OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(BIAS_INDEX, biasDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update bias tensor desc failed."), return false);
    }

    // step5: update scale, which comes from PostCube quant_scale_0
    if (hasScale) {
        TensorDesc quantScaleTensor;
        FUSION_PASS_CHECK(
            postCubeNode->GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, quantScaleTensor) != GRAPH_SUCCESS,
            OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."), return false);
        quantScaleTensor.SetFormat(FORMAT_ND);
        quantScaleTensor.SetOriginFormat(FORMAT_ND);
        OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(SCALE_INDEX, quantScaleTensor) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update scale tensor desc failed."), return false);
    }

    // step6: update output, 2D output desc expand to 3D desc
    OP_CHECK_IF(extendConvTransposeNode.UpdateOutputDesc(OUTPUT_INDEX, output3DDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update output tensor desc failed."), return false);

    return true;
}

int64_t Conv2DTransposeFixpipeFusionPass::GetScaleGraphInputIndex() const
{
    // the replacement graph input index must be continuous from 0, scale takes the bias index when
    // the optional bias input is absent, it must be consistent between boundary and Replacement
    return hasBias ? SCALE_INDEX : BIAS_INDEX;
}

std::unique_ptr<SubgraphBoundary> Conv2DTransposeFixpipeFusionPass::ConstructBoundary(const GNode& convTransposeNode)
{
    auto boundary = std::make_unique<SubgraphBoundary>();
    // add conv2dtranspose required inputs: input_size, x, filter
    for (int64_t index = 0; index < static_cast<int64_t>(CONV2D_TRANSPOSE_INPUT_NUM); ++index) {
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPassAlias::AddSubgraphInput(boundary, convTransposeNode, index, index),
                                return nullptr);
    }

    // add optional bias input
    if (hasBias) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphInput(boundary, convTransposeNode, BIAS_INDEX, BIAS_INDEX),
            return nullptr);
    }

    // add scale input, which comes from PostCube quant_scale_0
    if (hasScale) {
        // quant_scale_0 is produced by a SetM1Dequant host node which has no registered op_proto,
        // it gets pruned during subgraph replace and the scale would become zero, so the scale
        // boundary must be bound to the source of SetM1Dequant input(0), i.e. the dequant param
        // const; SetM1Dequant itself is rebuilt inside the replacement graph
        auto setM1Node = GetScaleSetM1Node();
        if (setM1Node != nullptr) {
            FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPassAlias::AddSubgraphInput(
                                        boundary, *setM1Node, SET_M1_INPUT_INDEX, GetScaleGraphInputIndex()),
                                    return nullptr);
        } else {
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPassAlias::AddSubgraphInput(
                    boundary, *postCubeNode, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, GetScaleGraphInputIndex()),
                return nullptr);
        }
    }

    // add graph output: postcube output when postcube fusion success, otherwise conv2dtranspose output
    if (hasPostCube) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, *postCubeNode, OUTPUT_INDEX, OUTPUT_INDEX),
            return nullptr);
    } else {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, convTransposeNode, OUTPUT_INDEX, OUTPUT_INDEX),
            return nullptr);
    }

    return boundary;
}

GraphUniqPtr Conv2DTransposeFixpipeFusionPass::Replacement(const GNode& convTransposeNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    std::string nodeNamePrefix;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::GetNodeName(convTransposeNode, nodeNamePrefix),
                OP_LOGE(GetNodeType().GetString(), "Get node name failed."), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    auto [iInputSize, iX, iFilter] = builder.CreateInputs<CONV2D_TRANSPOSE_INPUT_NUM>();

    // input side: unsqueeze x and filter to expand 2D input to 3D
    UnsqueezeNodeInfo unsqueezeXInfo;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::CreateUnsqueezeNode(
                    builder, iX, input1Desc, nodeNamePrefix + "_Unsqueeze_0", unsqueezeXInfo, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create unsqueeze x node failed"), return nullptr);

    UnsqueezeNodeInfo unsqueezeFilterInfo;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::CreateUnsqueezeNode(
                    builder, iFilter, input2Desc, nodeNamePrefix + "_Unsqueeze_1", unsqueezeFilterInfo, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create unsqueeze filter node failed"), return nullptr);

    // optional inputs: bias and scale, the index must be consistent with ConstructBoundary
    auto iBias = hasBias ? builder.CreateInput(BIAS_INDEX) : nullptr;
    auto iScale = hasScale ? builder.CreateInput(GetScaleGraphInputIndex()) : nullptr;

    // rebuild SetM1Dequant inside replacement graph: the original one (source of postcube
    // quant_scale_0) has no registered op_proto and is pruned during subgraph replace, so the
    // M1 scale must be regenerated here from the dequant param const
    EsTensorHolder scaleOutput;
    auto setM1Node = hasScale ? GetScaleSetM1Node() : nullptr;
    if (setM1Node != nullptr) {
        auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
        OP_CHECK_IF(innerGraph == nullptr,
                    OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."),
                    return nullptr);

        TensorDesc setM1InDesc;
        TensorDesc setM1OutDesc;
        OP_CHECK_IF(setM1Node->GetInputDesc(SET_M1_INPUT_INDEX, setM1InDesc) != GRAPH_SUCCESS ||
                        setM1Node->GetOutputDesc(OUTPUT_INDEX, setM1OutDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Get SetM1Dequant tensor desc failed."), return nullptr);

        std::string setM1Name = nodeNamePrefix + "_SetM1Dequant";
        ge::GNode setM1NewNode = ge::es::CompliantNodeBuilder(innerGraph)
                                     .OpType(SET_M1_DEQUANT_OP.GetString())
                                     .Name(setM1Name.c_str())
                                     .IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                     .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                     .Build();

        // copy host op attributes from the original SetM1Dequant node
        bool isSingleOp = true;
        if (setM1Node->GetAttr(kAttrSingleOp, isSingleOp) != GRAPH_SUCCESS) {
            OP_LOGD(GetNodeType().GetString(), "Get _is_single_op attr failed, use the default value true.");
            isSingleOp = true;
        }
        setM1NewNode.SetAttr(kAttrSingleOp, isSingleOp);
        int64_t m1OutDtype = 0;
        if (setM1Node->GetAttr(kAttrOutDtype, m1OutDtype) != GRAPH_SUCCESS) {
            OP_LOGD(GetNodeType().GetString(), "Get dequantouttype attr failed, use the default value 0.");
            m1OutDtype = 0;
        }
        if (outputDesc.GetDataType() == ge::DT_INT8) {
            m1OutDtype = static_cast<int64_t>(ge::DT_INT8);
        }
        setM1NewNode.SetAttr(kAttrOutDtype, m1OutDtype);
        // the host kernel selects the M1 packing path by the presence of the "offset" attr:
        // - requant scenario (int8 output): the attr carries the requant offset and the
        //   with-offset path packs it into the M1 high word, which the device kernel requires
        //   for the int8 output, so it must be set; the offset has been resolved by
        //   ResolveRequantOffset and the node without any offset source is skipped there;
        // - float output scenario: the attr must NOT be set, the with-offset path returns
        //   a zero M1 for float output dtypes
        if (m1OutDtype == static_cast<int64_t>(ge::DT_INT8)) {
            setM1NewNode.SetAttr(kAttrOffset, requantOffset);
            OP_LOGD(GetNodeType().GetString(), "SetM1Dequant dequantouttype is %ld, offset is %f for the rebuilt node.",
                    static_cast<long>(m1OutDtype), requantOffset);
        } else {
            OP_LOGD(GetNodeType().GetString(),
                    "SetM1Dequant dequantouttype is %ld, offset attr is not set for the rebuilt node.",
                    static_cast<long>(m1OutDtype));
        }

        OP_CHECK_IF(setM1NewNode.UpdateInputDesc(SET_M1_INPUT_INDEX, setM1InDesc) != GRAPH_SUCCESS ||
                        setM1NewNode.UpdateOutputDesc(OUTPUT_INDEX, setM1OutDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update SetM1Dequant tensor desc failed."), return nullptr);

        auto* scaleInputNode = iScale.GetProducer();
        OP_CHECK_IF(scaleInputNode == nullptr, OP_LOGE(GetNodeType().GetString(), "Get scale input node failed."),
                    return nullptr);
        OP_CHECK_IF(
            innerGraph->AddDataEdge(*scaleInputNode, OUTPUT_INDEX, setM1NewNode, SET_M1_INPUT_INDEX) != GRAPH_SUCCESS,
            OP_LOGE(GetNodeType().GetString(), "Add edge from scale input to SetM1Dequant failed."), return nullptr);

        auto* setM1OutHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(setM1NewNode, OUTPUT_INDEX);
        OP_CHECK_IF(setM1OutHolder == nullptr,
                    OP_LOGE(GetNodeType().GetString(), "Get SetM1Dequant output tensor holder failed."),
                    return nullptr);
        scaleOutput = EsTensorHolder(setM1OutHolder);
    }

    auto unsqueezeXOutput = EsTensorHolder(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(unsqueezeXInfo.node, OUTPUT_INDEX));
    auto unsqueezeFilterOutput = EsTensorHolder(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(unsqueezeFilterInfo.node, OUTPUT_INDEX));

    // output side: 2D output desc expands to the 3D desc of ExtendConvTranspose, which is NCDHW
    // because only NCHW input is accepted by CheckNodeSupport
    TensorDesc output3DTensor;
    ConvBackpropFusionUtilsPass::ExpandOutputDesc(outputDesc, output3DTensor);

    // create ExtendConvTranspose: input_size, x, filter, bias, scale + 3D attrs
    auto scaleArg = setM1Node != nullptr ? scaleOutput : iScale;
    auto extendConvTransposeOp = es::ExtendConvTranspose(
        iInputSize, unsqueezeXOutput, unsqueezeFilterOutput, iBias, scaleArg, convBpAttr.strides, convBpAttr.pads,
        convBpAttr.dilations, convBpAttr.groups, convBpAttr.dataFormat.c_str(), outputPadding, offsetX, fusionMode,
        DEFAULT_Y_QUANT_MODE);

    auto extendConvTransposeNode = extendConvTransposeOp.GetProducer();
    OP_CHECK_IF(extendConvTransposeNode == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get ExtendConvTranspose producer failed."), return nullptr);

    OP_CHECK_IF(!UpdateExtendConvTransposeDesc(*extendConvTransposeNode, unsqueezeXInfo.outDesc,
                                               unsqueezeFilterInfo.outDesc, output3DTensor),
                OP_LOGE(GetNodeType().GetString(), "Update ExtendConvTranspose desc failed."), return nullptr);

    // squeeze the 3D output back to 2D
    GNode squeezeNode;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::BuildSqueezeNode(builder, *extendConvTransposeNode, output3DTensor,
                                                               outputDesc, nodeNamePrefix, squeezeNode, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Build Squeeze node failed"), return nullptr);

    auto squeezeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(squeezeNode, OUTPUT_INDEX));
    std::vector<EsTensorHolder> outputs = {squeezeOutput};
    OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose trans to ExtendConvTranspose fusion success!");
    return builder.BuildAndReset(outputs);
}

Status Conv2DTransposeFixpipeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OP_LOGD(GetNodeType().GetString(), "Begin to do Conv2DTransposeFixpipeFusionPass.");

    std::vector<GNode> matchedNodes = {};
    OP_CHECK_IF(!ConvFusionUtilsPassAlias::GetMatchedNodes(graph, matchedNodes, {CONV2D_TRANSPOSE}),
                OP_LOGE(GetNodeType().GetString(), "Get matched nodes failed."), return FAILED);
    if (matchedNodes.empty()) {
        OP_LOGD(GetNodeType().GetString(), "No matched node, exit.");
        return GRAPH_NOT_CHANGED;
    }

    int32_t effectTimes = 0;
    for (auto& node : matchedNodes) {
        InitMember();

        if (!MeetRequirements(node)) {
            OP_LOGD(GetNodeType().GetString(), "MeetRequirements check failed, skip.");
            continue;
        }

        OP_CHECK_IF(!GetNodeDesc(node), OP_LOGE(GetNodeType().GetString(), "GetNodeDesc failed."), return FAILED);
        OP_CHECK_IF(!GetNodeAttrs(node), OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed."), return FAILED);

        // postcube fusion for the post nodes of conv2dtranspose, the graph may have been changed by
        // PostCubeUtils, so the conversion must be skipped when postcube fusion is not supported
        auto postCubeResult = PostCubeFusionImpl(graph, node, passContext);
        if (postCubeResult == PostCubeFusionResult::kSkipNode) {
            OP_LOGW(GetNodeType().GetString(), "PostCube fusion not supported, skip this node.");
            continue;
        }

        hasPostCube = postCubeResult == PostCubeFusionResult::kFused;
        if (hasPostCube) {
            hasScale = HasScaleNode();
            fusionMode = HasReluNode() ? RELU_FUSION_MODE : DEFAULT_FUSION_MODE;
            // when postcube fusion success, final output desc comes from postcube output
            OP_CHECK_IF(postCubeNode->GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS,
                        OP_LOGE(GetNodeType().GetString(), "Get PostCube output desc failed."), return FAILED);
            OP_LOGD(GetNodeType().GetString(), "Get postcube node success!");
        } else {
            OP_LOGD(GetNodeType().GetString(), "Get no postcube node, skip postcube fusion.");
        }

        // the final output desc is decided after the postcube fusion, check it before changing the graph
        if (!CheckOutputDesc()) {
            OP_LOGW(GetNodeType().GetString(), "Output desc of ExtendConvTranspose not supported, skip this node.");
            continue;
        }

        // resolve the requant offset for the rebuilt SetM1Dequant before the replacement changes
        // the graph, the node without any offset source is skipped instead of guessing a zero point
        if (!ResolveRequantOffset()) {
            continue;
        }

        auto boundary = ConstructBoundary(node);
        OP_CHECK_IF(boundary == nullptr, OP_LOGE(GetNodeType().GetString(), "Construct boundary failed."),
                    return FAILED);

        auto replacement = Replacement(node);
        OP_CHECK_IF(replacement == nullptr, OP_LOGE(GetNodeType().GetString(), "Construct replacement failed."),
                    return FAILED);

#if GE_COMPILER_VERSION_NUM >= 90100000U
        OP_CHECK_IF(SubgraphRewriter::Replace(*boundary, std::move(*replacement), passContext) != SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Replace for conv2dtranspose failed."), return FAILED);
#else
        OP_CHECK_IF(SubgraphRewriter::Replace(*boundary, std::move(*replacement)) != SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Replace for conv2dtranspose failed."), return FAILED);
#endif

        effectTimes++;
        OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose to ExtendConvTranspose fusion success.");
    }

    OP_LOGD(GetNodeType().GetString(), "Conv2DTransposeFixpipeFusionPass completed.");
    return effectTimes != 0 ? SUCCESS : GRAPH_NOT_CHANGED;
}

REG_DECOMPOSE_PASS(Conv2DTransposeFixpipeFusionPass, {CONV2D_TRANSPOSE}).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
