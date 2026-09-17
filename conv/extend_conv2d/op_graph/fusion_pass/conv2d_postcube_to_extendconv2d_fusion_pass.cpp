/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv2d_postcube_to_extendconv2d_fusion_pass.h"

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_nn_ops.h"
#include "ge/es_graph_builder.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace Conv2DPostCubeToExtendConv2DFusion;
using namespace ge;
using namespace fusion;

void Conv2DPostCubeToExtendConv2DFusionPass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    convDescInfo = ConvDescInfo();
    postCubeFusionOps.clear();
    postCubeNodes.clear();
    otherNodes.clear();
    outputCase = OutputCase::SINGLE;
    hasScale0 = false;
    hasScale1 = false;
    hasRelu0 = false;
    hasRelu1 = false;
    graphIndex = REQUIRED_INPUT_NUMS;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::MeetRequirements(const GNode& convNode)
{
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSocList(SUPPORT_SOC_LIST, npuArch, true),
                      OP_LOGD(FUSION_NAME, "Current soc not supported, no fusion."), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do Conv2DPostCubeToExtendConv2DFusionPass.");

    FUSION_PASS_CHECK(convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX).empty(),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D out nodes is empty, don't need fusion process."),
                      return false);

    // Check cur node's dtypes whether it is supported.
    std::vector<DataType> convDtypes = {convDescInfo.fmapDtype, convDescInfo.filterDtype, convDescInfo.outputDtype};
    if (convDescInfo.hasBias) {
        convDtypes.emplace_back(convDescInfo.biasDtype);
    }
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSupportList<DataType>(CONV_SUPPORT_DTYPES, convDtypes),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D dtype not supported, no fusion."), return false);

    // Check cur node's formats whether it is supported.
    std::vector<Format> convFormats = {convDescInfo.fmapFormat, convDescInfo.filterFormat, convDescInfo.outputFormat};
    auto convSupportFormats = CONV_SUPPORT_FORMATS_MAP.at(ConvFusionUtilsPass::GetArchKey());
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckSupportList<Format>(convSupportFormats, convFormats),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D format not supported, no fusion."), return false);

    return true;
}

std::set<AscendString> Conv2DPostCubeToExtendConv2DFusionPass::GetNodeTypes() const { return {CONV2D}; }

void Conv2DPostCubeToExtendConv2DFusionPass::PrintGraphStructure() const
{
    if (postCubeFusionOps.empty()) {
        return;
    }

    auto fusionList0 = ConvFusionUtilsPass::ListToAscendString(postCubeFusionOps.front());
    auto fusionList1 = ConvFusionUtilsPass::ListToAscendString(postCubeFusionOps.back());

    std::stringstream logStr;
    logStr << "graph structure: cube node name: [ " << convDescInfo.nodeNameStr << " ], ";
    if (outputCase == OutputCase::SINGLE) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0.GetString() << "].";
    } else if (outputCase == OutputCase::DUAL_POST_CUBE) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0.GetString() << "], ";
        logStr << "y1"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList1.GetString() << "].";
    } else if (outputCase == OutputCase::POST_CUBE_OTHER) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << "], ";
        logStr << "y1"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList1.GetString() << "].";
    } else if (outputCase == OutputCase::OTHER_POST_CUBE) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0.GetString() << "], ";
        logStr << "y1"
               << " output: [" << convDescInfo.nodeNameStr << "].";
    }

    OP_LOGI(convDescInfo.nodeNameStr, "%s", logStr.str().c_str());
}

Status Conv2DPostCubeToExtendConv2DFusionPass::ConvFusionPreImpl(GraphPtr& graph, GNode& convNode,
                                                                 CustomPassContext& passContext)
{
    GNodePtr nodePtr = ConvFusionUtilsPass::GetNodePtr(convNode, convDescInfo);
    FUSION_PASS_CHECK(nodePtr == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "GetNodePtr failed, no fusion."),
                      return CONV_NOT_CHANGED);

    ops::PostCubeUtils postCubeUtils;
    FUSION_PASS_CHECK(postCubeUtils.GetPostCubeNodeList(nodePtr, passContext) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "GetPostCubeNodeList failed, no fusion."),
                      return CONV_NOT_CHANGED);

    SelectPostCubePassByWhiteList(postCubeUtils.m_matchpasses_);

    FUSION_PASS_CHECK(postCubeUtils.SelectPostCubeNodeList(true) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "SelectPostCubeNodeList failed, no fusion."),
                      return CONV_NOT_CHANGED);

    std::vector<GNodePtr> newNodes;
    FUSION_PASS_CHECK(postCubeUtils.CreatePostCubeNode(convDescInfo.nodeNameStr, *graph, newNodes) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "CreatePostCubeNode failed, no fusion."),
                      return CONV_NOT_CHANGED);

    return SUCCESS;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::ConvFusionReplaceImpl(GraphPtr& graph, GNode& convNode,
                                                                   CustomPassContext& passContext)
{
    FUSION_PASS_CHECK(graph == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Graph is nullptr."), return false);

    FUSION_PASS_CHECK_NOLOG(!DefaultConvFusionReplaceImpl(convNode, passContext), return false);

    GNode extendConv2DNode;
    bool found = false;
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == "ExtendConv2D") {
            extendConv2DNode = node;
            found = true;
            break;
        }
    }
    FUSION_PASS_CHECK(!found, OP_LOGE(convDescInfo.nodeNameStr, "Find ExtendConv2D node failed."), return false);

    FUSION_PASS_CHECK_NOLOG(!AdjustLayout(graph, extendConv2DNode), return false);

    FUSION_PASS_CHECK_NOLOG(!InsertA16W8WeightRearrange(graph, extendConv2DNode), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Conv2DPostCubeToExtendConv2DFusionPass replace success.");
    return true;
}

std::unique_ptr<SubgraphBoundary> Conv2DPostCubeToExtendConv2DFusionPass::ConstructBoundary(const GNode& convNode)
{
    FUSION_PASS_CHECK_NOLOG(!GetPostCubeNodes(convNode), return nullptr);
    FUSION_PASS_CHECK_NOLOG(!CheckDescInfo(), return nullptr);

    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();
    for (size_t index = 0; index < convNode.GetInputsSize(); ++index) {
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphInput(boundary, convNode, static_cast<int64_t>(index),
                                                                       static_cast<int64_t>(index)),
                                return nullptr);
    }

    FUSION_PASS_CHECK_NOLOG(!AddScaleReluToBoundAry(boundary), return nullptr);

    if (outputCase == OutputCase::DUAL_POST_CUBE || outputCase == OutputCase::SINGLE) {
        for (size_t index = 0; index < postCubeNodes.size(); index++) {
            GNodePtr postCubeNode = postCubeNodes[index];
            FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(boundary, *postCubeNode, OUTPUT_0_INDEX,
                                                                            static_cast<int64_t>(index)),
                                    return nullptr);
        }
    } else if (outputCase == OutputCase::OTHER_POST_CUBE || outputCase == OutputCase::POST_CUBE_OTHER) {
        // Add PostCube node to boundary
        int64_t postCubeIndex = outputCase != OutputCase::OTHER_POST_CUBE ? OUTPUT_0_INDEX : OUTPUT_1_INDEX;
        int64_t otherIndex = outputCase != OutputCase::OTHER_POST_CUBE ? OUTPUT_1_INDEX : OUTPUT_0_INDEX;

        GNodePtr postCubeNode = postCubeNodes[0];
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(
                                    boundary, *postCubeNode, static_cast<int64_t>(OUTPUT_INDEX), postCubeIndex),
                                return nullptr);
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPass::AddSubgraphOutput(boundary, convNode, static_cast<int64_t>(OUTPUT_INDEX), otherIndex),
            return nullptr);
    }

    return boundary;
}

GraphUniqPtr Conv2DPostCubeToExtendConv2DFusionPass::Replacement(const GNode& convNode)
{
    auto graphBuilder = es::EsGraphBuilder("replacement");

    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(convNode, baseAttrs, convDescInfo), return nullptr);

    auto [fmap, filter] = graphBuilder.CreateInputs<REQUIRED_INPUT_NUMS>();
    auto bias = convDescInfo.hasBias ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto scale0 = hasScale0 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto relu0 = hasRelu0 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto scale1 = hasScale1 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto relu1 = hasRelu1 ? graphBuilder.CreateInput(graphIndex++) : nullptr;

    bool enableRelu0 = outputCase != OutputCase::OTHER_POST_CUBE && !postCubeFusionOps.empty() &&
                       IsReluEnable(postCubeFusionOps.front());
    bool enableRelu1 = (outputCase == OutputCase::DUAL_POST_CUBE || outputCase == OutputCase::OTHER_POST_CUBE) &&
                       !postCubeFusionOps.empty() && IsReluEnable(postCubeFusionOps.back());
    bool dualOutput = outputCase != OutputCase::SINGLE;

    // fmap, filter, bias, offset_w, scale0, relu_weight0, clip_value0, scale1, relu_weight1, clip_value1
    auto extendConv2D = es::ExtendConv2D(
        fmap, filter, bias, nullptr, scale0, relu0, nullptr, scale1, relu1, nullptr, baseAttrs.strides, baseAttrs.pads,
        baseAttrs.dilations, baseAttrs.groups, baseAttrs.dataFormat.GetString(), baseAttrs.offsetX, RINT.GetString(),
        baseAttrs.padMode.GetString(), baseAttrs.enableHf32, enableRelu0, enableRelu1, dualOutput);

    // Multi TensorHolder get from es::Op, it's GetProducer() point to one node.
    auto output0 = extendConv2D.y0.GetProducer();
    FUSION_PASS_CHECK_NOLOG(!UpdateExtendConv2DDesc(output0), return nullptr);
    FUSION_PASS_CHECK(output0->SetAttr(OP_IMPL_MODE_ENUM, baseAttrs.opImplModeEnum) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set _op_impl_mode_enum for ExtendConv2D failed."),
                      return nullptr);

    int64_t fixedShiftValue = 0;
    (void)convNode.GetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue);
    if (fixedShiftValue == 0) {
        fixedShiftValue = (convDescInfo.filterDtype == DT_FLOAT16) ? FIXED_SHIFT_VALUE_DEFAULT_A16W16 :
                                                                     FIXED_SHIFT_VALUE_DEFAULT_A16W8;
    }
    FUSION_PASS_CHECK(output0->SetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set fixed_shift_value for ExtendConv2D failed."),
                      return nullptr);

    std::vector<es::EsTensorHolder> replaceOutput = {extendConv2D.y0};
    if (dualOutput) {
        replaceOutput.emplace_back(extendConv2D.y1);
    }
    return graphBuilder.BuildAndReset(replaceOutput);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::AddScaleReluToBoundAry(std::unique_ptr<SubgraphBoundary>& boundary)
{
    // Add quant_scale_0 and relu_weight_0 to boundary
    if (outputCase != OutputCase::OTHER_POST_CUBE) {
        if (IsScaleEnable(postCubeFusionOps.front())) {
            GNodePtr postCubeNode = postCubeNodes.front();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                                       EXTENDCONV2D_QUANT_SCALE_0_INDEX),
                return false);
            hasScale0 = true;
        } else if (IsReluEnable(postCubeFusionOps.front(), Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU)) {
            GNodePtr postCubeNode = postCubeNodes.front();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                                       EXTENDCONV2D_RELU_WEIGHT_0_INDEX),
                return false);
            hasRelu0 = true;
        }
    }

    // Add quant_scale_1 and relu_weight_1 to boundary
    if (outputCase == OutputCase::OTHER_POST_CUBE || outputCase == OutputCase::DUAL_POST_CUBE) {
        if (IsScaleEnable(postCubeFusionOps.back())) {
            GNodePtr postCubeNode = postCubeNodes.back();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                                       EXTENDCONV2D_QUANT_SCALE_1_INDEX),
                return false);
            hasScale1 = true;
        } else if (IsReluEnable(postCubeFusionOps.back(), Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU)) {
            GNodePtr postCubeNode = postCubeNodes.back();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                                       EXTENDCONV2D_RELU_WEIGHT_1_INDEX),
                return false);
            hasRelu1 = true;
        }
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::CheckConvPostCubeDtype(const GNodePtr postCubeNode) const
{
    TensorDesc postCubeInDesc;
    FUSION_PASS_CHECK(postCubeNode->GetInputDesc(0, postCubeInDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube in tensor desc failed."), return false);
    DataType postCubeInDtype = postCubeInDesc.GetDataType();

    TensorDesc postCubeOutDesc;
    FUSION_PASS_CHECK(postCubeNode->GetOutputDesc(OUTPUT_INDEX, postCubeOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube out tensor desc failed."), return false);
    DataType postCubeOutDtype = postCubeOutDesc.GetDataType();

    std::vector<DataType> checkDtypes = {convDescInfo.fmapDtype, convDescInfo.filterDtype, postCubeInDtype,
                                         postCubeOutDtype};
    OP_LOGD(convDescInfo.nodeNameStr, "Current dtypes: fmap is %s weight is %s postCubeIn is %s postCubeOut is %s.",
            TypeUtils::DataTypeToSerialString(convDescInfo.fmapDtype).c_str(),
            TypeUtils::DataTypeToSerialString(convDescInfo.filterDtype).c_str(),
            TypeUtils::DataTypeToSerialString(postCubeInDtype).c_str(),
            TypeUtils::DataTypeToSerialString(postCubeOutDtype).c_str());

    auto supportedDtypes = SUPPORTED_DTYPES_WITH_POST_CUBE_MAP.at(ConvFusionUtilsPass::GetArchKey());
    if (!ConvFusionUtilsPass::CheckSupportList<DataType>(supportedDtypes, checkDtypes)) {
        std::string incorrectDtypes = VectorToString(checkDtypes);
        std::string reason = "The dtypes of these parameters support only the following combinations: " +
                             VectorsToString(supportedDtypes);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(convDescInfo.nodeNameStr.c_str(), "x, filter, postCubeIn, postCubeOut",
                                               incorrectDtypes.c_str(), reason.c_str());
        return false;
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::CheckDescInfo()
{
    for (auto postCubeNode : postCubeNodes) {
        FUSION_PASS_CHECK_NOLOG(!CheckConvPostCubeDtype(postCubeNode), return false);
        // Check PostCube not supported case.
        FUSION_PASS_CHECK_NOLOG(!CheckSupportPostCubeCase(postCubeNode), return false);
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::CheckSupportPostCubeCase(const GNodePtr postCubeNode)
{
    std::vector<AscendString> postCubeFusionOp;
    FUSION_PASS_CHECK(postCubeNode->GetAttr(FUSION_OP_LIST, postCubeFusionOp) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get fusion op list from PostCube unsuccessfully."),
                      return false);

    postCubeFusionOps.emplace_back(postCubeFusionOp);

    AscendString supportedListStr = ConvFusionUtilsPass::ListToAscendString(SUPPORTED_NODE_TYPES);
    for (auto& node : postCubeFusionOp) {
        if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), node) == SUPPORTED_NODE_TYPES.end()) {
            std::stringstream reason;
            reason << "In the fusion pass Conv2DPostCubeToExtendConv2DFusionPass, "
                   << "the output node connected to this node can only be of the following types: "
                   << std::string(supportedListStr.GetString());
            OP_LOGE_FOR_INVALID_GRAPH_NODE(convDescInfo.nodeNameStr.c_str(), reason.str());
            return false;
        }
    }

    if (std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ConvFusionUtils::ASCEND_DEQUANT) !=
            postCubeFusionOp.end() ||
        std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(),
                  Conv2DPostCubeToExtendConv2DFusion::ASCEND_REQUANT) != postCubeFusionOp.end()) {
        TensorDesc quantScale0Desc;
        FUSION_PASS_CHECK(
            postCubeNode->GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, quantScale0Desc) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube quant_scale_0 tensor desc failed."), return false);

        // check PostCube unit input format: quant_scale_0
        Format quantScale0Format = quantScale0Desc.GetFormat();
        if (quantScale0Format != FORMAT_ND && quantScale0Format != FORMAT_NCHW) {
            std::string correctFormat = GeFormatToString(FORMAT_ND) + ", " + GeFormatToString(FORMAT_NCHW);
            OP_LOGE_FOR_INVALID_FORMAT(convDescInfo.nodeNameStr.c_str(), "scale0",
                                       GeFormatToString(quantScale0Format).c_str(), correctFormat.c_str());
            return false;
        }

        // check PostCube unit input dtype: quant_scale_0
        DataType quantScale0dtype = quantScale0Desc.GetDataType();
        if (quantScale0dtype != ge::DT_UINT64 && quantScale0dtype != ge::DT_INT64) {
            std::string correctDtype = GeDtypeToString(ge::DT_UINT64) + ", " + GeDtypeToString(ge::DT_INT64);
            OP_LOGE_FOR_INVALID_DTYPE(convDescInfo.nodeNameStr.c_str(), "scale0",
                                      GeDtypeToString(quantScale0dtype).c_str(), correctDtype.c_str());
            return false;
        }
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::GetPostCubeNodes(const GNode& convNode)
{
    auto convOutputNodes = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(convOutputNodes.empty(),
                      OP_LOGE(convDescInfo.nodeNameStr, "Conv2D out nodes is empty after PostCube fusion."),
                      return false);

    for (auto& outputNode : convOutputNodes) {
        GNodePtr nodePtr = outputNode.first;
        FUSION_PASS_CHECK(nodePtr == nullptr,
                          OP_LOGE(convDescInfo.nodeNameStr, "After create PostCube, Conv2D out nodes is nullptr."),
                          return false);

        AscendString curNodeType;
        FUSION_PASS_CHECK(nodePtr->GetType(curNodeType) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get node type failed."), return false);
        if (curNodeType == POST_CUBE_OP) {
            postCubeNodes.emplace_back(nodePtr);
        } else {
            otherNodes.emplace_back(outputNode);
        }
    }

    FUSION_PASS_CHECK(postCubeNodes.empty(), OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube nodes failed."),
                      return false);

    AscendString firstNodeType;
    convOutputNodes[0].first->GetType(firstNodeType);
    bool isPostCubeFirst = firstNodeType == POST_CUBE_OP;

    if ((postCubeNodes.size() > DUAL_OUTPUTNUM) || (!otherNodes.empty() && postCubeNodes.size() == DUAL_OUTPUTNUM)) {
        AscendString tmpPostCube = ConvFusionUtilsPass::ListToAscendString(POST_CUBE_NODE_TYPES);
        std::string supportedPostCubeString(tmpPostCube.GetString());
        std::stringstream reason;
        reason << "In the fusion pass Conv2DPostCubeToExtendConv2DFusionPass, "
               << "the output node combination connected to this node can only be: "
               << "1. One postCube node and N non-postCube nodes; "
               << "2. Two postCube nodes. "
               << "The postCube node types include: " << supportedPostCubeString;
        OP_LOGE_FOR_INVALID_GRAPH_NODE(convDescInfo.nodeNameStr.c_str(), reason.str());
        return false;
    }

    if (postCubeNodes.size() == DUAL_OUTPUTNUM) {
        outputCase = OutputCase::DUAL_POST_CUBE;
    } else if (isPostCubeFirst && !otherNodes.empty()) {
        outputCase = OutputCase::POST_CUBE_OTHER;
    } else if (!isPostCubeFirst && !otherNodes.empty()) {
        outputCase = OutputCase::OTHER_POST_CUBE;
    } else {
        outputCase = OutputCase::SINGLE;
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsReluEnable(const std::vector<AscendString>& postCubeFusionOp,
                                                          const AscendString& opType) const
{
    if (postCubeFusionOp.empty()) {
        return false;
    }

    bool ret = false;
    if (opType == "default") {
        ret = std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), Conv2DPostCubeToExtendConv2DFusion::RELU) !=
                  postCubeFusionOp.end() ||
              std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(),
                        Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU) != postCubeFusionOp.end();
    } else {
        ret = std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), opType) != postCubeFusionOp.end();
    }

    return ret;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsScaleEnable(const std::vector<AscendString>& postCubeFusionOp) const
{
    if (postCubeFusionOp.empty()) {
        return false;
    }

    return std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ConvFusionUtils::ASCEND_QUANT) !=
               postCubeFusionOp.end() ||
           std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ConvFusionUtils::ASCEND_DEQUANT) !=
               postCubeFusionOp.end() ||
           std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ASCEND_REQUANT) != postCubeFusionOp.end();
}

void Conv2DPostCubeToExtendConv2DFusionPass::SelectPostCubePassByWhiteList(
    std::vector<ops::PostCubePassInfo>& matchLists) const
{
    std::vector<ops::PostCubePassInfo> tmpLists(matchLists);
    matchLists.clear();
    for (auto& postCubePass : tmpLists) {
        std::vector<AscendString> nodeTypeList;
        for (uint32_t index = 0; index < postCubePass.m_opnodes.size(); ++index) {
            auto curNode = postCubePass.m_opnodes[index].GetNode();
            FUSION_PASS_CHECK(curNode == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "Node is nullptr in postCubePass."),
                              return);
            AscendString nodeType;
            curNode->GetType(nodeType);
            nodeTypeList.push_back(nodeType);
            if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), nodeType) ==
                SUPPORTED_NODE_TYPES.end()) {
                OP_LOGD(convDescInfo.nodeNameStr, "Node[%s] is not supported, removing cur list.",
                        nodeType.GetString());
                break;
            }

            if (index == postCubePass.m_opnodes.size() - 1) {
                AscendString nodeTypeListStr = ConvFusionUtilsPass::ListToAscendString(nodeTypeList);
                if (std::find(nodeTypeList.begin(), nodeTypeList.end(),
                              Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU) != nodeTypeList.end() &&
                    std::find(nodeTypeList.begin(), nodeTypeList.end(), ConvFusionUtils::ASCEND_DEQUANT) !=
                        nodeTypeList.end()) {
                    OP_LOGD(convDescInfo.nodeNameStr, "List[%s] is not supported, removing.",
                            nodeTypeListStr.GetString());
                    break;
                }

                matchLists.push_back(postCubePass);
                OP_LOGD(convDescInfo.nodeNameStr, "PostCubePass after selected by Valid list is %s",
                        nodeTypeListStr.GetString());
            }
        }
    }
}

bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateExtendConv2DDesc(GNode* extendConv2D) const
{
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::UpdateInputDesc(extendConv2D, convDescInfo), return false);

    if (outputCase != OutputCase::OTHER_POST_CUBE) {
        TensorDesc output0Desc;
        FUSION_PASS_CHECK(postCubeNodes.front()->GetOutputDesc(OUTPUT_0_INDEX, output0Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube0 output tensor desc failed."), return false);
        FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_0_INDEX, output0Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output0 tensor desc failed."),
                          return false);

        if (hasScale0) {
            FUSION_PASS_CHECK_NOLOG(
                !UpdateScaleReluDesc(postCubeNodes.front(), extendConv2D, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                     EXTENDCONV2D_QUANT_SCALE_0_INDEX, SCALE_0),
                return false);
        }
        if (hasRelu0) {
            FUSION_PASS_CHECK_NOLOG(
                !UpdateScaleReluDesc(postCubeNodes.front(), extendConv2D, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                     EXTENDCONV2D_RELU_WEIGHT_0_INDEX, RELU_WEIGHT_0),
                return false);
        }

        if (outputCase == OutputCase::SINGLE) {
            FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_1_INDEX, output0Desc) != GRAPH_SUCCESS,
                              OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output0 tensor desc failed."),
                              return false);
        }
    }

    if (outputCase == OutputCase::DUAL_POST_CUBE || outputCase == OutputCase::OTHER_POST_CUBE) {
        TensorDesc output1Desc;
        FUSION_PASS_CHECK(postCubeNodes.back()->GetOutputDesc(OUTPUT_0_INDEX, output1Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube1 output tensor desc failed."), return false);
        FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_1_INDEX, output1Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output1 tensor desc failed."),
                          return false);

        if (hasScale1) {
            FUSION_PASS_CHECK_NOLOG(
                !UpdateScaleReluDesc(postCubeNodes.back(), extendConv2D, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                     EXTENDCONV2D_QUANT_SCALE_1_INDEX, SCALE_1),
                return false);
        }
        if (hasRelu1) {
            FUSION_PASS_CHECK_NOLOG(
                !UpdateScaleReluDesc(postCubeNodes.back(), extendConv2D, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                     EXTENDCONV2D_RELU_WEIGHT_1_INDEX, RELU_WEIGHT_1),
                return false);
        }
    }

    if (outputCase == OutputCase::POST_CUBE_OTHER || outputCase == OutputCase::OTHER_POST_CUBE) {
        int32_t index = outputCase == OutputCase::OTHER_POST_CUBE ? OUTPUT_0_INDEX : OUTPUT_1_INDEX;
        FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(index, convDescInfo.outputDesc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output%d tensor desc failed.", index),
                          return false);
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateScaleReluDesc(GNodePtr postCube, GNode* extendConv2D,
                                                                 const int32_t getIndex, const int32_t updateIndex,
                                                                 const AscendString& name) const
{
    TensorDesc tensorDesc;
    FUSION_PASS_CHECK(postCube->GetInputDesc(getIndex, tensorDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get %s tensor desc failed.", name.GetString()), return false);
    // Currently, conv only supports per-tensor quantization scenarios, but onnx plugin set format to NCHW
    tensorDesc.SetFormat(ge::FORMAT_ND);
    tensorDesc.SetOriginFormat(ge::FORMAT_ND);
    FUSION_PASS_CHECK(extendConv2D->UpdateInputDesc(updateIndex, tensorDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update %s tensor desc failed.", name.GetString()),
                      return false);

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::AdjustLayout(const GraphPtr& graph, GNode& fusedNode)
{
    FUSION_PASS_CHECK_NOLOG(!AdjustConvInputLayout(graph, fusedNode), return false);

    FUSION_PASS_CHECK(outputCase != OutputCase::SINGLE,
                      OP_LOGD(convDescInfo.nodeNameStr, "Multi output, skip post transpose."), return true);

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
    FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(OUTPUT_0_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output0 desc failed."), return false);
    if (fusedNode.GetOutputsSize() > 1) {
        FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(OUTPUT_1_INDEX, transOutDesc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output1 desc failed."), return false);
    }
    OP_LOGD(convDescInfo.nodeNameStr, "AdjustLayout post transpose success.");
    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::CheckTransposeValid(const GNode& transposeNode, bool isPreFusion)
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

bool Conv2DPostCubeToExtendConv2DFusionPass::RemoveTransposeNode(const GraphPtr& graph, GNode& transposeNode)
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

bool Conv2DPostCubeToExtendConv2DFusionPass::AdjustConvInputLayout(const GraphPtr& graph, GNode& convNode)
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

std::vector<int64_t> Conv2DPostCubeToExtendConv2DFusionPass::ReorderNchwToNhwc(const std::vector<int64_t>& attr)
{
    return {attr[0], attr[2], attr[3], attr[1]};
}

std::vector<int64_t> Conv2DPostCubeToExtendConv2DFusionPass::ReorderNhwcToNchw(const std::vector<int64_t>& attr)
{
    return {attr[0], attr[3], attr[1], attr[2]};
}

bool Conv2DPostCubeToExtendConv2DFusionPass::InsertA16W8WeightRearrange(const GraphPtr& graph, GNode& extendConv2DNode)
{
    if (convDescInfo.fmapDtype != DT_FLOAT16 || convDescInfo.filterDtype != DT_INT8) {
        OP_LOGD(convDescInfo.nodeNameStr, "No need to insert a16w8 weight rearrange op.");
        return true;
    }

    TensorDesc weightDesc;
    FUSION_PASS_CHECK(extendConv2DNode.GetInputDesc(INPUT_FILTER_INDEX, weightDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight desc failed."), return false);

    std::string rearrangeName = convDescInfo.nodeNameStr + "_rearrange_a16w8_weight";
    GNode rearrangeNode = es::CompliantNodeBuilder(graph.get())
                              .OpType(REARRANGE_A16W8_WEIGHT_FZ_OP.GetString())
                              .Name(rearrangeName.c_str())
                              .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                              .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .Build();

    TensorDesc rearrangeOutDesc = weightDesc;
    rearrangeOutDesc.SetDataType(DT_INT8);
    rearrangeOutDesc.SetOriginFormat(rearrangeOutDesc.GetFormat());
    FUSION_PASS_CHECK(rearrangeNode.UpdateOutputDesc(OUTPUT_INDEX, rearrangeOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update rearrange output desc failed."), return false);

    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(extendConv2DNode, baseAttrs, convDescInfo),
                            return false);
    FUSION_PASS_CHECK(rearrangeNode.SetAttr(GROUPS, baseAttrs.groups) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set groups for rearrange node failed."), return false);

    auto weightPair = extendConv2DNode.GetInDataNodesAndPortIndexs(INPUT_FILTER_INDEX);
    FUSION_PASS_CHECK(weightPair.first == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Get weight producer failed."),
                      return false);
    auto weightProducer = weightPair.first;
    int32_t weightPort = weightPair.second;

    FUSION_PASS_CHECK(
        graph->RemoveEdge(*weightProducer, weightPort, extendConv2DNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Remove old weight edge failed."), return false);
    FUSION_PASS_CHECK(graph->AddDataEdge(*weightProducer, weightPort, rearrangeNode, INPUT_INDEX_0) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add weight->rearrange edge failed."), return false);
    FUSION_PASS_CHECK(
        graph->AddDataEdge(rearrangeNode, OUTPUT_INDEX, extendConv2DNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Add rearrange->extendconv2d edge failed."), return false);

    FUSION_PASS_CHECK(extendConv2DNode.UpdateInputDesc(INPUT_FILTER_INDEX, rearrangeOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update weight input desc failed."), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Insert a16w8 weight rearrange node success.");
    return true;
}

#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(Conv2DPostCubeToExtendConv2DFusionPass).Stage(CustomPassStage::kCompatibleInherited);
#endif
} // namespace Ops
