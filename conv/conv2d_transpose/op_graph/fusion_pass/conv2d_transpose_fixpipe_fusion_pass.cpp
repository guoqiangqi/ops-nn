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
 * (conv2dtranspose -> postcube ===> extendConvTranspose, 2D input expand to 3D, 3D output squeeze to 2D,
 * A16W8 weight rearranged by the RearrangeA16W8WeightFzOp host node before ExtendConvTranspose)
 */
#include "conv2d_transpose_fixpipe_fusion_pass.h"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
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
// the SetM1Dequant host op packs the requant zero point into M1 bits[45:37] as a 9-bit
// two's-complement field: it reads the "offset" attr as a float, converts it to an int and
// shifts it left by 37, so a negative zero point must be pre-encoded with the 9-bit mask
// (e.g. zp -128 -> 384)
constexpr int32_t kRequantZeroPointMask = 0x1FF;
// symmetric int8 requant zero point, used when no requant zero point attr is available
constexpr int32_t kSymmetricInt8RequantZeroPoint = -128;

// read the requant zero point from the "offset" attr, the attr may be stored as float, int32
// or int64 by different graph sources
bool GetZeroPointAttr(const GNode& node, int32_t& zeroPoint)
{
    float floatOffset = 0.0f;
    if (node.GetAttr(kAttrOffset, floatOffset) == GRAPH_SUCCESS) {
        zeroPoint = static_cast<int32_t>(floatOffset);
        return true;
    }
    int32_t int32Offset = 0;
    if (node.GetAttr(kAttrOffset, int32Offset) == GRAPH_SUCCESS) {
        zeroPoint = int32Offset;
        return true;
    }
    int64_t int64Offset = 0;
    if (node.GetAttr(kAttrOffset, int64Offset) == GRAPH_SUCCESS) {
        zeroPoint = static_cast<int32_t>(int64Offset);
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
    hasRearrangeWeight = false;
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

    // ExtendConvTranspose supports int8 x + int8 filter (quant scenario) and float16 x + int8 filter
    // (A16W8 scenario), the other dtypes are handled by the Conv2DTransposeToV2FusionPass
    DataType xDtype = xDesc.GetDataType();
    DataType filterDtype = filterDesc.GetDataType();
    if (std::find(SUPPORT_X_DTYPES.begin(), SUPPORT_X_DTYPES.end(), xDtype) == SUPPORT_X_DTYPES.end() ||
        filterDtype != SUPPORT_FILTER_DTYPE) {
        std::vector<DataType> checkDtypes = {xDtype, filterDtype};
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            nodeNameStr, "x, filter", ConvFusionUtilsAlias::VectorToString(checkDtypes),
            "ExtendConvTranspose only supports " + ConvFusionUtilsAlias::VectorToString(SUPPORT_X_DTYPES) +
                " for x and " + ConvFusionUtilsAlias::GeDtypeToString(SUPPORT_FILTER_DTYPE) + " for filter");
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
    // ExtendConvTranspose: only int8 x + int8 filter and fp16 x + int8 filter (A16W8) are fused
    // by this pass, so there is no fp32 or hf32 path
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeAttrs(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeAttrs failed"), return false);

    // output_padding/offset_x keep the default values reset by InitMember when the attrs are absent
    if (node.GetAttr("output_padding", outputPadding) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get output_padding attr failed, use default value.");
    }
    if (node.GetAttr("offset_x", offsetX) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get offset_x attr failed, use default value.");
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
        bool allNodesSupported = true;
        for (auto& opNode : postCubePass.m_opnodes) {
            auto curNode = opNode.GetNode();
            AscendString nodeType;
            if (curNode == nullptr || curNode->GetType(nodeType) != GRAPH_SUCCESS ||
                std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), nodeType) ==
                    SUPPORTED_NODE_TYPES.end()) {
                OP_LOGD(GetNodeType().GetString(), "Node type[%s] is not supported, removing cur list.",
                        curNode == nullptr ? "null" : nodeType.GetString());
                allNodesSupported = false;
                break;
            }
        }
        if (allNodesSupported) {
            matchLists.push_back(postCubePass);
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

void Conv2DTransposeFixpipeFusionPass::ResolveRequantOffset()
{
    requantOffset = 0.0f;

    // the rebuilt SetM1Dequant needs the requant zero point only in the requant scenario:
    // postcube fused with a scale op and the final output is int8 (hasScale implies hasPostCube,
    // so postCubeNode is always valid below)
    if (!hasScale || outputDesc.GetDataType() != ge::DT_INT8) {
        return;
    }
    auto setM1Node = GetScaleSetM1Node();
    if (setM1Node == nullptr) {
        // quant_scale_0 is not produced by SetM1Dequant, no SetM1Dequant is rebuilt
        return;
    }
    // the requant zero point resolution order: the original SetM1Dequant offset attr, the
    // fused postcube node offset attr, then the symmetric int8 requant default (-128); the
    // requant fusion pass consumes the AscendQuant offset for its own bookkeeping and does
    // not always carry it over to either node
    int32_t requantZeroPoint = 0;
    if (!GetZeroPointAttr(*setM1Node, requantZeroPoint) && !GetZeroPointAttr(*postCubeNode, requantZeroPoint)) {
        requantZeroPoint = kSymmetricInt8RequantZeroPoint;
        std::string postCubeName;
        (void)ConvBackpropFusionUtilsPass::GetNodeName(*postCubeNode, postCubeName);
        OP_LOGD(GetNodeType().GetString(),
                "No requant zero point attr on node[%s] or the postcube node[%s], use the "
                "symmetric int8 requant zero point %d for node[%s].",
                SET_M1_DEQUANT_OP.GetString(), postCubeName.c_str(), kSymmetricInt8RequantZeroPoint,
                nodeNameStr.c_str());
    }
    // store the 9-bit encoded field value, Replacement sets it as the float "offset" attr
    requantOffset = static_cast<float>(requantZeroPoint & kRequantZeroPointMask);
}

bool Conv2DTransposeFixpipeFusionPass::NeedRearrangeWeightNode() const
{
    // A16W8 weight trans: only the fp16 x + int8 filter + groups == 1 scenario rearranges the
    // weight for the AIC, the multi-group scenario keeps the original weight layout
    return input1Desc.GetDataType() == ge::DT_FLOAT16 && input2Desc.GetDataType() == SUPPORT_FILTER_DTYPE &&
           convBpAttr.groups == A16W8_REARRANGE_GROUPS;
}

bool Conv2DTransposeFixpipeFusionPass::CreateRearrangeWeightNode(EsGraphBuilder& builder,
                                                                 UnsqueezeNodeInfo& unsqueezeFilterInfo,
                                                                 const std::string& nodeNamePrefix,
                                                                 EsTensorHolder& rearrangeOutput)
{
    auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(innerGraph == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."), return false);

    // the rearrange op input/output desc follows the 3D filter desc of ExtendConvTranspose, the
    // output dtype is int8 which the AIC requires for the A16W8 weight
    TensorDesc rearrangeOutDesc = unsqueezeFilterInfo.outDesc;
    rearrangeOutDesc.SetDataType(SUPPORT_FILTER_DTYPE);

    std::string rearrangeName = nodeNamePrefix + "_BEFORE_rearrange_a16w8_weight";
    ge::GNode rearrangeNode = ge::es::CompliantNodeBuilder(innerGraph)
                                  .OpType(REARRANGE_A16W8_WEIGHT_FZ_OP.GetString())
                                  .Name(rearrangeName.c_str())
                                  .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                  .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                  .Build();

    // conv2dtranspose consumes the weight in reverse order, the reverse mode and groups attrs
    // keep consistent with the original fixpipe pass
    int64_t rearrangeGroups = convBpAttr.groups;
    int64_t reverseMode = REARRANGE_REVERSE_MODE;
    OP_CHECK_IF(rearrangeNode.SetAttr(kAttrRearrangeGroups, rearrangeGroups) != GRAPH_SUCCESS ||
                    rearrangeNode.SetAttr(kAttrReverseMode, reverseMode) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Set attrs for rearrange weight node failed."), return false);

    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, unsqueezeFilterInfo.node, OUTPUT_INDEX, rearrangeNode,
                                                 REARRANGE_INPUT_X_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge from unsqueeze filter to rearrange weight node failed."),
                return false);
    OP_CHECK_IF(rearrangeNode.UpdateInputDesc(REARRANGE_INPUT_X_INDEX, unsqueezeFilterInfo.outDesc) != GRAPH_SUCCESS ||
                    rearrangeNode.UpdateOutputDesc(OUTPUT_INDEX, rearrangeOutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update rearrange weight node desc failed."), return false);

    auto* rearrangeOutHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(rearrangeNode, OUTPUT_INDEX);
    OP_CHECK_IF(rearrangeOutHolder == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get rearrange weight output tensor holder failed."), return false);
    rearrangeOutput = EsTensorHolder(rearrangeOutHolder);
    return true;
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

    // [Step 3.5] all skip decisions are made before the creation: CreatePostCubeNode deletes the
    // folded post op chain and the graph cannot be restored afterwards, a skip after it would
    // leave the engine-less FixPipe node in the graph and the graph compile fails with "cannot
    // find engine", so every post-creation check is derived from the selected passes and the
    // original graph before the graph is changed
    if (!CheckPostCubePassesPrepared(convTransposeNode, postCubeUtils.m_matchpasses_)) {
        OP_LOGW(GetNodeType().GetString(), "PostCube case not supported before creation, skip this node.");
        return PostCubeFusionResult::kSkipNode;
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

bool Conv2DTransposeFixpipeFusionPass::CheckPostCubePassesPrepared(
    const GNode& convTransposeNode, const std::vector<ops::PostCubePassInfo>& matchLists) const
{
    // no matched pass: the creation below builds nothing and GetPostCubeNodes only adopts a
    // pre-existing FixPipe node, the graph is not changed by this pass
    if (matchLists.empty()) {
        return true;
    }

    // each selected pass creates one FixPipe node consuming the conv2dtranspose output, only one
    // postcube output is supported (pre-check of the dual postcube case in GetPostCubeNodes)
    if (matchLists.size() >= DUAL_OUTPUT_NUM) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME << ", only one postcube output of Conv2DTranspose is supported, "
               << "but got " << matchLists.size() << " postcube nodes";
        OP_LOGE_FOR_INVALID_GRAPH_NODE(nodeNameStr, reason.str());
        return false;
    }

    // collect the folded post ops of the selected passes: the creation builds the FixPipe
    // fusion_op_list from their types, copies the FixPipe output desc from the last one and
    // deletes all of them from the graph
    std::vector<GNodePtr> foldedNodes;
    std::vector<AscendString> foldedNodeNames;
    GNodePtr scaleNode = nullptr;
    bool scaleNodeIsQuantOp = false;
    for (auto& postCubePass : matchLists) {
        for (size_t index = 1; index < postCubePass.m_opnodes.size(); ++index) {
            auto foldedNode = postCubePass.m_opnodes[index].GetNode();
            FUSION_PASS_CHECK(foldedNode == nullptr, OP_LOGE(GetNodeType().GetString(), "Get folded post node failed."),
                              return false);
            AscendString foldedType;
            FUSION_PASS_CHECK(foldedNode->GetType(foldedType) != GRAPH_SUCCESS,
                              OP_LOGE(GetNodeType().GetString(), "Get folded post node type failed."), return false);
            AscendString foldedName;
            FUSION_PASS_CHECK(foldedNode->GetName(foldedName) != GRAPH_SUCCESS,
                              OP_LOGE(GetNodeType().GetString(), "Get folded post node name failed."), return false);
            foldedNodes.push_back(foldedNode);
            foldedNodeNames.push_back(foldedName);
            // the first dequant/requant/quant op is the quant_scale_0 source of the FixPipe
            if (scaleNode == nullptr &&
                (foldedType == kAscendDequantOp || foldedType == kAscendRequantOp || foldedType == kAscendQuantOp)) {
                scaleNode = foldedNode;
                scaleNodeIsQuantOp = foldedType == kAscendQuantOp;
            }
        }
    }

    // every consumer of the conv2dtranspose output must be folded into the FixPipe, otherwise
    // the subgraph is not self-contained (pre-check of the other consumer case in GetPostCubeNodes)
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& outputNode : convOutputNodes) {
        // GNode handles returned by different apis are distinct objects of the same node, the
        // absorption is decided by the node name instead of the pointer
        AscendString consumerName;
        if (outputNode.first == nullptr || outputNode.first->GetName(consumerName) != GRAPH_SUCCESS ||
            std::find(foldedNodeNames.begin(), foldedNodeNames.end(), consumerName) == foldedNodeNames.end()) {
            std::stringstream reason;
            reason << "In the fusion pass " << FUSION_NAME
                   << ", the Conv2DTranspose output consumed by both postcube and other nodes is not supported";
            OP_LOGE_FOR_INVALID_GRAPH_NODE(nodeNameStr, reason.str());
            return false;
        }
    }
    // a selected pass without any folded op would create a meaningless FixPipe which folds
    // nothing, the conv2dtranspose output consumers above cannot be folded by such a pass either
    FUSION_PASS_CHECK(foldedNodes.empty(),
                      OP_LOGE(GetNodeType().GetString(), "No folded post node in the selected passes."), return false);

    // the FixPipe quant_scale_0 desc is copied from the scale input of the first dequant/requant
    // op with the dtype forced to uint64, its format is carried over, so the scale input must
    // have a producer and a supported format (pre-check of the quant_scale_0 case in
    // ReadAndCheckPostCubeFusionOps; the AscendQuant scale is generated from its attrs and has
    // no original graph source, so it is not checked here)
    if (scaleNode != nullptr && !scaleNodeIsQuantOp) {
        auto scaleInput = scaleNode->GetInDataNodesAndPortIndexs(QUANT_OP_SCALE_INPUT_INDEX);
        FUSION_PASS_CHECK(scaleInput.first == nullptr,
                          OP_LOGE(GetNodeType().GetString(), "Get scale input producer failed."), return false);
        TensorDesc quantScale0Desc;
        FUSION_PASS_CHECK(scaleNode->GetInputDesc(QUANT_OP_SCALE_INPUT_INDEX, quantScale0Desc) != GRAPH_SUCCESS,
                          OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."),
                          return false);
        Format quantScale0Format = quantScale0Desc.GetFormat();
        if (quantScale0Format != FORMAT_ND && quantScale0Format != FORMAT_NCHW) {
            std::string correctFormat = ConvFusionUtilsAlias::GeFormatToString(FORMAT_ND) + ", " +
                                        ConvFusionUtilsAlias::GeFormatToString(FORMAT_NCHW);
            OP_LOGE_FOR_INVALID_FORMAT(nodeNameStr, "quant_scale_0",
                                       ConvFusionUtilsAlias::GeFormatToString(quantScale0Format), correctFormat);
            return false;
        }
    }

    // the FixPipe output desc is copied from the output desc of the last folded op, the final
    // output dtype/format check of the conversion is derived here (pre-check of the postcube
    // case in CheckOutputDesc)
    GNodePtr tailNode = foldedNodes.back();
    TensorDesc tailOutputDesc;
    FUSION_PASS_CHECK(tailNode->GetOutputDesc(OUTPUT_INDEX, tailOutputDesc) != GRAPH_SUCCESS,
                      OP_LOGE(GetNodeType().GetString(), "Get postcube output tensor desc failed."), return false);
    DataType outDtype = tailOutputDesc.GetDataType();
    if (std::find(SUPPORT_OUTPUT_DTYPES.begin(), SUPPORT_OUTPUT_DTYPES.end(), outDtype) ==
        SUPPORT_OUTPUT_DTYPES.end()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeNameStr, "y", ConvFusionUtilsAlias::GeDtypeToString(outDtype),
                                              "The output dtype of ExtendConvTranspose should be within the range " +
                                                  ConvFusionUtilsAlias::VectorToString(SUPPORT_OUTPUT_DTYPES));
        return false;
    }
    if (tailOutputDesc.GetFormat() != SUPPORT_FORMAT_2D) {
        OP_LOGE_FOR_INVALID_FORMAT(nodeNameStr, "y", ConvFusionUtilsAlias::GeFormatToString(tailOutputDesc.GetFormat()),
                                   ConvFusionUtilsAlias::GeFormatToString(SUPPORT_FORMAT_2D));
        return false;
    }

    return true;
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

    // step3: update filter, 2D desc expand to 3D desc by Unsqueeze; the A16W8 rearrange weight node
    // reuses the same desc with the int8 dtype, which is already int8 for both supported scenarios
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
        }
        setM1NewNode.SetAttr(kAttrSingleOp, isSingleOp);
        int64_t m1OutDtype = 0;
        if (setM1Node->GetAttr(kAttrOutDtype, m1OutDtype) != GRAPH_SUCCESS) {
            OP_LOGD(GetNodeType().GetString(), "Get dequantouttype attr failed, use the default value 0.");
        }
        if (outputDesc.GetDataType() == ge::DT_INT8) {
            m1OutDtype = static_cast<int64_t>(ge::DT_INT8);
        }
        setM1NewNode.SetAttr(kAttrOutDtype, m1OutDtype);
        // the host op selects the M1 packing path by the presence of the "offset" attr and
        // reads it as a float (converted to an int internally):
        // - requant scenario (int8 output): it packs the value as a 9-bit two's-complement
        //   requant zero point into the M1 high word (M1 bits[45:37]), which the device
        //   kernel requires for the int8 output, so the encoded zero point (resolved by
        //   ResolveRequantOffset) must be set as the float attr value; an int attr is
        //   invisible to the host op float read and leaves the zero point bits of the M1
        //   high word zero;
        // - float output scenario: the attr must NOT be set, the with-offset path returns
        //   a zero M1 for float output dtypes
        if (m1OutDtype == static_cast<int64_t>(ge::DT_INT8)) {
            float m1Offset = requantOffset;
            setM1NewNode.SetAttr(kAttrOffset, m1Offset);
            OP_LOGD(GetNodeType().GetString(), "SetM1Dequant dequantouttype is %ld, offset is %f for the rebuilt node.",
                    static_cast<long>(m1OutDtype), m1Offset);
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

    // A16W8 weight trans (fp16 x + int8 filter + groups == 1): the int8 weight is rearranged by
    // the RearrangeA16W8WeightFzOp host node before entering ExtendConvTranspose, the host op has
    // no registered op_proto so it is rebuilt inside the replacement graph; the int8 x scenario
    // and the multi-group A16W8 scenario keep the unsqueezed weight directly
    EsTensorHolder rearrangeWeightOutput;
    if (hasRearrangeWeight) {
        OP_CHECK_IF(!CreateRearrangeWeightNode(builder, unsqueezeFilterInfo, nodeNamePrefix, rearrangeWeightOutput),
                    OP_LOGE(GetNodeType().GetString(), "Create rearrange weight node failed."), return nullptr);
    }
    auto filterArg = hasRearrangeWeight ? rearrangeWeightOutput : unsqueezeFilterOutput;

    // output side: 2D output desc expands to the 3D desc of ExtendConvTranspose, which is NCDHW
    // because only NCHW input is accepted by CheckNodeSupport
    TensorDesc output3DTensor;
    ConvBackpropFusionUtilsPass::ExpandOutputDesc(outputDesc, output3DTensor);

    // create ExtendConvTranspose: input_size, x, filter, bias, scale + 3D attrs. The node is
    // built by CompliantNodeBuilder (same as the SetM1Dequant and rearrange weight nodes above)
    // instead of the generated es api: the generated es::ExtendConvTranspose declaration only
    // exists in es sdk versions that already contain this op, the compliant builder only needs
    // the op type string and keeps the pass compilable on older environments
    auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(innerGraph == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."), return nullptr);

    std::string extendConvTransposeName = nodeNamePrefix + "_to_ExtendConvTranspose";
    ge::GNode extendConvTransposeNode = ge::es::CompliantNodeBuilder(innerGraph)
                                            .OpType("ExtendConvTranspose")
                                            .Name(extendConvTransposeName.c_str())
                                            .IrDefInputs(
                                                {{"input_size", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                                 {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                                 {"filter", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                                 {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                                 {"scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                                            .IrDefOutputs(
                                                {{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                            .Build();

    // connect the producers: input_size, unsqueezed x, filter (unsqueezed or rearranged)
    auto* inputSizeProducer = iInputSize.GetProducer();
    OP_CHECK_IF(inputSizeProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get input_size producer failed."),
                return nullptr);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *inputSizeProducer, iInputSize.GetProducerOutIndex(),
                                                 extendConvTransposeNode, INPUT_SIZE_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge for input_size failed."), return nullptr);

    auto* xProducer = unsqueezeXOutput.GetProducer();
    OP_CHECK_IF(xProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get x producer failed."), return nullptr);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *xProducer, unsqueezeXOutput.GetProducerOutIndex(),
                                                 extendConvTransposeNode, X_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge for x failed."), return nullptr);

    auto* filterProducer = filterArg.GetProducer();
    OP_CHECK_IF(filterProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get filter producer failed."),
                return nullptr);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *filterProducer, filterArg.GetProducerOutIndex(),
                                                 extendConvTransposeNode, FILTER_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge for filter failed."), return nullptr);

    // optional bias and scale producers: scale comes from the rebuilt SetM1Dequant or the boundary input
    if (hasBias) {
        auto* biasProducer = iBias.GetProducer();
        OP_CHECK_IF(biasProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get bias producer failed."),
                    return nullptr);
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *biasProducer, iBias.GetProducerOutIndex(),
                                                     extendConvTransposeNode, BIAS_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for bias failed."), return nullptr);
    }
    if (hasScale) {
        auto scaleArg = setM1Node != nullptr ? scaleOutput : iScale;
        auto* scaleProducer = scaleArg.GetProducer();
        OP_CHECK_IF(scaleProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get scale producer failed."),
                    return nullptr);
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *scaleProducer, scaleArg.GetProducerOutIndex(),
                                                     extendConvTransposeNode, SCALE_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for scale failed."), return nullptr);
    }

    // the same attr set as the generated es api: the 3D attrs expanded by GetNodeAttrs + fusion attrs
    AscendString dataFormat = convBpAttr.dataFormat.c_str();
    int64_t yQuantMode = DEFAULT_Y_QUANT_MODE;
    OP_CHECK_IF(extendConvTransposeNode.SetAttr("strides", convBpAttr.strides) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("pads", convBpAttr.pads) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("dilations", convBpAttr.dilations) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("groups", convBpAttr.groups) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("data_format", dataFormat) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("output_padding", outputPadding) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("offset_x", offsetX) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("fusion_mode", fusionMode) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("y_quant_mode", yQuantMode) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Set attrs for ExtendConvTranspose failed."), return nullptr);

    OP_CHECK_IF(!UpdateExtendConvTransposeDesc(extendConvTransposeNode, unsqueezeXInfo.outDesc,
                                               unsqueezeFilterInfo.outDesc, output3DTensor),
                OP_LOGE(GetNodeType().GetString(), "Update ExtendConvTranspose desc failed."), return nullptr);

    // squeeze the 3D output back to 2D
    GNode squeezeNode;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::BuildSqueezeNode(builder, extendConvTransposeNode, output3DTensor,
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

    std::vector<GNode> matchedNodes;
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

        // A16W8 weight trans scenario flag, the RearrangeA16W8WeightFzOp host node is rebuilt in
        // Replacement when the flag is set
        hasRearrangeWeight = NeedRearrangeWeightNode();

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
        // the graph, it falls back to the symmetric int8 requant zero point when neither the
        // SetM1Dequant node nor the fused postcube node carries an offset attr
        ResolveRequantOffset();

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
