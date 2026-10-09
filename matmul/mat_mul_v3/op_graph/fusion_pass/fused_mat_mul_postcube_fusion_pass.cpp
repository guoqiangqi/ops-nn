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
 * \file fused_mat_mul_postcube_fusion_pass.cpp
 * \brief the pass will effect if the graph pattern is as follows (s8s4 mmad platform):
 *
 *   x1(fp16)  x2(fp16)  bias(optional)          x1   x2   bias(optional)  x3(quant, optional)
 *      +         +        +                      +    +        +             +
 *      |         |        |                      |    |        |             |
 *      +-> MatMulV3/BatchMatMulV3 <-+    ===>    +-> FusedMatMul <-----------+
 *                     |                              fused_op_type = relu / quant / relu_quant
 *                     v
 *              Relu / AscendQuant / Relu->AscendQuant
 *                     |
 *                     v
 *
 * The pass reuses the open-sourced PostCube utils (common/op_graph/cube_utils, the renamed
 * FixPipe capability) to recognize the post-cube op chain, create the PostCube (FixPipe) node
 * and then replace {matmul + PostCube} with a single FusedMatMul node:
 *   1. PostCubeUtils::GetPostCubeNodeList  - recognize the chain after the matmul node
 *   2. SelectPostCubePassByWhiteList       - keep chains of {[Relu], [AscendQuant], [Relu, AscendQuant]}
 *   3. PostCubeUtils::SelectPostCubeNodeList - select the final pass (same as canndev: false)
 *   4. PostCubeUtils::CreatePostCubeNode   - fold the chain into a FixPipe node (the AscendQuant
 *      scale/offset attrs are converted to a SetQuantOffsetScale scalar input automatically)
 *   5. replace {matmul + FixPipe} with FusedMatMul via SubgraphRewriter::Replace
 */

#include "fused_mat_mul_postcube_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "common/op_graph/fusion_pass/matmul_fusion_utils_pass.h"
#include "cube_utils/cube_addinputstrategy.h"
#include "cube_utils/cube_common.h"
#include "cube_utils/cube_utils.h"
#include "es_nn_ops.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/subgraph_boundary.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace ge::es;
using namespace ge::fusion;
using namespace fe;

namespace ops {
namespace {

constexpr char kPassName[] = "FusedMatMulPostCubeFusionPass";
constexpr char kOpTypeMatMulV3[] = "MatMulV3";
constexpr char kOpTypeBatchMatMulV3[] = "BatchMatMulV3";
constexpr char kOpTypeRelu[] = "Relu";
constexpr char kOpTypeAscendQuant[] = "AscendQuant";
constexpr char kOpTypeFixPipe[] = "FixPipe"; // the PostCube node keeps the original FixPipe type
constexpr char kOpTypeFusedMatMul[] = "FusedMatMul";
constexpr char kFusedOpTypeRelu[] = "relu";
constexpr char kFusedOpTypeQuant[] = "quant";
constexpr char kFusedOpTypeReluQuant[] = "relu_quant";
constexpr char kAttrFusionOpList[] = "fusion_op_list";

constexpr int64_t kFmmX3InputIdx = 3;          // FusedMatMul.x3 (quant scale/offset scalar)
constexpr int64_t kPostCubeQuantScale0Idx = 2; // FixPipe.quant_scale_0
constexpr uint32_t kMatmulCheckNumBias = 4;
constexpr uint32_t kMatmulCheckNumNoBias = 3;
constexpr size_t kBiasDimNumOne = 1;

// s8s4 path only supports fp16 (aligned with canndev FUSED_MATMUL_FUSION_SUPPORT_DTYPES).
const std::vector<std::vector<DataType>> kS8s4SupportDtypes = {{DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16}};

const std::vector<Format> kMatmulFormatSupportList = {FORMAT_ND,    FORMAT_NCHW,  FORMAT_NHWC,
                                                      FORMAT_HWCN,  FORMAT_CHWN,  FORMAT_NDHWC,
                                                      FORMAT_NCDHW, FORMAT_DHWCN, FORMAT_DHWNC};

bool IsMatmulType(const AscendString& nodeType)
{
    return nodeType == kOpTypeMatMulV3 || nodeType == kOpTypeBatchMatMulV3;
}

bool IsBatchMatMulV3Type(const GNode& node)
{
    AscendString nodeType;
    return node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == kOpTypeBatchMatMulV3;
}

// s8s4 platform check: Intrinsic_mmad supports s8s4 (aligned with canndev CheckSocSupport).
bool IsS8s4MmadPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OPS_LOG_W(kPassName, "Failed to get platform info."), return false);
    auto iter = platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_mmad");
    if (iter == platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    return std::find(iter->second.begin(), iter->second.end(), "s8s4") != iter->second.end();
}

// Get the in-graph GNodePtr of the matmul node: the PostCube utils works on GNodePtr, resolve it
// through the first output node and back to its input source (same way as the conv pass does).
GNodePtr GetMatmulNodePtr(const GNode& matmulNode)
{
    auto outDataNodes = matmulNode.GetOutDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(outDataNodes.empty(), OPS_LOG_D(kPassName, "Matmul out nodes is empty."), return nullptr);
    GNodePtr nodePtr = outDataNodes[0].first->GetInDataNodesAndPortIndexs(outDataNodes[0].second).first;
    FUSION_PASS_CHECK(nodePtr == nullptr, OPS_LOG_D(kPassName, "Failed to resolve matmul node ptr."), return nullptr);
    AscendString name;
    AscendString selfName;
    FUSION_PASS_CHECK(
        nodePtr->GetName(name) != GRAPH_SUCCESS || matmulNode.GetName(selfName) != GRAPH_SUCCESS || name != selfName,
        OPS_LOG_D(kPassName, "Resolved node ptr does not match the matmul node."), return nullptr);
    return nodePtr;
}

// s8s4 (DAV_5102) bias only supports [N] or empty, and the last dim must be equal to output n dim.
bool CheckMatmulBiasShape(const GNode& matmulNode)
{
    TensorDesc biasDesc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kBiasInputIdx, biasDesc) != SUCCESS,
                      OPS_LOG_D(kPassName, "Failed to get bias input desc."), return false);
    const Shape biasShape = biasDesc.GetShape();
    const size_t biasDimNum = biasShape.GetDimNum();
    FUSION_PASS_CHECK(biasDimNum > kBiasDimNumOne, OPS_LOG_D(kPassName, "Bias only supports [N] or empty."),
                      return false);

    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matmulNode.GetOutputDesc(0, outputDesc) != SUCCESS,
                      OPS_LOG_D(kPassName, "Failed to get matmul output desc."), return false);
    const Shape outputShape = outputDesc.GetShape();
    FUSION_PASS_CHECK(outputShape.GetDimNum() == 0,
                      OPS_LOG_D(kPassName, "Matmul output shape is empty, cannot check bias shape."), return false);

    const int64_t biasN = biasShape.GetDim(biasDimNum - 1);
    const int64_t outputN = outputShape.GetDim(outputShape.GetDimNum() - 1);
    FUSION_PASS_CHECK(
        biasN > 0 && outputN > 0 && biasN != outputN,
        OPS_LOG_D(kPassName, "Bias dim[%lld] must be equal to matmul output n dim[%lld].", biasN, outputN),
        return false);
    return true;
}

bool CheckMatmulDtype(const GNode& matmulNode, bool hasBias)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kX1InputIdx, x1Desc) != SUCCESS ||
                          matmulNode.GetInputDesc(kX2InputIdx, x2Desc) != SUCCESS ||
                          matmulNode.GetOutputDesc(0, outputDesc) != SUCCESS,
                      OPS_LOG_W(kPassName, "Failed to get matmul input/output desc."), return false);

    std::vector<DataType> matmulDtypes = {x1Desc.GetDataType(), x2Desc.GetDataType(), outputDesc.GetDataType()};
    if (hasBias) {
        TensorDesc biasDesc;
        FUSION_PASS_CHECK(matmulNode.GetInputDesc(kBiasInputIdx, biasDesc) != SUCCESS,
                          OPS_LOG_W(kPassName, "Failed to get bias input desc."), return false);
        matmulDtypes.emplace_back(biasDesc.GetDataType());
    }

    const uint32_t compareSize = hasBias ? kMatmulCheckNumBias : kMatmulCheckNumNoBias;
    for (const auto& supportDtype : kS8s4SupportDtypes) {
        if (std::equal(matmulDtypes.begin(), matmulDtypes.begin() + compareSize, supportDtype.begin())) {
            return true;
        }
    }
    OPS_LOG_D(kPassName, "Matmul dtype is not supported on s8s4, no fusion.");
    return false;
}

bool CheckMatmulFormat(const GNode& matmulNode)
{
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    FUSION_PASS_CHECK(matmulNode.GetInputDesc(kX1InputIdx, x1Desc) != SUCCESS ||
                          matmulNode.GetInputDesc(kX2InputIdx, x2Desc) != SUCCESS,
                      OPS_LOG_W(kPassName, "Failed to get matmul input desc."), return false);

    FUSION_PASS_CHECK(std::find(kMatmulFormatSupportList.begin(), kMatmulFormatSupportList.end(), x1Desc.GetFormat()) ==
                          kMatmulFormatSupportList.end(),
                      OPS_LOG_D(kPassName, "X1's format is not supported, no fusion."), return false);
    FUSION_PASS_CHECK(std::find(kMatmulFormatSupportList.begin(), kMatmulFormatSupportList.end(), x2Desc.GetFormat()) ==
                          kMatmulFormatSupportList.end(),
                      OPS_LOG_D(kPassName, "X2's format is not supported, no fusion."), return false);
    return true;
}

// Read the transpose attrs of the matmul node. A failed GetAttr means the attr is absent and
// the IR default value (false) applies.
void GetTransposeAttrs(const GNode& matmulNode, bool& transX1, bool& transX2)
{
    const char* transStrX1 = IsBatchMatMulV3Type(matmulNode) ? kAttrAdjX1 : kAttrTransposeX1;
    const char* transStrX2 = IsBatchMatMulV3Type(matmulNode) ? kAttrAdjX2 : kAttrTransposeX2;
    if (matmulNode.GetAttr(transStrX1, transX1) != SUCCESS) {
        transX1 = false;
    }
    if (matmulNode.GetAttr(transStrX2, transX2) != SUCCESS) {
        transX2 = false;
    }
}

// Keep only the post-cube chains supported by FusedMatMul: [Relu], [AscendQuant] or
// [Relu, AscendQuant] (aligned with canndev SelectFixpipeByMatmulWhiteList).
void SelectPostCubePassByWhiteList(std::vector<PostCubePassInfo>& matchLists)
{
    std::vector<PostCubePassInfo> tmpLists(matchLists);
    matchLists.clear();
    for (auto& postCubePass : tmpLists) {
        // m_opnodes[0] is the head (matmul) node itself, the post-cube op chain starts at index 1
        // (same as canndev FIRST_FUSED_NODE_INDEX).
        if (postCubePass.m_opnodes.empty()) {
            continue;
        }
        std::vector<AscendString> nodeTypes;
        bool isSupported = true;
        for (size_t index = 1; index < postCubePass.m_opnodes.size(); index++) {
            auto curNode = postCubePass.m_opnodes[index].GetNode();
            if (curNode == nullptr) {
                isSupported = false;
                break;
            }
            AscendString nodeType;
            if (curNode->GetType(nodeType) != GRAPH_SUCCESS) {
                isSupported = false;
                break;
            }
            nodeTypes.emplace_back(nodeType);
        }

        // Supported chains: [Relu], [AscendQuant], [Relu, AscendQuant].
        const bool isReluChain = nodeTypes.size() == 1 && nodeTypes[0] == kOpTypeRelu;
        const bool isQuantChain = nodeTypes.size() == 1 && nodeTypes[0] == kOpTypeAscendQuant;
        const bool isReluQuantChain = nodeTypes.size() == 2 && nodeTypes[0] == kOpTypeRelu &&
                                      nodeTypes[1] == kOpTypeAscendQuant;
        if (isSupported && (isReluChain || isQuantChain || isReluQuantChain)) {
            matchLists.emplace_back(postCubePass);
        } else {
            OPS_LOG_D(kPassName, "PostCube chain is not supported by FusedMatMul, removed.");
        }
    }
}

// Map the recognized chain to the fused_op_type of FusedMatMul (aligned with canndev
// GetFusedOpTypeFromFixpipePass).
std::string GetFusedOpTypeFromChain(const std::vector<AscendString>& fusionOpList)
{
    if (fusionOpList.size() == 1) {
        if (fusionOpList[0] == kOpTypeRelu) {
            return kFusedOpTypeRelu;
        }
        if (fusionOpList[0] == kOpTypeAscendQuant) {
            return kFusedOpTypeQuant;
        }
    }
    if (fusionOpList.size() == 2 && fusionOpList[0] == kOpTypeRelu && fusionOpList[1] == kOpTypeAscendQuant) {
        return kFusedOpTypeReluQuant;
    }
    return "";
}

// Collect the PostCube (FixPipe) nodes created by the PostCube utils. For FusedMatMul, all data
// outputs of the matmul node must be covered by exactly one FixPipe node.
bool GetPostCubeNodes(const GNode& matmulNode, GNodePtr& postCubeNode)
{
    auto outDataNodes = matmulNode.GetOutDataNodesAndPortIndexs(0);
    FUSION_PASS_CHECK(outDataNodes.empty(), OPS_LOG_D(kPassName, "Matmul out nodes is empty."), return false);

    for (auto& outputNode : outDataNodes) {
        GNodePtr nodePtr = outputNode.first;
        FUSION_PASS_CHECK(nodePtr == nullptr, OPS_LOG_D(kPassName, "Matmul out node is nullptr."), return false);
        AscendString nodeType;
        FUSION_PASS_CHECK(nodePtr->GetType(nodeType) != GRAPH_SUCCESS, OPS_LOG_D(kPassName, "Get node type failed."),
                          return false);
        FUSION_PASS_CHECK(nodeType != kOpTypeFixPipe,
                          OPS_LOG_D(kPassName, "Matmul output is not covered by the PostCube chain, no fusion."),
                          return false);
    }

    FUSION_PASS_CHECK(outDataNodes.size() != 1, OPS_LOG_D(kPassName, "Matmul must have exactly one FixPipe output."),
                      return false);
    postCubeNode = outDataNodes[0].first;
    return true;
}

// Stage 1 (pre-process): run the PostCube utils to fold the post-cube chain into a FixPipe node.
Status PostCubeFusionImpl(GraphPtr& graph, const GNode& matmulNode, CustomPassContext& passContext)
{
    GNodePtr matmulNodePtr = GetMatmulNodePtr(matmulNode);
    FUSION_PASS_CHECK(matmulNodePtr == nullptr, OPS_LOG_D(kPassName, "Get matmul node ptr failed, no fusion."),
                      return GRAPH_NOT_CHANGED);

    PostCubeUtils postCubeUtils;
    FUSION_PASS_CHECK(postCubeUtils.GetPostCubeNodeList(matmulNodePtr, passContext) != GRAPH_SUCCESS,
                      OPS_LOG_D(kPassName, "GetPostCubeNodeList failed, no fusion."), return GRAPH_NOT_CHANGED);

    SelectPostCubePassByWhiteList(postCubeUtils.m_matchpasses_);
    FUSION_PASS_CHECK(postCubeUtils.m_matchpasses_.empty(),
                      OPS_LOG_D(kPassName, "No PostCube chain matches the FusedMatMul white list."),
                      return GRAPH_NOT_CHANGED);

    FUSION_PASS_CHECK(postCubeUtils.SelectPostCubeNodeList(false) != GRAPH_SUCCESS,
                      OPS_LOG_D(kPassName, "SelectPostCubeNodeList failed, no fusion."), return GRAPH_NOT_CHANGED);

    std::vector<GNodePtr> newNodes;
    FUSION_PASS_CHECK(postCubeUtils.CreatePostCubeNode(kPassName, *graph, newNodes) != GRAPH_SUCCESS,
                      OPS_LOG_D(kPassName, "CreatePostCubeNode failed, no fusion."), return GRAPH_NOT_CHANGED);
    return SUCCESS;
}

// Stage 2 (replace): replace {matmul + FixPipe} with a single FusedMatMul node.
Status ReplaceWithFusedMatMul(GraphPtr& graph, const GNode& matmulNode)
{
    GNodePtr postCubeNode;
    FUSION_PASS_CHECK(!GetPostCubeNodes(matmulNode, postCubeNode), OPS_LOG_D(kPassName, "Get PostCube nodes failed."),
                      return GRAPH_NOT_CHANGED);

    // Read the folded op list from the FixPipe node to decide the fused_op_type.
    std::vector<AscendString> fusionOpList;
    FUSION_PASS_CHECK(postCubeNode->GetAttr(kAttrFusionOpList, fusionOpList) != GRAPH_SUCCESS,
                      OPS_LOG_D(kPassName, "Get fusion_op_list from FixPipe failed."), return GRAPH_NOT_CHANGED);
    const std::string fusedOpType = GetFusedOpTypeFromChain(fusionOpList);
    FUSION_PASS_CHECK(fusedOpType.empty(), OPS_LOG_D(kPassName, "Fusion op list is not supported by FusedMatMul."),
                      return GRAPH_NOT_CHANGED);

    const bool hasBias = matmulNode.GetInDataNodesAndPortIndexs(kBiasInputIdx).first != nullptr;
    const bool hasX3 = (fusedOpType == kFusedOpTypeQuant) || (fusedOpType == kFusedOpTypeReluQuant);

    bool transX1 = false;
    bool transX2 = false;
    GetTransposeAttrs(matmulNode, transX1, transX2);

    // The desc info of every boundary input, used to create the replacement inputs.
    auto getInputDescOf = [](const GNode& node, int64_t inputIdx, TensorDesc& tensorDesc) -> bool {
        return node.GetInputDesc(inputIdx, tensorDesc) == GRAPH_SUCCESS;
    };

    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc biasDesc;
    TensorDesc x3Desc;
    FUSION_PASS_CHECK(
        !getInputDescOf(matmulNode, kX1InputIdx, x1Desc) || !getInputDescOf(matmulNode, kX2InputIdx, x2Desc),
        OPS_LOG_E(kPassName, "Failed to get matmul input desc."), return FAILED);
    if (hasBias) {
        FUSION_PASS_CHECK(!getInputDescOf(matmulNode, kBiasInputIdx, biasDesc),
                          OPS_LOG_E(kPassName, "Failed to get bias input desc."), return FAILED);
    }
    if (hasX3) {
        FUSION_PASS_CHECK(!getInputDescOf(*postCubeNode, kPostCubeQuantScale0Idx, x3Desc),
                          OPS_LOG_E(kPassName, "Failed to get FixPipe quant_scale_0 desc."), return FAILED);
    }

    // Construct the subgraph boundary: inputs come from the matmul node (x1/x2/bias) and the
    // FixPipe node (quant_scale_0 -> FusedMatMul.x3). The boundary indexes must be continuous
    // from 0 and map one by one to the CreateInput indexes of the replacement (same as the conv
    // postcube pass does with a rolling graph index).
    int64_t graphIndex = 0;
    SubgraphBoundary boundary;
    {
        SubgraphInput subgraphInput;
        FUSION_PASS_CHECK(subgraphInput.AddInput({matmulNode, kX1InputIdx}) != GRAPH_SUCCESS ||
                              boundary.AddInput(graphIndex++, std::move(subgraphInput)) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Add x1 boundary input failed."), return FAILED);
    }
    {
        SubgraphInput subgraphInput;
        FUSION_PASS_CHECK(subgraphInput.AddInput({matmulNode, kX2InputIdx}) != GRAPH_SUCCESS ||
                              boundary.AddInput(graphIndex++, std::move(subgraphInput)) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Add x2 boundary input failed."), return FAILED);
    }
    if (hasBias) {
        SubgraphInput subgraphInput;
        FUSION_PASS_CHECK(subgraphInput.AddInput({matmulNode, kBiasInputIdx}) != GRAPH_SUCCESS ||
                              boundary.AddInput(graphIndex++, std::move(subgraphInput)) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Add bias boundary input failed."), return FAILED);
    }
    if (hasX3) {
        SubgraphInput subgraphInput;
        FUSION_PASS_CHECK(subgraphInput.AddInput({*postCubeNode, kPostCubeQuantScale0Idx}) != GRAPH_SUCCESS ||
                              boundary.AddInput(graphIndex++, std::move(subgraphInput)) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Add x3 boundary input failed."), return FAILED);
    }
    {
        SubgraphOutput subgraphOutput;
        FUSION_PASS_CHECK(subgraphOutput.SetOutput({*postCubeNode, 0}) != GRAPH_SUCCESS ||
                              boundary.AddOutput(0, std::move(subgraphOutput)) != GRAPH_SUCCESS,
                          OPS_LOG_E(kPassName, "Add boundary output failed."), return FAILED);
    }

    // Build the replacement graph with the eager style API. The CreateInput indexes must be
    // continuous from 0 and map one by one to the boundary input indexes.
    int64_t replaceIndex = 0;
    auto replaceGraphBuilder = EsGraphBuilder("replacement");
    auto rX1 = replaceGraphBuilder.CreateInput(replaceIndex++, "x1", x1Desc.GetDataType(), x1Desc.GetFormat(),
                                               x1Desc.GetShape().GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(replaceIndex++, "x2", x2Desc.GetDataType(), x2Desc.GetFormat(),
                                               x2Desc.GetShape().GetDims());
    EsTensorHolder rBias = nullptr;
    if (hasBias) {
        rBias = replaceGraphBuilder.CreateInput(replaceIndex++, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
                                                biasDesc.GetShape().GetDims());
    }
    EsTensorHolder rX3 = nullptr;
    if (hasX3) {
        rX3 = replaceGraphBuilder.CreateInput(replaceIndex++, "x3", x3Desc.GetDataType(), x3Desc.GetFormat(),
                                              x3Desc.GetShape().GetDims());
    }

    // s8s4 only supports fp16, enable_hf32 keeps the default value (false).
    auto rY = es::FusedMatMul(rX1, rX2, rBias, rX3, transX1, transX2, false, fusedOpType.c_str());

    // Update the descs of the FusedMatMul node: inputs inherit the matmul/fixpipe descs and
    // the output inherits the FixPipe output desc (relu keeps shape, quant may change dtype).
    GNode fusedMatMulNode = *rY.GetProducer();
    TensorDesc matmulInputDesc;
    for (int64_t inputIdx = 0; inputIdx <= kBiasInputIdx; inputIdx++) {
        if (matmulNode.GetInputDesc(inputIdx, matmulInputDesc) == GRAPH_SUCCESS) {
            fusedMatMulNode.UpdateInputDesc(inputIdx, matmulInputDesc);
        }
    }
    if (hasX3) {
        fusedMatMulNode.UpdateInputDesc(kFmmX3InputIdx, x3Desc);
    }
    TensorDesc fixPipeOutputDesc;
    FUSION_PASS_CHECK(postCubeNode->GetOutputDesc(0, fixPipeOutputDesc) != SUCCESS,
                      OPS_LOG_E(kPassName, "Failed to get FixPipe output desc."), return FAILED);
    fusedMatMulNode.UpdateOutputDesc(0, fixPipeOutputDesc);

    FUSION_PASS_CHECK(!CopyOtherAttrs(matmulNode, fusedMatMulNode, kPassName),
                      OPS_LOG_E(kPassName, "Copy other attrs failed."), return FAILED);

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({rY});
    FUSION_PASS_CHECK(SubgraphRewriter::Replace(boundary, *replaceGraph) != SUCCESS,
                      OPS_LOG_E(kPassName, "SubgraphRewriter replace failed."), return FAILED);
    return SUCCESS;
}

} // namespace

Status FusedMatMulPostCubeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OPS_LOG_D(kPassName, "Enter FusedMatMulPostCubeFusionPass.");
    passContext.SetPassName(kPassName);

    FUSION_PASS_CHECK(!IsS8s4MmadPlatform(), OPS_LOG_D(kPassName, "Platform is not s8s4 mmad, skip fusion."),
                      return GRAPH_NOT_CHANGED);

    // Collect the matmul nodes first: the graph is modified during the fusion loop.
    std::vector<GNode> matmulNodes;
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS) {
            continue;
        }
        if (IsMatmulType(nodeType)) {
            matmulNodes.emplace_back(node);
        }
    }
    FUSION_PASS_CHECK(matmulNodes.empty(), OPS_LOG_D(kPassName, "No matmul node found, exit."),
                      return GRAPH_NOT_CHANGED);

    bool changed = false;
    for (auto& matmulNode : matmulNodes) {
        // NOTE: the FUSION_PASS_CHECK macro wraps the statement into a do{}while(0) block, where
        // a `continue` only leaves the do-while block instead of the for loop. Use plain if here.
        if (matmulNode.GetOutDataNodesAndPortIndexs(0).empty()) {
            OPS_LOG_D(kPassName, "Matmul out nodes is empty, don't need process.");
            continue;
        }

        // The optional input at index 3 (offset_w) is not supported (aligned with canndev).
        if (matmulNode.GetInDataNodesAndPortIndexs(kOffsetWInputIdx).first != nullptr) {
            OPS_LOG_D(kPassName, "Matmul with offset_w is not supported, no fusion.");
            continue;
        }

        const bool hasBias = matmulNode.GetInDataNodesAndPortIndexs(kBiasInputIdx).first != nullptr;
        if (hasBias && !CheckMatmulBiasShape(matmulNode)) {
            OPS_LOG_D(kPassName, "Matmul bias shape not supported, no fusion.");
            continue;
        }
        if (!CheckMatmulDtype(matmulNode, hasBias)) {
            OPS_LOG_D(kPassName, "Matmul dtype not supported, no fusion.");
            continue;
        }
        if (!CheckMatmulFormat(matmulNode)) {
            OPS_LOG_D(kPassName, "Matmul format not supported, no fusion.");
            continue;
        }

        // Stage 1: fold the post-cube chain into a FixPipe node.
        Status preRes = PostCubeFusionImpl(graph, matmulNode, passContext);
        if (preRes == FAILED) {
            OPS_LOG_E(kPassName, "PostCubeFusionImpl failed.");
            return FAILED;
        }
        if (preRes == GRAPH_NOT_CHANGED) {
            continue;
        }

        // Stage 2: replace {matmul + FixPipe} with FusedMatMul.
        Status replaceRes = ReplaceWithFusedMatMul(graph, matmulNode);
        if (replaceRes == FAILED) {
            OPS_LOG_E(kPassName, "ReplaceWithFusedMatMul failed.");
            return FAILED;
        }
        if (replaceRes == SUCCESS) {
            changed = true;
        }
    }

    OPS_LOG_D(kPassName, "Exit FusedMatMulPostCubeFusionPass, changed[%d].", changed ? 1 : 0);
    return changed ? SUCCESS : GRAPH_NOT_CHANGED;
}

REG_FUSION_PASS(FusedMatMulPostCubeFusionPass).Stage(GetCompatPassStage());

} // namespace ops
