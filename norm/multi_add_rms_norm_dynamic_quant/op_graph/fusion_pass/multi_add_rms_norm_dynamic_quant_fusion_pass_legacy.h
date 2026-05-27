/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file multi_add_rms_norm_dynamic_quant_fusion_pass.cc
 * \brief quant fusion for addrmsnorm
 */

#include "multi_add_rms_norm_dynamic_quant_fusion_pass.h"

#include <map>
#include <set>
#include <string>
#include <vector>

#include "error_util.h"
#include "fp16_t.hpp"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/node_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "op_log.h"
#include "pattern_fusion_util.h"
#include "platform/platform_info.h"

namespace fe {
static const uint8_t SINGLE_QUANT_NUM = 2;
static const uint8_t SINGLE_QUANT_NUM_RESHAPE = 1;
static const uint8_t DOUBLE_QUANT_NUM = 3;
static const uint8_t DOUBLE_QUANT_NUM_RESHAPE = 1;
constexpr int32_t DYNAMIC_QUANT_INPUT_SMOOTH_IDX = 1;
constexpr int32_t X1_INPUT_IDX = 0;
constexpr int32_t X2_INPUT_IDX = 1;
constexpr int32_t GAMMA_INPUT_IDX = 2;
constexpr int32_t SMOOTH1_INPUT_IDX = 3;
constexpr int32_t SMOOTH2_INPUT_IDX = 4;
constexpr int32_t ADD_RMS_NORM_X1_INPUT_IDX = 0;
constexpr int32_t ADD_RMS_NORM_X2_INPUT_IDX = 1;
constexpr int32_t ADD_RMS_NORM_GAMMA_INPUT_IDX = 2;
constexpr int32_t ADD_RMS_NORM_Y_OUTPUT_IDX = 0;
constexpr int32_t Y1_OUTPUT_IDX = 0;
constexpr int32_t Y2_OUTPUT_IDX = 1;
constexpr int32_t X_OUTPUT_IDX = 2;
constexpr int32_t Y_OUTPUT_IDX = 3;
constexpr int32_t SCALE1_OUTPUT_IDX = 4;
constexpr int32_t SCALE2_OUTPUT_IDX = 5;
constexpr int32_t DYNAMIC_QUANT_Y_OUTPUT_IDX = 0;
constexpr int32_t ADD_RMS_NORM_X_OUTPUT_IDX = 2;
constexpr int32_t DYNAMIC_QUANT_SCALE_OUTPUT_IDX = 1;
constexpr int32_t RESHAPE_X_INPUT_IDX = 0;
constexpr int32_t RESHAPE_Y_OUTPUT_IDX = 0;
constexpr int32_t PEER_NODE_IDX_0 = 0;
constexpr int32_t MAX_ADD_NUM = 4;

static const char* PATTERN_ADD_RMS_NORM = "add_rms_norm";
static const char* PATTERN_DYNAMICQUANT0 = "dynamic_quant0";
static const char* PATTERN_RESHAPE = "reshape";

static const std::string ADD = "Add";
static const std::string ADD_RMS_NORM = "AddRmsNorm";
static const std::string RESHAPE = "Reshape";
static const std::string DYNAMICQUANT = "DynamicQuant";

static const std::vector<ge::DataType> X1_SUPPORT_TYPE = {DT_FLOAT16, DT_BF16};

/*
×Function: Define fusion AddRmsNorm and dynamicquant pattern;
×Fusion pattern:
x
x                     x1_0  x1_1 or Add_1
x                       \   /
x        gamma    x2     Add_0  (dynamic, 1-4 op)               gamma    x2     x1  (1-5 list of tensor)
x          \      |      /                                        \      |       /
×            AddRmsNorm                         ==>          MultiAddRmsNormDynamicQuant  (1 or 2 DQ output)
×                 |       \
×            DynamicQuant   (DynamicQuant)
*/
void MultiAddRmsNormDynamicQuantFusionPass::DefineFusionPatternsCommon(vector<FusionPattern*>& patterns)
{
    FusionPattern* pattern = new (std::nothrow) FusionPattern("MultiAddRmsNormDynamicQuantFusionPass");
    FUSION_PASS_CHECK(
        nullptr == pattern,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "New fusion AddRmsNorm and DynamicQuant failed!"),
        return);
    pattern->AddOpDesc(PATTERN_ADD_RMS_NORM, {ADD_RMS_NORM})
        .AddOpDesc(PATTERN_DYNAMICQUANT0, {DYNAMICQUANT})
        .SetInputs(PATTERN_DYNAMICQUANT0, {PATTERN_ADD_RMS_NORM})
        .SetOutput(PATTERN_DYNAMICQUANT0);
    patterns.push_back(pattern);
}


/*
×Function: Define fusion AddRmsNorm and dynamicquant pattern;
×Fusion pattern:
x
x                     x1_0  x1_1 or Add_1
x                       \   /                                                 (1-5 list of tensor)
x        gamma    x2     Add_0  (dynamic, 1-4 op)               gamma    x2     x1       s1        s2
x          \      |      /                                        \      |       /      /        /
×            AddRmsNorm      (s1)   (s2)            ==>          MultiAddRmsNormDynamicQuant  (1 or 2 DQ output)
×                 |      \  *        *
×             (Reshape)  *(Reshape) *
*                 |   *    \       *
*            DynamicQuant   (DynamicQuant)     (1-2 dynamic DQ, each has 0-1 Reshape preceding)
*/
void MultiAddRmsNormDynamicQuantFusionPass::DefineFusionPatternsReshape(vector<FusionPattern*>& patterns)
{
    FusionPattern* pattern = new (std::nothrow) FusionPattern("MultiAddRmsNormDynamicQuantFusionPass");
    FUSION_PASS_CHECK(
        nullptr == pattern,
        OP_LOGW(
            FUSED_OP_TYPE.c_str(), "New fusion AddRmsNorm、Reshape and DynamicQuant failed!"),
        return);
    pattern->AddOpDesc(PATTERN_ADD_RMS_NORM, {ADD_RMS_NORM})
        .AddOpDesc(PATTERN_DYNAMICQUANT0, {DYNAMICQUANT})
        .AddOpDesc(PATTERN_RESHAPE, {RESHAPE})
        .SetInputs(PATTERN_RESHAPE, {PATTERN_ADD_RMS_NORM})
        .SetInputs(PATTERN_DYNAMICQUANT0, {PATTERN_RESHAPE})
        .SetOutput(PATTERN_DYNAMICQUANT0);
    patterns.push_back(pattern);
}

vector<FusionPattern*> MultiAddRmsNormDynamicQuantFusionPass::DefinePatterns()
{
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter MultiAddRmsNormDynamicQuantFusionPass DefinePatterns!");
    vector<FusionPattern*> patterns;
    DefineFusionPatternsCommon(patterns);
    DefineFusionPatternsReshape(patterns);
    return patterns;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsSupportPlatform() const
{
    PlatformInfo platFormInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platFormInfo, optionalInfo) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get platform info failed."), return false);
    static const std::set<std::string> supportPlatList = {"Ascend910B", "Ascend910_93"};
    const string currentPlat = platFormInfo.str_info.short_soc_version;
    if (supportPlatList.count(currentPlat) == 0) {
        OP_LOGI(FUSED_OP_TYPE.c_str(), "Fusion AddRmsNorm and DynamicQuant is not supported in this platform.");
        return false;
    }
    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsTrainingScene() const
{
    std::string graphRunMode;
    ge::GetContext().GetOption("ge.graphRunMode", graphRunMode);
    const int32_t base = 10;
    bool isTrainMode = static_cast<GraphRunMode>(std::strtol(graphRunMode.c_str(), nullptr, base)) == TRAIN;
    return isTrainMode;
}

bool MultiAddRmsNormDynamicQuantFusionPass::CheckAddRmsNorm(ge::NodePtr& addRmsNormNode)
{
    ge::OpDescPtr addRmsNormOp = addRmsNormNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == addRmsNormOp, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get AddRmsNorm Op failed."),
        return false);

    // Check AddRmsNorm begin
    ge::GeTensorDesc addRmsNormX1Desc = addRmsNormOp->GetInputDesc("x1");
    ge::GeTensorDesc addRmsNormGammaDesc = addRmsNormOp->GetInputDesc("gamma");

    // Check x1 dtype
    ge::DataType x1Type = addRmsNormX1Desc.GetDataType();
    bool isSupportType = (std::find(X1_SUPPORT_TYPE.begin(), X1_SUPPORT_TYPE.end(), x1Type) != X1_SUPPORT_TYPE.end());
    FUSION_PASS_CHECK(
        !isSupportType, OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm x1 dtype must be FP16 or BF16."), return false);

    // Check gamma shape
    auto gammaShape = addRmsNormGammaDesc.GetShape();
    if (gammaShape.GetDimNum() != 1) {
        OP_LOGI(FUSED_OP_TYPE.c_str(), "Gamma must be one dim, not change");
        return false;
    }

    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsFusionSingleDynamicQuant(ge::NodePtr& addRmsNormNode)
{
    std::vector<ge::NodePtr> peerInNodes = FusionTurbo::GetPeerInNodes(addRmsNormNode, ADD_RMS_NORM_Y_OUTPUT_IDX);
    OP_LOGI(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is linked to %d node.", int(peerInNodes.size()));
    for (const auto& peerInNode : peerInNodes) {
        OP_LOGI(FUSED_OP_TYPE.c_str(), "AddRmsNorm is linked to [%s] node.", peerInNode->GetType().c_str());
    }

    // AddRmsNorm output0: with reshape linked 1 node, without reshape linked 2 node.
    FUSION_PASS_CHECK(
        peerInNodes.size() != SINGLE_QUANT_NUM_RESHAPE && peerInNodes.size() != SINGLE_QUANT_NUM,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm is not linked 1 or 2 node."), return false);
    ge::NodePtr firstPeerInNode = peerInNodes.at(0); // DynamicQuant+NetOutput
    FUSION_PASS_CHECK(
        nullptr == firstPeerInNode,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "DynamicQuant node is null, fusion failed."),
        return false);
    std::vector<ge::NodePtr> checkInNodes = FusionTurbo::GetPeerInNodes(firstPeerInNode, PEER_NODE_IDX_0);

    if (firstPeerInNode->GetType() == RESHAPE) {
        OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter Reshape node.");
        FUSION_PASS_CHECK(
            peerInNodes.size() != SINGLE_QUANT_NUM_RESHAPE,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is not linked 1 node with reshape."), return false);
        // possible Reshape node is linked to 2 DynamicQuant node.
        FUSION_PASS_CHECK(
            checkInNodes.size() != SINGLE_QUANT_NUM, OP_LOGW(FUSED_OP_TYPE.c_str(), "Reshape is not linked 2 node."),
            return false);
        ge::NodePtr node = checkInNodes.at(0);
        FUSION_PASS_CHECK(
            node->GetType() != DYNAMICQUANT,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "After Reshape node is not DynamicQuant node, fusion failed."),
            return false);
    } else {
        FUSION_PASS_CHECK(
            peerInNodes.size() != SINGLE_QUANT_NUM,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is not linked 2 node without reshape."), return false);
        FUSION_PASS_CHECK(
            firstPeerInNode->GetType() != DYNAMICQUANT,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "After AddRmsNorm node is not DynamicQuant node, fusion failed."),
            return false);
    }
    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsFusionDoubleDynamicQuant(ge::NodePtr& addRmsNormNode)
{
    std::vector<ge::NodePtr> peerInNodes = FusionTurbo::GetPeerInNodes(addRmsNormNode, ADD_RMS_NORM_Y_OUTPUT_IDX);
    OP_LOGI(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is linked to %d node.", int(peerInNodes.size()));
    for (const auto& peerInNode : peerInNodes) {
        OP_LOGI(FUSED_OP_TYPE.c_str(), "AddRmsNorm is linked to [%s] node.", peerInNode->GetType().c_str());
    }

    // with reshape linked 1 node, without reshape linked 3 node.
    FUSION_PASS_CHECK(
        peerInNodes.size() != DOUBLE_QUANT_NUM_RESHAPE && peerInNodes.size() != DOUBLE_QUANT_NUM,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is not linked 1 or 3 node."), return false);

    ge::NodePtr dynamicQuantNode0 = peerInNodes.at(0);
    FUSION_PASS_CHECK(
        nullptr == dynamicQuantNode0,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "DynamicQuant0 node is null, fusion failed."),
        return false);

    ge::NodePtr reshapeNode0 = nullptr;

    if (dynamicQuantNode0->GetType() == RESHAPE) {
        OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter Reshape node.");
        FUSION_PASS_CHECK(
            peerInNodes.size() != DOUBLE_QUANT_NUM_RESHAPE,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is not linked 1 node with reshape."), return false);
        if (CheckReshapeAndDynamicQuant(dynamicQuantNode0, reshapeNode0)) {
            return true;
        }
    } else {
        FUSION_PASS_CHECK(
            peerInNodes.size() != DOUBLE_QUANT_NUM,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is not linked 3 node without reshape."), return false);
        ge::NodePtr dynamicQuantNode1 = peerInNodes.at(1);
        FUSION_PASS_CHECK(
            nullptr == dynamicQuantNode1,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "DynamicQuant1 node is null, fusion failed."),
            return false);
        FUSION_PASS_CHECK(
            (dynamicQuantNode0->GetType() != DYNAMICQUANT) || (dynamicQuantNode1->GetType() != DYNAMICQUANT),
            OP_LOGW(
                FUSED_OP_TYPE.c_str(), "AddRmsNorm output0 is not linked 2 DynamicQuant node without reshape."),
            return false);
        return true;
    }
    return false;
}

bool MultiAddRmsNormDynamicQuantFusionPass::CheckReshapeAndDynamicQuant(
    ge::NodePtr& dynamicQuantNode, ge::NodePtr& reshapeNode)
{
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter double Reshape node.");
    reshapeNode = dynamicQuantNode;
    auto reshapeOutNodes = FusionTurbo::GetPeerInNodes(reshapeNode, 0);
    FUSION_PASS_CHECK(
        reshapeOutNodes.size() != 3, OP_LOGW(FUSED_OP_TYPE.c_str(), "Reshape is not linked 3 node."), return false);
    dynamicQuantNode = reshapeOutNodes[0];
    FUSION_PASS_CHECK(
        nullptr == dynamicQuantNode, OP_LOGW(FUSED_OP_TYPE.c_str(), "Dynamicquant node is null, fusion failed."),
        return false);
    FUSION_PASS_CHECK(
        dynamicQuantNode->GetType() != DYNAMICQUANT, OP_LOGW(FUSED_OP_TYPE.c_str(), "DynamicQuantNode fusion failed."),
        return false);
    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsInputParamsVaild(
    ge::NodePtr& addRmsNormNode, ge::NodePtr& dynamicQuantNode)
{
    ge::OpDescPtr dynamicQuantNodeOp = dynamicQuantNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == dynamicQuantNodeOp,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get DynamicQuant Op desc failed."), return false);
    ge::GeTensorDesc dynamicQuantDesc = dynamicQuantNodeOp->GetInputDesc("smooth_scales");
    ge::DataType smoothType = dynamicQuantDesc.GetDataType();

    ge::OpDescPtr addRmsNormNodeOp = addRmsNormNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == addRmsNormNodeOp,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get AddRmsNorm Op desc failed."), return false);
    ge::GeTensorDesc addRmsNormDesc = addRmsNormNodeOp->GetInputDesc("x1");
    ge::DataType x1Type = addRmsNormDesc.GetDataType();

    FUSION_PASS_CHECK(
        smoothType != x1Type, OP_LOGW(FUSED_OP_TYPE.c_str(), "X1 and smooth_scales have diffent dtype, do not fusion."),
        return false);
    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsAddInputParamsVaild(ge::NodePtr& addNode, ge::NodePtr& baseNode)
{
    ge::OpDescPtr addNodeOp = addNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == addNodeOp, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get baseNode Op desc failed."),
        return false);

    ge::GeTensorDesc addX1Desc = addNodeOp->GetInputDesc("x1");
    ge::DataType addX1Type = addX1Desc.GetDataType();
    ge::GeTensorDesc addX2Desc = addNodeOp->GetInputDesc("x2");
    ge::DataType addX2Type = addX2Desc.GetDataType();
    FUSION_PASS_CHECK(
        addX1Type != addX2Type, OP_LOGW(FUSED_OP_TYPE.c_str(), "addNode x1 and x2 have diffent dtype, do not fusion."),
        return false);

    ge::OpDescPtr baseNodeOp = baseNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == baseNodeOp, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get baseNode Op desc failed."),
        return false);
    ge::GeTensorDesc baseX2Desc = baseNodeOp->GetInputDesc("x2");
    ge::DataType baseX2Type = baseX2Desc.GetDataType();
    FUSION_PASS_CHECK(
        addX2Type != baseX2Type, OP_LOGW(FUSED_OP_TYPE.c_str(), "addx2 and basex2 have diffent dtype, do not fusion."),
        return false);
    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::CheckHasAddNodeInput(ge::NodePtr& baseNode)
{
    ge::NodePtr addNode = nullptr;
    ge::InDataAnchorPtr baseInAnchorPtr = baseNode->GetInDataAnchor(0);
    FUSION_PASS_CHECK(
        nullptr == baseInAnchorPtr, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get indata anchor failed."),
        return PARAM_INVALID);

    ge::OutDataAnchorPtr baseOutAnchorPtr = baseInAnchorPtr->GetPeerOutAnchor();
    FUSION_PASS_CHECK(
        nullptr == baseOutAnchorPtr, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get outanchor failed."),
        return PARAM_INVALID);

    ge::NodePtr baseInNode = baseOutAnchorPtr->GetOwnerNode();
    FUSION_PASS_CHECK(
        nullptr == baseInNode, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get owner node failed."),
        return PARAM_INVALID);

    // 一个ADD
    OP_LOGI(FUSED_OP_TYPE.c_str(), "GetType: [%s]", baseInNode->GetType().c_str());
    if (baseInNode->GetType() == ADD) {
        addNode = baseInNode;
    } else {
        return false;
    }

    FUSION_PASS_CHECK(
        !IsAddInputParamsVaild(addNode, baseNode), OP_LOGW(FUSED_OP_TYPE.c_str(), "Add Check dtype failed."),
        return false);
    return true;
}

Status MultiAddRmsNormDynamicQuantFusionPass::FusionMultiAddRmsNormSingleDynamicQuant(
    ge::ComputeGraph& graph, Mapping& mapping, ge::NodePtr& addRmsNormNode)
{
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter fusion AddRmsNorm and single DynamicQuant process.");
    FUSION_PASS_CHECK(
        nullptr == addRmsNormNode,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm node is null, fusion failed."),
        return PARAM_INVALID);

    // Get quant node
    std::vector<ge::NodePtr> preFusionNodes;
    std::vector<ge::NodePtr> addNodes;
    ge::NodePtr baseNode = addRmsNormNode;
    int64_t addNodeNum = 0;
    while (addNodeNum < MAX_ADD_NUM && CheckHasAddNodeInput(baseNode)) {
        ge::NodePtr addNode = baseNode->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
        addNodes.push_back(addNode);
        preFusionNodes.push_back(addNode);
        baseNode = addNode;
        addNodeNum++;
    }

    ge::NodePtr dynamicQuantNode = GetNodeFromMapping(PATTERN_DYNAMICQUANT0, mapping);
    ge::InDataAnchorPtr dynamicInAnchorPtr = dynamicQuantNode->GetInDataAnchor(0);
    FUSION_PASS_CHECK(
        nullptr == dynamicInAnchorPtr,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get indata anchor failed."), return PARAM_INVALID);
    ge::OutDataAnchorPtr dynamicOutAnchorPtr = dynamicInAnchorPtr->GetPeerOutAnchor();
    FUSION_PASS_CHECK(
        nullptr == dynamicOutAnchorPtr, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get outanchor failed."),
        return PARAM_INVALID);
    ge::NodePtr DynamicQuantInNode = dynamicOutAnchorPtr->GetOwnerNode();
    FUSION_PASS_CHECK(
        nullptr == DynamicQuantInNode, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get owner node failed."),
        return PARAM_INVALID);
    ge::NodePtr reshapeNode = nullptr;
    if (DynamicQuantInNode->GetType() == RESHAPE) {
        reshapeNode = DynamicQuantInNode;
        preFusionNodes.push_back(reshapeNode);
    }

    bool isSmoothScalesInput = CheckDynamicQuantHasSmoothScalesInput(dynamicQuantNode);
    if (isSmoothScalesInput) {
        FUSION_PASS_CHECK(
            !IsInputParamsVaild(addRmsNormNode, dynamicQuantNode),
            OP_LOGW(FUSED_OP_TYPE.c_str(), "Check dtype failed."), return NOT_CHANGED);
    }

    FusionTurbo turboInstance(graph);
    auto fusionNodeDesc =
        turboInstance.CreateOpDesc(addRmsNormNode->GetName() + "/" + FUSED_OP_TYPE, FUSED_OP_TYPE, addNodeNum + 1);
    std::vector<NodePtr> oriNodes = {addRmsNormNode, dynamicQuantNode};
    std::vector<OpDescPtr> fusionOps = {fusionNodeDesc};
    auto fusionNodeList = graph.FuseNodeKeepTopo(oriNodes, fusionOps);
    FUSION_PASS_CHECK(
        fusionNodeList.empty(),
        OP_LOGW(FUSED_OP_TYPE.c_str(), "fusion_node_list is empty, fusion failed."),
        return PARAM_INVALID);
    auto fusionNode = fusionNodeList[0];
    FUSION_PASS_CHECK(
        nullptr == fusionNode,
        OP_LOGW(
            FUSED_OP_TYPE.c_str(), "MultiAddRmsNormSingleDynamicQuant node is null, fusion failed."),
        return PARAM_INVALID);
    UpdateFusionOpDescByAddRmsNorm(fusionNode, addRmsNormNode);
    UpdateFusionOpDescByDynamicQuant(fusionNode, dynamicQuantNode, false);
    UpdateFusionAttrByAddRmsNorm(fusionNode, addRmsNormNode);

    preFusionNodes.push_back(addRmsNormNode);
    preFusionNodes.push_back(dynamicQuantNode);

    Relations inRelations = {};
    if (addNodeNum) {
        inRelations = {
            {X2_INPUT_IDX + addNodeNum, {addRmsNormNode, ADD_RMS_NORM_X2_INPUT_IDX, PEER}},       // link x2 edge
            {GAMMA_INPUT_IDX + addNodeNum, {addRmsNormNode, ADD_RMS_NORM_GAMMA_INPUT_IDX, PEER}}, // link gamma edge
        };
        NodeIndex firstNodeIndex(addNodes[addNodes.size() - 1], 0, PEER);
        std::vector<NodeIndex> firstNodeIndexVec = {firstNodeIndex};
        inRelations.Add(0, firstNodeIndexVec);
        for (int64_t i = 0; i < addNodeNum; i++) {
            NodeIndex otherNodeIndex(addNodes[addNodes.size() - 1 - i], 1, PEER);
            std::vector<NodeIndex> otherNodeIndexVec = {otherNodeIndex};
            inRelations.Add(i + 1, otherNodeIndexVec);
        }
    } else {
        inRelations = {
            {X1_INPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_X1_INPUT_IDX, PEER}},       // link x1 edge
            {X2_INPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_X2_INPUT_IDX, PEER}},       // link x2 edge
            {GAMMA_INPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_GAMMA_INPUT_IDX, PEER}}, // link gamma edge
        };
    }
    if (isSmoothScalesInput) {
        NodeIndex nodeIndex(dynamicQuantNode, DYNAMIC_QUANT_INPUT_SMOOTH_IDX, PEER);
        std::vector<NodeIndex> nodeIndexVec = {nodeIndex};
        inRelations.Add(static_cast<int32_t>(SMOOTH1_INPUT_IDX + addNodeNum), nodeIndexVec);
    }

    Relations outRelations = {
        {Y1_OUTPUT_IDX, {dynamicQuantNode, DYNAMIC_QUANT_Y_OUTPUT_IDX, PEER}},         // link dynamicquant0 output edge
        {X_OUTPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_X_OUTPUT_IDX, PEER}},             // link x output edge
        {SCALE1_OUTPUT_IDX, {dynamicQuantNode, DYNAMIC_QUANT_SCALE_OUTPUT_IDX, PEER}}, // link dynamicquant0 output edge
    };

    // from reshape output
    if (reshapeNode != nullptr) {
        NodeIndex nodeIndex(reshapeNode, 0, PEER);
        std::vector<NodeIndex> nodeIndexVec = {nodeIndex};
        outRelations.Add(static_cast<int32_t>(Y_OUTPUT_IDX), nodeIndexVec);
    } else {
        NodeIndex nodeIndex(addRmsNormNode, ADD_RMS_NORM_Y_OUTPUT_IDX, PEER);
        std::vector<NodeIndex> nodeIndexVec = {nodeIndex};
        outRelations.Add(static_cast<int32_t>(Y_OUTPUT_IDX), nodeIndexVec);
    }

    Status fusionRes = turboInstance.MultiInOne(fusionNode, inRelations, outRelations, preFusionNodes, true);

    FUSION_PASS_CHECK(
        fusionRes != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Failed to fused AddRmsNorm and Single DynamicQuant."),
        return FAILED);

    // reshape related
    CreateReshape(turboInstance, mapping, fusionNode, false);
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Fusion AddRmsNorm and single dynamicquant success.");
    return SUCCESS;
}

Status MultiAddRmsNormDynamicQuantFusionPass::CreateReshape(
    FusionTurbo& turboInstance, Mapping& mapping, ge::NodePtr& baseFusionNode, bool isDoubleDynamicQuant)
{
    OP_LOGI(FUSED_RESHAPE_OP_TYPE.c_str(), "Enter create reshape.");
    ge::NodePtr reshapeNode = GetNodeFromMapping(PATTERN_RESHAPE, mapping);
    FUSION_PASS_CHECK(
        nullptr == reshapeNode, OP_LOGW(FUSED_RESHAPE_OP_TYPE.c_str(), "Reshape node is null."), return SUCCESS);

    auto baseFusionNodeDesc = baseFusionNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == baseFusionNodeDesc,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get basefusedNode desc failed."), return PARAM_INVALID);

    // insert y1 reshape
    ge::NodePtr fusionReshapeNode1 = turboInstance.InsertNodeAfter(
        baseFusionNode->GetName() + "/" + RESHAPE + "_Y1", FUSED_RESHAPE_OP_TYPE, baseFusionNode, Y1_OUTPUT_IDX,
        RESHAPE_X_INPUT_IDX, RESHAPE_Y_OUTPUT_IDX);
    FUSION_PASS_CHECK(
        nullptr == fusionReshapeNode1,
        OP_LOGW(FUSED_RESHAPE_OP_TYPE.c_str(), "Reshape_Y1 node is null, fusion failed."),
        return PARAM_INVALID);
    GetReshape(turboInstance, baseFusionNodeDesc, Y1_OUTPUT_IDX, fusionReshapeNode1);

    // insert y reshape
    ge::NodePtr fusionReshapeNode2 = turboInstance.InsertNodeAfter(
        baseFusionNode->GetName() + "/" + RESHAPE + "_Y", FUSED_RESHAPE_OP_TYPE, baseFusionNode, Y_OUTPUT_IDX,
        RESHAPE_X_INPUT_IDX, RESHAPE_Y_OUTPUT_IDX);
    FUSION_PASS_CHECK(
        nullptr == fusionReshapeNode2,
        OP_LOGW(FUSED_RESHAPE_OP_TYPE.c_str(), "Reshape_Y node is null, fusion failed."),
        return PARAM_INVALID);
    GetReshape(turboInstance, baseFusionNodeDesc, Y_OUTPUT_IDX, fusionReshapeNode2);

    // insert scale1 reshape
    ge::NodePtr fusionReshapeNode3 = turboInstance.InsertNodeAfter(
        baseFusionNode->GetName() + "/" + RESHAPE + "_SCALE1", FUSED_RESHAPE_OP_TYPE, baseFusionNode, SCALE1_OUTPUT_IDX,
        RESHAPE_X_INPUT_IDX, RESHAPE_Y_OUTPUT_IDX);
    FUSION_PASS_CHECK(
        nullptr == fusionReshapeNode3,
        OP_LOGW(FUSED_RESHAPE_OP_TYPE.c_str(), "Reshape_SCALE1 node is null, fusion failed."),
        return PARAM_INVALID);
    GetReshape(turboInstance, baseFusionNodeDesc, SCALE1_OUTPUT_IDX, fusionReshapeNode3);

    if (isDoubleDynamicQuant) {
        ge::NodePtr fusionReshapeNode4 = turboInstance.InsertNodeAfter(
            baseFusionNode->GetName() + "/" + RESHAPE + "_Y2", FUSED_RESHAPE_OP_TYPE, baseFusionNode, Y2_OUTPUT_IDX,
            RESHAPE_X_INPUT_IDX, RESHAPE_Y_OUTPUT_IDX);
        FUSION_PASS_CHECK(
            nullptr == fusionReshapeNode4,
            OP_LOGW(FUSED_RESHAPE_OP_TYPE.c_str(), "Reshape_Y2 node is null, fusion failed."),
            return PARAM_INVALID);
        GetReshape(turboInstance, baseFusionNodeDesc, Y2_OUTPUT_IDX, fusionReshapeNode4);

        ge::NodePtr fusionReshapeNode5 = turboInstance.InsertNodeAfter(
            baseFusionNode->GetName() + "/" + RESHAPE + "_SCALE2", FUSED_RESHAPE_OP_TYPE, baseFusionNode,
            SCALE2_OUTPUT_IDX, RESHAPE_X_INPUT_IDX, RESHAPE_Y_OUTPUT_IDX);
        FUSION_PASS_CHECK(
            nullptr == fusionReshapeNode5,
            OP_LOGW(
                FUSED_RESHAPE_OP_TYPE.c_str(), "Reshape_SCALE2 node is null, fusion failed."),
            return PARAM_INVALID);
        GetReshape(turboInstance, baseFusionNodeDesc, SCALE2_OUTPUT_IDX, fusionReshapeNode5);
    }
    OP_LOGI(FUSED_RESHAPE_OP_TYPE.c_str(), "Create reshape success.");
    return SUCCESS;
}

Status MultiAddRmsNormDynamicQuantFusionPass::GetReshape(
    FusionTurbo& turboInstance, ge::OpDescPtr& baseFusionNodeDesc, const int32_t outputIdx,
    ge::NodePtr& fusionReshapeNode)
{
    OP_LOGI(FUSED_RESHAPE_OP_TYPE.c_str(), "Enter GetReshape.");
    ge::GeTensorDesc outputDesc = baseFusionNodeDesc->GetOutputDesc(outputIdx);
    ge::GeShape outShape = outputDesc.GetShape();
    vector<int64_t> outShapeDim = outShape.GetDims();
    const size_t outDim = outShape.GetDimNum();

    int64_t* dataPtr = new int64_t[outDim];
    FUSION_PASS_CHECK(
        nullptr == dataPtr, OP_LOGW(FUSED_OP_TYPE, "Wight info data initialization failed."),
        return PARAM_INVALID);
    for (size_t i = 0; i < outDim; i++) {
        *(dataPtr + i) = outShapeDim[i];
    }
    WeightInfo weightInfo = {ge::GeShape({static_cast<int64_t>(outDim)}), ge::DT_INT64, ge::FORMAT_ND, dataPtr};
    ge::NodePtr constNode = turboInstance.AddWeight(fusionReshapeNode, 1, weightInfo);
    delete[] dataPtr;
    dataPtr = nullptr;
    OP_LOGI(FUSED_RESHAPE_OP_TYPE.c_str(), "GetReshape SUCCESS.");
    return SUCCESS;
}

Status MultiAddRmsNormDynamicQuantFusionPass::FusionMultiAddRmsNormDoubleDynamicQuant(
    ge::ComputeGraph& graph, Mapping& mapping, ge::NodePtr& addRmsNormNode)
{
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter fusion AddRmsNorm and double dynamicquant process.");
    FUSION_PASS_CHECK(
        nullptr == addRmsNormNode,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm node is null, fusion failed."),
        return PARAM_INVALID);

    std::vector<ge::NodePtr> preFusionNodes;
    std::vector<ge::NodePtr> addNodes;
    ge::NodePtr baseNode = addRmsNormNode;
    int64_t addNodeNum = 0;
    while (addNodeNum < MAX_ADD_NUM && CheckHasAddNodeInput(baseNode)) {
        ge::NodePtr addNode = baseNode->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
        addNodes.push_back(addNode);
        preFusionNodes.push_back(addNode);
        baseNode = addNode;
        addNodeNum++;
    }

    // Get dynamicquant node
    auto peerInNodes = FusionTurbo::GetPeerInNodes(addRmsNormNode, ADD_RMS_NORM_Y_OUTPUT_IDX);
    auto dynamicQuantNode0 = peerInNodes[0];
    ge::NodePtr dynamicQuantNode1 = nullptr;
    ge::NodePtr reshapeNode0 = nullptr;

    if (dynamicQuantNode0->GetType() == RESHAPE) {
        reshapeNode0 = dynamicQuantNode0;
        preFusionNodes.push_back(reshapeNode0);
        auto reshapeOutNodes0 = FusionTurbo::GetPeerInNodes(reshapeNode0, 0);
        dynamicQuantNode0 = reshapeOutNodes0[0];
        dynamicQuantNode1 = reshapeOutNodes0[1];
    } else {
        dynamicQuantNode1 = peerInNodes[1];
    }

    bool isSmoothScalesInput = CheckDynamicQuantHasSmoothScalesInput(dynamicQuantNode0);
    if (isSmoothScalesInput) {
        FUSION_PASS_CHECK(
            !(IsInputParamsVaild(addRmsNormNode, dynamicQuantNode0) &&
              IsInputParamsVaild(addRmsNormNode, dynamicQuantNode1)),
            OP_LOGW(FUSED_OP_TYPE.c_str(), "Check dtype failed."), return NOT_CHANGED);
    }
    FusionTurbo turboInstance(graph);
    auto fusionNodeDesc =
        turboInstance.CreateOpDesc(addRmsNormNode->GetName() + "/" + FUSED_OP_TYPE, FUSED_OP_TYPE, addNodeNum + 1);
    std::vector<NodePtr> oriNodes = {addRmsNormNode, dynamicQuantNode0, dynamicQuantNode1};
    std::vector<OpDescPtr> fusionOps = {fusionNodeDesc};
    auto fusionNodeList = graph.FuseNodeKeepTopo(oriNodes, fusionOps);
    FUSION_PASS_CHECK(
        fusionNodeList.empty(),
        OP_LOGW(FUSED_OP_TYPE.c_str(), "fusion_node_list is empty, fusion failed."),
        return PARAM_INVALID);
    auto fusionNode = fusionNodeList[0];
    FUSION_PASS_CHECK(
        nullptr == fusionNode,
        OP_LOGW(
            FUSED_OP_TYPE.c_str(), "AddRmsNormDoubleDynamicquant node is null, fusion failed."),
        return PARAM_INVALID);
    UpdateFusionOpDescByAddRmsNorm(fusionNode, addRmsNormNode);
    UpdateFusionOpDescByDynamicQuant(fusionNode, dynamicQuantNode0, true);
    UpdateFusionAttrByAddRmsNorm(fusionNode, addRmsNormNode);

    preFusionNodes.push_back(addRmsNormNode);
    preFusionNodes.push_back(dynamicQuantNode0);
    preFusionNodes.push_back(dynamicQuantNode1);

    Relations inRelations = {};
    if (addNodeNum) {
        inRelations = {
            {X2_INPUT_IDX + addNodeNum, {addRmsNormNode, ADD_RMS_NORM_X2_INPUT_IDX, PEER}},       // link x2 edge
            {GAMMA_INPUT_IDX + addNodeNum, {addRmsNormNode, ADD_RMS_NORM_GAMMA_INPUT_IDX, PEER}}, // link gamma edge
        };
        NodeIndex firstNodeIndex(addNodes[addNodes.size() - 1], 0, PEER);
        std::vector<NodeIndex> firstNodeIndexVec = {firstNodeIndex};
        inRelations.Add(0, firstNodeIndexVec);
        for (int64_t i = 0; i < addNodeNum; i++) {
            NodeIndex otherNodeIndex(addNodes[addNodes.size() - 1 - i], 1, PEER);
            std::vector<NodeIndex> otherNodeIndexVec = {otherNodeIndex};
            inRelations.Add(i + 1, otherNodeIndexVec);
        }
    } else {
        inRelations = {
            {X1_INPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_X1_INPUT_IDX, PEER}},       // link x1 edge
            {X2_INPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_X2_INPUT_IDX, PEER}},       // link x2 edge
            {GAMMA_INPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_GAMMA_INPUT_IDX, PEER}}, // link gamma edge
        };
    }

    if (isSmoothScalesInput) {
        NodeIndex nodeIndex0(dynamicQuantNode0, DYNAMIC_QUANT_INPUT_SMOOTH_IDX, PEER);
        std::vector<NodeIndex> nodeIndex0Vec = {nodeIndex0};
        inRelations.Add(static_cast<int32_t>(SMOOTH1_INPUT_IDX + addNodeNum), nodeIndex0Vec);

        NodeIndex nodeIndex1(dynamicQuantNode1, DYNAMIC_QUANT_INPUT_SMOOTH_IDX, PEER);
        std::vector<NodeIndex> nodeIndex1Vec = {nodeIndex1};
        inRelations.Add(static_cast<int32_t>(SMOOTH2_INPUT_IDX + addNodeNum), nodeIndex1Vec);
    }

    Relations outRelations = {
        {Y1_OUTPUT_IDX, {dynamicQuantNode0, DYNAMIC_QUANT_Y_OUTPUT_IDX, PEER}}, // link dynamicquant0 output edge
        {Y2_OUTPUT_IDX, {dynamicQuantNode1, DYNAMIC_QUANT_Y_OUTPUT_IDX, PEER}}, // link dynamicquant1 output edge
        {X_OUTPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_X_OUTPUT_IDX, PEER}},      // link x output edge
        {Y_OUTPUT_IDX, {addRmsNormNode, ADD_RMS_NORM_Y_OUTPUT_IDX, PEER}},      // link y output edge
        {SCALE1_OUTPUT_IDX,
         {dynamicQuantNode0, DYNAMIC_QUANT_SCALE_OUTPUT_IDX, PEER}}, // link dynamicquant0 output edge
        {SCALE2_OUTPUT_IDX,
         {dynamicQuantNode1, DYNAMIC_QUANT_SCALE_OUTPUT_IDX, PEER}}, // link dynamicquant1 output edge
    };

    // from reshape output
    if (reshapeNode0 != nullptr) {
        NodeIndex nodeIndex(reshapeNode0, 0, PEER);
        std::vector<NodeIndex> nodeIndexVec = {nodeIndex};
        outRelations.Add(static_cast<int32_t>(Y_OUTPUT_IDX), nodeIndexVec);
    } else {
        NodeIndex nodeIndex(addRmsNormNode, ADD_RMS_NORM_Y_OUTPUT_IDX, PEER);
        std::vector<NodeIndex> nodeIndexVec = {nodeIndex};
        outRelations.Add(static_cast<int32_t>(Y_OUTPUT_IDX), nodeIndexVec);
    }

    Status fusionRes = turboInstance.MultiInOne(fusionNode, inRelations, outRelations, preFusionNodes, true);

    FUSION_PASS_CHECK(
        fusionRes != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Failed to fused AddRmsNorm and Double DynamicQuant."),
        return FAILED);

    CreateReshape(turboInstance, mapping, fusionNode, true);

    OP_LOGI(FUSED_OP_TYPE.c_str(), "Fusion AddLayerNorm and double dynamicquant success.");
    return SUCCESS;
}

Status MultiAddRmsNormDynamicQuantFusionPass::UpdateFusionOpDescByAddRmsNorm(
    ge::NodePtr& fusedNode, ge::NodePtr& addRmsNormNode)
{
    auto fusedNodeDesc = fusedNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == fusedNodeDesc, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get fusedNode desc failed."),
        return PARAM_INVALID);
    // Update input x1 desc
    ge::OpDescPtr addRmsNormOp = addRmsNormNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == addRmsNormOp, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get RmsNorm Op desc failed."),
        return PARAM_INVALID);
    // Update input x2 desc
    ge::GeTensorDesc addRmsNormX2Desc = addRmsNormOp->GetInputDesc("x2");
    FUSION_PASS_CHECK(
        fusedNodeDesc->UpdateInputDesc("x2", addRmsNormX2Desc.Clone()) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Update x2 desc for fusion op failed."), return FAILED);
    // Update input gamma desc
    ge::GeTensorDesc addRmsNormGammaDesc = addRmsNormOp->GetInputDesc("gamma");
    FUSION_PASS_CHECK(
        fusedNodeDesc->UpdateInputDesc("gamma", addRmsNormGammaDesc.Clone()) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Update gamma desc for fusion op failed."),
        return FAILED);
    // Update output x desc
    ge::GeTensorDesc addRmsNormXDesc = addRmsNormOp->GetOutputDesc("x");
    FUSION_PASS_CHECK(
        fusedNodeDesc->UpdateOutputDesc("x", addRmsNormXDesc.Clone()) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Update x desc for fusion op failed."), return FAILED);
    // Update output y desc
    ge::GeTensorDesc addRmsNormYDesc = addRmsNormOp->GetOutputDesc("y");
    FUSION_PASS_CHECK(
        fusedNodeDesc->UpdateOutputDesc("y", addRmsNormYDesc.Clone()) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Update y desc for fusion op failed."), return FAILED);
    return SUCCESS;
}

bool MultiAddRmsNormDynamicQuantFusionPass::CheckDynamicQuantHasSmoothScalesInput(ge::NodePtr& dynamicQuantNode)
{
    auto peerOutNode = FusionTurbo::GetPeerOutNode(dynamicQuantNode, DYNAMIC_QUANT_INPUT_SMOOTH_IDX);
    FUSION_PASS_CHECK(
        nullptr == peerOutNode, OP_LOGI(FUSED_OP_TYPE.c_str(), "DynamicQuant not has smooth_scales input."),
        return false);
    return true;
}

Status MultiAddRmsNormDynamicQuantFusionPass::UpdateFusionOpDescByDynamicQuant(
    ge::NodePtr& fusedNode, ge::NodePtr& dynamicQuantNode, bool isDoubleDynamicQuant)
{
    auto fusedNodeDesc = fusedNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == fusedNodeDesc, OP_LOGW(FUSED_OP_TYPE.c_str(), "Get fused Node desc failed."),
        return PARAM_INVALID);
    ge::OpDescPtr dynamicQuantOp = dynamicQuantNode->GetOpDesc();
    FUSION_PASS_CHECK(
        nullptr == dynamicQuantOp,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Get dynamicQuant Op desc failed."),
        return PARAM_INVALID);
    if (CheckDynamicQuantHasSmoothScalesInput(dynamicQuantNode)) {
        // Update input smooth_scales desc
        ge::GeTensorDesc quantizeSmoothScalesDesc = dynamicQuantOp->GetInputDesc("smooth_scales");
        FUSION_PASS_CHECK(
            fusedNodeDesc->UpdateInputDesc("smooth_scale1", quantizeSmoothScalesDesc.Clone()) != SUCCESS,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "Update smooth_scale1 desc for fusion op failed."),
            return FAILED);
        if (isDoubleDynamicQuant) {
            FUSION_PASS_CHECK(
                fusedNodeDesc->UpdateInputDesc("smooth_scale2", quantizeSmoothScalesDesc.Clone()) != SUCCESS,
                OP_LOGW(
                    FUSED_OP_TYPE.c_str(), "Update smooth_scale2 desc for fusion op failed."),
                return FAILED);
        }
    }

    // Update output y1 desc
    ge::GeTensorDesc dynamicQuantYDesc = dynamicQuantOp->GetOutputDesc("y").Clone();
    FUSION_PASS_CHECK(
        fusedNodeDesc->UpdateOutputDesc("y1", dynamicQuantYDesc) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Update y1 desc for fusion op failed."), return FAILED);

    // Update output y2 desc
    if (isDoubleDynamicQuant) {
        FUSION_PASS_CHECK(
            fusedNodeDesc->UpdateOutputDesc("y2", dynamicQuantYDesc) != SUCCESS,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "Update y2 desc for fusion op failed."),
            return FAILED);
    } else {
        fusedNodeDesc->MutableOutputDesc(Y2_OUTPUT_IDX)->SetDataType(ge::DT_INT8);
    }

    // Update output scale1 desc
    ge::GeTensorDesc dynamicQuantScaleDesc = dynamicQuantOp->GetOutputDesc("scale").Clone();
    FUSION_PASS_CHECK(
        fusedNodeDesc->UpdateOutputDesc("scale1", dynamicQuantScaleDesc) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "Update scale1 desc for fusion op failed."),
        return FAILED);

    // Update output scale2 desc
    if (isDoubleDynamicQuant) {
        FUSION_PASS_CHECK(
            fusedNodeDesc->UpdateOutputDesc("scale2", dynamicQuantScaleDesc) != SUCCESS,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "Update scale2 desc for fusion op failed."),
            return FAILED);
    } else {
        fusedNodeDesc->MutableOutputDesc(SCALE2_OUTPUT_IDX)->SetDataType(ge::DT_FLOAT);
    }
    return SUCCESS;
}

Status MultiAddRmsNormDynamicQuantFusionPass::UpdateFusionAttrByAddRmsNorm(
    ge::NodePtr& fusedNode, ge::NodePtr& addRmsNormNode)
{
    Operator addRmsNormOp = ge::OpDescUtils::CreateOperatorFromNode(addRmsNormNode);
    float epsilon = 0.000001;

    addRmsNormOp.GetAttr("epsilon", epsilon);
    ge::AttrUtils::SetFloat(fusedNode->GetOpDesc(), "epsilon", epsilon);
    return SUCCESS;
}

Status MultiAddRmsNormDynamicQuantFusionPass::Fusion(
    ge::ComputeGraph& graph, Mapping& mapping, vector<ge::NodePtr>& fusionNodes)
{
    OP_LOGI(FUSED_OP_TYPE.c_str(), "Enter MultiAddRmsNormDynamicQuantFusionPass!");
    if (!IsSupportPlatform()) {
        return NOT_CHANGED;
    }
    FUSION_PASS_CHECK(
        IsTrainingScene(),
        OP_LOGI(FUSED_OP_TYPE.c_str(), "MultiAddRmsNormDynamicQuantFusionPass is not support train mode"),
        return NOT_CHANGED);
    // Get addrmsnorm node
    ge::NodePtr addRmsNormNode = GetNodeFromMapping(PATTERN_ADD_RMS_NORM, mapping);
    FUSION_PASS_CHECK(
        nullptr == addRmsNormNode,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "AddRmsNorm node is null, fusion failed."),
        return PARAM_INVALID);
    FUSION_PASS_CHECK(
        !CheckAddRmsNorm(addRmsNormNode),
        OP_LOGI(FUSED_OP_TYPE.c_str(), "AddRmsNorm shape and dtype not support, not change."), return NOT_CHANGED);
    if (IsFusionSingleDynamicQuant(addRmsNormNode)) {
        return FusionMultiAddRmsNormSingleDynamicQuant(graph, mapping, addRmsNormNode);
    }
    if (IsFusionDoubleDynamicQuant(addRmsNormNode)) {
        return FusionMultiAddRmsNormDoubleDynamicQuant(graph, mapping, addRmsNormNode);
    }
    return NOT_CHANGED;
}

REG_PASS(
    "MultiAddRmsNormDynamicQuantFusionPass", BUILT_IN_GRAPH_PASS, MultiAddRmsNormDynamicQuantFusionPass,
    SINGLE_SCENE_OPEN);
} // namespace fe