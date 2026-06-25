/**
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

/*!
 * \file where_fusion_pass.cc
 * \brief
 */

#include "where_fusion_pass.h"
#include <vector>
#include <string>
#include <initializer_list>
#include <algorithm>

#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "op_log.h"
#include "error_util.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "platform/platform_info.h"
#include "graph/operator_factory_impl.h"
#include "pattern_fusion_util.h"
#include "fusion_common_utils.h"
#include "tbe_ops_pass_util.h"

using namespace ge;
namespace fe {
static constexpr size_t INT_NUM_TWO = 2;
static const char* FUSED_NODE = "Where";
static const std::string PATTERN_FUSEDNODE_WHERE = "Where";
static const std::string PATTERN_FUSEDNODE_NONZERO = "NonZero";
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
    DT_FLOAT, DT_FLOAT16, DT_INT8, DT_UINT8,
    DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
    DT_BOOL, DT_BF16};
/*
          input                                                             input
            |                                                                 |
       W h e r e              ---  -fusion-  --->                    N  o  n  Z  e  r  o
*/

vector<FusionPattern*> WhereFusionPass::DefinePatterns()
{
    vector<FusionPattern*> patterns;
    FusionPattern* pattern0 = new (std::nothrow) FusionPattern("WhereFusionPass");
    FUSION_PASS_CHECK(pattern0 == nullptr,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "new a pattern object failed."),
                      return patterns);
    pattern0->AddOpDesc(PATTERN_FUSEDNODE_WHERE, {FUSED_NODE}).SetOutput(PATTERN_FUSEDNODE_WHERE);
    patterns.push_back(pattern0);
    return patterns;
}

Status WhereFusionPass::Fusion(ge::ComputeGraph& graph, Mapping& mapping, vector<ge::NodePtr>& fusionNodes)
{
    FUSION_PASS_CHECK(
        !IsRegBase(),
        OP_LOGW(FUSED_OP_TYPE.c_str(), "WhereFusionPass can only support regbase arch, do nothing."),
        return NOT_CHANGED);

    NodePtr fusedNode = GetNodeFromMapping(PATTERN_FUSEDNODE_WHERE, mapping);
    NodePtr outputNode = fusedNode->GetOutDataNodes().at(0);
    FUSION_PASS_CHECK(
        fusedNode == nullptr, OP_LOGW(FUSED_OP_TYPE.c_str(), "The fusedNode is nullptr, do nothing."),
        return NOT_CHANGED);
    OpDescPtr fusedDesc = fusedNode->GetOpDesc();
    FUSION_PASS_CHECK(
        fusedDesc == nullptr, OP_LOGW(FUSED_OP_TYPE.c_str(), "The fused node's op desc is nullptr, do nothing."),
        return NOT_CHANGED);
    FUSION_PASS_CHECK(
        fusedDesc->GetAllInputsSize() > INT_NUM_TWO,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "The fused node does not support more than 2 inputs, do nothing."),
        return NOT_CHANGED);

    GeTensorDesc inputDescCond = fusedDesc->GetInputDesc(0);
    GeTensorDesc fusedOutputDesc = fusedDesc->GetOutputDesc(0);
    DataType inputDtype = inputDescCond.GetDataType();
    auto iter = std::find(DTYPE_SUPPORT_LIST.begin(), DTYPE_SUPPORT_LIST.end(), inputDtype);
    FUSION_PASS_CHECK(
        iter == DTYPE_SUPPORT_LIST.end(),
        OP_LOGW(FUSED_OP_TYPE.c_str(), "The fused node does not support input dtype %s.",
                TypeUtils::DataTypeToSerialString(inputDtype).c_str()),
        return NOT_CHANGED);
    std::string nonZeroNodeName = fusedDesc->GetName() + "_" + "NonZero";
    auto opDesc = ge::OperatorFactory::CreateOperator(nonZeroNodeName.c_str(), PATTERN_FUSEDNODE_NONZERO.c_str());
    ge::OpDescPtr nonZeroDesc = ge::OpDescUtils::GetOpDescFromOperator(opDesc);
    FUSION_PASS_CHECK(
        nonZeroDesc == nullptr,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "nonZero_desc is null."),
        return NOT_CHANGED);

    FUSION_PASS_CHECK(
        nonZeroDesc->AddInputDesc("x", inputDescCond) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "add nonZero_desc input desc none."), return NOT_CHANGED);

    FUSION_PASS_CHECK(
        nonZeroDesc->UpdateOutputDesc("y", fusedOutputDesc) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "update nonZero_node output desc none."), return NOT_CHANGED);

    ge::NodePtr nonZeroNode = graph.AddNode(nonZeroDesc);
    FUSION_PASS_CHECK(
        CreateNode(nonZeroNode, nonZeroDesc, fusionNodes, outputNode) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "create node none"), return NOT_CHANGED);

    FUSION_PASS_CHECK(
        ReplaceNode(fusedNode, nonZeroNode, graph) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "replace node none."), return NOT_CHANGED);
    OP_LOGI(FUSED_OP_TYPE.c_str(), "WhereFusionPass end.");
    return SUCCESS;
}

Status WhereFusionPass::CreateNode(ge::NodePtr& nonZeroNode, ge::OpDescPtr nonZeroDesc,
                                   vector<ge::NodePtr>& fusionNodes, ge::NodePtr& outputNode)
{
    Operator nonZeroOp = OpDescUtils::CreateOperatorFromNode(nonZeroNode);
    nonZeroOp.SetAttr("transpose", false);
    nonZeroOp.SetAttr("dtype", ge::DT_INT64);
    auto inferShapeRet = nonZeroOp.InferShapeAndType();
    OP_LOGE_IF(inferShapeRet != GRAPH_SUCCESS, FAILED, FUSED_OP_TYPE, "InferShapeAndType failed!");
    auto nodeShape = nonZeroNode->GetOpDesc()->MutableOutputDesc(0)->GetShape();
    auto nodeOriShape = nonZeroNode->GetOpDesc()->MutableOutputDesc(0)->GetOriginShape();
    outputNode->GetOpDesc()->MutableInputDesc(0)->SetShape(nodeShape);
    outputNode->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(nodeOriShape);
    fusionNodes.push_back(nonZeroNode);
    return SUCCESS;
}

Status WhereFusionPass::RemoveNode(ge::NodePtr node, ge::ComputeGraph& graph)
{
    // remove input data edge
    for (size_t i = 0; i < node->GetAllInDataAnchors().size(); ++i) {
        auto inDataAnchor = node->GetInDataAnchor(i);
        FUSION_PASS_CHECK(
            inDataAnchor == nullptr,
            OP_LOGW(FUSED_OP_TYPE.c_str(), "inDataAnchor is null, fusion stop."),
            return NOT_CHANGED);
        auto preOutDataAnchor = inDataAnchor->GetPeerOutAnchor();
        if (preOutDataAnchor == nullptr) {
            continue;
        }
        FUSION_PASS_CHECK(
            ge::GraphUtils::RemoveEdge(preOutDataAnchor, inDataAnchor) != SUCCESS,
            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "remove inputdata edge error"), return FAILED);
    }
    // delete node
    FUSION_PASS_CHECK(
        graph.RemoveNode(node) != SUCCESS, VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "remove node failed"),
        return FAILED);
    return SUCCESS;
}

Status WhereFusionPass::ReplaceNode(ge::NodePtr oldNode, ge::NodePtr newNode, ge::ComputeGraph& graph)
{
    // input data edge
    for (size_t i = 0; i < oldNode->GetAllInDataAnchors().size(); ++i) {
        auto inDataAnchor = oldNode->GetInDataAnchor(static_cast<int>(i));
        auto inDataAnchorNew = newNode->GetInDataAnchor(static_cast<int>(i));
        FUSION_PASS_CHECK(
            inDataAnchor == nullptr,
            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "inDataAnchor is null, fusion failed."),
            return PARAM_INVALID);
        FUSION_PASS_CHECK(
            inDataAnchorNew == nullptr,
            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "inDataAnchorNew is null, fusion failed."),
            return PARAM_INVALID);

        auto preOutDataAnchor = inDataAnchor->GetPeerOutAnchor();
        if (preOutDataAnchor != nullptr) {
            FUSION_PASS_CHECK(
                ge::GraphUtils::RemoveEdge(preOutDataAnchor, inDataAnchor) != SUCCESS,
                VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "remove inputdata edge error"), return FAILED);
            FUSION_PASS_CHECK(
                ge::GraphUtils::AddEdge(preOutDataAnchor, inDataAnchorNew) != SUCCESS,
                VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add input edge error"), return FAILED);
        }
    }

    // output data edge
    for (size_t i = 0; i < oldNode->GetAllOutDataAnchors().size(); ++i) {
        auto outDataAnchor = oldNode->GetOutDataAnchor(static_cast<int>(i));
        auto outDataAnchorNew = newNode->GetOutDataAnchor(static_cast<int>(i));
        if (outDataAnchor == nullptr) {
            continue;
        }
        for (auto nextInDataAnchor : outDataAnchor->GetPeerInDataAnchors()) {
            FUSION_PASS_CHECK(
                ge::GraphUtils::RemoveEdge(outDataAnchor, nextInDataAnchor) != SUCCESS,
                VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "remove outData edge error"), return FAILED);
            FUSION_PASS_CHECK(
                ge::GraphUtils::AddEdge(outDataAnchorNew, nextInDataAnchor) != SUCCESS,
                VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add outData edge error"), return FAILED);
        }
    }
    OP_LOGI(FUSED_OP_TYPE.c_str(), "WhereFusionPass delete old node  !!");
    // delete old node
    FUSION_PASS_CHECK(
        RemoveNode(oldNode, graph) != SUCCESS,
        OP_LOGW(FUSED_OP_TYPE.c_str(), "remove old node none"), return NOT_CHANGED);
    return SUCCESS;
}

REG_PASS("WhereFusionPass", BUILT_IN_GRAPH_PASS, WhereFusionPass, FORBIDDEN_CLOSE);
} // namespace fe