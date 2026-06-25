/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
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
 * \file bernoulli_fusion_pass.cc
 * \brief bernoulli fusion pass(StatelessBernoulliV2 --> StatelessaBernoulli)
 */
#include "bernoulli_fusion_pass.h"

#include <vector>
#include <string>

#include "op_log.h"
#include "error_util.h"
#include "pattern_fusion_util.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/operator_factory_impl.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

using namespace ge;
namespace fe
{

static const char* FUSED_NODE = "StatelessBernoulliV2";
static const string STATELESSBERNOULLI_NODE = "StatelessBernoulli";
static const string PATTERN_FUSED_NODE = "StatelessBernoulliV2";
constexpr int INPUT_INDEX = 0;
constexpr int SEED_INDEX = 1;
constexpr int OFFSET_INDEX = 2;
constexpr int OUTPUT_INDEX = 0;
constexpr int CONSTANT_INPUT_INDEX = 0;
constexpr int STATELESS_SHAPE_INDEX = 0;
constexpr int STATELESS_PROB_INDEX = 1;
constexpr int STATELESS_SEED_INDEX = 2;
constexpr int STATELESS_OFFSET_INDEX = 3;
constexpr int STATELESS_OUTPUT_INDEX = 0;

vector<FusionPattern*> BernoulliFusionPass::DefinePatterns()
{
    vector<FusionPattern*> patterns;

    FusionPattern* pattern = new (std::nothrow) FusionPattern("BernoulliFusionPass");
    FUSION_PASS_CHECK(pattern == nullptr,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "new a pattern object fail."),
                      return patterns);

    pattern->AddOpDesc(PATTERN_FUSED_NODE, {FUSED_NODE}).SetOutput(PATTERN_FUSED_NODE);
    patterns.push_back(pattern);

    return patterns;
}

Status BernoulliFusionPass::AddConstNode(ge::ComputeGraph& graph, const ge::GeTensorDesc& shapeDesc,
                                         ge::NodePtr& newNode, const uint8_t* dataPtr, size_t size)
{
    const std::string nodeName = "xShapeConst";
    OP_LOGD("BernoulliFusionPass", "Define %s begin", nodeName.c_str());
    OpDescPtr constOpDesc;
    FUSION_PASS_MAKE_SHARED((constOpDesc = std::make_shared<ge::OpDesc>(nodeName, "Const")), return INTERNAL_ERROR);
    GeTensorPtr constValue = std::make_shared<ge::GeTensor>(shapeDesc, dataPtr, size);
    AttrUtils::SetTensor(constOpDesc, ATTR_NAME_WEIGHTS, constValue);
    constOpDesc->AddOutputDesc("shape", shapeDesc);
    newNode = graph.AddNode(constOpDesc);
    OP_LOGD("BernoulliFusionPass", "Define %s end", nodeName.c_str());
    return SUCCESS;
}

Status BernoulliFusionPass::CreateStatelessInputOpDesc(ge::OpDescPtr& statelessbernoulliDesc,
                                                       ge::GeTensorDesc shapeDesc, ge::GeTensorDesc inputDesc,
                                                       ge::GeTensorDesc seedDesc, ge::GeTensorDesc offsetDesc)
{
    FUSION_PASS_CHECK(
        statelessbernoulliDesc == nullptr,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "statelessbernoulli_desc is null, fusion fail."),
        return PARAM_INVALID);
    FUSION_PASS_CHECK(
        statelessbernoulliDesc->AddInputDesc("shape", shapeDesc) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add statelessbernoulli_node input desc fail."),
        return FAILED);
    FUSION_PASS_CHECK(
        statelessbernoulliDesc->AddInputDesc("prob", inputDesc) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add statelessbernoulli_node input desc fail."),
        return FAILED);
    FUSION_PASS_CHECK(
        statelessbernoulliDesc->AddInputDesc("seed", seedDesc) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add statelessbernoulli_node input desc fail."),
        return FAILED);
    FUSION_PASS_CHECK(
        statelessbernoulliDesc->AddInputDesc("offset", offsetDesc) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add statelessbernoulli_node input desc fail."),
        return FAILED);

    return SUCCESS;
}

Status BernoulliFusionPass::CreateStatelessOutputOpDesc(ge::OpDescPtr& statelessbernoulliDesc,
                                                        ge::GeTensorDesc outputDesc)
{
    FUSION_PASS_CHECK(
        statelessbernoulliDesc->UpdateOutputDesc("y", outputDesc) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "update statelessbernoulli_node output desc fail."),
        return FAILED);

    return SUCCESS;
}

Status BernoulliFusionPass::AddStatelessOpDesc(ge::ComputeGraph& graph, ge::OpDescPtr bernoulliDesc,
                                               ge::OpDescPtr& statelessbernoulliDesc, ge::NodePtr& shapeNode)
{
    ge::GeTensorDesc inputDesc = bernoulliDesc->GetInputDesc(INPUT_INDEX);
    ge::GeTensorDesc seedDesc = bernoulliDesc->GetInputDesc(SEED_INDEX);
    ge::GeTensorDesc offsetDesc = bernoulliDesc->GetInputDesc(OFFSET_INDEX);
    ge::GeTensorDesc outputDesc = bernoulliDesc->GetOutputDesc(OUTPUT_INDEX);

    int64_t inputDimNum = inputDesc.GetShape().GetDimNum();
    ge::GeShape shape = ge::GeShape({inputDimNum});
    ge::GeTensorDesc shapeDesc = ge::GeTensorDesc(shape, ge::FORMAT_ND, ge::DT_INT64);

    unique_ptr<int64_t[]> shapeValue(new int64_t[inputDimNum]);
    for (auto i = 0; i < inputDimNum; i++) {
        shapeValue[i] = inputDesc.GetShape().GetDim(i);
    }
    FUSION_PASS_CHECK(AddConstNode(graph, shapeDesc, shapeNode, reinterpret_cast<uint8_t*>(shapeValue.get()),
                                   inputDimNum * sizeof(int64_t)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "add shape_node input desc fail."),
                      return FAILED);

    if (CreateStatelessInputOpDesc(statelessbernoulliDesc, shapeDesc, inputDesc, seedDesc, offsetDesc) != SUCCESS) {
        OP_LOGD(FUSED_OP_TYPE.c_str(), "create stateless_node input desc fail.");
        return FAILED;
    }
    if (CreateStatelessOutputOpDesc(statelessbernoulliDesc, outputDesc) != SUCCESS) {
        OP_LOGD(FUSED_OP_TYPE.c_str(), "create stateless_node output desc fail.");
        return FAILED;
    }

    return SUCCESS;
}

Status BernoulliFusionPass::ReMoveEdgeFromNode(ge::NodePtr statelessbernoulliNode, ge::NodePtr bernoulliNode)
{
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(bernoulliNode->GetInDataAnchor(INPUT_INDEX)->GetPeerOutAnchor(),
                                                 bernoulliNode->GetInDataAnchor(INPUT_INDEX)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge fail."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(bernoulliNode->GetInDataAnchor(SEED_INDEX)->GetPeerOutAnchor(),
                                                 bernoulliNode->GetInDataAnchor(SEED_INDEX)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge fail."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::RemoveEdge(bernoulliNode->GetInDataAnchor(OFFSET_INDEX)->GetPeerOutAnchor(),
                                                 bernoulliNode->GetInDataAnchor(OFFSET_INDEX)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge fail."),
                      return FAILED);

    for (auto& inDataAnchor : bernoulliNode->GetOutDataAnchor(OUTPUT_INDEX)->GetPeerInDataAnchors()) {
        FUSION_PASS_CHECK(
            ge::GraphUtils::RemoveEdge(bernoulliNode->GetOutDataAnchor(OUTPUT_INDEX), inDataAnchor) != SUCCESS,
            VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove out data edge fail."), return FAILED);
        FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(statelessbernoulliNode->GetOutDataAnchor(STATELESS_OUTPUT_INDEX),
                                                  inDataAnchor) != SUCCESS,
                          VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Add out data edge fail."),
                          return FAILED);
    }

    return SUCCESS;
}

Status BernoulliFusionPass::ReLinkAnchor(ge::NodePtr shapeNode, ge::NodePtr statelessbernoulliNode,
                                         ge::NodePtr bernoulliNode)
{
    FUSION_PASS_CHECK(
        ge::GraphUtils::AddEdge(shapeNode->GetOutDataAnchor(CONSTANT_INPUT_INDEX),
                                statelessbernoulliNode->GetInDataAnchor(STATELESS_SHAPE_INDEX)) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                                       "Add edge between bernoulli_node and statelessbernoulli_node fail."),
        return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(bernoulliNode->GetInDataAnchor(INPUT_INDEX)->GetPeerOutAnchor(),
                                              statelessbernoulliNode->GetInDataAnchor(STATELESS_PROB_INDEX)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between bernoulli_node and statelessbernoulli_node fail."),
                      return FAILED);
    FUSION_PASS_CHECK(ge::GraphUtils::AddEdge(bernoulliNode->GetInDataAnchor(SEED_INDEX)->GetPeerOutAnchor(),
                                              statelessbernoulliNode->GetInDataAnchor(STATELESS_SEED_INDEX)) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(
                          FUSED_OP_TYPE.c_str(), "Add edge between bernoulli_node and statelessbernoulli_node fail."),
                      return FAILED);
    FUSION_PASS_CHECK(
        ge::GraphUtils::AddEdge(bernoulliNode->GetInDataAnchor(OFFSET_INDEX)->GetPeerOutAnchor(),
                                statelessbernoulliNode->GetInDataAnchor(STATELESS_OFFSET_INDEX)) != SUCCESS,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(),
                                       "Add edge between bernoulli_node and statelessbernoulli_node fail."),
        return FAILED);

    if (ReMoveEdgeFromNode(statelessbernoulliNode, bernoulliNode) != SUCCESS) {
        OP_LOGD(FUSED_OP_TYPE.c_str(), "Remove out data edge fail.");
        return FAILED;
    }

    return SUCCESS;
}

Status BernoulliFusionPass::UpdateAttr(ge::NodePtr statelessbernoulliNode, ge::NodePtr bernoulliNode)
{
    Operator statelessbernoulliOp = OpDescUtils::CreateOperatorFromNode(statelessbernoulliNode);
    Operator bernoulliOp = OpDescUtils::CreateOperatorFromNode(bernoulliNode);

    DataType dtype;
    bernoulliOp.GetAttr("dtype", dtype);
    statelessbernoulliOp.SetAttr("dtype", dtype);

    return SUCCESS;
}

Status BernoulliFusionPass::Fusion(ge::ComputeGraph& graph, Mapping& mapping, vector<NodePtr>& newNodes)
{
    OP_LOGD(FUSED_OP_TYPE.c_str(), "BernoulliFusionPass Fusion in!");

    ge::NodePtr bernoulliNode = GetNodeFromMapping(PATTERN_FUSED_NODE, mapping);
    FUSION_PASS_CHECK(bernoulliNode == nullptr,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "bernoulli_node is null, fusion fail."),
                      return PARAM_INVALID);

    ge::OpDescPtr bernoulliDesc = bernoulliNode->GetOpDesc();
    FUSION_PASS_CHECK(bernoulliDesc == nullptr,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "bernoulli_desc is null, fusion fail."),
                      return PARAM_INVALID);

    std::string statelessbernoulliNodeName = bernoulliNode->GetName() + "_" + "Stateless";
    auto opDesc =
        ge::OperatorFactory::CreateOperator(statelessbernoulliNodeName.c_str(), STATELESSBERNOULLI_NODE.c_str());
    ge::OpDescPtr statelessbernoulliDesc = ge::OpDescUtils::GetOpDescFromOperator(opDesc);
    FUSION_PASS_CHECK(
        statelessbernoulliDesc == nullptr,
        VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "statelessbernoulli_desc is null, fusion fail."),
        return PARAM_INVALID);

    ge::NodePtr shapeNode;
    if (AddStatelessOpDesc(graph, bernoulliDesc, statelessbernoulliDesc, shapeNode) != SUCCESS) {
        OP_LOGD(FUSED_OP_TYPE.c_str(), "Add statelessbernoulli_desc fail.");
        return FAILED;
    }

    ge::NodePtr statelessbernoulliNode = graph.AddNode(statelessbernoulliDesc);
    if (UpdateAttr(statelessbernoulliNode, bernoulliNode) != SUCCESS) {
        OP_LOGD(FUSED_OP_TYPE.c_str(), "Update statelessbernoulli_mode dtype fail.");
        return FAILED;
    }
    newNodes.push_back(statelessbernoulliNode);

    if (ReLinkAnchor(shapeNode, statelessbernoulliNode, bernoulliNode) != SUCCESS) {
        OP_LOGD(FUSED_OP_TYPE.c_str(), "Relink StatelessBernoulli edge fail.");
        return FAILED;
    }

    FUSION_PASS_CHECK(graph.RemoveNode(bernoulliNode) != SUCCESS,
                      VECTOR_FUSION_INNER_ERR_REPORT(FUSED_OP_TYPE.c_str(), "Remove bernoulli_node fail."),
                      return FAILED);
    return SUCCESS;
}

REGISTER_PASS("BernoulliFusionPass", BUILT_IN_GRAPH_PASS, BernoulliFusionPass);
}  // namespace fe
