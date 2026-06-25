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
 * \file bernoulli_fusion_pass.h
 * \brief
 */
#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_BERNOULLI_FUSION_PASS_H_
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_BERNOULLI_FUSION_PASS_H_

#include <vector>
#include <string>
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe
{
class BernoulliFusionPass : public PatternFusionBasePass
{
protected:
    vector<FusionPattern*> DefinePatterns() override;
    Status Fusion(ge::ComputeGraph& graph, Mapping& mapping, vector<ge::NodePtr>& newNodes) override;

private:
    Status AddStatelessOpDesc(ge::ComputeGraph& graph, ge::OpDescPtr bernoulliDesc,
                              ge::OpDescPtr& statelessbernoulliDesc, ge::NodePtr& shapeNode);
    Status CreateStatelessInputOpDesc(ge::OpDescPtr& statelessbernoulliDesc, ge::GeTensorDesc shapeDesc,
                                      ge::GeTensorDesc inputDesc, ge::GeTensorDesc seedDesc,
                                      ge::GeTensorDesc offsetDesc);
    Status CreateStatelessOutputOpDesc(ge::OpDescPtr& statelessbernoulliDesc, ge::GeTensorDesc outputDesc);
    Status AddConstNode(ge::ComputeGraph& graph, const ge::GeTensorDesc& yDesc, ge::NodePtr& newNode,
                        const uint8_t* dataPtr, size_t size);
    Status ReLinkAnchor(ge::NodePtr shapeNode, ge::NodePtr statelessbernoulliNode, ge::NodePtr bernoulliNode);
    Status ReMoveEdgeFromNode(ge::NodePtr statelessbernoulliNode, ge::NodePtr bernoulliNode);
    Status UpdateAttr(ge::NodePtr statelessbernoulliNode, ge::NodePtr bernoulliNode);

    const string FUSED_OP_TYPE = "StatelessBernoulli";
};
}  // namespace fe
#endif  // OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_BERNOULLI_FUSION_PASS_H_
