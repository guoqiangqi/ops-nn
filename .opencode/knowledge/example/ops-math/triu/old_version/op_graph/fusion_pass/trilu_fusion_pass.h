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
 * \file trilu_fusion_pass.h
 * \brief
 */
#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_TRILU_FUSION_PASS_H
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_TRILU_FUSION_PASS_H

#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {
class TriluFusionPass : public PatternFusionBasePass {
 protected:
  std::vector<FusionPattern*> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph& graph, Mapping& mapping, vector<ge::NodePtr>& fusionNodes) override;
  bool IsSupportSoc() const;
  Status MoveControlEdge(ge::NodePtr& src_node, ge::NodePtr& dst_node);
  Status GetDiagonalValue(ge::NodePtr& src_node, ge::OpDescPtr src_desc_ptr, ge::Operator src_op);
  Status FuseNode(ge::ComputeGraph& graph, ge::NodePtr& src_node, const string dst_node_str, vector<ge::NodePtr>& fusion_nodes);

 private:
  const std::string FUSED_OP_TYPE = "Trilu";
  int32_t diagonal_inner = 0;
};

}  // namespace fe

#endif  // OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_TRILU_FUSION_PASS_H
