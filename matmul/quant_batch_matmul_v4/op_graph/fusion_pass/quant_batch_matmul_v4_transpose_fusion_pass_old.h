/*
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
 * \file quant_batch_matmul_v4_transpose_fusion_pass.h
 * \brief quant_batch_matmul_v4_transpose fusion pass
 */
#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H

#include <vector>

#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {
class QuantBatchMatmulV4TransposeFusionPass : public PatternFusionBasePass {
protected:
    vector<FusionPattern *> DefinePatterns() override;
    Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

    bool CheckNode(const Mapping &mapping) const;
    bool CheckNodeDtype(ge::GeTensorDescPtr &x1Desc, ge::GeTensorDescPtr &x2Desc,
                        ge::GeTensorDescPtr &outputDesc) const;
    bool CheckNodeShape(ge::GeTensorDescPtr &x1Desc, ge::GeTensorDescPtr &x2Desc) const;
    bool CheckTranspose(ge::NodePtr &nodeQuantBmmv4) const;
    bool GetTransposeNode(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2);
    bool CheckReshapeTranspose(const ge::NodePtr &nodeX2ScaleReshape) const;
    bool UpdateDesc(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2, ge::NodePtr &nodeTransX2Scale);
    bool RelinkGraph(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2, ge::NodePtr &nodeTransX2Scale);
    bool RemoveNode(ge::ComputeGraph &graph, ge::NodePtr &nodeTransX2, ge::NodePtr &nodeTransX2Scale);
    bool RelinkNode(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTrans, const int index);
    bool GetScaleTransNode(ge::NodePtr &nodeQuantBmmv4, ge::NodePtr &nodeTransX2Scale);

    ge::NodePtr node_reshape_x2_scale = nullptr;
    ge::NodePtr node_pack_x2_scale = nullptr;
    ge::NodePtr node_gather_x2_scale = nullptr;
    ge::NodePtr node_shape_x2_scale = nullptr;
    ge::NodePtr node_data_x2_scale = nullptr;
    bool isDynamic = false;
};
}  // namespace fe

#endif  // OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_QUANT_BATCHMATMUL_V4_TRANSPOSE_FUSION_PASS_H