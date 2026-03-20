/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2023. All rights reserved.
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
 * \file weight_quant_batch_matmul_v2_transpose_fusion_pass.h
 * \brief weight_quant_batch_matmul_v2_transpose fusion pass
 */
#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H

#include <vector>

#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {
class WeightQuantBatchMatmulV2TransposeFusionPass : public PatternFusionBasePass {
 protected:
  vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

  bool CheckNode(Mapping &mapping);
  bool CheckNodeDtype(ge::GeTensorDescPtr &input_x_desc, ge::GeTensorDescPtr &input_weight_desc,
                      ge::GeTensorDescPtr &output_desc);
  bool CheckNodeShape(ge::GeTensorDescPtr &input_x_desc, ge::GeTensorDescPtr &input_weight_desc);
  bool CheckTranspose();
  bool CheckAntiQuantTranspose();
  bool CheckAntiQuantReshape(ge::GeTensorDescPtr& intput_antiquant_scale_desc);
  bool UpdateDesc();
  bool RelinkGraph();
  bool RelinkGraphScaleOffset();
  bool RemoveNode(ge::ComputeGraph &graph);
  virtual bool CheckPlatForm();

  ge::NodePtr node_transpose = nullptr;
  ge::NodePtr node_weight_quant_batch_matmul_v2 = nullptr;
  ge::NodePtr node_input_x = nullptr;
  ge::NodePtr node_transpose_x = nullptr;
  ge::NodePtr node_input_weight = nullptr;
  ge::NodePtr node_transpose_weight = nullptr;
  ge::NodePtr node_input_scale = nullptr;
  ge::NodePtr node_transpose_scale = nullptr;
  ge::NodePtr node_reshape_scale = nullptr;
  ge::NodePtr node_input_offset = nullptr;
  ge::NodePtr node_transpose_offset = nullptr;
  ge::NodePtr node_reshape_offset = nullptr;
};

class WeightQuantBatchMatmulV2TransposeNZFusionPass: public WeightQuantBatchMatmulV2TransposeFusionPass {
protected:
  bool CheckPlatForm() override;
};
}  // namespace fe

#endif  // OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_WEIGHT_QUANT_BATCHMATMUL_V2_TRANSPOSE_FUSION_PASS_H