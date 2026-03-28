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
 * \brief weight_quant_batch_matmul_v2_transpose fusion pass (pattern-based)
 */
#ifndef NN_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H
#define NN_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

class __attribute__((visibility("default"))) WeightQuantBatchMatmulV2TransposeFusionPass : public PatternFusionPass {
 protected:
  std::vector<PatternUniqPtr> Patterns() override;
  bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;
  std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};

class __attribute__((visibility("default"))) WeightQuantBatchMatmulV2TransposeNZFusionPass : public WeightQuantBatchMatmulV2TransposeFusionPass {
 protected:
  bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;
};

} // namespace ops

#endif // NN_WEIGHT_QUANT_BATCH_MATMUL_V2_TRANSPOSE_FUSION_PASS_H
