/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_to_v3_fusion_pass.h
 * \brief quant_batch_matmul_v4_to_v3 fusion pass
 */
#ifndef OPS_NN_MATMUL_QUANT_BATCH_MATMUL_V4_OP_GRAPH_FUSION_PASS_QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_H
#define OPS_NN_MATMUL_QUANT_BATCH_MATMUL_V4_OP_GRAPH_FUSION_PASS_QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ge {
class QuantBatchMatmulV4ToV3FusionPass : public PatternFusionPass {
 public:
  QuantBatchMatmulV4ToV3FusionPass();

 protected:
  std::vector<PatternUniqPtr> Patterns() override;
  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override;
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override;

 private:
  static const std::map<size_t, size_t> V3_V4_INDEX_V4_TO_V3_MAP;
  size_t GetV4InputIdx(size_t qmmV3Index) const;
};
}

#endif  // OPS_NN_MATMUL_QUANT_BATCH_MATMUL_V4_OP_GRAPH_FUSION_PASS_QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_H
