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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or impliedly.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef NN_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H
#define NN_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ge {
namespace fusion {

class __attribute__((visibility("default"))) QuantBatchMatmulV4TransposeFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const MatchResultSharedPtr& match_result) const override;

    GraphUniqPtr Replacement(const MatchResultSharedPtr& match_result) override;

private:
    bool CheckNodeDtype(const NodeIo& node) const;

    bool CheckNodeShape(const NodeIo& node) const;

    bool CheckReshapeTranspose(const NodeIo& node) const;
};

}  // namespace fusion
}  // namespace ge

#endif  // NN_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H
