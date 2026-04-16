/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H
#define NN_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

class __attribute__((visibility("default"))) QuantBatchMatmulV4TransposeFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;

private:
    bool CheckNodeDtype(const NodeIo& node) const;

    bool CheckNodeShape(const NodeIo& node) const;

    bool CheckReshapeTranspose(const NodeIo& node) const;

    bool CheckPackGather(const NodeIo& pack_node) const;

    PatternUniqPtr CreatePattern1_BasicTranspose();

    PatternUniqPtr CreatePattern2_TransposeWithReshape();

    PatternUniqPtr CreatePattern3_BasicTransposeNoOptional();

    PatternUniqPtr CreatePattern4_TransposeWithReshapeNoOptional();

    PatternUniqPtr CreatePattern5_SimplifiedTranspose();
};
}  // namespace ops

#endif  // NN_QUANT_BATCH_MATMUL_V4_TRANSPOSE_FUSION_PASS_H
