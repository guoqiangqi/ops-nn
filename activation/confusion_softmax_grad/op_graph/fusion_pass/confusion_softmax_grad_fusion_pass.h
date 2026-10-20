/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef NN_CONFUSION_SOFTMAX_GRAD_FUSION_PASS_H
#define NN_CONFUSION_SOFTMAX_GRAD_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

// 迁移自 canndev ZConfusionSoftmaxGradFusionPass（图融合规则注册名保持一致）：
// Mul -> ReduceSum(最后一维, keep_dims=true) -> Sub（Sub 与 Mul 共享 input0）融合为 ConfusionSoftmaxGrad。
class __attribute__((visibility("default"))) ZConfusionSoftmaxGradFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};

} // namespace ops
#endif // NN_CONFUSION_SOFTMAX_GRAD_FUSION_PASS_H
