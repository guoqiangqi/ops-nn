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
 * \file layernorm_inference_fusion_pass.h
 * \brief 推理形态的手写 LayerNorm 展开子图（10 节点）--> LayerNorm
 *
 *   x --+-- mean1 = ReduceMean(x, axes) --+-- squared = SquaredDifference(x, mean1)
 *       |                                  |              |
 *       |                                  |    mean2 = ReduceMean(squared, axes)
 *       |                                  |              |
 *       |                                  |    add1 = Add(mean2, eps)
 *       |                                  |              |
 *       |                                  |    rsqrt = Rsqrt(add1)
 *       |                                  |              |
 *       |                                  |    mul1 = Mul(rsqrt, gamma)
 *       |                                  |              +--------------+
 *       |                                  +-- mul2 = Mul(mean1, mul1)   |
 *       |                                             |                  |
 *       |                                    sub = Sub(beta, mul2)       |
 *       +------------------ mul3 = Mul(mul1, x) ----------+              |
 *                                                          +- add2 = Add(mul3, sub)
 *
 *                                    ↓ 10 节点折叠为 1
 *
 *                      LayerNorm(x, gamma, beta) -> y / mean / variance
 *
 * 与 LayerNormFusionPass 的差别只在展开形态：这一路把 rsqrt 先乘 gamma 再分发，属推理图常见写法。
 * 迁移自 canndev 的 fe::LayerNormInferenceFusionPass（BUILT_IN_GRAPH_PASS）。
 * 路线与阶段的选择理由见 CASE_ROOT/requirements-analysis.md §5 / §6.2。
 */
#ifndef OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYERNORM_INFERENCE_FUSION_PASS_H_
#define OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYERNORM_INFERENCE_FUSION_PASS_H_

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;

class __attribute__((visibility("default"))) LayerNormInferenceFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};
} // namespace ops

#endif // OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYERNORM_INFERENCE_FUSION_PASS_H_
