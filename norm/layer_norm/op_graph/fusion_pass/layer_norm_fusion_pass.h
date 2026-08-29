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
 * \file layer_norm_fusion_pass.h
 * \brief 手写展开的 LayerNorm 子图（9 节点）--> LayerNorm
 *
 *                 x --+-------------- mean0 = ReduceMean(x, axes) --+-- sub0 = Sub(x, mean0)
 *                     |                                             |
 *                     +-- squared0 = SquaredDifference(x, mean0) ---+          |
 *                                    |                                         |
 *                          mean1 = ReduceMean(squared0, axes)                  |
 *                                    |                                         |
 *                          add0 = Add(mean1, eps)                              |
 *                                    |                                         |
 *                          rsqrt0 = Rsqrt(add0) -----------------------------+ |
 *                                                                            | |
 *              形态 A: mul0 = Mul(sub0, rsqrt0) - mul1 = Mul(mul0, gamma) ---+-+
 *              形态 B: mul0 = Mul(rsqrt0, gamma) - mul1 = Mul(mul0, sub0) ---+
 *                                                                            |
 *                                            add1 = Add(beta, mul1) ---------+
 *
 *                                    ↓ 9 节点折叠为 1
 *
 *                      LayerNorm(x, gamma, beta) -> y / mean / variance
 *
 * 迁移自 canndev 的 fe::LayerNormFusionPass（BUILT_IN_GRAPH_PASS）。
 * 路线与阶段的选择理由见 CASE_ROOT/requirements-analysis.md §5 / §6.2。
 */
#ifndef OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_FUSION_PASS_H_
#define OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_FUSION_PASS_H_

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;

class __attribute__((visibility("default"))) LayerNormFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};
} // namespace ops

#endif // OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_FUSION_PASS_H_
