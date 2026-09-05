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
 * \file layer_norm_onnx_fusion_pass.h
 * \brief ONNX 导入的 LayerNorm 展开子图（7~10 节点）--> LayerNorm
 *
 *      x ──┬──────────────────────────────────────────────────┐
 *          │                                                  │
 *          └─> reduce_mean0(axes,keep) ─> sub0 = Sub(x,mean0) ─┼─> [cast0] ─> pow0 = Pow(·,2) | Square
 *                                                              │                  │
 *                                                              │           reduce_mean1(axes,keep)
 *                                                              │                  │
 *                                                              │            add0 = Add(·,eps)
 *                                                              │                  │
 *                                                              │      [Maximum → Minimum] 或 [Minimum → Maximum]
 *                                                              │                  │
 *                                                              │               sqrt0 = Sqrt(·)
 *                                                              │                  │
 *                                                              └─> div0 = RealDiv|Div(sub0, sqrt0)
 *                                                                                 │
 *                                                          [mul0 = Mul(div0,gamma) ─> add1 = Add(mul0,beta)]
 *                                                                                 │
 *                                                                                 y
 *
 *                                          ↓ 折叠为 1
 *
 *                              LayerNorm(x, gamma, beta) -> y / mean / variance
 *
 * 迁移自 canndev 的 fe::LayerNormONNXFusionPass（BUILT_IN_GRAPH_PASS）。
 * 路线：PatternFusionPass + ES 建 pattern。源规则用 FE 的 `AddOpDesc(id, {TypeA, TypeB})`
 * 做 op type 集合匹配，而 ES 的 Pattern 由一张具体 Graph 构造、op type 写死，
 * 且 PatternMatcherConfig 无交换律开关，因此类型变体与操作数顺序都靠枚举 pattern 承接。
 * 枚举口径与已知收窄见 CASE_ROOT/artifacts/migration-equivalence.md。
 */
#ifndef OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_ONNX_FUSION_PASS_H_
#define OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_ONNX_FUSION_PASS_H_

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;

class __attribute__((visibility("default"))) LayerNormONNXFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};
} // namespace ops

#endif // OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_ONNX_FUSION_PASS_H_
