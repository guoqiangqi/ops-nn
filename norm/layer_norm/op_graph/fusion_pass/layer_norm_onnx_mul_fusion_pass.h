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
 * \file layer_norm_onnx_mul_fusion_pass.h
 * \brief ONNX 导入的 LayerNorm 展开子图（双 Sub 形态，8~10 节点）--> LayerNormV3
 *
 *      x ──┬──> reduce_mean0(axes,keep) ──┬──> sub0 = Sub(x, mean0) ─────────────────┐
 *          ├──────────────────────────────┘                                          │
 *          └──> sub1 = Sub(x, mean0) ──> mul0 = Mul(sub1,sub1) 或 pow0 = Pow(sub1,2)  │
 *                                                    │                               │
 *                                          reduce_mean1(axes,keep)                   │
 *                                                    │                               │
 *                                              add0 = Add(·, eps)                    │
 *                                                    │                               │
 *                                 rsqrt0 = Sqrt(add0) 或 Pow(add0, 0.5)               │
 *                                                    │                               │
 *                                       div0 = RealDiv(sub0, rsqrt0) <───────────────┘
 *                                                    │
 *                         [mul1 = Mul(div0, gamma) ──> add1 = Add(mul1, beta)]
 *                                                    │
 *                                                    y
 *
 *                                  ↓ 折叠为 1
 *
 *                 LayerNormV3(x, gamma, beta) -> y / mean / rstd
 *
 * 迁移自 canndev 的 fe::LayerNormONNXMULFusionPass（BUILT_IN_GRAPH_PASS）。
 * 与 LayerNormONNXFusionPass 的区别：本形态有两个 Sub（sub0 供分子、sub1 供方差），
 * 且平方支路用 Mul(sub1,sub1) 或 Pow(sub1,2)；两条规则在同一张图上互斥。
 *
 * 路线：PatternFusionPass + ES 建 pattern，枚举口径见 .cpp 的 Patterns()。
 * 本规则**不与 LayerNormONNXFusionPass 共享任何头/类/工具函数**，所需逻辑各自内联。
 */
#ifndef OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_ONNX_MUL_FUSION_PASS_H_
#define OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_ONNX_MUL_FUSION_PASS_H_

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;

class __attribute__((visibility("default"))) LayerNormONNXMULFusionPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;
};
} // namespace ops

#endif // OPS_NORM_LAYER_NORM_OP_GRAPH_FUSION_PASS_LAYER_NORM_ONNX_MUL_FUSION_PASS_H_
