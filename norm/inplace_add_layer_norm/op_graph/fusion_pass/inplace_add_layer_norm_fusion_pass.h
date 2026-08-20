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
 * \file inplace_add_layer_norm_fusion_pass.h
 * \brief AddLayerNorm --> InplaceAddLayerNorm (graph base route)
 *
 *   x1 x2 gamma beta [bias]              x1 x2 gamma beta [bias]
 *     \  \   |    /    /                   \  \   |    /    /
 *      AddLayerNorm            -->        InplaceAddLayerNorm
 *     /   |    |    \                     /    |    |    \
 *    y  mean  rstd   x                  x1'  mean  rstd   x2'
 *
 * 1:1 同构换型：算子数、拓扑、输入输出个数全部不变，只换 op type 并透传 attr，
 * 收益来自 InplaceAddLayerNorm 的原地写回语义（输出 0/3 复用输入 0/1 的显存）。
 *
 * 走 graph base 路线（FusionBasePass + 原生 Graph/GNode 改图）而非 PatternFusionPass，
 * 是为了满足「高版本 CANN 编译、最低 8.5.0 运行」的兼容性要求：
 *   - FusionBasePass 纯抽象、无 out-of-line 成员，派生类 vtable/typeinfo 由本 .so 自行发出，
 *     不向 libge 解析任何符号；PatternFusionPass 有 out-of-line 构造与 Run，vtable 布局由 GE 侧固定。
 *   - 不使用 es::* / SubgraphRewriter / InferShapeUtil —— 它们的符号版本下限不可证。
 * 逐条依据见 CASE_ROOT/artifacts/compat-evidence.md 与 api-signature-checklist.md。
 *
 * 命名：与老规则 fe::InplaceAddLayerNormFusionPass 的注册名保持一致，同为
 * "ZInplaceAddLayerNormFusionPass"（REG_FUSION_PASS 以类名作注册名）。两者分属
 * FE 内置与 GE 自定义两个注册表，C++ 符号也因命名空间不同（fe:: / ops::）而不冲突。
 * 注意老规则的 Z 前缀在 FE 侧是功能性的——FE 同批次按注册名字母序执行，Z 保证它排在
 * AddLayerNormFusionPass 之后才有 AddLayerNorm 可匹配；本规则不依赖该机制，时机由
 * Stage(kAfterBuiltinFusionPass) 的语义保证，此处沿用 Z 仅为与老规则命名一致。
 */
#ifndef OPS_NORM_INPLACE_ADD_LAYER_NORM_OP_GRAPH_FUSION_PASS_INPLACE_ADD_LAYER_NORM_FUSION_PASS_H_
#define OPS_NORM_INPLACE_ADD_LAYER_NORM_OP_GRAPH_FUSION_PASS_INPLACE_ADD_LAYER_NORM_FUSION_PASS_H_

#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;

class __attribute__((visibility("default"))) ZInplaceAddLayerNormFusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& passContext) override;
};
} // namespace ops

#endif // OPS_NORM_INPLACE_ADD_LAYER_NORM_OP_GRAPH_FUSION_PASS_INPLACE_ADD_LAYER_NORM_FUSION_PASS_H_
