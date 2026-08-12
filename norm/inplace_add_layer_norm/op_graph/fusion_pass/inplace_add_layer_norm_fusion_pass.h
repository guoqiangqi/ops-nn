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
 * \brief AddLayerNorm --> InplaceAddLayerNorm (es API rewrite, PatternFusionPassV2)
 *
 * 版本兼容说明（对应 fusion-pass-compat 的 D3 场景）：
 *   本 pass 继承 PatternFusionPassV2（9.1.0 新增），继承需要完整类定义生成 vtable，
 *   无法用弱符号规避，因此整个类声明必须由编译宏保护；旧版本 compiler 包编译时整块不参与编译。
 *   运行时兼容采用「整体静默」：低版本 GE 上注册到其不调度的 stage，Run() 不会被调用；
 *   低版本上该融合由 老框架 FE 规则兜底。
 */
#ifndef OPS_NORM_INPLACE_ADD_LAYER_NORM_OP_GRAPH_FUSION_PASS_INPLACE_ADD_LAYER_NORM_FUSION_PASS_H_
#define OPS_NORM_INPLACE_ADD_LAYER_NORM_OP_GRAPH_FUSION_PASS_INPLACE_ADD_LAYER_NORM_FUSION_PASS_H_

#if GE_COMPILER_VERSION_NUM >= 90100000

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

class __attribute__((visibility("default"))) ZInplaceAddLayerNormFusionPass : public PatternFusionPassV2 {
protected:
    std::vector<PatternUniqPtr> Patterns() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result, CustomPassContext& pass_context) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result,
                                       CustomPassContext& pass_context) override;
};
} // namespace ops

#endif // GE_COMPILER_VERSION_NUM >= 90100000

#endif // OPS_NORM_INPLACE_ADD_LAYER_NORM_OP_GRAPH_FUSION_PASS_INPLACE_ADD_LAYER_NORM_FUSION_PASS_H_
