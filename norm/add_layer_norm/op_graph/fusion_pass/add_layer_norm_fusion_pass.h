/**
* This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <memory>
#include "build/generated_ops/es_all_ops.h"
#include "ge/fusion/pattern_matcher.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"

#ifndef NN_ADD_LAYER_NORM_FUSION_PASS_H
#define NN_ADD_LAYER_NORM_FUSION_PASS_H

using namespace ge;
using namespace fe;
using namespace fusion;

#endif // NN_ADD_LAYER_NORM_FUSION_PASS_H
class AddLayerNormPass : public PatternFusionPass {
protected:

    std::vector<std::unique_ptr<Graph>> PatternGraphs() override;

    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override;

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult> &match_result) override;
};