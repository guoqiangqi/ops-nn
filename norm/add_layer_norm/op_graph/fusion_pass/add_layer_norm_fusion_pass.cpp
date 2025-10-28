/**
* This program is free software, you can redistribute it and/or modify.
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include "ge/fusion/pass/pattern_fusion_pass.h"

using namespace ge::fusion;
class AddLayerNormFusionPass : public PatternFusionPass {
protected:
    std::vector<GraphUniqPtr> PatternGraphs() override
    {
        return std::vector<GraphUniqPtr>();
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override
    {
        return PatternFusionPass::MeetRequirements(match_result);
    }
    ge::fusion::GraphUniqPtr Replacement(const std::unique_ptr<MatchResult>& match_result) override
    {
        return ge::fusion::GraphUniqPtr();
    }
};