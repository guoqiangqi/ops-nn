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
 * \file dynamic_quant_update_scatter_v2_fusion_pass.h
 * \brief
 */
#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_DYNAMIC_QUANT_SCATTER_V2_H
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_DYNAMIC_QUANT_SCATTER_V2_H

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"

class DynamicQuantUpdateScatterV2FusionPass : public fe::PatternFusionPass {
protected:
    std::vector<std::unique_ptr<ge::Graph>> PatternGraphs() override;

    bool MeetRequirements(const std::unique_ptr<fusion::MatchResult>& match_result) override;

    std::unique_ptr<ge::Graph> Replacement(const std::unique_ptr<fusion::MatchResult>& match_result) override;
};

#endif // OPS_BUILT_IN_FUSION_PASS_GRAPH_DYNAMIC_QUANT_SCATTER_V2_H
