//
// Created by s00937318 on 2025/10/28.
//
#include <iostream>
#include <memory>
#include "build/generated_ops/es_all_ops.h"
#include "ge/fusion/pattern_matcher.h"
#include "ge/ge_utils.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "../../../../common/inc/error_util.h"
//#include "ge_common/ge_api_error_codes.h"
#include "platform/platform_info.h"
#include "op_common/op_host/util/shape_util.h"
#include "ge/es_graph_builder.h"

#ifndef NN_ADD_LAYER_NORM_FUSION_PASS_H
#define NN_ADD_LAYER_NORM_FUSION_PASS_H

using namespace ge;
using namespace fe;
using namespace fusion;

#endif // NN_ADD_LAYER_NORM_FUSION_PASS_H
class AddLayerNormPass : public PatternFusionPass {
protected:

    //void MakePatternForLayernorm(std::vector<std::unique_ptr<Graph>>& pattern_graphs) {}

    std::vector<std::unique_ptr<Graph>> PatternGraphs() override {}

    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {}

    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult> &match_result) override {}
};