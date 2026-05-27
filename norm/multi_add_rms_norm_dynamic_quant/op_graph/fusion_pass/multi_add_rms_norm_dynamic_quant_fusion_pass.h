/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/**
 * \file multi_add_rms_norm_dynamic_quant_fusion_pass.h
 * \brief quant fusion for multi-add, addrmsnorm
 */

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"

#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_FUSION_PASS_H_
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_FUSION_PASS_H_

using namespace ge;
using namespace fe;
using namespace fusion;

class MultiAddRmsNormDynamicQuantFusionPass : public PatternFusionPass {
protected:
    std::vector<std::unique_ptr<Graph>> PatternGraphs() override;
    bool MeetRequirements(const std::unique_ptr<MatchResult>& match_result) override;
    std::unique_ptr<Graph> Replacement(const std::unique_ptr<MatchResult>& match_result) override;

    // make pattern graphs
    void MakePatternForMultiAddRmsNormDynamicQuant(
        std::vector<UniqueGraphPtr>& pattern_graphs, int p_num_add_nodes, int p_num_smooth, bool p_has_reshape);
    // check requirements
    bool MultiAddRmsNormDynamicQuantFusionPass::IsMaxSubGraph(
        const std::vector<NodeIo>& input_nodes, int64_t& patern_add_num, int64_t& patern_smooth_num);
    std::tuple<int64_t, int64_t> MultiAddRmsNormDynamicQuantFusionPass::GetMatchedNodes(
        const std::vector<NodeIo>& input_nodes, std::vector<NodeIo>& matched_adds, std::vector<NodeIo>& matched_addrns,
        std::vector<NodeIo>& matched_reshapes);
    bool MultiAddRmsNormDynamicQuantFusionPass::IsMaxAdd(
        const std::vector<NodeIo>& input_nodes, std::vector<NodeIo>& matched_adds, int64_t& patern_add_num);
    bool MultiAddRmsNormDynamicQuantFusionPass::IsMaxSmooth(
        const std::vector<NodeIo>& input_nodes, std::vector<NodeIo>& matched_addrns,
        std::vector<NodeIo>& matched_reshapes, int64_t& patern_smooth_num);
    // make replacement
    void MultiAddRmsNormDynamicQuantFusionPass::MakeFusedOutput(
        es::EsGraphBuilder& replace_bdr, es::EsGraphBuilder& dummy_bdr,
        es::MultiAddRmsNormDynamicQuantOutput& marndq_out);
    UniqueGraphPtr MultiAddRmsNormDynamicQuantFusionPass::BuildGraphFromOutputs(
        es::EsGraphBuilder& replace_bdr, es::MultiAddRmsNormDynamicQuantOutput& marndq_out);

    const std::string FUSED_OP_TYPE = "MultiAddRmsNormDynamicQuant";
    const std::string FUSED_RESHAPE_OP_TYPE = "Reshape";
    const std::string ADD_RMS_NORM_SINGLE_DYNAMIC_QUANT = "AddRmsNorm/SingleDynamicQuant";
    const std::string ADD_RMS_NORM_DOUBLE_DYNAMIC_QUANT = "AddRmsNorm/DoubleDynamicQuant";
    const int64_t MAX_ADD_NUM = 4;
    const int64_t MAX_SMOOTH_NUM = 2;
    int64_t add_num = 0;
    int64_t smooth_num = 0;
    bool has_reshape = false;
};

#endif // OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_FUSION_PASS_H_