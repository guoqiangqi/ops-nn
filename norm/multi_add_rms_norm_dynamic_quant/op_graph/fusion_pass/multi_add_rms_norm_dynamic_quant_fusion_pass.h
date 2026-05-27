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

#ifndef OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_FUSION_PASS_H_
#define OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_FUSION_PASS_H_

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"

class MultiAddRmsNormDynamicQuantFusionPass : public fe::PatternFusionPass {
protected:
    std::vector<std::unique_ptr<ge::Graph>> PatternGraphs() override;
    bool MeetRequirements(const std::unique_ptr<fusion::MatchResult>& match_result) override;
    std::unique_ptr<ge::Graph> Replacement(const std::unique_ptr<fusion::MatchResult>& match_result) override;

    // make pattern graphs
    void MakePatternForMultiAddRmsNormDynamicQuant(
        std::vector<UniqueGraphPtr>& pattern_graphs, int64_t p_num_add_nodes, int64_t p_num_smooth, bool p_has_reshape);
    // check requirements
    bool IsMaxSubGraph(
        const std::vector<fusion::NodeIo>& input_nodes, int64_t& patern_add_num, int64_t& patern_smooth_num);
    std::tuple<int64_t, int64_t> GetMatchedNodes(
        const std::vector<fusion::NodeIo>& input_nodes, std::vector<fusion::NodeIo>& matched_adds,
        std::vector<fusion::NodeIo>& matched_addrns, std::vector<fusion::NodeIo>& matched_reshapes);
    bool IsMaxAdd(const std::vector<fusion::NodeIo>& input_nodes, int64_t& patern_add_num);
    bool IsMaxSmooth(const std::vector<fusion::NodeIo>& input_nodes, int64_t& patern_smooth_num);
    // make replacement
    void MakeFusedOutput(
        es::EsGraphBuilder& replace_bdr, es::EsGraphBuilder& dummy_bdr,
        es::MultiAddRmsNormDynamicQuantOutput& marndq_out);
    UniqueGraphPtr BuildGraphFromOutputs(
        es::EsGraphBuilder& replace_bdr, es::MultiAddRmsNormDynamicQuantOutput& marndq_out);

    const std::string FUSED_OP_TYPE = "MultiAddRmsNormDynamicQuant";
    const std::string FUSED_RESHAPE_OP_TYPE = "Reshape";
    const int64_t MAX_ADD_NUM = 4;
    const int64_t MAX_SMOOTH_NUM = 2;
    int64_t add_num = 0;
    int64_t smooth_num = 0;
    bool has_reshape = false;
};

#endif // OPS_BUILT_IN_FUSION_PASS_GRAPH_FUSION_AI_CORE_MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_FUSION_PASS_H_
