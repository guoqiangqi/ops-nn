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
 * \file multi_add_rms_norm_dynamic_quant_fusion_pass.cpp
 * \brief quant fusion for addrmsnorm
 *
 * Function: Define fusion AddRmsNorm and dynamicquant pattern;
 * Fusion pattern:
 *                                    ...
 *                     x1_0  x1_1 or Add_1
 *                       \   /                                  (x1: 1-5 list of tensor)
 *        gamma    x2    Add_0  (dynamic, 0-4 Add op)             x1     x2     gamma     s1     s2
 *            \    |    /                                           \     |      /      /       /
 *            AddRmsNorm                              ==>            MultiAddRmsNormDynamicQuant
 *           /     |                                               /     /     |     |     \     \
 *          x  (Reshape)                                  (Reshape) (Reshape)  |  (Reshape) \     \
 *                 |                                           /      /        |     |       \     \
 *              y--+      (s1)   (s2)                        y1      y2        x     y      scale1  scale2
 *                 |     *        *
 *               /   \*          *                        Note: Either all or none Reshape(s) are present.
 *              /  *  \         *
 *       DynamicQuant  (DynamicQuant) (1-2 dynamic DQ)
 *       /         \      /        \
 *     y1       scale1  y2       scale2
 *
 */

#include "multi_add_rms_norm_dynamic_quant_fusion_pass.h"

#include <map>
#include <set>
#include <string>
#include <vector>

#include "ge/ge_utils.h"
#include "common/inc/error_util.h"
#include "build/generated_ops/es_all_ops.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace {

REG_PASS(
    "MultiAddRmsNormDynamicQuantFusionPass", BUILT_IN_GRAPH_PASS, MultiAddRmsNormDynamicQuantFusionPass,
    SINGLE_SCENE_OPEN);
} // namespace

namespace {

const std::string FUSED_OP_TYPE = "MultiAddRmsNormDynamicQuant";
const std::string SOC_ASCEND910B = "Ascend910b";
const std::string SOC_ASCEND910_93 = "Ascend910_93";

using UniqueGraphPtr = std::unique_ptr<Graph>;
const std::string PASS_NAME = "MultiAddRmsNormDynamicQuantFusionPass";

bool IsTargetPlatform()
{
    OPS_LOG_I(PASS_NAME.c_str(), "Begin check platform information");
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, PASS_NAME.c_str(), "Get platform_info failed.");

    const string soc = platform_info.str_info.short_soc_version;
    bool is_platform910b = soc == SOC_ASCEND910B;
    bool is_platform910_93 = soc == SOC_ASCEND910_93;
    OPS_LOG_I(PASS_NAME.c_str(), "Platform short soc: %s", soc.c_str());
    OP_LOGE_IF(
        !is_platform910b && !is_platform910_93, false, PASS_NAME.c_str(),
        "Platform is not support, only work on 910b or 910_93.");
    return true;
}

bool IsAllNodeNotNull(const std::vector<NodeIo>& input_nodes)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Begin check if all node not null.");

    AscendString node_type;
    for (const auto& input_node : input_nodes) {
        input_node.node.GetType(node_type);
        OP_LOGE_IF(
            &input_node.node == nullptr, false, PASS_NAME.c_str(), "node %s can't be null.", node_type.GetString());
    }
    OPS_LOG_I(PASS_NAME.c_str(), "All nodes not null.");
    return true;
}

bool IsMaxAdd(const std::vector<NodeIo>& input_nodes)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Check IsMaxAdd for specify subgraph.");
    std::vector<NodeIo> matched_adds;
    for (const auto& input_node : input_nodes) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);
        if (node_type == "Add") {
            matched_adds.push_back(input_node);
        }
    }
    for (const auto& input_node : matched_adds) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);

        auto prev_second_node = input_node.node.GetInDataNodesAndPortIndexs(1);
        AscendString prev_node_name;
        prev_second_node.first->GetType(prev_node_name);
        if (node_type == "Add") {
            return false;
        }
    }
    return true;
}

bool IsMaxSmooth(const std::vector<NodeIo>& input_nodes)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Check IsMaxSmooth for specify subgraph.");
    int64_t smooth_cnt = 0;
    for (const auto& input_node : input_nodes) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);
        if (node_type == "DynamicQuant") {
            smooth_cnt++;
        }
    }
    return true;
}

Status InferShape(UniqueGraphPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

// void GetInputShapeAndDtype(
//     std::vector<Shape>& input_shapes, std::vector<DataType>& input_dtypes, const std::vector<NodeIo>& input_nodes)
// {
//     OPS_LOG_I(PASS_NAME.c_str(), "Begin get input_shape and input_dtype.");
//     for (const auto& input_node : input_nodes) {
//         AscendString node_type;
//         input_node.node.GetType(node_type);
//         TensorDesc tensor_desc;
//         input_node.node.GetInputDesc(input_node.index, tensor_desc);
//         if (node_type == "DynamicQuantV2") {
//             input_shapes[0] = tensor_desc.GetShape();
//             input_dtypes[0] = tensor_desc.GetDataType();
//         } else if (node_type == "Scatter") {
//             auto prev_second_node = input_node.node.GetInDataNodesAndPortIndexs(1);
//             AscendString prev_node_name;
//             prev_second_node.first->GetType(prev_node_name);
//             if (prev_node_name == "Reshape") {
//                 if (input_node.index == 1) {
//                     input_shapes[1] = tensor_desc.GetShape();
//                     input_dtypes[1] = tensor_desc.GetDataType();
//                 } else if (input_node.index == 0) {
//                     input_shapes[2] = tensor_desc.GetShape();
//                     input_dtypes[2] = tensor_desc.GetDataType();
//                 }
//             } else if (prev_node_name == "DynamicQuantV2") {
//                 if (input_node.index == 0) {
//                     input_shapes[3] = tensor_desc.GetShape();
//                     input_dtypes[3] = tensor_desc.GetDataType();
//                 }
//             } else if (prev_node_name == "Neg") {
//                 if (input_node.index == 0) {
//                     input_shapes[4] = tensor_desc.GetShape();
//                     input_dtypes[4] = tensor_desc.GetDataType();
//                 }
//             }
//         }
//     }
// }

// void GetOutputDtype(
//     std::vector<DataType>& output_dtypes, const std::vector<NodeIo>& input_nodes,
//     const std::vector<NodeIo>& output_nodes)
// {
//     OPS_LOG_I(PASS_NAME.c_str(), "Begin get output_dtype.");
//     for (const auto& input_node : input_nodes) {
//         AscendString node_type;
//         input_node.node.GetType(node_type);
//         TensorDesc tensor_desc;
//         input_node.node.GetOutputDesc(input_node.index, tensor_desc);
//         if (node_type == "DynamicQuantV2") {
//             if (input_node.index == 0) {
//                 output_dtypes[0] = tensor_desc.GetDataType();
//                 break;
//             }
//         }
//     }
//     for (const auto& output_node : output_nodes) {
//         AscendString node_type;
//         output_node.node.GetType(node_type);
//         TensorDesc tensor_desc;
//         output_node.node.GetOutputDesc(output_node.index, tensor_desc);
//         if (node_type == "Reshape") {
//             auto prev_second_node = output_node.node.GetInDataNodesAndPortIndexs(1);
//             AscendString prev_node_name;
//             prev_second_node.first->GetType(prev_node_name);
//             if (prev_node_name == "Bitcast") {
//                 output_dtypes[1] = tensor_desc.GetDataType();
//             }
//         }
//     }
// }

} // namespace

void MultiAddRmsNormDynamicQuantFusionPass::MakePatternForMultiAddRmsNormDynamicQuant(
    std::vector<UniqueGraphPtr>& pattern_graphs, int64_t p_num_add_nodes, int64_t p_num_smooth, bool p_has_reshape)
{
    auto graph_bdr = es::EsGraphBuilder(
        "patternForMulti%dAddRmsNorm%dDynamicQuant%sReshape", p_num_add_nodes, p_num_smooth,
        p_has_reshape ? "Has" : "No");
    auto dummy_bdr = es::EsGraphBuilder("dummy");

    auto x1_0 = graph_bdr.CreateInput(0);
    auto x1_1 = p_num_add_nodes > 0 ? graph_bdr.CreateInput(1) : dummy_bdr.CreateInput(0);
    auto x1_2 = p_num_add_nodes > 1 ? graph_bdr.CreateInput(2) : dummy_bdr.CreateInput(1);
    auto x1_3 = p_num_add_nodes > 2 ? graph_bdr.CreateInput(3) : dummy_bdr.CreateInput(2);
    auto x1_4 = p_num_add_nodes > 3 ? graph_bdr.CreateInput(4) : dummy_bdr.CreateInput(3);
    auto x2 = graph_bdr.CreateInput(1 + p_num_add_nodes);
    auto gamma = graph_bdr.CreateInput(2 + p_num_add_nodes);

    auto smooth1 = p_num_smooth > 0 ? graph_bdr.CreateInput(3 + p_num_add_nodes) : dummy_bdr.CreateInput(4);
    auto smooth2 = p_num_smooth > 1 ? graph_bdr.CreateInput(4 + p_num_add_nodes) : dummy_bdr.CreateInput(5);

    es::EsTensorHolder x1;
    if (p_num_add_nodes == 0) {
        x1 = p_num_add_nodes;
    } else if (p_num_add_nodes == 1) {
        x1 = es::Add(x1_0, x1_1);
    } else if (p_num_add_nodes == 2) {
        auto x1_add1 = es::Add(x1_0, x1_1);
        x1 = es::Add(x1_add1, x1_2);
    } else if (p_num_add_nodes == 3) {
        auto x1_add1 = es::Add(x1_0, x1_1);
        auto x1_add2 = es::Add(x1_add1, x1_2);
        x1 = es::Add(x1_add2, x1_3);
    } else { // this case: p_num_add_nodes = 4
        auto x1_add1 = es::Add(x1_0, x1_1);
        auto x1_add2 = es::Add(x1_add1, x1_2);
        auto x1_add3 = es::Add(x1_add2, x1_3);
        x1 = es::Add(x1_add3, x1_4);
    }

    auto [x, y] = es::AddRmsNorm(x1, x2, gamma)

        auto y_reshape = p_has_reshape ? es::ReShape(y, es::Const(graph_bdr)) : y;

    auto [y1, scale1] = p_num_smooth == 0 ? es::DynamicQuant(y_reshape) : es::DynamicQuant(y_reshape, smooth1);
    auto [y2, scale2] = p_num_smooth == 2 ? es::DynamicQuant(y_reshape, smooth2) : [ y1, scale1 ];
    auto graph =
        p_num_smooth == 2 ? graph_bdr.Build({y1, y2, x, y, scale1, scale2}) : graph_bdr.Build({y1, x, y, scale1});
    pattern_graphs.emplace_back(std::move(graph));
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsMaxSubGraph(
    const std::vector<NodeIo>& input_nodes, int64_t& patern_add_num, int64_t& patern_smooth_num)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Check IsMaxSubGraph for specify subgraph.");
    std::vector<NodeIo> matched_adds;
    std::vector<NodeIo> matched_addrns;
    std::vector<NodeIo> matched_reshapes;

    [ patern_add_num, patern_smooth_num ] =
        GetMatchedNodes(input_nodes, matched_adds, matched_addrns, matched_reshapes);

    if (this->add_num > patern_add_num || !IsMaxAdd(input_nodes, matched_adds, patern_add_num)) {
        OP_LOGW_IF(true, PASS_NAME.c_str(), "Check IsMaxAdd failed.");
        return false;
    }
    if (this->smooth_num > patern_smooth_num ||
        !IsMaxSmooth(input_nodes, matched_addrns, matched_reshapes, patern_smooth_num)) {
        OP_LOGW_IF(true, PASS_NAME.c_str(), "Check IsMaxSmooth failed.");
        return false;
    }

    this->has_reshape = matched_reshapes.size() > 0;
    return true;
}

std::tuple<int64_t, int64_t> MultiAddRmsNormDynamicQuantFusionPass::GetMatchedNodes(
    const std::vector<NodeIo>& input_nodes, std::vector<NodeIo>& matched_adds, std::vector<NodeIo>& matched_addrns,
    std::vector<NodeIo>& matched_reshapes)
{
    OPS_LOG_I(PASS_NAME.c_str(), "GetMatchedNodes for specify subgraph.");
    int64_t p_add_num = 0;
    int64_t p_smooth_num = 0;
    for (const auto& input_node : input_nodes) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);
        if (node_type == "Add") {
            p_add_num++;
            matched_adds.emplace_back(std::move(input_node));
        }
        if (node_type == "AddRmsNorm") {
            matched_addrns.emplace_back(std::move(input_node));
        }
        if (node_type == "DynamicQuant") {
            p_smooth_num++;
            // find preceding node
            auto prev_node = input_node.node.GetInDataNodesAndPortIndexs(0);
            AscendString prev_node_name;
            prev_node.first->GetType(prev_node_name);
            if (prev_node_name == "Reshape") {
                matched_reshapes.emplace_back(std::move(prev_node));
            }
        }
    }
    return std::make_tuple(p_add_num, p_smooth_num);
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsMaxAdd(
    const std::vector<NodeIo>& input_nodes, std::vector<NodeIo>& matched_adds, int64_t& patern_add_num)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Check IsMaxAdd for specify subgraph.");
    std::vector<NodeIo> matched_adds;
    for (const auto& input_node : input_nodes) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);
        if (node_type == "Add") {
            matched_adds.emplace_back(std::move(input_node));
        }
    }
    for (const auto& input_node : matched_adds) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);

        auto prev_second_node = input_node.node.GetInDataNodesAndPortIndexs(1);
        AscendString prev_node_name;
        prev_second_node.first->GetType(prev_node_name);
        if (node_type == "Add") {
            return false;
        }
    }
    return true;
}

bool MultiAddRmsNormDynamicQuantFusionPass::IsMaxSmooth(
    const std::vector<NodeIo>& input_nodes, std::vector<NodeIo>& matched_addrns, std::vector<NodeIo>& matched_reshapes,
    int64_t& patern_smooth_num)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Check IsMaxSmooth for specify subgraph.");
    int64_t smooth_cnt = 0;
    for (const auto& input_node : input_nodes) {
        AscendString node_type;
        input_node.node.GetType(node_type);
        TensorDesc tensor_desc;
        input_node.node.GetInputDesc(input_node.index, tensor_desc);
        if (node_type == "DynamicQuant") {
            smooth_cnt++;
            // find preceding node
            auto prev_second_node = input_node.node.GetInDataNodesAndPortIndexs(1);
            AscendString prev_node_name;
            prev_second_node.first->GetType(prev_node_name);
            if (prev_node_name == "AddRmsNorm") {
                return false;
            }
        }
    }
    patern_smooth_num = smooth_cnt;

    if (smooth_cnt < 2) { // if matched single DQ and has external DQ following AddRmsNorm or Reshape, return false
        x
    }

    return true;
}

void MultiAddRmsNormDynamicQuantFusionPass::MakeFusedOutput(
    es::EsGraphBuilder& replace_bdr, es::EsGraphBuilder& dummy_bdr, es::MultiAddRmsNormDynamicQuantOutput& marndq_out)
{
    auto r_x1_0 = replace_bdr.CreateInput(0);
    auto r_x1_1 = this->add_num > 0 ? replace_bdr.CreateInput(1) : dummy_bdr.CreateInput(0);
    auto r_x1_2 = this->add_num > 1 ? replace_bdr.CreateInput(2) : dummy_bdr.CreateInput(1);
    auto r_x1_3 = this->add_num > 2 ? replace_bdr.CreateInput(3) : dummy_bdr.CreateInput(2);
    auto r_x1_4 = this->add_num > 3 ? replace_bdr.CreateInput(4) : dummy_bdr.CreateInput(3);
    auto r_x2 = replace_bdr.CreateInput(1 + this->add_num);
    auto r_gamma = replace_bdr.CreateInput(2 + this->add_num);
    auto r_s1 = this->smooth_num > 0 ? replace_bdr.CreateInput(3 + this->add_num) : dummy_bdr.CreateInput(4);
    auto r_s2 = this->smooth_num > 1 ? replace_bdr.CreateInput(4 + this->add_num) : dummy_bdr.CreateInput(5);

    if (this->smooth_num == 0) {
        if (this->add_num == 0) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x2, r_gamma);
        } else if (this->add_num == 1) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x2, r_gamma);
        } else if (this->add_num == 2) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x2, r_gamma);
        } else if (this->add_num == 3) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x1_3, r_x2, r_gamma);
        } else { // this case: this->add_num = 4
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x1_3, r_x1_4, r_x2, r_gamma);
        }
    } else if (this->smooth_num == 1) {
        if (this->add_num == 0) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x2, r_gamma, r_s1);
        } else if (this->add_num == 1) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x2, r_gamma, r_s1);
        } else if (this->add_num == 2) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x2, r_gamma, r_s1);
        } else if (this->add_num == 3) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x1_3, r_x2, r_gamma, r_s1);
        } else { // this case: this->add_num = 4
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x1_3, r_x1_4, r_x2, r_gamma, r_s1);
        }
    } else { // this case: smooth_num = 2
        if (this->add_num == 0) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x2, r_gamma, r_s1, r_s2);
        } else if (this->add_num == 1) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x2, r_gamma, r_s1, r_s2);
        } else if (this->add_num == 2) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x2, r_gamma, r_s1, r_s2);
        } else if (this->add_num == 3) {
            marndq_out = es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x1_3, r_x2, r_gamma, r_s1, r_s2);
        } else { // this case: this->add_num = 4
            marndq_out =
                es::MultiAddRmsNormDynamicQuant(r_x1_0, r_x1_1, r_x1_2, r_x1_3, r_x1_4, r_x2, r_gamma, r_s1, r_s2);
        }
    }
}

UniqueGraphPtr MultiAddRmsNormDynamicQuantFusionPass::BuildGraphFromOutputs(
    es::EsGraphBuilder& replace_bdr, es::MultiAddRmsNormDynamicQuantOutput& marndq_out)
{
    std::vector<es::EsTensorHolder> replace_outputs;
    if (this->has_reshape) {
        auto const0 = es::Const(replace_bdr);
        auto const1 = es::Const(replace_bdr);
        auto const2 = es::Const(replace_bdr);
        replace_outputs.emplace_back(es::Reshape(marndq_out.y1, const0));
        replace_outputs.emplace_back(es::Reshape(marndq_out.y2, const0));
        replace_outputs.emplace_back(marndq_out.x);
        replace_outputs.emplace_back(es::Reshape(marndq_out.y, const1));
        replace_outputs.emplace_back(es::Reshape(marndq_out.scale1, const2));
        replace_outputs.emplace_back(es::Reshape(marndq_out.scale2, const2));
    } else {
        replace_outputs.emplace_back(marndq_out.y1);
        replace_outputs.emplace_back(marndq_out.y2);
        replace_outputs.emplace_back(marndq_out.x);
        replace_outputs.emplace_back(marndq_out.y);
        replace_outputs.emplace_back(marndq_out.scale1);
        replace_outputs.emplace_back(marndq_out.scale2);
    }
    if (this->smooth_num != 2) { // 单 DQ 模式不构图 s2、scale2
        replace_outputs.erase(1);
        replace_outputs.erase(4);
    }

    UniqueGraphPtr replace_graph = replace_bdr.Build(replace_outputs);
    return std::move(replace_graph);
}

std::vector<UniqueGraphPtr> MultiAddRmsNormDynamicQuantFusionPass::PatternGraphs()
{
    OPS_LOG_I(PASS_NAME.c_str(), "Define pattern for MultiAddRmsNormDynamicQuantFusionPass");
    std::vector<UniqueGraphPtr> pattern_graphs;

    for (int64_t p_num_smooth = this->MAX_SMOOTH_NUM; p_num_smooth >= 0; p_num_smooth--) {
        for (int64_t p_num_add_nodes = this->MAX_ADD_NUM; p_num_add_nodes >= 0; p_num_add_nodes--) {
            MakePatternForMultiAddRmsNormDynamicQuant(pattern_graphs, p_num_add_nodes, p_num_smooth, true);
            MakePatternForMultiAddRmsNormDynamicQuant(pattern_graphs, p_num_add_nodes, p_num_smooth, false);
        }
    }

    return pattern_graphs;
}

bool MultiAddRmsNormDynamicQuantFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_I(PASS_NAME.c_str(), "Enter MeetRequirements");
    if (!IsTargetPlatform()) {
        OPS_LOG_I(PASS_NAME.c_str(), "CheckPlatform Fail");
        return false;
    }

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    std::vector<SubgraphOutput> subgraph_outputs;
    match_result->ToSubgraphBoundary()->GetAllOutputs(subgraph_outputs);

    std::vector<NodeIo> input_nodes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto boundary_node = subgraph_input.GetAllInputs().at(0);
        input_nodes.emplace_back(boundary_node);
    }

    std::vector<NodeIo> output_nodes;
    for (const auto& subgraph_output : subgraph_outputs) {
        auto boundary_node = subgraph_output.GetAllOutputs().at(0);
        output_nodes.emplace_back(boundary_node);
    }

    if (!IsAllNodeNotNull(input_nodes)) {
        OPS_LOG_I(PASS_NAME.c_str(), "Check All NodeNotNull Fail");
        return false;
    }
    // check if num of Add notes properly matched
    int64_t patern_add_num = 0;
    int64_t patern_smooth_num = 0;
    if (!IsMaxSubGraph(input_nodes, patern_add_num, patern_smooth_num)) {
        OPS_LOG_I(PASS_NAME.c_str(), "Check IsMaxSubGraph Fail");
        return false;
    }

    bool is_output_inproper = InferShape(matched_subgraph, subgraph_inputs) != SUCCESS;
    if (is_output_inproper) {
        OP_LOGW_IF(is_output_inproper, PASS_NAME.c_str(), "Infershape for replacement failed.");
        return false;
    }

    this->add_num = patern_add_num;
    this->smooth_num = patern_smooth_num;
    return true;
}

UniqueGraphPtr MultiAddRmsNormDynamicQuantFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    auto replace_bdr = es::EsGraphBuilder("replacement");
    auto dummy_bdr = es::EsGraphBuilder("dummy");

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    es::MultiAddRmsNormDynamicQuantOutput marndq_out;

    MakeFusedOutput(replace_bdr, dummy_bdr, marndq_out);

    UniqueGraphPtr replace_graph = BuildReplaceOutputs(replace_bdr, marndq_out);

    OP_LOGW_IF(
        InferShape(replace_graph, subgraph_inputs) != SUCCESS, PASS_NAME.c_str(), "Infershape for replacement failed.");
    return std::move(replace_graph);
}
REG_FUSION_PASS(MultiAddRmsNormDynamicQuantFusionPass).Stage(CustomPassStage::kAfterInferShape);