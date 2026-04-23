/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <algorithm>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/graph_rewriter.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"

using namespace ge;
using namespace fusion;

namespace ops {

const std::string kPassName = "QuantBatchMatmulV4PackGatherFusionPass";

static const int X1_INDEX = 0;
static const int X2_INDEX = 1;
static const int X2_SCALE_INDEX = 4;

static bool IsReshapeFromPackGatherShape(const GNode& reshape_node)
{
    if (reshape_node.GetInputsSize() < 2) {
        return false;
    }

    auto pack_pair = reshape_node.GetInDataNodesAndPortIndexs(1);
    auto pack_node = pack_pair.first;
    AscendString pack_type;
    if (pack_node->GetType(pack_type) != GRAPH_SUCCESS) {
        return false;
    }

    if (pack_type != "Pack") {
        return false;
    }

    if (pack_node->GetInputsSize() < 1) {
        return false;
    }

    // 遍历Pack的所有输入，找到Gather节点（可能不在index 0）
    GNodePtr gather_node = nullptr;
    for (size_t i = 0; i < pack_node->GetInputsSize(); ++i) {
        auto input_pair = pack_node->GetInDataNodesAndPortIndexs(i);
        auto input_node = input_pair.first;
        if (input_node == nullptr) {
            continue;
        }
        AscendString input_type;
        if (input_node->GetType(input_type) != GRAPH_SUCCESS) {
            continue;
        }
        if (input_type == "Gather") {
            gather_node = input_node;
            break;
        }
    }

    if (gather_node == nullptr) {
        return false;
    }

    if (gather_node->GetInputsSize() < 1) {
        return false;
    }

    auto shape_pair = gather_node->GetInDataNodesAndPortIndexs(0);
    auto shape_node = shape_pair.first;
    AscendString shape_type;
    if (shape_node->GetType(shape_type) != GRAPH_SUCCESS) {
        return false;
    }

    if (shape_type != "Shape") {
        return false;
    }

    if (shape_node->GetInputsSize() < 1) {
        return false;
    }

    return true;
}

static bool FindQuantBmmv4NodesMeetRequirements(const GraphPtr& graph, std::vector<GNode>& target_nodes)
{
    for (auto& node : graph->GetDirectNode()) {
        AscendString node_type;
        if (node.GetType(node_type) != GRAPH_SUCCESS) {
            return false;
        }

        if (node_type != "QuantBatchMatmulV4") {
            continue;
        }

        bool transpose_x2 = false;
        if (node.GetAttr("transpose_x2", transpose_x2) != GRAPH_SUCCESS) {
            transpose_x2 = false;
        }

        if (transpose_x2) {
            continue;
        }

        auto x2_pair = node.GetInDataNodesAndPortIndexs(X2_INDEX);
        auto x2_node = x2_pair.first;
        if (x2_node == nullptr) {
            continue;
        }

        AscendString x2_type;
        if (x2_node->GetType(x2_type) != GRAPH_SUCCESS) {
            continue;
        }

        if (x2_type != "Transpose") {
            continue;
        }

        auto x2_scale_pair = node.GetInDataNodesAndPortIndexs(X2_SCALE_INDEX);
        auto x2_scale_node = x2_scale_pair.first;
        if (x2_scale_node == nullptr) {
            continue;
        }

        AscendString x2_scale_type;
        if (x2_scale_node->GetType(x2_scale_type) != GRAPH_SUCCESS) {
            continue;
        }

        if (x2_scale_type != "Reshape") {
            continue;
        }

        if (!IsReshapeFromPackGatherShape(*x2_scale_node)) {
            continue;
        }

        target_nodes.emplace_back(node);
    }
    return true;
}

static GraphUniqPtr Replacement(const GNode& quant_bmmv4_node)
{
    auto replacement_graph_builder = es::EsGraphBuilder("replacement");

    size_t new_input_idx = 0;

    auto x1 = replacement_graph_builder.CreateInput(new_input_idx++);
    auto x2 = replacement_graph_builder.CreateInput(new_input_idx++);

    auto y_scale_pair = quant_bmmv4_node.GetInDataNodesAndPortIndexs(5);
    auto y_scale =
        (y_scale_pair.first != nullptr) ? replacement_graph_builder.CreateInput(new_input_idx++) : es::EsTensorHolder();

    auto x2_scale = replacement_graph_builder.CreateInput(new_input_idx++);

    TensorDesc output_desc;
    if (quant_bmmv4_node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS) {
        return nullptr;
    }
    int64_t dtype = static_cast<int64_t>(output_desc.GetDataType());

    auto new_quant_bmmv4 = es::QuantBatchMatmulV4(
        x1, x2, nullptr, nullptr, x2_scale, y_scale, nullptr, nullptr, nullptr, nullptr, dtype, -1, false, true);

    std::vector<es::EsTensorHolder> replace_outputs = {new_quant_bmmv4};
    auto replace_graph = replacement_graph_builder.BuildAndReset(replace_outputs);
    return replace_graph;
}

static std::unique_ptr<SubgraphBoundary> ConstructSubgraphBoundary(const GNode& quant_bmmv4_node)
{
    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();

    SubgraphInput input0;
    input0.AddInput({quant_bmmv4_node, 0});
    if (boundary->AddInput(0, std::move(input0)) != SUCCESS) {
        return nullptr;
    }

    auto transpose_pair = quant_bmmv4_node.GetInDataNodesAndPortIndexs(X2_INDEX);
    auto transpose_node = transpose_pair.first;
    if (transpose_node == nullptr) {
        return nullptr;
    }
    SubgraphInput input1;
    input1.AddInput(NodeIo{*transpose_node, 0});
    if (boundary->AddInput(1, std::move(input1)) != SUCCESS) {
        return nullptr;
    }

    auto y_scale_pair = quant_bmmv4_node.GetInDataNodesAndPortIndexs(5);
    if (y_scale_pair.first != nullptr) {
        SubgraphInput input2;
        input2.AddInput({quant_bmmv4_node, 5});
        if (boundary->AddInput(2, std::move(input2)) != SUCCESS) {
            return nullptr;
        }
    }

    auto reshape_pair = quant_bmmv4_node.GetInDataNodesAndPortIndexs(X2_SCALE_INDEX);
    auto reshape_node = reshape_pair.first;
    if (reshape_node == nullptr) {
        return nullptr;
    }
    auto pack_pair2 = reshape_node->GetInDataNodesAndPortIndexs(1);
    auto pack_node2 = pack_pair2.first;
    if (pack_node2 == nullptr) {
        return nullptr;
    }

    // 遍历Pack的所有输入，找到Gather节点（可能不在index 0）
    GNodePtr gather_node2 = nullptr;
    for (size_t i = 0; i < pack_node2->GetInputsSize(); ++i) {
        auto input_pair = pack_node2->GetInDataNodesAndPortIndexs(i);
        auto input_node = input_pair.first;
        if (input_node == nullptr) {
            continue;
        }
        AscendString input_type;
        if (input_node->GetType(input_type) != GRAPH_SUCCESS) {
            continue;
        }
        if (input_type == "Gather") {
            gather_node2 = input_node;
            break;
        }
    }

    if (gather_node2 == nullptr) {
        return nullptr;
    }
    auto shape_pair2 = gather_node2->GetInDataNodesAndPortIndexs(0);
    auto shape_node2 = shape_pair2.first;
    if (shape_node2 == nullptr) {
        return nullptr;
    }
    SubgraphInput input3;
    input3.AddInput(NodeIo{*shape_node2, 0});
    if (boundary->AddInput(3, std::move(input3)) != SUCCESS) {
        return nullptr;
    }

    SubgraphOutput subgraph_output({quant_bmmv4_node, 0});
    if (boundary->AddOutput(0, std::move(subgraph_output)) != SUCCESS) {
        return nullptr;
    }

    return boundary;
}

static bool FuseQuantBmmv4PackGather(const GNode& quant_bmmv4_node)
{
    const auto replacement = Replacement(quant_bmmv4_node);
    if (!replacement) {
        return false;
    }

    auto boundary = ConstructSubgraphBoundary(quant_bmmv4_node);
    if (boundary == nullptr) {
        return false;
    }

    if (SubgraphRewriter::Replace(*boundary, *replacement) != SUCCESS) {
        return false;
    }

    return true;
}

class QuantBatchMatmulV4PackGatherFusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& pass_context) override
    {
        Graph origin_graph = *graph;

        std::vector<GNode> target_nodes;
        if (!FindQuantBmmv4NodesMeetRequirements(graph, target_nodes)) {
            *graph = origin_graph;
            return FAILED;
        }

        if (target_nodes.empty()) {
            return SUCCESS;
        }

        for (auto& node : target_nodes) {
            if (!FuseQuantBmmv4PackGather(node)) {
                *graph = origin_graph;
                return FAILED;
            }
        }

        return SUCCESS;
    }
};

REG_FUSION_PASS(QuantBatchMatmulV4PackGatherFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops