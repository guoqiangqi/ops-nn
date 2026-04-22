/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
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

// Check if the reshape node is fed by pack->gather->shape chain from x2_scale
static bool IsReshapeFromPackGatherShape(const GNode& reshape_node)
{
    // Check if reshape has shape input from pack (input index 1 is shape)
    if (reshape_node.GetInputsSize() < 2) {
        return false;
    }

    // Get the shape input node of reshape (should be pack)
    auto pack_pair = reshape_node.GetInDataNodesAndPortIndexs(1);
    auto pack_node = pack_pair.first;
    AscendString pack_type;
    if (pack_node->GetType(pack_type) != GRAPH_SUCCESS) {
        std::cout << "GetType for pack node failed" << std::endl;
        return false;
    }

    if (pack_type != "Pack") {
        std::cout << "Reshape input is not Pack, type: " << pack_type.GetString() << std::endl;
        return false;
    }

    // Check if pack has gather input
    if (pack_node->GetInputsSize() < 1) {
        return false;
    }

    auto gather_pair = pack_node->GetInDataNodesAndPortIndexs(0);
    auto gather_node = gather_pair.first;
    AscendString gather_type;
    if (gather_node->GetType(gather_type) != GRAPH_SUCCESS) {
        std::cout << "GetType for gather node failed" << std::endl;
        return false;
    }

    if (gather_type != "GatherV2") {
        std::cout << "Pack input is not GatherV2, type: " << gather_type.GetString() << std::endl;
        return false;
    }

    // Check if gather has shape input from x2_scale
    if (gather_node->GetInputsSize() < 1) {
        return false;
    }

    auto shape_pair = gather_node->GetInDataNodesAndPortIndexs(0);
    auto shape_node = shape_pair.first;
    AscendString shape_type;
    if (shape_node->GetType(shape_type) != GRAPH_SUCCESS) {
        std::cout << "GetType for shape node failed" << std::endl;
        return false;
    }

    if (shape_type != "Shape") {
        std::cout << "Gather input is not Shape, type: " << shape_type.GetString() << std::endl;
        return false;
    }

    // Check if shape input is from x2_scale
    if (shape_node->GetInputsSize() < 1) {
        return false;
    }

    auto x2_scale_pair = shape_node->GetInDataNodesAndPortIndexs(0);
    auto x2_scale_source = x2_scale_pair.first;

    // The shape node's input should be x2_scale (we'll verify this later)
    std::cout << "Found Pack->Gather->Shape chain from reshape" << std::endl;
    return true;
}

// Find QuantBatchMatmulV4 nodes that have transpose_x2=false and x2_scale from reshape
static bool FindQuantBmmv4NodesMeetRequirements(const GraphPtr& graph, std::vector<GNode>& target_nodes)
{
    for (auto& node : graph->GetDirectNode()) {
        AscendString node_type;
        if (node.GetType(node_type) != GRAPH_SUCCESS) {
            std::cout << "GetType in FindQuantBmmv4NodesMeetRequirements failed" << std::endl;
            return false;
        }

        if (node_type != "QuantBatchMatmulV4") {
            continue;
        }

        // Check transpose_x2 attribute
        bool transpose_x2 = false;
        if (node.GetAttr("transpose_x2", transpose_x2) != GRAPH_SUCCESS) {
            std::cout << "GetAttr transpose_x2 failed, assume false" << std::endl;
            transpose_x2 = false;
        }

        if (transpose_x2) {
            std::cout << "QuantBatchMatmulV4 already has transpose_x2=true" << std::endl;
            continue;
        }

        // Check if x2 input comes from Transpose
        if (node.GetInputsSize() <= X2_INDEX) {
            continue;
        }

        auto x2_pair = node.GetInDataNodesAndPortIndexs(X2_INDEX);
        auto x2_node = x2_pair.first;
        AscendString x2_type;
        if (x2_node->GetType(x2_type) != GRAPH_SUCCESS) {
            continue;
        }

        if (x2_type != "Transpose") {
            std::cout << "x2 input is not Transpose, type: " << x2_type.GetString() << std::endl;
            continue;
        }

        // Check if x2_scale input comes from Reshape
        if (node.GetInputsSize() <= X2_SCALE_INDEX) {
            continue;
        }

        auto x2_scale_pair = node.GetInDataNodesAndPortIndexs(X2_SCALE_INDEX);
        auto x2_scale_node = x2_scale_pair.first;
        AscendString x2_scale_type;
        if (x2_scale_node->GetType(x2_scale_type) != GRAPH_SUCCESS) {
            continue;
        }

        if (x2_scale_type != "Reshape") {
            std::cout << "x2_scale input is not Reshape, type: " << x2_scale_type.GetString() << std::endl;
            continue;
        }

        // Check if reshape is from pack->gather->shape chain
        if (!IsReshapeFromPackGatherShape(*x2_scale_node)) {
            continue;
        }

        std::cout << "Found QuantBatchMatmulV4 with Pack->Gather->Shape chain" << std::endl;
        target_nodes.emplace_back(node);
    }
    return true;
}

// Call es interface to construct replacement structure
static GraphUniqPtr Replacement(const GNode& quant_bmmv4_node)
{
    std::cout << "Define Replacement for QuantBatchMatmulV4PackGatherFusionPass" << std::endl;

    auto replacement_graph_builder = es::EsGraphBuilder("replacement");

    // Create inputs for QuantBatchMatmulV4 (10 inputs)
    auto x1 = replacement_graph_builder.CreateInput(0);
    auto x2 = replacement_graph_builder.CreateInput(1);
    auto bias = replacement_graph_builder.CreateInput(2);
    auto x1_scale = replacement_graph_builder.CreateInput(3);
    auto x2_scale = replacement_graph_builder.CreateInput(4); // Direct x2_scale input
    auto y_scale = replacement_graph_builder.CreateInput(5);
    auto x1_offset = replacement_graph_builder.CreateInput(6);
    auto x2_offset = replacement_graph_builder.CreateInput(7);
    auto y_offset = replacement_graph_builder.CreateInput(8);
    auto x2_table = replacement_graph_builder.CreateInput(9);

    // Get output dtype from original node
    TensorDesc output_desc;
    if (quant_bmmv4_node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS) {
        std::cout << "GetOutputDesc failed" << std::endl;
        return nullptr;
    }
    int64_t dtype = static_cast<int64_t>(output_desc.GetDataType());

    // Create new QuantBatchMatmulV4 with transpose_x2=true
    // This absorbs the transpose and reshape operations
    auto new_quant_bmmv4 = es::QuantBatchMatmulV4(
        x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, dtype, -1, false,
        true // transpose_x2 = true
    );

    std::vector<es::EsTensorHolder> replace_outputs = {new_quant_bmmv4};
    auto replace_graph = replacement_graph_builder.BuildAndReset(replace_outputs);
    return replace_graph;
}

// Construct subgraph boundary for the nodes to be replaced
static std::unique_ptr<SubgraphBoundary> ConstructSubgraphBoundary(const GNode& quant_bmmv4_node)
{
    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();

    // QuantBatchMatmulV4 has 10 inputs
    // We need to map:
    // - x1 (input 0): directly from original
    // - x2 (input 1): from Transpose's input (x2 original)
    // - bias (input 2): directly from original
    // - x1_scale (input 3): directly from original
    // - x2_scale (input 4): from Shape's input (x2_scale original)
    // - y_scale (input 5): directly from original
    // - x1_offset (input 6): directly from original
    // - x2_offset (input 7): directly from original
    // - y_offset (input 8): directly from original
    // - x2_table (input 9): directly from original

    // Input 0: x1 (direct)
    SubgraphInput input0;
    input0.AddInput({quant_bmmv4_node, 0});
    if (boundary->AddInput(0, std::move(input0)) != SUCCESS) {
        return nullptr;
    }

    // Input 1: x2 (from Transpose's input)
    auto transpose_pair = quant_bmmv4_node.GetInDataNodesAndPortIndexs(X2_INDEX);
    auto transpose_node = transpose_pair.first;
    SubgraphInput input1;
    input1.AddInput(NodeIo{*transpose_node, 0});
    if (boundary->AddInput(1, std::move(input1)) != SUCCESS) {
        return nullptr;
    }

    // Input 2: bias (direct)
    SubgraphInput input2;
    input2.AddInput({quant_bmmv4_node, 2});
    if (boundary->AddInput(2, std::move(input2)) != SUCCESS) {
        return nullptr;
    }

    // Input 3: x1_scale (direct)
    SubgraphInput input3;
    input3.AddInput({quant_bmmv4_node, 3});
    if (boundary->AddInput(3, std::move(input3)) != SUCCESS) {
        return nullptr;
    }

    // Input 4: x2_scale (from Shape's input, which is from x2_scale original)
    auto reshape_pair = quant_bmmv4_node.GetInDataNodesAndPortIndexs(X2_SCALE_INDEX);
    auto reshape_node = reshape_pair.first;
    auto pack_pair2 = reshape_node->GetInDataNodesAndPortIndexs(1); // shape input is at index 1
    auto pack_node2 = pack_pair2.first;
    auto gather_pair2 = pack_node2->GetInDataNodesAndPortIndexs(0);
    auto gather_node2 = gather_pair2.first;
    auto shape_pair2 = gather_node2->GetInDataNodesAndPortIndexs(0);
    auto shape_node2 = shape_pair2.first;
    SubgraphInput input4;
    input4.AddInput(NodeIo{*shape_node2, 0});
    if (boundary->AddInput(4, std::move(input4)) != SUCCESS) {
        return nullptr;
    }

    // Input 5: y_scale (direct)
    SubgraphInput input5;
    input5.AddInput({quant_bmmv4_node, 5});
    if (boundary->AddInput(5, std::move(input5)) != SUCCESS) {
        return nullptr;
    }

    // Input 6: x1_offset (direct)
    SubgraphInput input6;
    input6.AddInput({quant_bmmv4_node, 6});
    if (boundary->AddInput(6, std::move(input6)) != SUCCESS) {
        return nullptr;
    }

    // Input 7: x2_offset (direct)
    SubgraphInput input7;
    input7.AddInput({quant_bmmv4_node, 7});
    if (boundary->AddInput(7, std::move(input7)) != SUCCESS) {
        return nullptr;
    }

    // Input 8: y_offset (direct)
    SubgraphInput input8;
    input8.AddInput({quant_bmmv4_node, 8});
    if (boundary->AddInput(8, std::move(input8)) != SUCCESS) {
        return nullptr;
    }

    // Input 9: x2_table (direct)
    SubgraphInput input9;
    input9.AddInput({quant_bmmv4_node, 9});
    if (boundary->AddInput(9, std::move(input9)) != SUCCESS) {
        return nullptr;
    }

    // Output: from QuantBatchMatmulV4 output 0
    SubgraphOutput subgraph_output({quant_bmmv4_node, 0});
    if (boundary->AddOutput(0, std::move(subgraph_output)) != SUCCESS) {
        return nullptr;
    }

    return boundary;
}

static bool FuseQuantBmmv4PackGather(const GNode& quant_bmmv4_node)
{
    // Construct replacement
    const auto replacement = Replacement(quant_bmmv4_node);
    if (!replacement) {
        std::cout << "Define replacement failed" << std::endl;
        return false;
    }

    // Construct subgraph boundary
    auto boundary = ConstructSubgraphBoundary(quant_bmmv4_node);
    if (boundary == nullptr) {
        std::cout << "ConstructSubgraphBoundary failed, boundary is nullptr" << std::endl;
        return false;
    }

    // Replace
    if (SubgraphRewriter::Replace(*boundary, *replacement) != SUCCESS) {
        std::cout << "Replace failed" << std::endl;
        return false;
    }

    std::cout << "Replacement of QuantBatchMatmulV4PackGatherFusionPass succeeded" << std::endl;
    return true;
}

/*
 * Fusion pattern:
 *
 *                                    x2_scale
 *                                    |    \
 *                                    |     \
 *                                    |     shape
 *                                    |       /
 *                                    |    gather
 *                                    |     /
 *                      x2            |   pack
 *                      |             |   /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 * Description: This pass recognizes the pattern on the left (QuantBatchMatmulV4 with
 * Transpose on x2 and Reshape on x2_scale from Pack->Gather->Shape chain) and fuses
 * these operations by setting transpose_x2=true in QuantBatchMatmulV4.
 */
class QuantBatchMatmulV4PackGatherFusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& pass_context) override
    {
        std::cout << "QuantBatchMatmulV4PackGatherFusionPass" << std::endl;

        // Backup original graph for rollback
        Graph origin_graph = *graph;

        // Find target QuantBatchMatmulV4 nodes
        std::vector<GNode> target_nodes;
        if (!FindQuantBmmv4NodesMeetRequirements(graph, target_nodes)) {
            std::cout << "FindQuantBmmv4NodesMeetRequirements failed" << std::endl;
            *graph = origin_graph;
            return FAILED;
        }

        if (target_nodes.empty()) {
            std::cout << "No target nodes found" << std::endl;
            return SUCCESS;
        }

        // Process each target node
        for (auto& node : target_nodes) {
            if (!FuseQuantBmmv4PackGather(node)) {
                std::cout << "FuseQuantBmmv4PackGather failed" << std::endl;
                *graph = origin_graph;
                return FAILED;
            }
        }

        return SUCCESS;
    }
};

REG_FUSION_PASS(QuantBatchMatmulV4PackGatherFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
