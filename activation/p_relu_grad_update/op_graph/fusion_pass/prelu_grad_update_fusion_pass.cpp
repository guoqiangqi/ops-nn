/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/inc/error_util.h"
#include "prelu_grad_update_fusion_pass.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "compliant_node_builder.h"

using namespace ge;
using namespace fe;
using namespace fusion;
using namespace es;

/**
 * @brief Define fusion PReluGradUpdate pattern
 * @details Split PReluGrad into PReluGradUpdate and PReluGradReduce
 *                  dy, x, weight                dy, x, weight
 *                    |       |                     |       |
 *                  PReluGrad        ==>      PReluGradUpdate
 *                   /    \                           /    \
 *                 dx     da                      dx    update
 *                                                  |
 *                                            PReluGradReduce
 *                                                  |
 *                                                 da
 */

namespace ops {

static const std::string PASS_NAME = "PReluGradUpdateFusionPass";
const int64_t CAPTURE_TENSOR_IDX_PRELU_GRAD = 0l;

std::vector<PatternUniqPtr> PReluGradUpdateFusionPass::Patterns()
{
    OPS_LOG_D(PASS_NAME.c_str(), "Enter Patterns for PReluGradUpdateFusionPass");
    std::vector<PatternUniqPtr> pattern_graphs;
    auto graph_builder = es::EsGraphBuilder(PASS_NAME.c_str());

    auto dy = graph_builder.CreateInput(0);
    auto x = graph_builder.CreateInput(1);
    auto weight = graph_builder.CreateInput(2);

    auto prelu_grad = es::CompliantNodeBuilder(graph_builder.GetCGraphBuilder())
        .OpType("PReluGrad")
        .Name("PReluGrad")
        .IrDefInputs({
            {"dy", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"weight", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"dx", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"da", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .Inputs({dy, x, weight})
        .Build();

    auto graph = graph_builder.BuildAndReset({prelu_grad.GetOutput(0), prelu_grad.GetOutput(1)});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*prelu_grad.GetOutput(0).GetProducer(), 0});

    pattern_graphs.emplace_back(std::move(pattern));
    return pattern_graphs;
}

bool PReluGradUpdateFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(PASS_NAME.c_str(), "Enter MeetRequirements for PReluGradUpdateFusionPass");

    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, PASS_NAME.c_str(), "Get platform_info failed.");
    
    const std::string soc = platform_info.str_info.short_soc_version;
    OPS_LOG_D(PASS_NAME.c_str(), "Platform short soc: %s", soc.c_str());
    
    bool is_supported = (soc == "Ascend910_93") || (soc == "Ascend950");
    if (!is_supported) {
        OPS_LOG_D(PASS_NAME.c_str(), "Only support Ascend910_93 and Ascend950");
        return false;
    }

    return true;
}

GraphUniqPtr PReluGradUpdateFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(PASS_NAME.c_str(), "Enter Replacement for PReluGradUpdateFusionPass");
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_dy = replace_graph_builder.CreateInput(0, "dy", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_x = replace_graph_builder.CreateInput(1, "x", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_weight = replace_graph_builder.CreateInput(2, "weight", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());

    auto prelu_grad_update = es::CompliantNodeBuilder(replace_graph_builder.GetCGraphBuilder())
        .OpType("PReluGradUpdate")
        .Name("PReluGradUpdate")
        .IrDefInputs({
            {"dy", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"weight", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"dx", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"update", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .Inputs({r_dy, r_x, r_weight})
        .Build();

    auto prelu_grad_reduce = es::CompliantNodeBuilder(replace_graph_builder.GetCGraphBuilder())
        .OpType("PReluGradReduce")
        .Name("PReluGradReduce")
        .IrDefInputs({
            {"dy", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"weight", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"update", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        })
        .IrDefOutputs({
            {"da", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
        })
        .Inputs({r_dy, r_x, r_weight, prelu_grad_update.GetOutput(1)})
        .Build();

    GraphUniqPtr replace_graph = replace_graph_builder.BuildAndReset({prelu_grad_update.GetOutput(0), prelu_grad_reduce.GetOutput(0)});

    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(PASS_NAME.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    return replace_graph;
}

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraph_inputs, std::vector<Shape>& input_shapes,
    std::vector<DataType>& input_dtypes, std::vector<Format>& input_formats)
{
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
        input_dtypes.emplace_back(tensor_desc.GetDataType());
        input_formats.emplace_back(tensor_desc.GetFormat());
    }
}

static Status InferShape(const GraphUniqPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OPS_LOG_D(PASS_NAME.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

REG_FUSION_PASS(PReluGradUpdateFusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops
