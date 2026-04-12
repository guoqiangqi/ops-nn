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
 * \file tensor_scatter_add_fusion_pass.cpp
 * \brief TensorScatterAdd / ScatterNonAliasingAdd --> TensorMove + ScatterNdAdd
 *
 *   x        indices    updates           x        indices  updates
 *    \         |          /                |           |       /
 *     \        |         /                 |           |      /
 *   TensorScatterAdd           -->    TensorMove      |     /
 *   or ScatterNonAliasingAdd              |           |    /
 *            |                            |           |   /
 *            y                        ScatterNdAdd(use_locking=false)
 *                                         |
 *                                         y
 */

#include "tensor_scatter_add_fusion_pass.h"
#include "es_nn_ops.h"
#include "compliant_node_builder.h"
#include "common/inc/error_util.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/es_graph_builder.h"
#include <set>

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {

const std::string kPassName = "TensorScatterAddFusionPass";
const int64_t kCaptureIdxOutput = 0l;
const std::set<std::string> kSupportedOpTypes = {"TensorScatterAdd", "ScatterNonAliasingAdd"};

// ---------------------------------------------------------------------------
// 工具函数
// ---------------------------------------------------------------------------
bool IsTargetPlatform()
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    bool is_supported = (soc == "Ascend910_93") || (soc == "Ascend950");
    if (!is_supported) {
        OPS_LOG_D(kPassName.c_str(), "Platform %s is not supported.", soc.c_str());
        return false;
    }
    return true;
}

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraph_inputs,
    std::vector<Shape>& input_shapes,
    std::vector<DataType>& input_dtypes,
    std::vector<Format>& input_formats)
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

static void UpdateInputFormat(GNode& node, uint32_t idx, Format format)
{
    TensorDesc desc;
    node.GetInputDesc(idx, desc);
    desc.SetFormat(format);
    node.UpdateInputDesc(idx, desc);
}

static Status InferShape(const GraphUniqPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacement.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// 构建单个 Pattern：使用 CompliantNodeBuilder（方案B，TensorScatterAdd 无 ES API）
// ---------------------------------------------------------------------------
static PatternUniqPtr MakePattern(const std::string& op_type)
{
    auto graph_builder = es::EsGraphBuilder((kPassName + "_" + op_type).c_str());
    auto x = graph_builder.CreateInput(0);
    auto indices = graph_builder.CreateInput(1);
    auto updates = graph_builder.CreateInput(2);

    ge::Graph* graph_ptr = graph_builder.GetCGraphBuilder()->GetGraph();

    GNode op_node = es::CompliantNodeBuilder(graph_ptr)
        .OpType(op_type.c_str())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                       {"indices", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                       {"updates", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    GNode x_node = *x.GetProducer();
    GNode indices_node = *indices.GetProducer();
    GNode updates_node = *updates.GetProducer();
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, x_node, 0, op_node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, indices_node, 0, op_node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, updates_node, 0, op_node, 2);

    es::EsTensorHolder output(graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(op_node, 0));

    auto graph = graph_builder.BuildAndReset({output});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.GetProducer(), 0});
    return pattern;
}

// ===========================================================================
// Patterns — 方案B：CompliantNodeBuilder 构建 Pattern
// ===========================================================================
std::vector<PatternUniqPtr> TensorScatterAddFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for TensorScatterAddFusionPass");
    std::vector<PatternUniqPtr> patterns;
    patterns.emplace_back(MakePattern("TensorScatterAdd"));
    patterns.emplace_back(MakePattern("ScatterNonAliasingAdd"));
    return patterns;
}

// ===========================================================================
// MeetRequirements — 校验平台 + 匹配节点 OpType
// ===========================================================================
bool TensorScatterAddFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for TensorScatterAddFusionPass");

    if (!IsTargetPlatform()) {
        OPS_LOG_D(kPassName.c_str(), "Platform check failed, skip fusion.");
        return false;
    }

    NodeIo captured;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCaptureIdxOutput, captured) != SUCCESS,
        false, kPassName.c_str(), "Failed to get captured tensor.");

    // 校验匹配节点的 OpType
    AscendString node_type;
    captured.node.GetType(node_type);
    std::string type_str = node_type.GetString();
    if (kSupportedOpTypes.find(type_str) == kSupportedOpTypes.end()) {
        OPS_LOG_D(kPassName.c_str(), "Matched node type %s is not supported, skip.", type_str.c_str());
        return false;
    }

    return true;
}

// ===========================================================================
// Replacement — 构建替换图：TensorMove + ScatterNdAdd
// ===========================================================================
GraphUniqPtr TensorScatterAddFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for TensorScatterAddFusionPass");

    // 1. 获取子图边界的所有输入信息
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    // 2. 创建替换图输入
    auto builder = es::EsGraphBuilder("replacement");
    auto r_x = builder.CreateInput(
        0, "x", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_indices = builder.CreateInput(
        1, "indices", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());
    auto r_updates = builder.CreateInput(
        2, "updates", input_dtypes[2], input_formats[2], input_shapes[2].GetDims());

    ge::Graph* graph_ptr = builder.GetCGraphBuilder()->GetGraph();

    // 3. TensorMove 节点（仓内无 ES API，使用 CompliantNodeBuilder）
    GNode tensor_move_node = es::CompliantNodeBuilder(graph_ptr)
        .OpType("TensorMove")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .InstanceOutputShape("y", input_shapes[0].GetDims())
        .InstanceOutputDataType("y", input_dtypes[0])
        .InstanceOutputFormat("y", input_formats[0])
        .Build();

    // 4. 连边：x -> TensorMove
    GNode x_node = *r_x.GetProducer();
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, x_node, 0, tensor_move_node, 0);

    // 4.1 刷新 TensorMove 节点输入的 Format（InferShape 不推导 Format）
    UpdateInputFormat(tensor_move_node, 0, input_formats[0]);

    // 5. TensorMove 输出转为 EsTensorHolder，用于 ScatterNdAdd ES API
    es::EsTensorHolder tensor_move_output(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(tensor_move_node, 0));

    // 6. ScatterNdAdd 节点（使用 ES API）
    auto scatter_nd_add_output = es::ScatterNdAdd(tensor_move_output, r_indices, r_updates, false);

    // 7. 刷新 ScatterNdAdd 节点所有输入的 Format（InferShape 不推导 Format）
    GNode scatter_nd_add_node = *scatter_nd_add_output.GetProducer();
    UpdateInputFormat(scatter_nd_add_node, 0, input_formats[0]);
    UpdateInputFormat(scatter_nd_add_node, 1, input_formats[1]);
    UpdateInputFormat(scatter_nd_add_node, 2, input_formats[2]);

    // 8. 构建替换图
    GraphUniqPtr replace_graph = builder.BuildAndReset({scatter_nd_add_output});
    if (replace_graph == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "BuildAndReset returned nullptr.");
        return nullptr;
    }

    // 9. InferShape
    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_W(kPassName.c_str(), "InferShape failed, continue with manual desc.");
    }

    OPS_LOG_D(kPassName.c_str(), "Replacement graph built successfully.");
    return replace_graph;
}

REG_FUSION_PASS(TensorScatterAddFusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops