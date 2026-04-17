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
 * \file gather_fusion_pass.cpp
 * \brief Gather --> GatherV2 fusion pass (regbase only)
 *
 *       x     indices                  x     indices   axis(=0)
 *        \      /                       \      |       /
 *        Gather            -->           GatherV2
 *          |                                |
 *          y                                y
 */

#include "gather_fusion_pass.h"
#include "es_nn_ops.h"
#include "compliant_node_builder.h"
#include "common/inc/error_util.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/es_graph_builder.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {

const std::string kPassName = "GatherToGatherV2FusionPass";
const int64_t kCaptureIdxOutput = 0l;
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
// Pattern：匹配 Gather 算子（CompliantNodeBuilder，Gather 无 ES API）
// ---------------------------------------------------------------------------
std::vector<PatternUniqPtr> GatherToGatherV2FusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for GatherToGatherV2FusionPass");
    std::vector<PatternUniqPtr> patterns;

    auto graph_builder = es::EsGraphBuilder(kPassName.c_str());
    auto x = graph_builder.CreateInput(0);
    auto indices = graph_builder.CreateInput(1);

    ge::Graph* graph_ptr = graph_builder.GetCGraphBuilder()->GetGraph();

    GNode op_node = es::CompliantNodeBuilder(graph_ptr)
        .OpType("Gather")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                       {"indices", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"batch_dims", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
             es::CreateFrom(static_cast<int64_t>(0))},
            {"is_preprocessed", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
             es::CreateFrom(false)},
            {"negative_index_support", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
             es::CreateFrom(false)}
        })
        .Build();

    GNode x_node = *x.GetProducer();
    GNode indices_node = *indices.GetProducer();
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, x_node, 0, op_node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, indices_node, 0, op_node, 1);

    es::EsTensorHolder output(graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(op_node, 0));

    auto graph = graph_builder.BuildAndReset({output});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));

    return patterns;
}

// ---------------------------------------------------------------------------
// MeetRequirements：校验平台
// ---------------------------------------------------------------------------
bool GatherToGatherV2FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements");

    if (!IsTargetPlatform()) {
        OPS_LOG_D(kPassName.c_str(), "Platform check failed, skip fusion.");
        return false;
    }

    NodeIo captured;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(kCaptureIdxOutput, captured) != SUCCESS,
        false, kPassName.c_str(), "Failed to get captured tensor.");

    AscendString node_type;
    captured.node.GetType(node_type);
    std::string type_str = node_type.GetString();
    if (type_str != "Gather") {
        OPS_LOG_D(kPassName.c_str(), "Matched node type %s is not Gather, skip.", type_str.c_str());
        return false;
    }

    return true;
}
// ---------------------------------------------------------------------------
// Replacement：构建替换图 GatherV2 (x, indices, axis=0)
// ---------------------------------------------------------------------------
GraphUniqPtr GatherToGatherV2FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement");

    // 1. 获取匹配节点信息
    NodeIo captured;
    if (match_result->GetCapturedTensor(kCaptureIdxOutput, captured) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get captured tensor.");
        return nullptr;
    }

    // 2. 获取原始 Gather 节点的属性
    int64_t batch_dims = 0;
    bool is_preprocessed = false;
    bool negative_index_support = false;
    captured.node.GetAttr("batch_dims", batch_dims);
    captured.node.GetAttr("is_preprocessed", is_preprocessed);
    captured.node.GetAttr("negative_index_support", negative_index_support);

    // 3. 获取子图边界输入信息
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    // 4. 创建替换图
    auto builder = es::EsGraphBuilder("replacement");
    auto r_x = builder.CreateInput(
        0, "x", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_indices = builder.CreateInput(
        1, "indices", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());

    ge::Graph* graph_ptr = builder.GetCGraphBuilder()->GetGraph();

    // 5. 创建 axis 标量常量节点 (值为 0, 类型 INT64)
    auto r_axis = builder.CreateScalar(static_cast<int64_t>(0));

    // 6. 创建 GatherV2 节点（无 ES API，使用 CompliantNodeBuilder）
    GNode gatherv2_node = es::CompliantNodeBuilder(graph_ptr)
        .OpType("GatherV2")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                       {"indices", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                       {"axis", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"batch_dims", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
             es::CreateFrom(batch_dims)},
            {"is_preprocessed", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
             es::CreateFrom(is_preprocessed)},
            {"negative_index_support", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
             es::CreateFrom(negative_index_support)}
        })
        .Build();

    // 7. 连边
    GNode x_node = *r_x.GetProducer();
    GNode indices_node = *r_indices.GetProducer();
    GNode axis_node = *r_axis.GetProducer();
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, x_node, 0, gatherv2_node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, indices_node, 0, gatherv2_node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph_ptr, axis_node, 0, gatherv2_node, 2);

    // 8. 构建替换图
    es::EsTensorHolder gatherv2_output(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(gatherv2_node, 0));
    GraphUniqPtr replace_graph = builder.BuildAndReset({gatherv2_output});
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

REG_FUSION_PASS(GatherToGatherV2FusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops
