/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \brief dynamic_quant_update_scatter_v2_fusion_pass.cpp
 * \details fusion pass
 *                         x                            x  indices  In0  In1  In2
 *                         |                            |     |      |    |    |
 *          Const0    DynamicQuantV2                    |     |      |    |    |
 *                \       /|\                           |     |      |    |    |
 *                 Reshape0| \                --->     DynamicQuantUpdateScatterV2
 *                      /  | Neg indices                  |         |        |
 *        Const1   Bitcast0|   \ * /|                     |         |        |
 *              \     /    | *  \ / |                    var   var_scale var_offset
 *           In0 Reshape1 *| In1 X  | In2
 *             \    /  *   |  | / \ |  |
 *       Const2 Scatter0 Scatter1 Scatter2
 *           \    |        |        |
 *            Reshape2     |        |
 *                |        |        |
 *     Const3 Bitcast1 Unsqueeze0 Unsqueeze1
 *           \    |        |        |
 *            Reshape3     |        |
 *                |        |        |
 *               var   var_scale var_offset
 */

#include <vector>
#include <string>
#include <algorithm>
#include "common/inc/error_util.h"
#include "dynamic_quant_update_scatter_v2_fusion_pass.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/es_graph_builder.h"
#include "compliant_node_builder.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

static const std::string kPassName = "DynamicQuantUpdateScatterV2FusionPass";
static const std::string kFusedOpType = "DynamicQuantUpdateScatterV2";

static const int64_t kCaptureIdxDynamicQuantV2 = 0L;
static const int64_t kCaptureIdxScatter0 = 1L;
static const int64_t kCaptureIdxReshape3 = 2L;

static const uint32_t kIdx0 = 0;
static const uint32_t kIdx1 = 1;
static const uint32_t kIdx2 = 2;
static const uint32_t kIdx3 = 3;
static const uint32_t kIdx4 = 4;
static const uint32_t kIdx8 = 8;
static const int64_t kFullLoadHSize = 14960;

static void SetTensorDescForNode(GNode& node, DataType dtype = DT_FLOAT16, Format format = FORMAT_ND)
{
    TensorDesc outputDesc;
    node.GetOutputDesc(0, outputDesc);
    outputDesc.SetDataType(dtype);
    outputDesc.SetShape(Shape({1}));
    outputDesc.SetFormat(format);
    node.UpdateOutputDesc(0, outputDesc);
}

static es::EsTensorHolder BuildDynamicQuantV2(es::EsGraphBuilder& graphBuilder,
    const es::EsTensorHolder& x)
{
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graphPtr)
        .OpType("DynamicQuantV2")
        .Name("DynamicQuantV2")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"scale", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"offset", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    SetTensorDescForNode(node, DT_INT4);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildReshape(es::EsGraphBuilder& graphBuilder,
    const es::EsTensorHolder& input, const es::EsTensorHolder& shape, const std::string& name)
{
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graphPtr)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    SetTensorDescForNode(node, DT_INT4);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *shape.GetProducer(), shape.GetProducerOutIndex(), node, 1);
    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildBitcast(es::EsGraphBuilder& graphBuilder,
    const es::EsTensorHolder& input, const std::string& name)
{
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graphPtr)
        .OpType("Bitcast")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    SetTensorDescForNode(node, DT_INT32);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildScatter(es::EsGraphBuilder& graphBuilder,
    const es::EsTensorHolder& var, const es::EsTensorHolder& indices,
    const es::EsTensorHolder& updates, const std::string& name)
{
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graphPtr)
        .OpType("Scatter")
        .Name(name.c_str())
        .IrDefInputs({
            {"var", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"indices", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"updates", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({
            {"var", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    SetTensorDescForNode(node, DT_INT32);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *var.GetProducer(), var.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *indices.GetProducer(), indices.GetProducerOutIndex(), node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *updates.GetProducer(), updates.GetProducerOutIndex(), node, 2);
    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

std::vector<PatternUniqPtr> DynamicQuantUpdateScatterV2FusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns");
    std::vector<PatternUniqPtr> patternGraphs;

    auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());

    // Create inputs
    auto x = graphBuilder.CreateInput(0);         // DynamicQuantV2 input
    auto input0 = graphBuilder.CreateInput(1);    // Scatter0 var input (In0)
    auto indices = graphBuilder.CreateInput(2);   // Scatter0 indices
    auto const0 = graphBuilder.CreateInput(3);    // Reshape0 shape
    auto const1 = graphBuilder.CreateInput(4);    // Reshape1 shape
    auto const2 = graphBuilder.CreateInput(5);    // Reshape2 shape
    auto const3 = graphBuilder.CreateInput(6);    // Reshape3 shape

    SetTensorDescForNode(*x.GetProducer(), DT_FLOAT16);
    SetTensorDescForNode(*input0.GetProducer(), DT_INT32);
    SetTensorDescForNode(*indices.GetProducer(), DT_INT32);
    SetTensorDescForNode(*const0.GetProducer(), DT_INT64);
    SetTensorDescForNode(*const1.GetProducer(), DT_INT64);
    SetTensorDescForNode(*const2.GetProducer(), DT_INT64);
    SetTensorDescForNode(*const3.GetProducer(), DT_INT64);

    // Build pattern: DynamicQuantV2 -> Reshape0 -> Bitcast0 -> Reshape1 -> Scatter0
    //               -> Reshape2 -> Bitcast1 -> Reshape3
    auto dynamicQuantV2 = BuildDynamicQuantV2(graphBuilder, x);
    auto reshape0 = BuildReshape(graphBuilder, dynamicQuantV2, const0, "Reshape0");
    auto bitcast0 = BuildBitcast(graphBuilder, reshape0, "Bitcast0");
    auto reshape1 = BuildReshape(graphBuilder, bitcast0, const1, "Reshape1");
    auto scatter0 = BuildScatter(graphBuilder, input0, indices, reshape1, "Scatter0");
    auto reshape2 = BuildReshape(graphBuilder, scatter0, const2, "Reshape2");
    auto bitcast1 = BuildBitcast(graphBuilder, reshape2, "Bitcast1");
    auto reshape3 = BuildReshape(graphBuilder, bitcast1, const3, "Reshape3");

    auto graph = graphBuilder.BuildAndReset(std::vector<es::EsTensorHolder>{reshape3});

    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*dynamicQuantV2.GetProducer(), 0});
    pattern->CaptureTensor({*scatter0.GetProducer(), 0});
    pattern->CaptureTensor({*reshape3.GetProducer(), 0});
    patternGraphs.emplace_back(std::move(pattern));

    return patternGraphs;
}

static bool CheckNodeShape(NodeIo& dynamicQuantV2NodeIo, NodeIo& scatterNodeIo)
{
    // Check x shape: must be 3D
    TensorDesc xDesc;
    dynamicQuantV2NodeIo.node.GetInputDesc(0, xDesc);
    Shape xShape = xDesc.GetShape();
    if (xShape.GetDimNum() != kIdx3) {
        OPS_LOG_D(kPassName.c_str(), "x shape dim count %zu != 3.", xShape.GetDimNum());
        return false;
    }

    int64_t hDim = xShape.GetDim(kIdx2);
    if ((hDim % kIdx8) != 0 || hDim > kFullLoadHSize) {
        OPS_LOG_D(kPassName.c_str(), "H dim %ld not valid (must be %%8==0 and <=14960).", hDim);
        return false;
    }

    // Check var shape: must be 4D
    TensorDesc varDesc;
    scatterNodeIo.node.GetInputDesc(0, varDesc);
    Shape varShape = varDesc.GetShape();
    if (varShape.GetDimNum() != kIdx4) {
        OPS_LOG_D(kPassName.c_str(), "var shape dim count %zu != 4.", varShape.GetDimNum());
        return false;
    }

    if (varShape.GetDim(kIdx2) != kIdx1 ||
        (varShape.GetDim(kIdx3) * static_cast<int64_t>(kIdx8)) != hDim) {
        OPS_LOG_D(kPassName.c_str(), "var shape not consistent with x.");
        return false;
    }
    return true;
}

static bool CheckNodeDataType(NodeIo& dynamicQuantV2NodeIo, NodeIo& scatterNodeIo,
                              NodeIo& reshapeNodeIo)
{
    // Check x dtype: FP16 or BF16
    TensorDesc xDesc;
    dynamicQuantV2NodeIo.node.GetInputDesc(0, xDesc);
    DataType xDtype = xDesc.GetDataType();
    if (xDtype != DT_FLOAT16 && xDtype != DT_BF16) {
        OPS_LOG_D(kPassName.c_str(), "x dtype %d not supported.", xDtype);
        return false;
    }

    // Check quant output: must be INT4
    TensorDesc quantOutDesc;
    dynamicQuantV2NodeIo.node.GetOutputDesc(0, quantOutDesc);
    if (quantOutDesc.GetDataType() != DT_INT4) {
        OPS_LOG_D(kPassName.c_str(), "Quant output not INT4.");
        return false;
    }

    // Check indices dtype: INT32
    TensorDesc indicesDesc;
    scatterNodeIo.node.GetInputDesc(1, indicesDesc);
    if (indicesDesc.GetDataType() != DT_INT32) {
        OPS_LOG_D(kPassName.c_str(), "Indices dtype not INT32.");
        return false;
    }

    // Check var dtype: INT32
    TensorDesc varDesc;
    scatterNodeIo.node.GetInputDesc(0, varDesc);
    if (varDesc.GetDataType() != DT_INT32) {
        OPS_LOG_D(kPassName.c_str(), "var dtype not INT32.");
        return false;
    }

    // Check var output dtype: INT4
    TensorDesc varOutDesc;
    reshapeNodeIo.node.GetOutputDesc(0, varOutDesc);
    if (varOutDesc.GetDataType() != DT_INT4) {
        OPS_LOG_D(kPassName.c_str(), "var output dtype not INT4.");
        return false;
    }
    return true;
}

bool DynamicQuantUpdateScatterV2FusionPass::MeetRequirements(
    const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements");

    NodeIo dynamicQuantV2NodeIo;
    NodeIo scatterNodeIo;
    NodeIo reshapeNodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxDynamicQuantV2, dynamicQuantV2NodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get DynamicQuantV2 node.");
        return false;
    }
    if (match_result->GetCapturedTensor(kCaptureIdxScatter0, scatterNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get Scatter0 node.");
        return false;
    }
    if (match_result->GetCapturedTensor(kCaptureIdxReshape3, reshapeNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get Reshape3 node.");
        return false;
    }

    if (!CheckNodeShape(dynamicQuantV2NodeIo, scatterNodeIo)) {
        return false;
    }

    if (!CheckNodeDataType(dynamicQuantV2NodeIo, scatterNodeIo, reshapeNodeIo)) {
        return false;
    }

    return true;
}

static void GetInputsInfo(const std::vector<SubgraphInput>& subgraphInputs,
                          std::vector<Shape>& inputShapes,
                          std::vector<DataType>& inputDtypes,
                          std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

static Status InferShape(const std::unique_ptr<Graph>& replaceGraph,
                         const std::vector<SubgraphInput>& subgraphInputs)
{
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

static es::EsTensorHolder BuildDynamicQuantUpdateScatterV2(
    es::EsGraphBuilder& graphBuilder, std::vector<es::EsTensorHolder>& inputs)
{
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("DynamicQuantUpdateScatterV2")
        .Name("DynamicQuantUpdateScatterV2")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"indices", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"var", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"var_scale", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"var_offset", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({
            {"var", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"var_scale", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"var_offset", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    // Connect inputs
    for (size_t i = 0; i < inputs.size() && i < 5; ++i) {
        es::AddEdgeAndUpdatePeerDesc(*graph,
            *inputs[i].GetProducer(), inputs[i].GetProducerOutIndex(), node, i);
    }

    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

std::unique_ptr<Graph> DynamicQuantUpdateScatterV2FusionPass::Replacement(
    const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement");

    // 1. Get inputs info
    std::vector<SubgraphInput> subgraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    // 2. Build replacement graph
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    std::vector<es::EsTensorHolder> replaceInputs;
    for (size_t i = 0; i < inputShapes.size(); ++i) {
        std::vector<int64_t> dims;
        for (size_t d = 0; d < inputShapes[i].GetDimNum(); ++d) {
            dims.push_back(inputShapes[i].GetDim(d));
        }
        std::string name = "input_" + std::to_string(i);
        auto input = replaceGraphBuilder.CreateInput(i, name.c_str(),
            inputDtypes[i], inputFormats[i], dims);
        replaceInputs.push_back(input);
    }

    auto fusedOutput = BuildDynamicQuantUpdateScatterV2(replaceGraphBuilder, replaceInputs);
    auto replaceGraph = replaceGraphBuilder.BuildAndReset({fusedOutput});

    // Infer shape
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    OPS_LOG_I(kPassName.c_str(), "DynamicQuantUpdateScatterV2 fusion success!");
    return replaceGraph;
}

REG_FUSION_PASS(DynamicQuantUpdateScatterV2FusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
