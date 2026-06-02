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

#include <vector>
#include <string>
#include <set>
#include <algorithm>
#include "common/inc/error_util.h"
#include "multi_add_rms_norm_dynamic_quant_fusion_pass.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/es_graph_builder.h"
#include "compliant_node_builder.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace OPS {
namespace NN {

static const std::string kPassName = "MultiAddRmsNormDynamicQuantFusionPass";
static const std::string kFusedOpType = "MultiAddRmsNormDynamicQuant";
static const std::string kPatternAddRmsNorm = "AddRmsNorm";
static const std::string kPatternDynamicQuant = "DynamicQuant";
static const std::string kPatternReshape = "Reshape";

static const int64_t kCaptureIdxAddRmsNorm = 0L;
static const int64_t kCaptureIdxDynamicQuant = 1L;

static const std::vector<DataType> kX1SupportTypes = {DT_FLOAT16, DT_BF16};

static bool IsSupportPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OPS_LOG_W(kPassName.c_str(), "Get platform info failed.");
        return false;
    }
    static const std::set<std::string> supportPlatList = {"Ascend910B", "Ascend910_93"};
    const std::string currentPlat = platformInfo.str_info.short_soc_version;
    if (supportPlatList.count(currentPlat) == 0) {
        OPS_LOG_D(kPassName.c_str(), "Platform %s not supported.", currentPlat.c_str());
        return false;
    }
    return true;
}

static bool IsTrainingScene()
{
    std::string graphRunMode;
    ge::GetContext().GetOption("ge.graphRunMode", graphRunMode);
    const int32_t base = 10;
    bool isTrainMode = static_cast<GraphRunMode>(std::strtol(graphRunMode.c_str(), nullptr, base)) == TRAIN;
    return isTrainMode;
}

static bool CheckAddRmsNormNode(NodeIo& addRmsNormNodeIo)
{
    // Check x1 dtype
    TensorDesc x1Desc;
    addRmsNormNodeIo.node.GetInputDesc(0, x1Desc);
    DataType x1Type = x1Desc.GetDataType();
    bool isSupportType = (std::find(kX1SupportTypes.begin(), kX1SupportTypes.end(), x1Type) != kX1SupportTypes.end());
    if (!isSupportType) {
        OPS_LOG_D(kPassName.c_str(), "AddRmsNorm x1 dtype %d not supported.", x1Type);
        return false;
    }

    // Check gamma shape (must be 1D)
    TensorDesc gammaDesc;
    addRmsNormNodeIo.node.GetInputDesc(2, gammaDesc);
    Shape gammaShape = gammaDesc.GetShape();
    if (gammaShape.GetDimNum() != 1) {
        OPS_LOG_D(kPassName.c_str(), "Gamma must be 1D, got %zu dims.", gammaShape.GetDimNum());
        return false;
    }
    return true;
}

static bool CheckDynamicQuantNode(NodeIo& dynamicQuantNodeIo)
{
    AscendString nodeType;
    dynamicQuantNodeIo.node.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != "DynamicQuant") {
        OPS_LOG_D(kPassName.c_str(), "Node type %s is not DynamicQuant.", typeStr.c_str());
        return false;
    }
    return true;
}

static void SetTensorDescForNode(GNode& node, DataType dtype = DT_FLOAT16, Format format = FORMAT_ND)
{
    TensorDesc outputDesc;
    node.GetOutputDesc(0, outputDesc);
    outputDesc.SetDataType(dtype);
    outputDesc.SetShape(Shape({1}));
    outputDesc.SetFormat(format);
    node.UpdateOutputDesc(0, outputDesc);
}

static es::EsTensorHolder BuildAddRmsNorm(es::EsGraphBuilder& graphBuilder,
    const es::EsTensorHolder& x1, const es::EsTensorHolder& x2, const es::EsTensorHolder& gamma)
{
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graphPtr)
        .OpType("AddRmsNorm")
        .Name("AddRmsNorm")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"gamma", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"rstd", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"x", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    SetTensorDescForNode(node, DT_FLOAT16);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *x1.GetProducer(), x1.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *x2.GetProducer(), x2.GetProducerOutIndex(), node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *gamma.GetProducer(), gamma.GetProducerOutIndex(), node, 2);

    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildDynamicQuant(es::EsGraphBuilder& graphBuilder,
    const es::EsTensorHolder& input)
{
    auto graphPtr = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graphPtr)
        .OpType("DynamicQuant")
        .Name("DynamicQuant")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"smooth_scales", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"scale", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .Build();

    SetTensorDescForNode(node, DT_INT8);
    es::AddEdgeAndUpdatePeerDesc(*graphPtr, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);

    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

std::vector<PatternUniqPtr> MultiAddRmsNormDynamicQuantFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns");
    std::vector<PatternUniqPtr> patternGraphs;

    // Pattern 1: AddRmsNorm -> DynamicQuant (common)
    {
        auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());
        auto x1 = graphBuilder.CreateInput(0);
        auto x2 = graphBuilder.CreateInput(1);
        auto gamma = graphBuilder.CreateInput(2);
        SetTensorDescForNode(*x1.GetProducer(), DT_FLOAT16);
        SetTensorDescForNode(*x2.GetProducer(), DT_FLOAT16);
        SetTensorDescForNode(*gamma.GetProducer(), DT_FLOAT16);

        auto addRmsNorm = BuildAddRmsNorm(graphBuilder, x1, x2, gamma);
        auto dynamicQuant = BuildDynamicQuant(graphBuilder, addRmsNorm);

        auto graph = graphBuilder.BuildAndReset(std::vector<es::EsTensorHolder>{dynamicQuant});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*addRmsNorm.GetProducer(), 0});
        pattern->CaptureTensor({*dynamicQuant.GetProducer(), 0});
        patternGraphs.emplace_back(std::move(pattern));
    }

    return patternGraphs;
}

bool MultiAddRmsNormDynamicQuantFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements");

    if (!IsSupportPlatform()) {
        OPS_LOG_D(kPassName.c_str(), "Platform not supported.");
        return false;
    }

    if (IsTrainingScene()) {
        OPS_LOG_D(kPassName.c_str(), "Training scene not supported.");
        return false;
    }

    NodeIo addRmsNormNodeIo;
    NodeIo dynamicQuantNodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxAddRmsNorm, addRmsNormNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get AddRmsNorm node.");
        return false;
    }
    if (match_result->GetCapturedTensor(kCaptureIdxDynamicQuant, dynamicQuantNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get DynamicQuant node.");
        return false;
    }

    if (!CheckAddRmsNormNode(addRmsNormNodeIo)) {
        OPS_LOG_D(kPassName.c_str(), "AddRmsNorm check failed.");
        return false;
    }

    if (!CheckDynamicQuantNode(dynamicQuantNodeIo)) {
        OPS_LOG_D(kPassName.c_str(), "DynamicQuant check failed.");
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
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacement.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

static es::EsTensorHolder BuildMultiAddRmsNormDynamicQuant(
    es::EsGraphBuilder& graphBuilder, std::vector<es::EsTensorHolder>& inputs,
    bool hasSmoothScale, float epsilon)
{
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    std::vector<es::CompliantNodeBuilder::IrDefInput> irInputs = {
        {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"gamma", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"smooth_scale1", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        {"smooth_scale2", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
    };

    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("MultiAddRmsNormDynamicQuant")
        .Name("MultiAddRmsNormDynamicQuant")
        .IrDefInputs(irInputs)
        .IrDefOutputs({
            {"y1", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"y2", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"x", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"scale1", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
            {"scale2", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}
        })
        .IrDefAttrs({
            {"epsilon", es::CompliantNodeBuilder::kEsAttrRequired, "Float",
             es::CreateFrom(epsilon)}
        })
        .Build();

    // Connect inputs: x1(0), x2(1), gamma(2)
    for (size_t i = 0; i < 3 && i < inputs.size(); ++i) {
        es::AddEdgeAndUpdatePeerDesc(*graph,
            *inputs[i].GetProducer(), inputs[i].GetProducerOutIndex(), node, i);
    }

    // Connect smooth_scale1 if present (index 3)
    if (hasSmoothScale && inputs.size() > 3) {
        es::AddEdgeAndUpdatePeerDesc(*graph,
            *inputs[3].GetProducer(), inputs[3].GetProducerOutIndex(), node, 3);
    }

    return es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

std::unique_ptr<Graph> MultiAddRmsNormDynamicQuantFusionPass::Replacement(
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

    // 2. Get matched nodes for attribute extraction
    NodeIo addRmsNormNodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxAddRmsNorm, addRmsNormNodeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get AddRmsNorm node in Replacement.");
        return nullptr;
    }

    // 3. Get epsilon attribute from AddRmsNorm
    float epsilon = 0.000001f;
    addRmsNormNodeIo.node.GetAttr("epsilon", epsilon);

    // 4. Build replacement graph
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    // Create inputs with proper shape/dtype info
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

    bool hasSmoothScale = (inputShapes.size() > 3);
    auto fusedOutput = BuildMultiAddRmsNormDynamicQuant(
        replaceGraphBuilder, replaceInputs, hasSmoothScale, epsilon);

    auto replaceGraph = replaceGraphBuilder.BuildAndReset({fusedOutput});

    // Infer shape
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }

    OPS_LOG_I(kPassName.c_str(), "MultiAddRmsNormDynamicQuant fusion success!");
    return replaceGraph;
}

REG_FUSION_PASS(MultiAddRmsNormDynamicQuantFusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace NN
} // namespace OPS
