/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_bernoulli_fusion_pass.cpp
 * \brief bernoulli fusion pass (StatelessBernoulliV2 --> StatelessBernoulli)
 *
 * Pattern:
 *              x(prob), seed, offset              x(prob), seed, offset
 *                  |                              |
 *           StatelessBernoulliV2    ==>   StatelessBernoulli
 *                  |                              |
 *                  y                              y
 *
 * The key difference:
 * - StatelessBernoulliV2 has 3 inputs: x (prob tensor), seed, offset
 * - StatelessBernoulli has 4 inputs: shape, prob, seed, offset
 * - The shape is dynamically extracted using es::Shape operator
 */

#include <vector>
#include <string>
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "log/log.h"
#include "stateless_bernoulli_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

static const std::string kPassName = "StatelessBernoulliFusionPass";
static const int64_t kCaptureIdxV2Node = 0l;

std::vector<PatternUniqPtr> StatelessBernoulliFusionPass::Patterns()
{
    OP_LOGD(kPassName.c_str(), "Enter Patterns for StatelessBernoulliFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    auto graphBuilder = es::EsGraphBuilder(kPassName.c_str());

    auto x = graphBuilder.CreateInput(0);
    auto seed = graphBuilder.CreateInput(1);
    auto offset = graphBuilder.CreateInput(2);

    auto output = es::StatelessBernoulliV2(x, seed, offset);
    auto graph = graphBuilder.BuildAndReset({output});

    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.GetProducer(), 0});

    patternGraphs.emplace_back(std::move(pattern));
    return patternGraphs;
}

bool StatelessBernoulliFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OP_LOGD(kPassName.c_str(), "Enter MeetRequirements for StatelessBernoulliFusionPass");

    // 1. Platform check - only Ascend950 is supported
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Get platformInfo failed.");
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (soc != "Ascend950") {
        OP_LOGD(kPassName.c_str(), "Platform %s is not supported, only Ascend950.", soc.c_str());
        return false;
    }

    // 2. Get matched node and check type
    NodeIo v2NodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxV2Node, v2NodeIo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to GetCaptured tensor");
        return false;
    }
    AscendString nodeType;
    v2NodeIo.node.GetType(nodeType);
    std::string typeStr = nodeType.GetString();
    if (typeStr != "StatelessBernoulliV2") {
        OP_LOGD(kPassName.c_str(), "Node type %s is not StatelessBernoulliV2, skip.", typeStr.c_str());
        return false;
    }

    // 3. Check input dtype - StatelessBernoulliV2 input x(prob) supports FLOAT16 and FLOAT
    TensorDesc inputDesc;
    v2NodeIo.node.GetInputDesc(0, inputDesc);
    DataType inputDtype = inputDesc.GetDataType();
    if (inputDtype != DT_FLOAT16 && inputDtype != DT_FLOAT) {
        OP_LOGD(kPassName.c_str(), "Input prob dtype %d not supported, skip.", inputDtype);
        return false;
    }

    return true;
}

std::unique_ptr<Graph> StatelessBernoulliFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OP_LOGD(kPassName.c_str(), "Enter Replacement for StatelessBernoulliFusionPass");

    // 1. Get inputs info from matched subgraph
    std::vector<SubgraphInput> subgraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    // 2. Get dtype attribute from the original StatelessBernoulliV2 node
    NodeIo v2NodeIo;
    if (match_result->GetCapturedTensor(kCaptureIdxV2Node, v2NodeIo) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to GetCaptured tensor in Replacement");
        return nullptr;
    }

    DataType dtype = DT_FLOAT;
    v2NodeIo.node.GetAttr("dtype", dtype);
    if (dtype == DT_UNDEFINED) {
        dtype = DT_FLOAT;
    }

    // 3. Build replacement graph
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    // Create inputs: x(prob), seed, offset (same as StatelessBernoulliV2)
    std::vector<int64_t> probDims;
    for (size_t i = 0; i < inputShapes[0].GetDimNum(); i++) {
        probDims.push_back(inputShapes[0].GetDim(i));
    }
    std::vector<int64_t> seedDims;
    for (size_t i = 0; i < inputShapes[1].GetDimNum(); i++) {
        seedDims.push_back(inputShapes[1].GetDim(i));
    }
    std::vector<int64_t> offsetDims;
    for (size_t i = 0; i < inputShapes[2].GetDimNum(); i++) {
        offsetDims.push_back(inputShapes[2].GetDim(i));
    }

    auto rProb = replaceGraphBuilder.CreateInput(0, "prob", inputDtypes[0], inputFormats[0], probDims);
    auto rSeed = replaceGraphBuilder.CreateInput(1, "seed", inputDtypes[1], inputFormats[1], seedDims);
    auto rOffset = replaceGraphBuilder.CreateInput(2, "offset", inputDtypes[2], inputFormats[2], offsetDims);

    // 4. Use es::Shape to dynamically extract shape tensor from prob input
    // es::Shape returns a 1D int64 tensor containing the shape dimensions
    auto rShape = es::Shape(rProb, DT_INT64);

    // 5. Create StatelessBernoulli node with 4 inputs: shape, prob, seed, offset
    auto output = es::StatelessBernoulli(rShape, rProb, rSeed, rOffset, dtype);

    // 6. Build and infer shape
    std::vector<es::EsTensorHolder> outputs = {output};
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset(outputs);

    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    return replaceGraph;
}

static void GetInputsInfo(const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
                          std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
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

static Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
{
    OP_LOGD(kPassName.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

REG_FUSION_PASS(StatelessBernoulliFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
