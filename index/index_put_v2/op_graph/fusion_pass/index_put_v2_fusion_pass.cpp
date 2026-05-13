/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "common/inc/error_util.h"
#include "index_put_v2_fusion_pass.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "index_put_v2_utils.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

const std::string patternName = "IndexPutV2Patterns";
const std::string replacementName = "IndexPutV2PatternsReplacement";
const int64_t kIndexPutWithSortV2CaptureIdx = 0l;
const int64_t kIdxIndices = 4;

PatternUniqPtr CreatePatter (int32_t indicesN) 
{
    string passname = patternName + "indices Num" + to_string(indicesN);
    auto graphBuilder = es::EsGraphBuilder(passname.c_str());
    auto [x, value, indexedSizes, indexedStrides] = graphBuilder.CreateInputs<4>();
    std::vector<es::EsTensorHolder> indices;
    for (int i = 0; i <= indicesN; i++) {
        indices.emplace_back(graphBuilder.CreateInput(kIdxIndices + i));
    }

    auto indexPutOpOut = es::IndexPutV2(x, value, indexedSizes, indexedStrides, indices);
    std::vector<es::EsTensorHolder> outPuts;
    outPuts.emplace_back(indexPutOpOut);
    auto graph = graphBuilder.BuildAndReset(outPuts);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*indexPutOpOut.GetProducer(), 0});

    return pattern;
}

std::vector<PatternUniqPtr> IndexPutV2FusionPass::Patterns()
{
    OPS_LOG_D(patternName.c_str(), "Enter Patterns for IndexPutV2FusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    for (int32_t i = 0; i < 8; i++) {
        auto pattern = CreatePatter(i);
        patternGraphs.emplace_back(std::move(pattern));
    }

    return patternGraphs;
}

static bool IsDeterministic() 
{
    return true;
}

static bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, patternName.c_str(), "Get platform_info failed.");
    const std::string soc = platformInfo.str_info.short_soc_version;
    bool isPlatform950 = (soc == "Ascend950");
    OPS_LOG_D(patternName.c_str(), "Platform short soc: %s", soc.c_str());
    if (!isPlatform950) {
        OPS_LOG_D(patternName.c_str(), "Platform is not support, only work on Ascend950 or Ascend910_93.");
        return false;
    }
    return true;
}

static void GetInputsInfo(
    const std::vector<SubgraphInput>& subgraphInputs, std::vector<Shape>& inputShapes,
    std::vector<DataType>& inputDtypes, std::vector<Format>& inputFormats)
{
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        AscendString nodeType;
        matchNode.node.GetType(nodeType);
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
        inputDtypes.emplace_back(tensorDesc.GetDataType());
        inputFormats.emplace_back(tensorDesc.GetFormat());
    }
}

bool IndexPutV2FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(patternName.c_str(), "Enter MeetRequirements for AddLayerNormFusionPass");

    if (!IsTargetPlatform()) {
        OPS_LOG_D(patternName.c_str(), "Check platform fail");
        return false;
    }

    if (!IsDeterministic()) {
        OPS_LOG_D(patternName.c_str(), "No Determinitic");
        return false;
    }

    return true;
}

static Status InferShape(const GraphUniqPtr& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    OPS_LOG_D(patternName.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

GraphUniqPtr IndexPutV2FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    std::vector<SubgraphInput> subgraphInputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    int inputSize = inputShapes.size();
    auto replacementGraphBuilder = es::EsGraphBuilder(replacementName.c_str());
    NodeIo indexPutWithSortV2node;
    if (match_result->GetCapturedTensor(kIndexPutWithSortV2CaptureIdx, indexPutWithSortV2node) != SUCCESS) {
        OPS_LOG_E(patternName.c_str(), "get indexputwithsortv2 node failed.");
    }
    bool attrAccumulate;
    indexPutWithSortV2node.node.GetAttr("accumulate", attrAccumulate);

    std::vector<int64_t> stride(inputShapes[0].GetDimNum(), 1);
    std::vector<int64_t> valueSize(inputShapes[0].GetDimNum(), 0);
    auto selfShape = inputShapes[0];
    valueSize[valueSize.size() -  1] = selfShape.GetDim(valueSize.size() -  1);
    for (int32_t i = valueSize.size() -  2; i >= 0; --i) {
        valueSize[i] = selfShape.GetDim(i);
        stride[i] = stride[i + 1] * valueSize[i + 1];
    }

    auto xStride = replacementGraphBuilder.CreateConst(stride, {inputShapes[0].GetDimNum()});
    auto xShapeSize = replacementGraphBuilder.CreateConst(valueSize, {inputShapes[0].GetDimNum()});
    std::vector<es::EsTensorHolder> rIndices;
    std::vector<int64_t> rIndexedSizes(inputShapes[0].GetDimNum(), 0);

    auto rX = replacementGraphBuilder.CreateInput(
        0, "x", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto rValue = replacementGraphBuilder.CreateInput(
        1, "value", inputDtypes[1], inputFormats[1], inputShapes[1].GetDims());
    auto rIndexedSizest = replacementGraphBuilder.CreateInput(
        2, "indexed_sizes", inputDtypes[2], inputFormats[2], valueSize);
    auto rIndexedStrides = replacementGraphBuilder.CreateInput(
        3, "indexed_strides", inputDtypes[3], inputFormats[3], stride);

    for(int i = 4; i < inputSize; i++) {
        std::string indicesName = "indices" + to_string(i - 4);
        rIndices.emplace_back(replacementGraphBuilder.CreateInput(
        i, indicesName.c_str(), inputDtypes[i], inputFormats[i], inputShapes[i].GetDims()));
        if (inputShapes[i].GetShapeSize() > 0) {
            rIndexedSizes[i - 4] = 1;
        }
    }

    auto linearIndex = es::LinearIndexV2(rIndices, xStride, xShapeSize);
    auto [sortIndex, posIdx] = es::Sort(linearIndex, -1, false, true, DT_INT32);
    auto posIdxCast = es::Cast(posIdx, DT_INT32);
    auto indexPutOpOut = es::IndexPutWithSortV2(rX, linearIndex, posIdxCast, rValue, rIndexedSizes, attrAccumulate);
    std::vector<es::EsTensorHolder> outPuts;
    outPuts.emplace_back(indexPutOpOut);
    GraphUniqPtr replaceGraph = replacementGraphBuilder.BuildAndReset(outPuts);
    if (InferShape(replaceGraph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(patternName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }

    return std::move(replaceGraph);
}

REG_FUSION_PASS(IndexPutV2FusionPass).Stage(CustomPassStage::kCompatibleInherited);
}