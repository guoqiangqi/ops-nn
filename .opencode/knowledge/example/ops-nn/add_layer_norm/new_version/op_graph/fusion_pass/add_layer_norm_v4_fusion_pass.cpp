/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include "add_layer_norm_v4_fusion_pass.h"
#include "common/inc/error_util.h"
#include "platform/platform_info.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "add_layer_norm_utils.h"

namespace ops {
namespace {
const std::string kPassName = "AddLayerNormV4FusionPass";
const std::string kPatternOutputCast = "Cast1";
const std::string kPatternOutputAdd = "Add2";
const int64_t kLayerNormV4CaptureIdx = 0l;
const int64_t kAdd1CaptureIdx = 1l;
const int64_t kAdd2CaptureIdx = 2l;
const int64_t kCast1CaptureIdx = 3l;

const int64_t kGammaInputIndex = 2;
const int64_t kBetaInputIndex = 3;

bool GetOptionalInputIfExist(const GNode& node, int32_t inputIndex, TensorDesc& inputDesc)
{
    const auto node2PortIndex = node.GetInDataNodesAndPortIndexs(inputIndex);
    if (node2PortIndex.first == nullptr) {
        return false;
    }
    if (node.GetInputDesc(inputIndex, inputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    return true;
}

bool IsOptionalInputDescAsExpect(const TensorDesc& inputDesc, const Shape& x1Shape)
{
    const auto shape = inputDesc.GetShape();
    if (IsDynamicShape(shape)) {
        return false;
    }
    if (shape.GetDim(0) != x1Shape.GetDims().back()) {
        return false;
    }
    if (shape.GetDimNum() != 1) {
        return false;
    }
    if (inputDesc.GetDataType() != DT_FLOAT) {
        return false;
    }
    return true;
}

std::string GetPatternNameByParamConfig(const std::array<bool, 6>& paramConfig)
{
    auto patternName = paramConfig[0] ? kPassName + "Cast1" : kPassName;
    patternName = paramConfig[1] ? patternName + "Gamma" : patternName;
    patternName = paramConfig[2] ? patternName + "Beta" : patternName;
    patternName = paramConfig[3] ? patternName + "Add2" : patternName;
    patternName = paramConfig[4] ? patternName + "BiasFirst" : patternName + "BiasSecond";
    patternName = paramConfig[5] ? patternName + "AddFirst" : patternName + "AddSecond";
    return patternName;
}

PatternUniqPtr MakePatternForLayernormV4(const std::array<bool, 6>& paramConfig)
{
    auto patternName = GetPatternNameByParamConfig(paramConfig);
    auto graphBuilder = es::EsGraphBuilder(patternName.c_str());
    auto [x1, x2, bias, normalizedShape] = graphBuilder.CreateInputs<4>();
    auto add1 = paramConfig[4] ? bias + x2 : x2 + bias;
    auto add2 = paramConfig[5] ? add1 + x1 : x1 + add1;
    auto cast1 = es::Cast(add2, DT_FLOAT);
    int64_t curDataIndex = 3;
    es::EsTensorHolder gamma = paramConfig[1] ? graphBuilder.CreateInput(++curDataIndex) : nullptr;
    es::EsTensorHolder beta = paramConfig[2] ? graphBuilder.CreateInput(++curDataIndex) : nullptr;

    auto [y, mean, rstd] = es::LayerNormV4(cast1, normalizedShape, gamma, beta);
    y = es::Cast(y, DT_FLOAT16);

    std::vector<es::EsTensorHolder> patternOutputs = {y, mean, rstd};
    if (paramConfig[0]) {
        // paramConfig[0]表示是否将cast1作为输出
        patternOutputs.emplace_back(cast1);
    }
    if (paramConfig[3]) {
        // paramConfig[3]表示是否将add2作为输出
        patternOutputs.emplace_back(add2);
    }
    auto graph = graphBuilder.BuildAndReset(patternOutputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*mean.GetProducer(), 0})
        .CaptureTensor({*add1.GetProducer(), 0})
        .CaptureTensor({*add2.GetProducer(), 0})
        .CaptureTensor({*cast1.GetProducer(), 0});
    return pattern;
}

bool IsAscend950Platform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    OP_LOGE_IF(
        fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");

    const std::string soc = platformInfo.str_info.short_soc_version;
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    if (soc != "Ascend950") {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support, layerNormV4 only work on Ascend950.");
        return false;
    }
    return true;
}

Status GetLNV4BeginNormAxis(const GNode& layerNormNode, int32_t& beginNormAxis)
{
    TensorDesc xInputDesc;
    layerNormNode.GetInputDesc(0, xInputDesc);
    const size_t xRank = xInputDesc.GetShape().GetDimNum();

    TensorDesc normalizedShapeInputDesc;
    layerNormNode.GetInputDesc(1, normalizedShapeInputDesc);
    auto normalizedShapeShape = normalizedShapeInputDesc.GetShape();
    const int64_t normalizedShapeRank = (normalizedShapeShape.GetDimNum() == 0) ?
                                              1 :
                                              normalizedShapeShape.GetDim(0);
    if (normalizedShapeRank <= 0) {
        OP_LOGE(kPassName.c_str(), "normalized_shape can not be -1");
        return FAILED;
    }
    beginNormAxis = xRank - normalizedShapeRank;
    return SUCCESS;
}

bool IsBeginNormAxisRight(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo layerNormV4Node;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kLayerNormV4CaptureIdx, layerNormV4Node) != SUCCESS, false,
        kPassName.c_str(),
        "get layernorm node failed.");
    NodeIo add2Node;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kAdd2CaptureIdx, add2Node) != SUCCESS, false, kPassName.c_str(),
        "get add2 node failed.");
    int32_t beginNormAxis = -2;
    if (GetLNV4BeginNormAxis(layerNormV4Node.node, beginNormAxis) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get begin_norm_axis");
        return false;
    }
    TensorDesc add2Input0TensorDesc;
    add2Node.node.GetInputDesc(0, add2Input0TensorDesc);
    if (beginNormAxis != -1 && beginNormAxis != ((int64_t)add2Input0TensorDesc.GetShape().GetDimNum() - 1)) {
        OPS_LOG_D(kPassName.c_str(), "Attr begin_norm_axis must be -1 or last axis, not change.");
        return false;
    }
    return true;
}

bool IsAdd1ShapeDataTypeValid(const GNode& add1Node, const AscendString& add1NodeName)
{
    TensorDesc add1Input0TensorDesc;
    TensorDesc add1Input1TensorDesc;
    add1Node.GetInputDesc(0, add1Input0TensorDesc);
    add1Node.GetInputDesc(1, add1Input1TensorDesc);

    const auto add1Input0Shape = add1Input0TensorDesc.GetShape();
    const auto add1Input1Shape = add1Input1TensorDesc.GetShape();
    auto [add1InputxShape, add1InputbiasShape] = add1Input0Shape.GetShapeSize() > add1Input1Shape.
                                                      GetShapeSize() ?
                                                         std::pair{add1Input0Shape, add1Input1Shape} :
                                                         std::pair{add1Input1Shape, add1Input0Shape};

    if (add1InputxShape.GetDimNum() < add1InputbiasShape.GetDimNum()) {
        OPS_LOG_D(kPassName.c_str(), "%s not support dim of bias larger than dim of x.", add1NodeName.GetString());
        return false;
    }
    if (IsScaler(add1InputxShape) || IsScaler(add1InputbiasShape)) {
        OPS_LOG_D(kPassName.c_str(), "%s inputs not support scaler.", add1NodeName.GetString());
        return false;
    }
    if (IsDynamicShape(add1InputxShape) || IsDynamicShape(add1InputbiasShape)) {
        OPS_LOG_D(kPassName.c_str(), "%s not support dynamic input.", add1NodeName.GetString());
        return false;
    }
    if (add1InputxShape.GetDims().back() != add1InputbiasShape.GetDims().back()) {
        OPS_LOG_D(kPassName.c_str(), "Only support %s inputs have same last dim.", add1NodeName.GetString());
        return false;
    }
    if (add1Input0TensorDesc.GetDataType() != add1Input1TensorDesc.GetDataType()) {
        OPS_LOG_D(kPassName.c_str(), "Only support %s inputs have same dtype.", add1NodeName.GetString());
        return false;
    }
    const std::set<DataType> supportedDatatype = {DT_FLOAT16, DT_BF16};
    if (supportedDatatype.count(add1Input0TensorDesc.GetDataType()) == 0) {
        OPS_LOG_D(
            kPassName.c_str(), "Only support %s inputs fp16/bf16, but now is %d", add1NodeName.GetString(),
            add1Input0TensorDesc.GetDataType());
        return false;
    }
    return true;
}

bool IsGammaBetaTensorDescAsExpect(const GNode& layerNormV4Node, const Shape& x1Shape)
{
    bool isGammaExist = false;
    TensorDesc gammaTensorDesc;
    if (GetOptionalInputIfExist(layerNormV4Node, kGammaInputIndex, gammaTensorDesc)) {
        isGammaExist = true;
        if (!IsOptionalInputDescAsExpect(gammaTensorDesc, x1Shape)) {
            return false;
        }
    }
    bool isBetaExist = false;
    TensorDesc betaTensorDesc;
    if (GetOptionalInputIfExist(layerNormV4Node, kBetaInputIndex, betaTensorDesc)) {
        isBetaExist = true;
        if (!IsOptionalInputDescAsExpect(betaTensorDesc, x1Shape)) {
            return false;
        }
    }
    if (isGammaExist && isBetaExist) {
        OP_LOGE_IF(
            gammaTensorDesc.GetShape().GetDims() != betaTensorDesc.GetShape().GetDims(), false,
            kPassName.c_str(), "Only support gamma/beta have same shape.");
        OP_LOGE_IF(
            gammaTensorDesc.GetDataType() != betaTensorDesc.GetDataType(), false,
            kPassName.c_str(), "Only support gamma/beta have same dtype.");
    }
    return true;
}

bool IsAllInputShapeDtypeRight(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo add1OutNode;
    NodeIo add2OutNode;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kAdd1CaptureIdx, add1OutNode) != SUCCESS, false, kPassName,
        "Failed to GetCapture tensor");
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kAdd2CaptureIdx, add2OutNode) != SUCCESS, false, kPassName,
        "Failed to GetCapture tensor");
    auto add1Node = add1OutNode.node;
    auto add2Node = add2OutNode.node;
    AscendString add1NodeName;
    add1Node.GetName(add1NodeName);
    AscendString add2NodeName;
    add2Node.GetName(add2NodeName);

    if (!IsAdd1ShapeDataTypeValid(add1Node, add1NodeName)) {
        OPS_LOG_D(kPassName, "%s shape/dtype invalid", add1NodeName.GetString());
        return false;
    }
    if (!IsAdd2InputValid(add1Node, add2Node, add1NodeName, add2NodeName, kPassName)) {
        OPS_LOG_D(kPassName, "%s shape/dtype invalid", add2NodeName.GetString());
        return false;
    }

    NodeIo layerNormV4Output;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kLayerNormV4CaptureIdx, layerNormV4Output) != SUCCESS, false, kPassName,
        "Failed to get layernormv4");
    auto layerNormV4Node = layerNormV4Output.node;
    AscendString layerNormNodeName;
    layerNormV4Node.GetName(layerNormNodeName);

    TensorDesc add2Input0TensorDesc;
    add2Node.GetInputDesc(0, add2Input0TensorDesc);
    if (!IsGammaBetaTensorDescAsExpect(layerNormV4Node, add2Input0TensorDesc.GetShape())) {
        OPS_LOG_D(kPassName, "beta/gamma in %s is invalid", layerNormNodeName.GetString());
        return false;
    }
    return true;
}

struct OptionalFillInfo {
    int32_t optionalInputIndex;
    float32_t fillValue;
};

es::EsTensorHolder GetOrFillOptionalInput(
    const GNode& layerNormNode, const es::EsTensorHolder& normalizeShape, const OptionalFillInfo& fillInfo,
    es::EsGraphBuilder& graphBuilder, int64_t& currentDataIndex)
{
    TensorDesc optionalInputDesc;
    if (GetOptionalInputIfExist(layerNormNode, fillInfo.optionalInputIndex, optionalInputDesc)) {
        return graphBuilder.CreateInput(++currentDataIndex);
    }
    auto fillValue = graphBuilder.CreateScalar(fillInfo.fillValue);
    return es::Fill(normalizeShape, fillValue);
}
} // namespace

std::vector<PatternUniqPtr> AddLayerNormV4FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;
    // 遍历所有参数情况
    for (int i = 0; i < 64; ++i) {
        std::array<bool, 6> paramConfig{(i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0, (i & 16) != 0,
                                         (i & 32) != 0};
        patternGraphs.emplace_back(MakePatternForLayernormV4(paramConfig));
    }
    return patternGraphs;
}

bool AddLayerNormV4FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter AddLayerNormV4FusionPass MeetRequirements");
    if (!IsAscend950Platform()) {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support, layerNormV4 only work on Ascend910_95.");
        return false;
    }
    if (!IsBeginNormAxisRight(matchResult)) {
        OPS_LOG_D(kPassName.c_str(), "CheckAllAttr Failed.");
        return false;
    }
    if (!IsAllInputShapeDtypeRight(matchResult)) {
        OPS_LOG_D(kPassName.c_str(), "CheckAllInputShape Failed.");
        return false;
    }
    if (IsCast1HasControlEdge(matchResult, kCast1CaptureIdx, kPassName)) {
        OPS_LOG_D(kPassName.c_str(), "Not support cast_1 have control edge.");
        return false;
    }
    NodeIo layerNormOutput;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kLayerNormV4CaptureIdx, layerNormOutput) != SUCCESS, false, kPassName,
        "Failed to get layernorm in meetrequirements");
    auto yOutputNodes = layerNormOutput.node.GetOutDataNodesAndPortIndexs(0);
    if (yOutputNodes.size() != 1) {
        return false;
    }
    return true;
}

std::unique_ptr<Graph> AddLayerNormV4FusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter AddLayerNormV4FusionPass Replacement");
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    std::vector<Shape> inputShapes;
    std::vector<DataType> inputDtypes;
    std::vector<Format> inputFormats;
    GetInputsInfo(subgraphInputs, inputShapes, inputDtypes, inputFormats);

    auto rX1 = replaceGraphBuilder.CreateInput(0, "x1", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto rX2 = replaceGraphBuilder.CreateInput(1, "x2", inputDtypes[1], inputFormats[1], inputShapes[1].GetDims());
    auto rBias = replaceGraphBuilder.CreateInput(2, "bias", inputDtypes[2], inputFormats[2], inputShapes[2].GetDims());
    auto rNormalizeShape = replaceGraphBuilder.CreateInput(3, "normalize_shape", inputDtypes[3], inputFormats[3], inputShapes[3].GetDims());
    int64_t currentDataIndex = 3;
    NodeIo layerNormV4Node;
    if (matchResult->GetCapturedTensor(kLayerNormV4CaptureIdx, layerNormV4Node) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "get layernorm node failed.");
    }
    auto rGamma = GetOrFillOptionalInput(
        layerNormV4Node.node, rNormalizeShape, {kGammaInputIndex, 1.0f}, replaceGraphBuilder, currentDataIndex);
    auto rBeta = GetOrFillOptionalInput(
        layerNormV4Node.node, rNormalizeShape, {kBetaInputIndex, 0.0f}, replaceGraphBuilder, currentDataIndex);
    float32_t epsilon;
    layerNormV4Node.node.GetAttr("epsilon", epsilon);
    es::AddLayerNormOutput addlayernorm = es::AddLayerNorm(rX1, rX2, rGamma, rBeta, rBias, epsilon, true);
    GNode addlayernormNode = *addlayernorm.y.GetProducer();
    auto layernormNodeFormat = inputFormats[3];
    UpdateAddLayerNormFormat(layernormNodeFormat, addlayernormNode);

    std::vector<es::EsTensorHolder> replaceOutputs = {addlayernorm.y, addlayernorm.mean, addlayernorm.rstd};
    AscendString patternName;
    matchResult->GetPatternGraph().GetName(patternName);
    std::string patternNameStr = patternName.GetString();
    if (patternNameStr.find(kPatternOutputCast) != std::string::npos) {
        replaceOutputs.emplace_back(es::Cast(addlayernorm.x, DT_FLOAT));
    }
    if (patternNameStr.find(kPatternOutputAdd) != std::string::npos) {
        replaceOutputs.emplace_back(addlayernorm.x);
    }
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset(replaceOutputs);

    OP_LOGW_IF(
        replaceGraph->AddControlEdge(*rNormalizeShape.GetProducer(), *addlayernorm.y.GetProducer()) != SUCCESS,
        kPassName.c_str(), "Add control edge failed.");
    OPS_LOG_I(kPassName.c_str(), "Add control edge from normalize_shape to addlayernorm.");
    if (InferShape(replaceGraph, subgraphInputs, kPassName) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    return std::move(replaceGraph);
}

REG_FUSION_PASS(AddLayerNormV4FusionPass).Stage(CustomPassStage::kAfterInferShape);
}
